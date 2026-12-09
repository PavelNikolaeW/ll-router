"""Inspect the upstream response before committing downstream SSE headers."""
import json
import re
from contextlib import AsyncExitStack, aclosing

import anyio
import httpx
from fastapi.responses import JSONResponse, StreamingResponse


def _error(code, message):
    return {"error": {"code": code, "type": "upstream_error", "message": message}}


def error_status(payload, default=502):
    err = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(err, dict) and err.get("code") == "vision_disabled":
        return 400
    return default


def _as_sse(payload):
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\ndata: [DONE]\n\n"


# A blank line ends an SSE event. Keep CRLF intact across transport chunks.
_SEPARATOR = re.compile(rb"\r\n\r\n|\n\n|\r\r")


async def _frames(chunks):
    buf = bytearray()
    async for chunk in chunks:
        start = max(0, len(buf) - 3)
        buf.extend(chunk)
        while match := _SEPARATOR.search(buf, start):
            yield bytes(buf[:match.end()])
            del buf[:match.end()]
            start = 0
    if buf:
        yield bytes(buf)


def _frame_error(frame):
    # Also accept a backend that writes a bare JSON error to an open event stream.
    if frame.lstrip().startswith(b"{"):
        data = frame
    else:
        data = b"\n".join(line[5:].lstrip(b" ") for line in frame.splitlines() if line.startswith(b"data:"))
    if b'"error"' in data:
        try:
            obj = json.loads(data)
        except ValueError:
            return None
        if isinstance(obj, dict) and "error" in obj:
            return obj
    return None


class _OwnedStream(StreamingResponse):
    """Release the upstream even when a downstream send fails before iteration."""
    def __init__(self, content, close):
        super().__init__(content, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self.close = close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()
                await self.close()


async def forward_stream(client, url, body, sem, *, iter_chunks=None, transform=None):
    # The caller transfers exactly one acquired permit, including on early errors.
    stack = AsyncExitStack()
    stack.callback(sem.release)
    transferred = False
    try:
        resp = await stack.enter_async_context(client.stream("POST", url, json=body))
        mime = resp.headers.get("content-type", "").partition(";")[0].strip().lower()
        if resp.status_code >= 300 or mime != "text/event-stream":
            await resp.aread()
            try:
                payload = resp.json()
            except ValueError:
                payload = _error("invalid_upstream_response", "Expected JSON or an event stream.")
                return JSONResponse(payload, status_code=resp.status_code if resp.is_error else 502)
            status = resp.status_code
            if resp.is_success and isinstance(payload, dict) and "error" in payload:
                status = error_status(payload)
            return JSONResponse(payload, status_code=status)

        chunks = iter_chunks(resp) if iter_chunks else resp.aiter_bytes()
        await stack.enter_async_context(aclosing(chunks))
        frames = await stack.enter_async_context(aclosing(_frames(chunks)))
        first = await anext(frames, b"")
        error = _frame_error(first)
        if error is not None:
            return JSONResponse(error, status_code=error_status(error))

        async def generate():
            try:
                if first:
                    yield transform(first) if transform else first
                async for frame in frames:
                    error = _frame_error(frame)
                    if error is not None:
                        yield _as_sse(error)
                        return
                    yield transform(frame) if transform else frame
            except httpx.HTTPError:
                yield _as_sse(_error("upstream_stream_error", "The upstream stream was interrupted."))
            finally:
                with anyio.CancelScope(shield=True):
                    await stack.aclose()

        result = _OwnedStream(generate(), stack.aclose)
        transferred = True
        return result
    except httpx.HTTPError:
        return JSONResponse(_error("upstream_unavailable", "Could not read the upstream response."), status_code=502)
    finally:
        if not transferred:
            with anyio.CancelScope(shield=True):
                await stack.aclose()
