import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from ll_router import main, proxy
from ll_router.config import Backend, Config
from ll_router.streaming import forward_stream


ERROR = {"error": {"code": "vision_disabled", "message": "vision is off"}}
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAI0lEQVR4nGP8//8/AymAiSTVDKMaiANMRKqDg1ENxACSQwkAVW0DHeN02ZEAAAAASUVORK5CYII="
IMAGE = [{"role": "user", "content": [
    {"type": "text", "text": "Describe this"}, {"type": "image_url", "image_url": {"url": PNG}},
]}]


class Chunks(httpx.AsyncByteStream):
    def __init__(self, *parts):
        self.parts = parts
        self.closed = False

    async def __aiter__(self):
        for part in self.parts:
            if isinstance(part, Exception):
                raise part
            yield part

    async def aclose(self):
        self.closed = True


class VisionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.posts = []
        self.gets = []
        self.stream = None
        self.up_status = 200
        self.mime = "text/event-stream"
        async def handle(req):
            if req.method == "GET":
                self.assertEqual(req.url.path, "/v1/models")
                self.gets.append(req.url.host)
                if req.url.host == "offline":
                    raise httpx.ConnectError("offline")
                return httpx.Response(200, json={"data": [
                    {"id": "v", "architecture": {"input_modalities": ["text", "image"]}},
                    {"id": "t", "architecture": {"input_modalities": ["text", "image"]},
                     "modalities": {"vision": False}},
                    {"id": "different-model", "modalities": {"vision": True}},
                ]})
            self.assertEqual(req.url.path, "/v1/chat/completions")
            body = json.loads(req.content)
            self.posts.append(body)
            if self.stream is not None:
                return httpx.Response(self.up_status, headers={"Content-Type": self.mime}, stream=self.stream)
            if body["model"] == "v":
                self.assertEqual(body["messages"], IMAGE)
                if body.get("stream"):
                    return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                          stream=Chunks(b'data: {"choices":[]}\n\ndata: [DONE]\n\n'))
                return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
            return httpx.Response(400, json=ERROR)

        self.upstream = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self.router = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://router")
        self.addAsyncCleanup(self.router.aclose)
        self.addAsyncCleanup(self.upstream.aclose)
        config = Config([
            Backend("multi", "http://models", "cpu", 1, {"camera": "v", "alias": "v", "text": "t", "unknown": "u"},
                    read_model_catalog=True, input_modalities={"t": ["text", "image"]}),
            Backend("offline", "http://offline", "cpu", 1, {"other": "v"}, read_model_catalog=True),
            Backend("fixed", "http://fixed", "cpu", 1, {"fixed": "v"}, input_modalities={"v": ["text"]}),
        ])
        self.enterContext(patch.object(proxy, "_HTTPX", self.upstream))
        self.enterContext(patch.object(proxy, "_semaphores", {}))
        self.enterContext(patch.object(main, "config", config))
        self.ensure = self.enterContext(patch.object(main, "ensure_active", new_callable=AsyncMock))

    async def chat(self, model, stream):
        return await self.router.post("/v1/chat/completions", json={"model": model, "messages": IMAGE, "stream": stream})

    async def test_catalog_is_read_only_and_matches_served_id(self):
        rows = {r["id"]: r for r in (await self.router.get("/v1/models")).json()["data"]}
        self.assertCountEqual(self.gets, ["models", "offline"])
        self.assertEqual(rows["alias"]["backend_model"], "v")
        self.assertEqual(rows["alias"]["kind"], "chat")
        for alias in ("alias", "camera"):
            self.assertEqual(rows[alias]["architecture"]["input_modalities"], ["text", "image"])
        for alias in ("text", "fixed"):
            self.assertEqual(rows[alias]["architecture"]["input_modalities"], ["text"])
        for alias in ("unknown", "other"):
            self.assertNotIn("architecture", rows[alias])
        self.assertEqual(self.posts, [])
        self.ensure.assert_not_awaited()

    async def test_image_alias_forwards_png_unchanged(self):
        for stream in (False, True):
            r = await self.chat("alias", stream)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(self.posts[-1]["model"], "v")
            if stream:
                self.assertTrue(r.content.endswith(b"data: [DONE]\n\n"))
            else:
                self.assertEqual(r.json()["choices"][0]["message"]["content"], "ok")

    async def test_disabled_and_unknown_both_response_modes(self):
        for alias in ("text", "unknown"):
            for stream in (True, False):
                r = await self.chat(alias, stream)
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.headers["Content-Type"], "application/json")
                self.assertEqual(r.json()["error"]["code"], "vision_disabled")
        self.assertEqual([r["model"] for r in self.posts], ["u", "u"])

    async def test_first_frame_rejection(self):
        data = json.dumps(ERROR).encode()
        for prefix in (b"", b"data: "):
            self.stream = Chunks(prefix + data[:9], data[9:] + b"\r\n\r", b"\n")
            r = await self.chat("unknown", True)
            self.assertEqual((r.status_code, r.json()), (400, ERROR))
            self.assertTrue(self.stream.closed)
            self.assertEqual(proxy._semaphores["multi"]._value, 1)

    async def test_error_after_start_is_one_complete_sse_event(self):
        for prefix in (b"", b"data: "):
            self.stream = Chunks(b": open\r\n\r", b"\n" + prefix + b'{"err', b'or":{"code":"vision_disabled"}}')
            r = await self.chat("unknown", True)
            self.assertEqual(r.status_code, 200)
            self.assertIn("text/event-stream", r.headers["Content-Type"])
            self.assertEqual(r.text.splitlines(), [": open", "", 'data: {"error":{"code":"vision_disabled"}}',
                                                  "", "data: [DONE]", ""])
            self.assertTrue(self.stream.closed)

    async def test_success_status_with_json_refusal(self):
        self.mime = "application/json"
        for stream in (False, True):
            self.stream = Chunks(json.dumps(ERROR).encode())
            r = await self.chat("unknown", stream)
            self.assertEqual((r.status_code, r.json()), (400, ERROR))

    async def test_http_error_preserved_before_headers(self):
        self.mime, self.up_status = "application/json", 429
        self.stream = Chunks(b'{"error":{"code":"busy"}}')
        r = await self.chat("unknown", True)
        self.assertEqual((r.status_code, r.json()), (429, {"error": {"code": "busy"}}))

    async def test_broken_stream_after_headers(self):
        self.stream = Chunks(b": open\n\n", httpx.ReadError("link closed"))
        r = await self.chat("unknown", True)
        self.assertIn("upstream_stream_error", r.text)
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        self.assertEqual(proxy._semaphores["multi"]._value, 1)

    async def test_disconnect_before_iteration_releases_permit(self):
        self.stream = Chunks(b": open\n\n")
        sem = asyncio.Semaphore(0)
        response = await forward_stream(self.upstream, "http://models/v1/chat/completions",
                                        {"model": "u"}, sem)
        async def fail_send(message):
            raise OSError("client left")
        with self.assertRaises(Exception):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, fail_send)
        self.assertTrue(self.stream.closed)
        self.assertEqual(sem._value, 1)
