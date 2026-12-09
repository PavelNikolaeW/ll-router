"""Image input capabilities belong to a serving route and its upstream model ID."""
import asyncio

import httpx
from fastapi.responses import JSONResponse

from .config import Backend


def _modalities(value):
    if isinstance(value, list) and value and all(isinstance(x, str) and x for x in value):
        return value
    return None


async def _read_catalog(client: httpx.AsyncClient, url: str) -> dict:
    try:
        async with asyncio.timeout(1):
            response = await client.get(url.rstrip("/") + "/v1/models", timeout=1)
        response.raise_for_status()
        data = response.json()
    except (TimeoutError, httpx.HTTPError, ValueError):
        return {}
    rows = data.get("data") if isinstance(data, dict) else None
    result = {}
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        arch = row.get("architecture")
        inputs = _modalities(arch.get("input_modalities")) if isinstance(arch, dict) else None
        flags = row.get("modalities")
        vision = flags.get("vision") if isinstance(flags, dict) else None
        if vision is False:  # Runtime disablement wins over architecture metadata.
            inputs = [x for x in inputs or ["text"] if x != "image"] or ["text"]
        elif vision is True and inputs is None:
            inputs = ["text", "image"]
        result[row["id"]] = inputs
    return result


async def read_catalogs(client, routes):
    urls = {b.url for b, _ in routes if b.read_model_catalog and b.kind == "chat"}
    return dict(zip(urls, await asyncio.gather(*(_read_catalog(client, url) for url in urls))))


def input_modalities(backend: Backend, model: str, catalogs):
    if backend.kind != "chat":
        return None
    runtime = catalogs.get(backend.url, {}) if backend.read_model_catalog else {}
    if runtime and model not in runtime:
        return None  # A different model is listening at this address.
    reported = runtime.get(model)
    configured = _modalities(backend.input_modalities.get(model))
    if configured and reported:
        # A route-level restriction can narrow the upstream capabilities.
        return [m for m in reported if m in configured] or None
    return reported or configured


def has_image(body):
    messages = body.get("messages")
    return isinstance(messages, list) and any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for message in messages if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


async def image_refusal(client, backend, model, body):
    if has_image(body):
        catalogs = await read_catalogs(client, [(backend, model)])
        inputs = input_modalities(backend, model, catalogs)
        if inputs is not None and "image" not in inputs:
            return JSONResponse({"error": {
                "code": "vision_disabled", "type": "invalid_request_error",
                "message": "This route does not accept image inputs.",
            }}, status_code=400)
    return None
