"""OpenAI-compatible HTTP endpoints, shared by the server and the client daemon.

Implements ``GET /v1/models``, ``POST /v1/chat/completions`` and ``POST /v1/completions``
with streaming (server-sent events) and non-streaming responses. Generation itself is
delegated to a callable, so the same handlers run on the server (in-process loopback with a
server-side lookup drafter) and in ``specmesh connect`` (remote server, local drafters).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from aiohttp import web

from ..errors import GenerationRejected, ServerError
from ..protocol import FinishReason
from ..sampling import SamplingParams
from ..tokenizers import IncrementalDecoder, Tokenizer, normalize_messages


@dataclass
class GenRequest:
    params: SamplingParams
    messages: list[dict[str, Any]] | None = None
    prompt: str | None = None
    prompt_tokens: list[int] | None = None
    json_keys: list[str] | None = None


class GenHandle:
    """What a generation function returns: an async token stream plus its outcome."""

    def __init__(
        self,
        stream: AsyncIterator[list[int]],
        prompt_len: Callable[[], int],
        finish: Callable[[], FinishReason],
        error: Callable[[], str] = lambda: "",
    ):
        self.stream = stream
        self.prompt_len = prompt_len
        self.finish = finish
        self.error = error  # why it ended, when ``finish()`` is ERROR


GenerateFn = Callable[[GenRequest], Awaitable[GenHandle]]
AuthFn = Callable[[web.Request], Awaitable[Any]]

_UNSUPPORTED = {
    "n": lambda v: v not in (None, 1),
    "best_of": lambda v: v not in (None, 1),
    "tools": bool,
    "functions": bool,
    "logprobs": lambda v: v not in (None, False),
    "top_logprobs": bool,
    "logit_bias": bool,
    "presence_penalty": bool,
    "frequency_penalty": bool,
    "echo": bool,
    "suffix": bool,
}


def _error(status: int, message: str, kind: str = "invalid_request_error") -> web.HTTPException:
    """An OpenAI-style JSON error."""
    cls: dict[int, type[web.HTTPException]] = {
        400: web.HTTPBadRequest,
        401: web.HTTPUnauthorized,
        429: web.HTTPTooManyRequests,
        502: web.HTTPBadGateway,
        503: web.HTTPServiceUnavailable,
    }
    return cls[status](text=json.dumps(error_body(message, kind)), content_type="application/json")


def error_body(message: str, kind: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


def _as_http(e: Exception) -> web.HTTPException:
    if isinstance(e, GenerationRejected):
        if e.overloaded:
            return _error(503, str(e), "overloaded_error")
        return _error(400, str(e))
    return _error(502, f"generation failed: {e}", "server_error")


def _finish_name(r: FinishReason) -> str:
    return "length" if r == FinishReason.LENGTH else "stop"


def parse_params(body: dict[str, Any], default_max: int = 256) -> SamplingParams:
    for name, used in _UNSUPPORTED.items():
        if used(body.get(name)):
            raise ValueError(f"{name!r} is not supported by this server")
    fmt = body.get("response_format") or {}
    if fmt.get("type") == "json_object" or (fmt.get("json_schema") or {}).get("strict"):
        # a schema only guides drafting; the model's output is never constrained to it
        raise ValueError("this server cannot enforce JSON output")
    stop = body.get("stop") or ()
    if isinstance(stop, str):
        stop = (stop,)
    given = (body.get("max_completion_tokens"), body.get("max_tokens"), default_max)
    max_tokens = next(v for v in given if v is not None)
    temperature = body.get("temperature")
    sp = SamplingParams(
        temperature=1.0 if temperature is None else float(temperature),
        top_p=1.0 if body.get("top_p") is None else float(body["top_p"]),
        top_k=int(body.get("top_k", 0) or 0),
        seed=body.get("seed"),
        max_tokens=int(max_tokens),
        stop=tuple(stop),
    )
    sp.validate()
    return sp


def _json_keys(body: dict[str, Any]) -> list[str] | None:
    rf = body.get("response_format") or {}
    if rf.get("type") == "json_schema":
        schema = (rf.get("json_schema") or {}).get("schema") or {}
        props = schema.get("properties")
        if isinstance(props, dict) and props:
            return list(props)
    return None


def _completion_request(prompt: Any, params: SamplingParams) -> GenRequest:
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
        prompt = prompt[0]  # a batch of one
    if isinstance(prompt, str):
        return GenRequest(params, prompt=prompt)
    if isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt):
        return GenRequest(params, prompt_tokens=prompt)
    raise ValueError("prompt must be one string or one list of token ids")


def _check_finish(handle: GenHandle) -> None:
    if handle.finish() in (FinishReason.ERROR, FinishReason.CANCELLED):
        raise ServerError(handle.error() or "the generation did not complete")


def _trim_stop(text: str, stops: tuple[str, ...]) -> tuple[str, bool]:
    cut = len(text)
    hit = False
    for s in stops:
        i = text.find(s)
        if i >= 0 and i < cut:
            cut, hit = i, True
    return text[:cut], hit


def add_openai_routes(
    app: web.Application,
    *,
    generate: GenerateFn,
    tokenizer: Tokenizer,
    model_name: str,
    auth: AuthFn | None = None,
    default_max_tokens: int = 256,
) -> None:
    async def models(request: web.Request) -> web.Response:
        if auth:
            await auth(request)
        return web.json_response(
            {
                "object": "list",
                "data": [{"id": model_name, "object": "model", "owned_by": "specmesh"}],
            }
        )

    async def chat(request: web.Request) -> web.StreamResponse:
        return await _complete(request, chat=True)

    async def completions(request: web.Request) -> web.StreamResponse:
        return await _complete(request, chat=False)

    async def _complete(request: web.Request, *, chat: bool) -> web.StreamResponse:
        if auth:
            await auth(request)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("the request body must be a JSON object")
            params = parse_params(body, default_max_tokens)
            if chat:
                msgs = normalize_messages(body.get("messages"))
                req = GenRequest(params, messages=msgs, json_keys=_json_keys(body))
            else:
                req = _completion_request(body.get("prompt"), params)
        except (ValueError, TypeError, AttributeError) as e:
            raise _error(400, str(e)) from e
        # wait for the first tokens before answering, so that a request the engine refuses
        # gets a proper HTTP status even when streaming
        try:
            handle = await generate(req)
            first = await anext(handle.stream, None)
            _check_finish(handle)
        except (ServerError, OSError, asyncio.TimeoutError) as e:
            raise _as_http(e) from e
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        dec = IncrementalDecoder(tokenizer)
        obj = "chat.completion.chunk" if chat else "text_completion"

        def chunk(delta_text: str | None, finish: str | None, first: bool = False) -> dict:
            if chat:
                delta: dict[str, Any] = {}
                if first:
                    delta["role"] = "assistant"
                if delta_text:
                    delta["content"] = delta_text
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
            else:
                choice = {
                    "index": 0,
                    "text": delta_text or "",
                    "finish_reason": finish,
                    "logprobs": None,
                }
            return {
                "id": rid,
                "object": obj,
                "created": created,
                "model": model_name,
                "choices": [choice],
            }

        text_so_far = ""
        n_tokens = 0
        stopped_by_string = False

        async def texts() -> AsyncIterator[str]:
            """All text so far, after every step; stops at a stop string or a gone client."""
            nonlocal text_so_far, n_tokens, stopped_by_string
            toks = first
            while toks is not None:
                n_tokens += len(toks)
                text_so_far += dec.push(toks)
                if params.stop and _trim_stop(text_so_far, params.stop)[1]:
                    stopped_by_string = True
                    yield text_so_far
                    return
                yield text_so_far
                if request.transport is None or request.transport.is_closing():
                    return  # nobody is listening: stop using the GPU
                toks = await anext(handle.stream, None)
            _check_finish(handle)
            text_so_far += dec.flush()
            yield text_so_far

        def usage() -> dict[str, int]:
            p = handle.prompt_len()
            return {
                "prompt_tokens": p,
                "completion_tokens": n_tokens,
                "total_tokens": p + n_tokens,
            }

        def finish_name() -> str:
            return "stop" if stopped_by_string else _finish_name(handle.finish())

        # hold back text that could be the start of a stop string
        hold = max((len(x) - 1 for x in params.stop), default=0)
        try:
            if body.get("stream"):
                resp = web.StreamResponse(
                    headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
                )
                await resp.prepare(request)

                async def send(obj: dict[str, Any]) -> None:
                    await resp.write(f"data: {json.dumps(obj)}\n\n".encode())

                sent = 0
                try:
                    if chat:
                        await send(chunk(None, None, first=True))
                    async for text in texts():
                        visible, hit = _trim_stop(text, params.stop)
                        limit = len(visible) if hit else max(len(visible) - hold, sent)
                        if limit > sent:
                            await send(chunk(visible[sent:limit], None))
                            sent = limit
                    visible, _ = _trim_stop(text_so_far, params.stop)
                    if len(visible) > sent:
                        await send(chunk(visible[sent:], None))
                    final = chunk(None, finish_name())
                    final["usage"] = usage()
                    await send(final)
                    if (body.get("stream_options") or {}).get("include_usage"):
                        await send({**chunk(None, None), "choices": [], "usage": usage()})
                    await resp.write(b"data: [DONE]\n\n")
                    await resp.write_eof()
                except (ServerError, asyncio.TimeoutError) as e:
                    # the status line is gone; OpenAI clients raise on an error event
                    await send(error_body(f"generation failed: {e}", "server_error"))
                    await resp.write_eof()
                except ConnectionError:
                    pass  # the caller hung up
                return resp
            try:
                async for _ in texts():
                    pass
            except (ServerError, asyncio.TimeoutError) as e:
                raise _as_http(e) from e
        finally:
            await handle.stream.aclose()  # type: ignore[attr-defined]
        visible, _ = _trim_stop(text_so_far, params.stop)
        finish = finish_name()
        choice: dict[str, Any]
        if chat:
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": visible},
                "finish_reason": finish,
            }
        else:
            choice = {"index": 0, "text": visible, "finish_reason": finish, "logprobs": None}
        return web.json_response(
            {
                "id": rid,
                "object": "chat.completion" if chat else "text_completion",
                "created": created,
                "model": model_name,
                "choices": [choice],
                "usage": usage(),
            }
        )

    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/completions", completions)


def generation_handle(gen: Any) -> GenHandle:
    """Wrap a :class:`specmesh.client.generation.Generation` as a :class:`GenHandle`."""

    async def stream() -> AsyncIterator[list[int]]:
        agen = gen.stream()
        try:
            async for toks in agen:
                yield toks
        finally:
            await agen.aclose()

    return GenHandle(
        stream(), lambda: len(gen.prompt_tokens), lambda: gen.finish_reason, lambda: gen.error
    )
