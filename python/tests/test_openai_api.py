"""The OpenAI-compatible API: statuses, refusals, usage, streaming, and text assembly."""

from __future__ import annotations

import json

import aiohttp
import pytest

from specmesh.server.app import ENGINE
from specmesh.tokenizers import ByteTokenizer, HFTokenizer, IncrementalDecoder, normalize_messages

from .test_e2e import start

CHAT = {"messages": [{"role": "user", "content": "ka lo"}], "max_tokens": 5, "temperature": 0}


@pytest.fixture
async def post(tmp_path):
    server = await start(tmp_path)
    async with aiohttp.ClientSession() as http:

        async def call(path: str, body, raw: bool = False):
            data = body if raw else json.dumps(body)
            async with http.post(server.make_url(path), data=data) as r:
                return r.status, await r.text()

        call.server = server
        yield call
    await server.close()


@pytest.mark.parametrize(
    "extra",
    [
        {"max_tokens": 10**6},
        {"max_tokens": 0},
        {"seed": 1.5},
        {"n": 3},
        {"tools": [{"type": "function"}]},
        {"logprobs": True},
        {"presence_penalty": 1.0},
        {"response_format": {"type": "json_object"}},
        {"response_format": {"type": "json_schema", "json_schema": {"strict": True}}},
        {"temperature": float("nan")},
        {"top_p": 0},
        {"messages": []},
        {"messages": "hello"},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        {"stop": ["x"] * 100},
    ],
    ids=str,
)
@pytest.mark.parametrize("stream", [False, True])
async def test_bad_requests_get_a_400_with_a_reason(post, extra, stream) -> None:
    status, text = await post("/v1/chat/completions", {**CHAT, **extra, "stream": stream})
    assert status == 400, text
    err = json.loads(text)["error"]
    assert err["message"] and err["type"] == "invalid_request_error"


async def test_malformed_json_is_a_400(post) -> None:
    for raw in ("{", "[]", "null", '"x"'):
        assert (await post("/v1/chat/completions", raw, raw=True))[0] == 400


async def test_content_parts_and_token_prompts(post) -> None:
    _, a = await post("/v1/chat/completions", CHAT)
    parts = [{"type": "text", "text": "ka "}, {"type": "text", "text": "lo"}]
    _, b = await post(
        "/v1/chat/completions", {**CHAT, "messages": [{"role": "user", "content": parts}]}
    )
    assert json.loads(a)["choices"] == json.loads(b)["choices"]
    status, c = await post("/v1/completions", {"prompt": [5, 6], "max_tokens": 3, "temperature": 0})
    assert status == 200 and json.loads(c)["usage"]["prompt_tokens"] == 2


async def test_stream_has_the_same_text_and_usage(post) -> None:
    _, plain = await post("/v1/chat/completions", CHAT)
    status, text = await post(
        "/v1/chat/completions", {**CHAT, "stream": True, "stream_options": {"include_usage": True}}
    )
    assert status == 200
    events = [x[6:] for x in text.split("\n\n") if x]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    got = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    want = json.loads(plain)
    assert got == want["choices"][0]["message"]["content"]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == want["usage"]


async def test_failure_in_the_middle_of_a_stream_is_visible(post) -> None:
    backend = post.server.app[ENGINE].backend
    real, calls = backend.score_batch, []

    def flaky(items):
        calls.append(1)
        if len(calls) > 2:
            raise RuntimeError("gpu fell off the bus")
        return real(items)

    backend.score_batch = flaky
    status, text = await post("/v1/chat/completions", {**CHAT, "max_tokens": 50, "stream": True})
    assert status == 200
    assert '"error"' in text and "[DONE]" not in text
    assert "bus" not in text  # internals stay in the server log
    calls.clear()
    status, text = await post("/v1/chat/completions", {**CHAT, "max_tokens": 50})
    assert status == 502


def test_incremental_decoder_loses_nothing() -> None:
    tok = ByteTokenizer()
    text = "naïve 日本語 🙂 done"
    dec = IncrementalDecoder(tok)
    out = [dec.push([b]) for b in text.encode()]
    assert "".join(out) + dec.flush() == text
    assert not any("\ufffd" in x for x in out)
    dec = IncrementalDecoder(tok)
    assert dec.push([*b"hi", 0xF0, 0x9F]) + dec.flush() == "hi\ufffd"


def test_normalize_messages() -> None:
    m = [{"role": "assistant", "content": None}]
    assert normalize_messages(m) == [{"role": "assistant", "content": ""}]
    for bad in (None, [], ["x"], [{"content": "x"}], [{"role": "user", "content": 3}]):
        with pytest.raises(ValueError):
            normalize_messages(bad)


def test_chat_template_output_of_transformers_4_and_5() -> None:
    from collections import UserDict

    class Tok:
        chat_template = "x"

        def __init__(self, out) -> None:
            self.out = out

        def apply_chat_template(self, *a, **k):
            return self.out

    for out in ([1, 2, 3], UserDict(input_ids=[1, 2, 3], attention_mask=[1, 1, 1])):
        t = HFTokenizer.__new__(HFTokenizer)
        t.tok = Tok(out)
        assert t.chat([{"role": "user", "content": "x"}]) == [1, 2, 3]
