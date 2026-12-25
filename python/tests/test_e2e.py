"""End to end over real sockets: SMP/1 clients, the OpenAI API, auth, metrics."""

from __future__ import annotations

import asyncio
import json

import aiohttp
import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from specmesh.backends import ToyBackend
from specmesh.bench.netem import PROFILES, DelayedConnection
from specmesh.client import DraftSession, Generation, WSConnection
from specmesh.drafters import ToyDrafter, ToyLM, ToySpec
from specmesh.protocol import (
    DraftTreeMsg,
    FinishReason,
    FrameType,
    HeartbeatMsg,
    VerdictMsg,
    control,
    decode,
    encode,
)
from specmesh.sampling import SamplingParams
from specmesh.server import ServerConfig, create_app
from specmesh.server.auth import KeyStore
from specmesh.tokenizers import ToyTokenizer
from specmesh.tree import DraftTree

SPEC = ToySpec(vocab_size=512)


def plain_greedy(prompt: list[int], n: int) -> list[int]:
    lm = ToyLM(SPEC)
    out = list(prompt)
    gen = []
    for _ in range(n):
        t = int(np.argmax(lm.logits(out)))
        out.append(t)
        gen.append(t)
        if t == SPEC.eos_token:
            break
    return gen


async def start(tmp_path, step_base_s: float = 0.0, **cfg_kw) -> TestServer:
    cfg = ServerConfig(keys_db=str(tmp_path / "keys.db"), **cfg_kw)
    backend = ToyBackend(SPEC, step_base_s=step_base_s, step_per_node_s=step_base_s / 100)
    app = create_app(backend, ToyTokenizer(SPEC.vocab_size), cfg)
    server = TestServer(app)
    await server.start_server()
    return server


@pytest.mark.parametrize("pipelining", [False, True])
async def test_greedy_over_websocket_matches_plain_greedy(tmp_path, pipelining: bool) -> None:
    """Over a 4G-like link with a memory-bound target, drafting and pipelining kick in."""
    server = await start(tmp_path, step_base_s=0.01)
    try:
        ws = await WSConnection(str(server.make_url("/"))).connect()
        conn = DelayedConnection(ws, PROFILES["4g"], seed=0)
        ds = DraftSession(ToyDrafter(SPEC, noise=0.3), pipelining=pipelining, bandit_seed=0)
        for prompt in ([5, 6, 7], [100, 3], [42]):
            gen = Generation(
                conn, ds, SamplingParams(temperature=0.0, max_tokens=60), prompt_tokens=prompt
            )
            try:
                out = await gen.run()
            except BaseException:
                await conn.close()
                raise
            assert out == plain_greedy(prompt, 60)
            assert gen.finish_reason in (FinishReason.LENGTH, FinishReason.STOP)
        await conn.close()
        assert ds.stats.accepted > 0
        assert ds.stats.tokens / ds.stats.rounds > 1.3
        if pipelining:
            assert ds.stats.conditional_sent > 0
    finally:
        await server.close()


async def test_pipelining_hits_when_outcomes_are_predictable(tmp_path) -> None:
    """A drafter that matches the target makes outcomes predictable: conditional trees hit."""
    server = await start(tmp_path, step_base_s=0.01)
    try:
        ws = await WSConnection(str(server.make_url("/"))).connect()
        conn = DelayedConnection(ws, PROFILES["4g"], seed=0)
        ds = DraftSession(ToyDrafter(SPEC, noise=0.0), bandit_seed=0, allowed_arms=["neural"])
        for prompt in ([5, 6, 7], [100, 3]):
            gen = Generation(
                conn, ds, SamplingParams(temperature=0.0, max_tokens=80), prompt_tokens=prompt
            )
            assert await gen.run() == plain_greedy(prompt, 80)
        await conn.close()
        assert ds.stats.conditional_sent > 0
        assert ds.stats.conditional_hits > 0
    finally:
        await server.close()


async def test_concurrent_sampled_generations(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        conn = await WSConnection(str(server.make_url("/"))).connect()
        ds = DraftSession(ToyDrafter(SPEC, noise=0.8), bandit_seed=1)
        params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=40, seed=3)
        gens = [Generation(conn, ds, params, prompt_tokens=[i + 1, i + 2]) for i in range(6)]
        outs = await asyncio.gather(*(g.run() for g in gens))
        for o, g in zip(outs, gens, strict=True):
            assert 1 <= len(o) <= 40
            assert all(0 <= t < SPEC.vocab_size for t in o)
            if g.finish_reason == FinishReason.LENGTH:
                assert len(o) == 40
        await conn.close()
    finally:
        await server.close()


async def test_stop_token_ids_end_generation(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        conn = await WSConnection(str(server.make_url("/"))).connect()
        ds = DraftSession(ToyDrafter(SPEC, noise=0.5), bandit_seed=2)
        ref = plain_greedy([9, 9], 30)
        stop_tok = ref[5]
        gen = Generation(
            conn,
            ds,
            SamplingParams(temperature=0.0, max_tokens=30, stop_token_ids=(stop_tok,)),
            prompt_tokens=[9, 9],
        )
        out = await gen.run()
        assert out == ref[: ref.index(stop_tok) + 1]
        assert gen.finish_reason == FinishReason.STOP
        await conn.close()
    finally:
        await server.close()


async def raw_ws(server: TestServer, api_key: str = ""):
    session = aiohttp.ClientSession()
    ws = await session.ws_connect(server.make_url("/smp"))
    await ws.send_bytes(encode(control(FrameType.HELLO, protocol=1, api_key=api_key)))
    return session, ws


async def recv(ws) -> object:
    m = await asyncio.wait_for(ws.receive(), 5)
    assert m.type == aiohttp.WSMsgType.BINARY, m
    return decode(m.data)


async def test_raw_protocol_stale_and_errors(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        session, ws = await raw_ws(server)
        welcome = await recv(ws)
        assert welcome.type == FrameType.WELCOME
        await recv(ws)  # policy
        await ws.send_bytes(
            encode(
                control(
                    FrameType.OPEN_GEN,
                    request_id=7,
                    prompt_tokens=[1, 2, 3],
                    sampling={"temperature": 0, "max_tokens": 5},
                )
            )
        )
        pre = await recv(ws)
        assert pre.type == FrameType.PREFILLED and pre.body["prompt_tokens"] == [1, 2, 3]
        # stale: wrong base length
        await ws.send_bytes(encode(DraftTreeMsg(7, 1, 99, DraftTree(), sampled=False)))
        v = await recv(ws)
        while not isinstance(v, VerdictMsg):
            v = await recv(ws)
        assert v.stale and v.epoch == 1
        # empty tree decodes exactly one token
        await ws.send_bytes(encode(DraftTreeMsg(7, 2, 3, DraftTree(), sampled=False)))
        v = await recv(ws)
        while not isinstance(v, VerdictMsg):
            v = await recv(ws)
        assert not v.stale and len(v.tokens) == 1 and v.new_len == 4
        assert v.tokens == plain_greedy([1, 2, 3], 1)
        # garbage frame -> error, connection stays up
        await ws.send_bytes(b"\x99\x01junk")
        e = await recv(ws)
        assert e.type == FrameType.ERROR
        # unknown request
        await ws.send_bytes(encode(DraftTreeMsg(55, 1, 3, DraftTree(), sampled=False)))
        e = await recv(ws)
        assert e.type == FrameType.ERROR
        # heartbeat echo
        await ws.send_bytes(encode(HeartbeatMsg(123)))
        h = await recv(ws)
        assert isinstance(h, HeartbeatMsg) and h.echo and h.t_ns == 123
        await ws.close()
        await session.close()
    finally:
        await server.close()


async def test_auth_required(tmp_path) -> None:
    server = await start(tmp_path, require_auth=True)
    try:
        keys = KeyStore(str(tmp_path / "keys.db"))
        key = keys.create("alice", rpm=1000)
        session, ws = await raw_ws(server, api_key="wrong")
        e = await recv(ws)
        assert e.type == FrameType.ERROR and e.body["code"] == "unauthorized"
        await session.close()
        conn = await WSConnection(str(server.make_url("/")), api_key=key).connect()
        await conn.close()
        async with aiohttp.ClientSession() as s:
            r = await s.get(server.make_url("/v1/models"))
            assert r.status == 401
            r = await s.get(
                server.make_url("/v1/models"), headers={"Authorization": f"Bearer {key}"}
            )
            assert r.status == 200
        keys.revoke("alice")
        async with aiohttp.ClientSession() as s:
            r = await s.get(
                server.make_url("/v1/models"), headers={"Authorization": f"Bearer {key}"}
            )
            assert r.status == 401
    finally:
        await server.close()


@pytest.mark.parametrize("public", [False, True])
async def test_operator_pages_need_a_key_with_auth(tmp_path, public: bool) -> None:
    server = await start(tmp_path, require_auth=True, public_metrics=public)
    try:
        key = KeyStore(str(tmp_path / "keys.db")).create("ops", rpm=1000)
        async with aiohttp.ClientSession() as s:
            for path in ("/metrics", "/api/stats", "/dashboard"):
                r = await s.get(server.make_url(path))
                assert r.status == (200 if public else 401), path
                r = await s.get(server.make_url(path), headers={"Authorization": f"Bearer {key}"})
                assert r.status == 200, path
                r = await s.get(server.make_url(path), params={"api_key": key})
                assert r.status == 200, path
            r = await s.get(server.make_url("/healthz"))
            assert r.status == 200
    finally:
        await server.close()


async def test_openai_api_chat_and_completions(tmp_path) -> None:
    server = await start(tmp_path)
    tok = ToyTokenizer(SPEC.vocab_size)
    try:
        async with aiohttp.ClientSession() as s:
            r = await s.post(
                server.make_url("/v1/chat/completions"),
                json={
                    "model": "x",
                    "messages": [{"role": "user", "content": "kalo mine"}],
                    "temperature": 0,
                    "max_tokens": 25,
                },
            )
            assert r.status == 200
            body = await r.json()
            text = body["choices"][0]["message"]["content"]
            prompt = tok.chat([{"role": "user", "content": "kalo mine"}])
            ref = plain_greedy(prompt, 25)
            assert text == tok.decode(ref)
            assert body["usage"]["completion_tokens"] == len(ref)
            # streaming gives the same text
            r = await s.post(
                server.make_url("/v1/chat/completions"),
                json={
                    "messages": [{"role": "user", "content": "kalo mine"}],
                    "temperature": 0,
                    "max_tokens": 25,
                    "stream": True,
                },
            )
            chunks = []
            async for line in r.content:
                line = line.decode().strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks.append(json.loads(line[6:]))
            streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            assert streamed == text
            assert chunks[-1]["choices"][0]["finish_reason"] in ("length", "stop")
            # stop strings trim output
            words = text.split()
            stop = words[3]
            r = await s.post(
                server.make_url("/v1/completions"),
                json={"prompt": "kalo mine", "temperature": 0, "max_tokens": 25, "stop": stop},
            )
            body = await r.json()
            assert stop not in body["choices"][0]["text"]
            assert body["choices"][0]["finish_reason"] == "stop"
            r = await s.post(server.make_url("/v1/chat/completions"), json={"messages": []})
            assert r.status == 400
            r = await s.get(server.make_url("/metrics"))
            assert "specmesh_tokens_committed_total" in await r.text()
            r = await s.get(server.make_url("/api/stats"))
            stats = await r.json()
            assert stats["tokens_committed"] > 0
            r = await s.get(server.make_url("/dashboard"))
            assert "SpecMesh" in await r.text()
    finally:
        await server.close()


async def test_lookup_drafting_accelerates_copying(tmp_path) -> None:
    """When the output repeats text from the prompt, lookup drafts are accepted."""
    server = await start(tmp_path)
    try:
        conn = await WSConnection(str(server.make_url("/"))).connect()
        ds = DraftSession(None, use_lookup=True, bandit_seed=0)
        lm = ToyLM(SPEC)
        seed = [11, 12]
        ref = plain_greedy(seed, 120)
        # find a prefix after which the regime is back to its starting state, so repeating
        # the start of the text makes the target repeat what followed it
        a = next(seed + ref[:k] for k in range(40, 120) if lm.regime(seed + ref[:k]) == 0)
        prompt = a + seed + ref[:20]
        gen = Generation(
            conn, ds, SamplingParams(temperature=0.0, max_tokens=40), prompt_tokens=prompt
        )
        out = await gen.run()
        assert out == plain_greedy(prompt, 40)
        assert out[:20] == ref[20:40]  # the target really is copying
        assert gen.accepted >= 10
        assert gen.rounds < 30
        await conn.close()
    finally:
        await server.close()
