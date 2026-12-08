"""The built-in demo model, `specmesh demo`, and the demo server endpoints."""

from __future__ import annotations

import time

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from specmesh.client import DraftSession, Generation, WSConnection
from specmesh.demo import DemoBackend, DemoDrafter, DemoTokenizer, corpus_tokens
from specmesh.demo.race import run_race
from specmesh.drafters.factory import make_drafter
from specmesh.sampling import SamplingParams
from specmesh.server.app import ServerConfig, create_app
from specmesh.tokenizers import load_tokenizer


def greedy(backend: DemoBackend, ctx: list[int], n: int) -> list[int]:
    out: list[int] = []
    ctx = list(ctx)
    for _ in range(n):
        t = int(np.argmax(backend.lm.logits(ctx)))
        if t in backend.eos_token_ids:
            break
        ctx.append(t)
        out.append(t)
    return out


def test_tokenizer_round_trip_and_pieces() -> None:
    tok = DemoTokenizer()
    text = "The lighthouse stood at the end of a long stone pier, and every night."
    ids = tok.encode(text)
    assert 1 not in ids  # every word is in the vocabulary
    assert tok.decode(ids) == text
    assert "".join(tok.pieces(ids)) == text
    assert load_tokenizer("demo").fingerprint == tok.fingerprint


def test_demo_model_continues_the_corpus_readably() -> None:
    tok = DemoTokenizer()
    out = tok.decode(greedy(DemoBackend(), tok.encode("Speculative decoding is"), 30))
    assert out.startswith("a way to make a large language model answer faster")


def test_drafter_agrees_often_but_not_always() -> None:
    tok, backend, drafter = DemoTokenizer(), DemoBackend(), DemoDrafter()
    ctx = tok.encode("The lighthouse stood")
    agree = 0
    out = greedy(backend, ctx, 150)
    for i in range(len(out)):
        c = ctx + out[:i]
        agree += int(np.argmax(drafter.logits(c))) == out[i]
    rate = agree / len(out)
    assert 0.6 < rate < 0.98, rate
    assert isinstance(make_drafter("demo:1"), DemoDrafter)


async def test_speculative_output_equals_plain_decoding() -> None:
    tok = DemoTokenizer()
    backend = DemoBackend()
    server = TestServer(create_app(backend, tok, ServerConfig(keys_db=":memory:")))
    await server.start_server()
    try:
        conn = await WSConnection(str(server.make_url("/"))).connect()
        ds = DraftSession(DemoDrafter(), bandit_seed=0)
        prompt = tok.encode("A good cup of tea")
        gen = Generation(
            conn, ds, SamplingParams(temperature=0.0, max_tokens=80), prompt_tokens=prompt
        )
        assert await gen.run() == greedy(DemoBackend(), prompt, 80)
        assert gen.accepted > 40  # most tokens came from the device's drafts
        await conn.close()
    finally:
        await server.close()


async def test_demo_endpoint_and_simulated_rtt() -> None:
    tok = DemoTokenizer()
    cfg = ServerConfig(keys_db=":memory:", simulated_rtt_ms=80)
    client = TestClient(TestServer(create_app(DemoBackend(), tok, cfg)))
    await client.start_server()
    try:
        r = await client.get("/v1/demo")
        body = await r.json()
        assert body["words"] == tok.words
        assert body["corpus_tokens"] == corpus_tokens(tok)
        t0 = time.perf_counter()
        conn = await WSConnection(str(client.make_url("/"))).connect()
        assert time.perf_counter() - t0 >= 0.08  # WELCOME waited one simulated round trip
        await conn.close()
    finally:
        await client.close()


async def test_race_reports_identical_output(capsys) -> None:
    assert await run_race(link="wifi", tokens=40, step_ms=5) == 0
    out = capsys.readouterr().out
    assert "identical output (40 tokens)" in out
    assert "faster" in out
