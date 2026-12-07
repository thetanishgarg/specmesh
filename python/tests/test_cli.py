"""CLI smoke tests, the daemon, the simulation benchmark and tokenizers."""

from __future__ import annotations

import json

import aiohttp
import numpy as np
from aiohttp.test_utils import TestServer

from specmesh.backends import ToyBackend
from specmesh.bench.harness import SimConfig, run_sim, to_markdown
from specmesh.cli import main
from specmesh.client.daemon import Daemon, DaemonConfig, TokenizerMismatch
from specmesh.drafters import ToyDrafter, ToySpec
from specmesh.drafters.factory import make_drafter
from specmesh.drafters.structured import JsonObjectScanner
from specmesh.server import ServerConfig, create_app
from specmesh.tokenizers import ByteTokenizer, IncrementalDecoder, ToyTokenizer


def test_keys_and_replay_commands(tmp_path, capsys) -> None:
    db = str(tmp_path / "k.db")
    assert main(["keys", "create", "bob", "--keys-db", db]) == 0
    key = capsys.readouterr().out.strip()
    assert key.startswith("sm-")
    assert main(["keys", "list", "--keys-db", db]) == 0
    assert "bob" in capsys.readouterr().out
    assert main(["keys", "revoke", "bob", "--keys-db", db]) == 0
    traces = tmp_path / "t.npz"
    rng = np.random.default_rng(0)
    np.savez(traces, a=rng.random(400), b=rng.random(400))
    assert main(["replay", str(traces), "--gammas", "2,4", "--replays", "3"]) == 0
    out = capsys.readouterr().out
    assert "landmark" in out and "\n2\t" in out
    assert main(["doctor"]) == 0


def test_tokenizers_and_scanner() -> None:
    bt = ByteTokenizer()
    s = "héllo, wörld"
    assert bt.decode(bt.encode(s)) == s
    dec = IncrementalDecoder(bt)
    pieces = [dec.push([t]) for t in bt.encode(s)]
    assert "".join(pieces) == s
    tt = ToyTokenizer(512)
    assert tt.decode(tt.encode("kalo mine")) == "kalo mine"
    assert tt.fingerprint != ToyTokenizer(256).fingerprint
    sc = JsonObjectScanner(["name", "age"])
    assert sc.forced("") == '{"name": '
    assert sc.forced('{"na') == 'me": '
    assert sc.forced('{"name": "Bo') is None
    assert sc.forced('{"name": "Bob"') == ', "age": '
    assert sc.forced('{"name": "Bob", "age": 31') is None
    assert sc.forced('{"name": "Bob", "age": "x"') == "}"
    assert sc.forced("[") is None
    assert make_drafter("none") is None
    assert make_drafter("toy:0.5").name == "toy"


async def test_daemon_serves_openai_api_through_server(tmp_path) -> None:
    spec = ToySpec(vocab_size=512)
    server = TestServer(
        create_app(
            ToyBackend(spec), ToyTokenizer(512), ServerConfig(keys_db=str(tmp_path / "k.db"))
        )
    )
    await server.start_server()
    tok = ToyTokenizer(512)
    daemon = Daemon(
        DaemonConfig(server=str(server.make_url("/"))), tok, ToyDrafter(spec, noise=0.3)
    )
    dserver = TestServer(daemon.app())
    await dserver.start_server()
    try:
        async with aiohttp.ClientSession() as s:
            r = await s.post(
                dserver.make_url("/v1/chat/completions"),
                json={
                    "messages": [{"role": "user", "content": "kalo mine"}],
                    "temperature": 0,
                    "max_tokens": 30,
                },
            )
            body = await r.json()
            assert r.status == 200
            assert body["usage"]["completion_tokens"] == 30
            # identical to the server's own (non-drafting) OpenAI endpoint
            r2 = await s.post(
                server.make_url("/v1/chat/completions"),
                json={
                    "messages": [{"role": "user", "content": "kalo mine"}],
                    "temperature": 0,
                    "max_tokens": 30,
                },
            )
            assert (await r2.json())["choices"][0]["message"]["content"] == body["choices"][0][
                "message"
            ]["content"]
            st = await (await s.get(dserver.make_url("/status"))).json()
            assert st["connected"] and st["tokens"] == 30
        # a client with a different tokenizer is refused before it can draft garbage
        bad = Daemon(DaemonConfig(server=str(server.make_url("/"))), ByteTokenizer(), None)
        try:
            await bad.connection()
            raise AssertionError("expected TokenizerMismatch")
        except TokenizerMismatch:
            pass
    finally:
        await dserver.close()
        await server.close()


async def test_sim_benchmark_runs_and_specmesh_beats_plain() -> None:
    report = await run_sim(
        SimConfig(
            links=("4g",),
            users=(2,),
            max_tokens=32,
            requests_per_user=2,
            strategies=("plain", "specmesh"),
        )
    )
    res = {r["strategy"]: r for r in report["results"]}
    assert res["specmesh"]["tokens_per_round"] > 1.5
    assert res["specmesh"]["tokens_per_s_user"] > res["plain"]["tokens_per_s_user"]
    md = to_markdown(report)
    assert "| 4g | specmesh | 2 |" in md
    json.dumps(report)
