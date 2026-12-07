"""Python client -> Rust gateway (WebSocket listener) -> Python server, end to end.

Skipped when the gateway binary has not been built (``cargo build -p specmesh-gateway``).
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from specmesh.backends import ToyBackend
from specmesh.client import DraftSession, Generation, WSConnection
from specmesh.drafters import ToyDrafter, ToyLM, ToySpec
from specmesh.sampling import SamplingParams
from specmesh.server import ServerConfig, create_app
from specmesh.tokenizers import ToyTokenizer

ROOT = Path(__file__).resolve().parents[2]
BINARIES = [ROOT / "target" / p / "specmesh-gateway" for p in ("release", "debug")]
GATEWAY = next((b for b in BINARIES if b.exists()), None)
SPEC = ToySpec(vocab_size=512)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(GATEWAY is None, reason="gateway binary not built")
async def test_python_client_through_rust_gateway(tmp_path) -> None:
    app = create_app(
        ToyBackend(SPEC), ToyTokenizer(512), ServerConfig(keys_db=str(tmp_path / "k.db"))
    )
    server = TestServer(app)
    await server.start_server()
    ws_port, quic_port, health_port = _free_port(), _free_port(), _free_port()
    proc = await asyncio.create_subprocess_exec(
        str(GATEWAY),
        "--backends",
        str(server.make_url("/smp")).replace("http", "ws"),
        "--ws",
        f"127.0.0.1:{ws_port}",
        "--quic",
        f"127.0.0.1:{quic_port}",
        "--health",
        f"127.0.0.1:{health_port}",
    )
    try:
        for _ in range(100):
            try:
                _, w = await asyncio.open_connection("127.0.0.1", ws_port)
                w.close()
                break
            except OSError:
                await asyncio.sleep(0.05)
        conn = await WSConnection(f"ws://127.0.0.1:{ws_port}").connect()
        assert conn.info.model == "toy-512"
        ds = DraftSession(ToyDrafter(SPEC, noise=0.3), bandit_seed=0)
        prompt = [5, 6, 7]
        out = await Generation(
            conn, ds, SamplingParams(temperature=0.0, max_tokens=40), prompt_tokens=prompt
        ).run()
        lm = ToyLM(SPEC)
        ctx = list(prompt)
        for _ in range(40):
            t = int(np.argmax(lm.logits(ctx)))
            ctx.append(t)
            if t == SPEC.eos_token:
                break
        assert out == ctx[len(prompt) :]
        await conn.close()
        reader, writer = await asyncio.open_connection("127.0.0.1", health_port)
        writer.write(b"GET / HTTP/1.1\r\n\r\n")
        body = (await reader.read()).decode()
        assert '"ok":true' in body and '"connections":1' in body
        writer.close()
    finally:
        proc.terminate()
        await proc.wait()
        await server.close()
