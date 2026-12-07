"""Child process for the CPU benchmark: a SpecMesh server over the simulated GPU.

``python -m specmesh.bench.toyserver '<SimConfig JSON>'`` prints its port, then serves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys

from aiohttp import web

from ..backends.toy import ToyBackend
from ..drafters.toy import ToySpec
from ..server.app import ServerConfig, create_app
from ..tokenizers import ToyTokenizer


async def _main(cfg: dict) -> None:
    spec = ToySpec(vocab_size=cfg["vocab_size"])
    backend = ToyBackend(
        spec,
        step_base_s=cfg["step_base_ms"] / 1000,
        step_per_node_s=cfg["step_per_token_ms"] / 1000,
        modelled_time=True,
    )
    app = create_app(backend, ToyTokenizer(cfg["vocab_size"]), ServerConfig(keys_db=":memory:"))
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    server = site._server
    assert server is not None
    port = server.sockets[0].getsockname()[1]  # type: ignore[attr-defined]
    print(port, flush=True)
    await asyncio.Event().wait()


def main() -> None:
    logging.disable(logging.INFO)
    asyncio.run(_main(json.loads(sys.argv[1])))


if __name__ == "__main__":
    main()
