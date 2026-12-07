"""``specmesh connect``: a local OpenAI-compatible endpoint backed by a SpecMesh server.

Apps point their OpenAI client at ``http://localhost:8643/v1``. Each request is generated
remotely with drafts from this device's drafters. If the connection drops the daemon
reconnects on the next request. Optional background learning (A6) fine-tunes the drafter
from verdicts while the machine is idle.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from typing import Any

from aiohttp import web

from ..drafters.base import Drafter
from ..server.openai_api import GenHandle, GenRequest, add_openai_routes, generation_handle
from ..tokenizers import Tokenizer
from .connection import WSConnection
from .generation import DraftSession, Generation

log = logging.getLogger("specmesh.daemon")


class TokenizerMismatch(RuntimeError):
    pass


@dataclass
class DaemonConfig:
    server: str
    api_key: str | None = None
    host: str = "127.0.0.1"
    port: int = 8643
    pipelining: bool = True
    learn: bool = False
    learn_interval_s: float = 30.0


class Daemon:
    def __init__(
        self, cfg: DaemonConfig, tokenizer: Tokenizer, drafter: Drafter | None, learner: Any = None
    ) -> None:
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.ds = DraftSession(drafter, tokenizer=tokenizer, pipelining=cfg.pipelining)
        self.conn: WSConnection | None = None
        self._lock = asyncio.Lock()
        self.learner = learner
        self._learn_task: asyncio.Task | None = None

    async def connection(self) -> WSConnection:
        async with self._lock:
            if self.conn is None or self.conn.closed.is_set():
                if self.conn is not None:
                    with contextlib.suppress(Exception):
                        await self.conn.close()
                conn = WSConnection(
                    self.cfg.server, api_key=self.cfg.api_key, client_name="specmesh-daemon"
                )
                await conn.connect()
                if conn.info.tokenizer and conn.info.tokenizer != self.tokenizer.fingerprint:
                    await conn.close()
                    raise TokenizerMismatch(
                        f"server tokenizer {conn.info.tokenizer} != local "
                        f"{self.tokenizer.fingerprint}; "
                        "use the target model's tokenizer on this device"
                    )
                self.conn = conn
                log.info("connected to %s (model %s)", self.cfg.server, conn.info.model)
            return self.conn

    async def generate(self, req: GenRequest) -> GenHandle:
        conn = await self.connection()
        gen = Generation(
            conn,
            self.ds,
            req.params,
            messages=req.messages,
            prompt=req.prompt,
            json_keys=req.json_keys,
            want_soft_labels=self.learner is not None,
        )
        handle = generation_handle(gen)
        if self.learner is None:
            return handle

        async def stream():  # record training signal once the generation ends
            try:
                async for toks in handle.stream:
                    yield toks
            finally:
                self.learner.add_generation(gen.prompt_tokens, gen.output, gen.soft_labels)

        return GenHandle(stream(), handle.prompt_len, handle.finish)

    async def _learn_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self.cfg.learn_interval_s)
            if self.learner is not None and self.learner.ready():
                promoted = await loop.run_in_executor(
                    self.ds.pool, self.learner.train_and_maybe_promote
                )
                log.info(
                    "drafter learning round: %s",
                    "promoted" if promoted else "kept previous adapter",
                )

    def app(self) -> web.Application:
        app = web.Application()
        add_openai_routes(
            app, generate=self.generate, tokenizer=self.tokenizer, model_name="specmesh"
        )

        async def status(request: web.Request) -> web.Response:
            s = self.ds.stats
            body = {
                "server": self.cfg.server,
                "connected": self.conn is not None and not self.conn.closed.is_set(),
                "rtt_ms": (self.conn.rtt * 1000) if self.conn else None,
                "rounds": s.rounds,
                "tokens": s.tokens,
                "tokens_per_round": s.tokens / s.rounds if s.rounds else 0,
                "drafts_accepted": s.accepted,
                "conditional_hits": s.conditional_hits,
                "conditional_sent": s.conditional_sent,
                "arms": s.arm_pulls,
                "regime_belief_easy": self.ds.regime.belief,
            }
            return web.json_response(body)

        app.router.add_get("/status", status)

        async def on_start(app: web.Application) -> None:
            if self.cfg.learn and self.learner is not None:
                self._learn_task = asyncio.create_task(self._learn_loop())

        async def on_stop(app: web.Application) -> None:
            if self._learn_task:
                self._learn_task.cancel()
            if self.conn is not None:
                await self.conn.close()
            self.ds.pool.shutdown(wait=False)

        app.on_startup.append(on_start)
        app.on_cleanup.append(on_stop)
        return app

    def run(self) -> None:
        web.run_app(self.app(), host=self.cfg.host, port=self.cfg.port, print=lambda s: log.info(s))
