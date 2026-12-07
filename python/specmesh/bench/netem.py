"""In-process network emulation for benchmarks and tests.

:class:`DelayedConnection` wraps any :class:`~specmesh.client.connection.Connection` and
adds one-way latency (with optional jitter) to draft trees going up and verdicts coming
down, preserving order like a real stream. It lets the CPU benchmark reproduce Wi-Fi, 4G
or cross-region links without touching the operating system's network stack.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from dataclasses import dataclass
from typing import Any

from ..client.connection import Connection, Opened
from ..protocol import DraftTreeMsg, VerdictMsg
from ..sampling import SamplingParams


@dataclass(frozen=True)
class LinkProfile:
    name: str
    one_way_s: float
    jitter_s: float = 0.0


PROFILES = {
    "lan": LinkProfile("lan", 0.001),
    "wifi": LinkProfile("wifi", 0.0075, 0.002),
    "4g": LinkProfile("4g", 0.030, 0.008),
    "cross-region": LinkProfile("cross-region", 0.040, 0.003),
    "3g": LinkProfile("3g", 0.090, 0.030),
}


class _DelayLine:
    """Delivers items in order, each no earlier than send time + delay."""

    def __init__(self, profile: LinkProfile, deliver: Any, rng: random.Random) -> None:
        self.profile = profile
        self.deliver = deliver
        self.rng = rng
        self.q: asyncio.Queue = asyncio.Queue()
        self.task = asyncio.create_task(self._run())
        self.last_due = 0.0

    def push(self, item: Any) -> None:
        d = self.profile.one_way_s + (self.rng.uniform(-1, 1) * self.profile.jitter_s if self.profile.jitter_s else 0.0)
        due = max(time.perf_counter() + max(d, 0.0), self.last_due)  # in-order delivery
        self.last_due = due
        self.q.put_nowait((due, item))

    async def _run(self) -> None:
        while True:
            due, item = await self.q.get()
            wait = due - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
            r = self.deliver(item)
            if asyncio.iscoroutine(r):
                await r

    def close(self) -> None:
        self.task.cancel()


class DelayedConnection(Connection):
    def __init__(self, inner: Connection, profile: LinkProfile, seed: int = 0) -> None:
        super().__init__()
        self.inner = inner
        self.profile = profile
        self.rng = random.Random(seed)
        self.info = inner.info
        self._up: _DelayLine | None = None
        self._down: list[_DelayLine] = []

    @property  # type: ignore[override]
    def policy(self):  # noqa: D102
        return self.inner.policy

    @policy.setter
    def policy(self, v) -> None:  # noqa: ANN001
        pass

    @property  # type: ignore[override]
    def rtt(self) -> float:
        return self.inner.rtt + 2 * self.profile.one_way_s

    @rtt.setter
    def rtt(self, v: float) -> None:
        pass

    async def open_generation(self, params: SamplingParams, **kw: Any) -> Opened:
        await asyncio.sleep(self.profile.one_way_s)
        opened = await self.inner.open_generation(params, **kw)
        await asyncio.sleep(self.profile.one_way_s)
        outq: asyncio.Queue[VerdictMsg] = asyncio.Queue()
        line = _DelayLine(self.profile, outq.put_nowait, self.rng)
        self._down.append(line)

        async def pump() -> None:
            while True:
                v = await opened.verdicts.get()
                line.push(v)

        task = asyncio.create_task(pump())
        line.task.add_done_callback(lambda _t: task.cancel())
        return Opened(opened.request_id, opened.prompt_tokens, opened.eos_token_ids, outq)

    async def send_tree(self, msg: DraftTreeMsg) -> None:
        if self._up is None:
            self._up = _DelayLine(self.profile, self.inner.send_tree, self.rng)
        self._up.push(msg)

    async def close_generation(self, request_id: int) -> None:
        await self.inner.close_generation(request_id)

    async def close(self) -> None:
        if self._up:
            self._up.close()
        for d in self._down:
            d.close()
        with contextlib.suppress(Exception):
            await self.inner.close()
