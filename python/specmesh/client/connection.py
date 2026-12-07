"""Client-side connections to a SpecMesh server.

* :class:`WSConnection` speaks SMP/1 over a WebSocket (``/smp``) and multiplexes many
  generations by request id.
* :class:`LoopbackConnection` talks to an in-process :class:`~specmesh.server.engine.Engine`
  with the same interface; the server's own OpenAI endpoint uses it.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from .._version import __version__
from ..protocol import (
    Control,
    DraftTreeMsg,
    FrameType,
    HeartbeatMsg,
    Message,
    PolicyMsg,
    ProtocolError,
    VerdictMsg,
    control,
    decode,
    encode,
)
from ..sampling import SamplingParams

log = logging.getLogger("specmesh.client")


class ServerError(Exception):
    pass


@dataclass
class Opened:
    request_id: int
    prompt_tokens: list[int]
    eos_token_ids: tuple[int, ...]
    verdicts: asyncio.Queue[VerdictMsg]


@dataclass
class ServerInfo:
    model: str = ""
    tokenizer: str = ""
    vocab_size: int = 0
    eos_token_ids: tuple[int, ...] = ()
    server_version: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class Connection(ABC):
    def __init__(self) -> None:
        self.info = ServerInfo()
        self.policy = PolicyMsg(64, 16, 2, 0, True, 10_000, 100)
        self.rtt = 0.0
        self._ids = itertools.count(1)
        self._queues: dict[int, asyncio.Queue[VerdictMsg]] = {}
        self.bytes_out = 0
        self.bytes_in = 0

    def _on_policy(self, msg: PolicyMsg) -> None:
        self.policy = msg

    @abstractmethod
    async def open_generation(
        self,
        params: SamplingParams,
        *,
        prompt_tokens: list[int] | None = None,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        want_soft_labels: bool = False,
    ) -> Opened: ...

    @abstractmethod
    async def send_tree(self, msg: DraftTreeMsg) -> None: ...

    @abstractmethod
    async def close_generation(self, request_id: int) -> None: ...

    async def close(self) -> None:
        return None


# ============================================================================ WebSocket
class WSConnection(Connection):
    def __init__(
        self, url: str, *, api_key: str | None = None, client_name: str = "specmesh-py"
    ) -> None:
        super().__init__()
        self.url = url.rstrip("/")
        if not self.url.endswith("/smp"):
            self.url += "/smp"
        if self.url.startswith("http"):
            self.url = "ws" + self.url[4:]
        self.api_key = api_key
        self.client_name = client_name
        self._session: aiohttp.ClientSession | None = None
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._pinger: asyncio.Task | None = None
        self._pending_open: dict[int, asyncio.Future] = {}
        self._welcome: asyncio.Future | None = None
        self._send_lock = asyncio.Lock()
        self.closed = asyncio.Event()

    async def connect(self, timeout: float = 15.0) -> WSConnection:
        self._session = aiohttp.ClientSession()
        self._ws = await self._session.ws_connect(self.url, max_msg_size=4 << 20, heartbeat=30)
        loop = asyncio.get_running_loop()
        self._welcome = loop.create_future()
        self._reader = asyncio.create_task(self._read_loop())
        await self._send(
            control(
                FrameType.HELLO,
                protocol=1,
                client=self.client_name,
                client_version=__version__,
                api_key=self.api_key or "",
            )
        )
        body = await asyncio.wait_for(self._welcome, timeout)
        self.info = ServerInfo(
            model=body.get("model", ""),
            tokenizer=body.get("tokenizer", ""),
            vocab_size=int(body.get("vocab_size", 0)),
            eos_token_ids=tuple(body.get("eos_token_ids", ())),
            server_version=body.get("server_version", ""),
            extra=body,
        )
        self._pinger = asyncio.create_task(self._ping_loop())
        return self

    async def _send(self, msg: Message) -> None:
        if self._ws is None or self._ws.closed:
            raise ServerError("connection is closed")
        data = encode(msg)
        self.bytes_out += len(data)
        async with self._send_lock:
            await self._ws.send_bytes(data)

    async def _ping_loop(self) -> None:
        with contextlib.suppress(asyncio.CancelledError, ServerError, ConnectionError):
            while True:
                await self._send(HeartbeatMsg(time.monotonic_ns()))
                await asyncio.sleep(2.0)

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for m in self._ws:
                if m.type == aiohttp.WSMsgType.BINARY:
                    self.bytes_in += len(m.data)
                    try:
                        msg = decode(m.data)
                    except ProtocolError as e:
                        log.warning("bad frame from server: %s", e)
                        continue
                    self._dispatch(msg)
                elif m.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.ERROR,
                ):
                    break
        finally:
            self.closed.set()
            err = ServerError("connection closed")
            if self._welcome is not None and not self._welcome.done():
                self._welcome.set_exception(err)
            for f in self._pending_open.values():
                if not f.done():
                    f.set_exception(err)
            for q in self._queues.values():
                q.put_nowait(VerdictMsg(0, 0, 0, stale=True, finished=True))

    def _dispatch(self, msg: Message) -> None:
        if isinstance(msg, VerdictMsg):
            q = self._queues.get(msg.request_id)
            if q is not None:
                q.put_nowait(msg)
        elif isinstance(msg, PolicyMsg):
            self._on_policy(msg)
        elif isinstance(msg, HeartbeatMsg):
            if msg.echo:
                rtt = (time.monotonic_ns() - msg.t_ns) / 1e9
                self.rtt = rtt if self.rtt == 0 else 0.8 * self.rtt + 0.2 * rtt
        elif isinstance(msg, Control):
            body = msg.body
            if msg.type == FrameType.WELCOME and self._welcome and not self._welcome.done():
                self._welcome.set_result(body)
            elif msg.type == FrameType.PREFILLED:
                f = self._pending_open.pop(int(body["request_id"]), None)
                if f and not f.done():
                    f.set_result(body)
            elif msg.type == FrameType.ERROR:
                rid = body.get("request_id")
                err = ServerError(body.get("message", "server error"))
                if rid is not None and int(rid) in self._pending_open:
                    f = self._pending_open.pop(int(rid))
                    if not f.done():
                        f.set_exception(err)
                elif self._welcome and not self._welcome.done():
                    self._welcome.set_exception(err)
                else:
                    log.warning("server error: %s", body)
                    if rid is not None and int(rid) in self._queues:
                        self._queues[int(rid)].put_nowait(
                            VerdictMsg(int(rid), 0, 0, stale=True, finished=True)
                        )

    async def open_generation(
        self,
        params: SamplingParams,
        *,
        prompt_tokens: list[int] | None = None,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        want_soft_labels: bool = False,
    ) -> Opened:
        rid = next(self._ids)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._pending_open[rid] = fut
        q: asyncio.Queue[VerdictMsg] = asyncio.Queue()
        self._queues[rid] = q
        body: dict[str, Any] = {
            "request_id": rid,
            "sampling": params.to_json(),
            "soft_labels": want_soft_labels,
        }
        if prompt_tokens is not None:
            body["prompt_tokens"] = prompt_tokens
        elif messages is not None:
            body["messages"] = messages
        elif prompt is not None:
            body["prompt"] = prompt
        else:
            raise ValueError("need prompt_tokens, prompt or messages")
        await self._send(Control(FrameType.OPEN_GEN, body))
        try:
            res = await asyncio.wait_for(fut, 60)
        except BaseException:
            self._queues.pop(rid, None)
            raise
        return Opened(rid, list(res["prompt_tokens"]), tuple(res.get("eos_token_ids", ())), q)

    async def send_tree(self, msg: DraftTreeMsg) -> None:
        await self._send(msg)

    async def close_generation(self, request_id: int) -> None:
        self._queues.pop(request_id, None)
        with contextlib.suppress(ServerError, ConnectionError):
            await self._send(control(FrameType.CLOSE_GEN, request_id=request_id))

    async def close(self) -> None:
        for t in (self._pinger, self._reader):
            if t is not None:
                t.cancel()
        if self._ws is not None:
            await self._ws.close()
        if self._session is not None:
            await self._session.close()


async def connect(url: str, *, api_key: str | None = None) -> WSConnection:
    return await WSConnection(url, api_key=api_key).connect()


# ============================================================================ loopback
class LoopbackConnection(Connection):
    """Same interface, no network: frames go straight to an in-process engine."""

    def __init__(self, engine: Any, conn_id: str = "loopback") -> None:
        super().__init__()
        self.engine = engine
        self.conn_id = conn_id
        tok = engine.tokenizer
        self.info = ServerInfo(
            model=engine.backend.model_id,
            tokenizer=tok.fingerprint,
            vocab_size=engine.backend.vocab_size,
            eos_token_ids=tuple(tok.eos_token_ids),
        )
        self.policy = engine.policy_for()

    def _deliver(self, msg: Message) -> None:
        if isinstance(msg, VerdictMsg):
            q = self._queues.get(msg.request_id)
            if q is not None:
                q.put_nowait(msg)
        elif isinstance(msg, PolicyMsg):
            self._on_policy(msg)

    async def open_generation(
        self,
        params: SamplingParams,
        *,
        prompt_tokens: list[int] | None = None,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        want_soft_labels: bool = False,
    ) -> Opened:
        tok = self.engine.tokenizer
        if prompt_tokens is None:
            if messages is not None:
                prompt_tokens = tok.chat(messages)
            elif prompt is not None:
                prompt_tokens = tok.encode(prompt)
            else:
                raise ValueError("need prompt_tokens, prompt or messages")
        rid = next(self._ids)
        q: asyncio.Queue[VerdictMsg] = asyncio.Queue()
        self._queues[rid] = q
        await self.engine.open(
            self.conn_id,
            rid,
            list(prompt_tokens),
            params,
            self._deliver,
            want_soft_labels=want_soft_labels,
        )
        return Opened(rid, list(prompt_tokens), tuple(tok.eos_token_ids), q)

    async def send_tree(self, msg: DraftTreeMsg) -> None:
        self.engine.submit(self.conn_id, msg)

    async def close_generation(self, request_id: int) -> None:
        self._queues.pop(request_id, None)
        self.engine.close(self.conn_id, request_id)
