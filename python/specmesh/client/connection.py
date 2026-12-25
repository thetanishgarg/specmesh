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
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from .._version import __version__
from ..errors import ConnectionLost, GenerationRejected, ServerError
from ..protocol import (
    Control,
    DraftTreeMsg,
    FinishReason,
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

__all__ = ["Connection", "ConnectionLost", "GenerationRejected", "ServerError", "WSConnection"]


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
        self._errors: dict[int, str] = {}
        self.bytes_out = 0
        self.bytes_in = 0

    async def ensure_connected(self) -> None:
        """Make the connection usable again after :class:`ConnectionLost`, if it can be."""
        raise ConnectionLost("this connection cannot reconnect")

    def error_for(self, request_id: int) -> str:
        """The message the server sent when it failed ``request_id``, if any."""
        return self._errors.pop(request_id, "")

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
        resume_from: int = 0,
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
        self,
        url: str,
        *,
        api_key: str | None = None,
        client_name: str = "specmesh-py",
        open_timeout: float = 120.0,
    ) -> None:
        super().__init__()
        self.open_timeout = open_timeout
        self.url = url.rstrip("/")
        if not self.url.endswith("/smp"):
            self.url += "/smp"
        if self.url.startswith("http"):
            self.url = "ws" + self.url[4:]
        self.api_key = api_key
        self.client_name = client_name
        # sent in HELLO so that a gateway routes reconnects to the same server
        self.session_key = uuid.uuid4().hex
        self._connect_lock = asyncio.Lock()
        self._session: aiohttp.ClientSession | None = None
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._pinger: asyncio.Task | None = None
        self._pending_open: dict[int, asyncio.Future] = {}
        self._welcome: asyncio.Future | None = None
        self._send_lock = asyncio.Lock()
        self.closed = asyncio.Event()

    async def connect(self, timeout: float = 15.0) -> WSConnection:
        """Connect and say HELLO. Raises :class:`ServerError` when that fails."""
        try:
            await asyncio.wait_for(self._connect(), timeout)
        except asyncio.TimeoutError as e:
            await self.close()
            raise ConnectionLost(f"no answer from {self.url} within {timeout:.0f} s") from e
        except (aiohttp.ClientError, OSError) as e:
            await self.close()
            raise ConnectionLost(f"cannot connect to {self.url}: {e}") from e
        except BaseException:
            await self.close()
            raise
        return self

    async def ensure_connected(self) -> None:
        async with self._connect_lock:  # many generations may notice the loss together
            if self._ws is not None and not self._ws.closed and not self.closed.is_set():
                return
            await self.close()
            self.closed = asyncio.Event()
            self.rtt = 0.0
            await self.connect()

    async def _connect(self) -> None:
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
                session=self.session_key,
            )
        )
        body = await self._welcome
        self.info = ServerInfo(
            model=body.get("model", ""),
            tokenizer=body.get("tokenizer", ""),
            vocab_size=int(body.get("vocab_size", 0)),
            eos_token_ids=tuple(body.get("eos_token_ids", ())),
            server_version=body.get("server_version", ""),
            extra=body,
        )
        self._pinger = asyncio.create_task(self._ping_loop())

    async def _send(self, msg: Message) -> None:
        if self._ws is None or self._ws.closed:
            raise ConnectionLost("connection is closed")
        data = encode(msg)
        self.bytes_out += len(data)
        try:
            async with self._send_lock:
                await self._ws.send_bytes(data)
        except (aiohttp.ClientError, OSError) as e:
            raise ConnectionLost(f"connection lost: {e}") from e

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
            err = ConnectionLost("connection closed by the server")
            if self._welcome is not None and not self._welcome.done():
                self._welcome.set_exception(err)
            for f in self._pending_open.values():
                if not f.done():
                    f.set_exception(err)
            self._pending_open.clear()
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
                text = str(body.get("message", "server error"))
                code = str(body.get("code", ""))
                # a gateway without a live server: the same as a lost connection, so retry
                err: ServerError = (
                    ConnectionLost(text)
                    if code == "unavailable"
                    else GenerationRejected(text, code)
                )
                if rid is not None and int(rid) in self._pending_open:
                    f = self._pending_open.pop(int(rid))
                    if not f.done():
                        f.set_exception(err)
                elif self._welcome and not self._welcome.done():
                    self._welcome.set_exception(err)
                else:
                    log.warning("server error: %s", body)
                    # without an id, the server refused a frame of ours whose answer will
                    # never come: whatever is in flight cannot be trusted to finish
                    for r in list(self._queues) if rid is None else [int(rid)]:
                        self._fail_generation(r, text, err)

    def _fail_generation(self, rid: int, text: str, err: ServerError) -> None:
        f = self._pending_open.pop(rid, None)
        if f is not None and not f.done():
            f.set_exception(err)
        q = self._queues.get(rid)
        if q is not None:
            self._errors[rid] = text
            q.put_nowait(
                VerdictMsg(rid, 0, 0, stale=True, finished=True, finish_reason=FinishReason.ERROR)
            )

    async def open_generation(
        self,
        params: SamplingParams,
        *,
        prompt_tokens: list[int] | None = None,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        want_soft_labels: bool = False,
        resume_from: int = 0,
    ) -> Opened:
        if prompt_tokens is None and messages is None and prompt is None:
            raise ValueError("need prompt_tokens, prompt or messages")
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
        else:
            body["prompt"] = prompt
        if resume_from:
            if "resume" not in (self.info.extra.get("features") or ()):
                raise ServerError("the connection was lost and this server cannot resume")
            body["resume_from"] = resume_from
        try:
            await self._send(Control(FrameType.OPEN_GEN, body))
            res = await asyncio.wait_for(fut, self.open_timeout)
        except BaseException as e:
            self._pending_open.pop(rid, None)
            await self.close_generation(rid)  # the server may still be prefilling it
            if isinstance(e, asyncio.TimeoutError):
                raise ServerError(f"no prefill within {self.open_timeout:.0f} s") from e
            raise
        return Opened(rid, list(res["prompt_tokens"]), tuple(res.get("eos_token_ids", ())), q)

    async def send_tree(self, msg: DraftTreeMsg) -> None:
        await self._send(msg)

    async def close_generation(self, request_id: int) -> None:
        self._queues.pop(request_id, None)
        self._errors.pop(request_id, None)
        with contextlib.suppress(ServerError, ConnectionError):
            await self._send(control(FrameType.CLOSE_GEN, request_id=request_id))

    async def close(self) -> None:
        for t in (self._pinger, self._reader):
            if t is not None:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
        self._pinger = self._reader = None
        self.closed.set()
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
        resume_from: int = 0,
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
        try:
            await self.engine.open(
                self.conn_id,
                rid,
                list(prompt_tokens),
                params,
                self._deliver,
                want_soft_labels=want_soft_labels,
                resumed=resume_from,
            )
        except BaseException as e:
            self._queues.pop(rid, None)
            if isinstance(e, asyncio.CancelledError):
                self.engine.close(self.conn_id, rid)
            if hasattr(e, "code") and isinstance(e.code, str):
                raise GenerationRejected(str(e), e.code) from e
            raise
        return Opened(rid, list(prompt_tokens), tuple(tok.eos_token_ids), q)

    async def send_tree(self, msg: DraftTreeMsg) -> None:
        try:
            self.engine.submit(self.conn_id, msg)
        except Exception as e:
            raise GenerationRejected(str(e), getattr(e, "code", "request")) from e

    async def close_generation(self, request_id: int) -> None:
        self._queues.pop(request_id, None)
        self.engine.close(self.conn_id, request_id)
