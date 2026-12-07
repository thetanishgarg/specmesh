"""SMP/1 wire format. The normative specification is ``proto/SMP1.md``.

Every frame starts with a two-byte header ``[type: u8][version: u8 = 1]``. Control frames
carry a UTF-8 JSON object; hot-path frames (draft trees, verdicts, policy, heartbeats) use a
fixed little-endian binary layout. The transport supplies framing: one WebSocket message per
frame, or a ``u32`` little-endian length prefix on byte streams (QUIC, TCP).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from ..sampling import SparseDist
from ..tree import DraftTree

VERSION = 1


class FrameType(IntEnum):
    HELLO = 0x01
    WELCOME = 0x02
    OPEN_GEN = 0x03
    PREFILLED = 0x04
    CLOSE_GEN = 0x05
    ERROR = 0x06
    DRAFT_TREE = 0x10
    VERDICT = 0x11
    POLICY = 0x12
    HEARTBEAT = 0x13


CONTROL_TYPES = {
    FrameType.HELLO,
    FrameType.WELCOME,
    FrameType.OPEN_GEN,
    FrameType.PREFILLED,
    FrameType.CLOSE_GEN,
    FrameType.ERROR,
}


class FinishReason(IntEnum):
    NONE = 0
    STOP = 1
    LENGTH = 2
    CANCELLED = 3
    ERROR = 4


class ProtocolError(ValueError):
    pass


# ---------------------------------------------------------------------------- messages
@dataclass
class Control:
    type: FrameType
    body: dict[str, Any]


@dataclass
class DraftTreeMsg:
    request_id: int
    epoch: int
    base_len: int
    tree: DraftTree
    sampled: bool
    conditional: bool = False
    assume_hash: bytes = b""
    draft_us: int = 0


@dataclass
class VerdictMsg:
    request_id: int
    epoch: int
    new_len: int
    accepted: list[int] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    finished: bool = False
    stale: bool = False
    bonus: bool = False
    finish_reason: FinishReason = FinishReason.NONE
    verify_us: int = 0
    soft_labels: SparseDist | None = None


@dataclass
class PolicyMsg:
    max_nodes: int
    max_depth: int
    max_inflight: int
    load_level: int
    allow_conditional: bool
    verify_us_base: int
    verify_us_per_node: int


@dataclass
class HeartbeatMsg:
    t_ns: int
    echo: bool = False


Message = Control | DraftTreeMsg | VerdictMsg | PolicyMsg | HeartbeatMsg

# ---------------------------------------------------------------------------- helpers
_U8 = struct.Struct("<B")
_U16 = struct.Struct("<H")
_I16 = struct.Struct("<h")
_U32 = struct.Struct("<I")
_TREE_HEAD = struct.Struct("<IIIBI")  # request_id, epoch, base_len, flags, draft_us
_NODE = struct.Struct("<hIBBB")  # parent, token, multiplicity, drafter, qk
_Q = struct.Struct("<IH")  # token, weight
_VERDICT_HEAD = struct.Struct("<IIBBII")  # request_id, epoch, flags, finish, new_len, verify_us
_POLICY = struct.Struct("<HBBBBII")
_HEARTBEAT = struct.Struct("<QB")

TREE_CONDITIONAL = 0x01
TREE_SAMPLED = 0x02

V_FINISHED = 0x01
V_STALE = 0x02
V_SOFT = 0x04
V_BONUS = 0x08


class _Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, pos: int = 0) -> None:
        self.buf = buf
        self.pos = pos

    def take(self, s: struct.Struct) -> tuple:
        if self.pos + s.size > len(self.buf):
            raise ProtocolError("frame truncated")
        out = s.unpack_from(self.buf, self.pos)
        self.pos += s.size
        return out

    def raw(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise ProtocolError("frame truncated")
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def done(self) -> None:
        if self.pos != len(self.buf):
            raise ProtocolError(f"{len(self.buf) - self.pos} trailing bytes")


def _put_q(out: bytearray, q: SparseDist | None) -> None:
    if q is None:
        out += _U8.pack(0)
        return
    if len(q.tokens) > 255:
        raise ProtocolError("sparse distribution has more than 255 entries")
    out += _U8.pack(len(q.tokens))
    for t, w in zip(q.tokens, q.weights, strict=True):
        out += _Q.pack(t, w)


def _get_q(r: _Reader, k: int) -> SparseDist | None:
    if k == 0:
        return None
    toks, ws = [], []
    for _ in range(k):
        t, w = r.take(_Q)
        toks.append(t)
        ws.append(w)
    try:
        return SparseDist(tuple(toks), tuple(ws))
    except ValueError as e:
        raise ProtocolError(f"bad sparse distribution: {e}") from e


# ---------------------------------------------------------------------------- encode
def encode(msg: Message) -> bytes:
    if isinstance(msg, Control):
        if msg.type not in CONTROL_TYPES:
            raise ProtocolError(f"{msg.type!r} is not a control frame")
        body = json.dumps(msg.body, separators=(",", ":"), sort_keys=True).encode()
        return bytes([msg.type, VERSION]) + body
    if isinstance(msg, DraftTreeMsg):
        return _encode_tree(msg)
    if isinstance(msg, VerdictMsg):
        return _encode_verdict(msg)
    if isinstance(msg, PolicyMsg):
        return bytes([FrameType.POLICY, VERSION]) + _POLICY.pack(
            msg.max_nodes,
            msg.max_depth,
            msg.max_inflight,
            msg.load_level,
            1 if msg.allow_conditional else 0,
            msg.verify_us_base,
            msg.verify_us_per_node,
        )
    if isinstance(msg, HeartbeatMsg):
        return bytes([FrameType.HEARTBEAT, VERSION]) + _HEARTBEAT.pack(
            msg.t_ns, 1 if msg.echo else 0
        )
    raise TypeError(f"cannot encode {type(msg).__name__}")


def _encode_tree(m: DraftTreeMsg) -> bytes:
    flags = (TREE_CONDITIONAL if m.conditional else 0) | (TREE_SAMPLED if m.sampled else 0)
    out = bytearray([FrameType.DRAFT_TREE, VERSION])
    out += _TREE_HEAD.pack(m.request_id, m.epoch, m.base_len, flags, min(m.draft_us, 0xFFFFFFFF))
    if m.conditional:
        if len(m.assume_hash) != 16:
            raise ProtocolError("assume_hash must be 16 bytes")
        out += m.assume_hash
    _put_q(out, m.tree.root_q if m.sampled else None)
    if len(m.tree.nodes) > 0xFFFF:
        raise ProtocolError("too many nodes")
    out += _U16.pack(len(m.tree.nodes))
    for n in m.tree.nodes:
        q = n.child_q if m.sampled else None
        out += _NODE.pack(
            n.parent, n.token, n.multiplicity, n.drafter, 0 if q is None else len(q.tokens)
        )
        if q is not None:
            for t, w in zip(q.tokens, q.weights, strict=True):
                out += _Q.pack(t, w)
    return bytes(out)


def _encode_verdict(m: VerdictMsg) -> bytes:
    flags = (
        (V_FINISHED if m.finished else 0)
        | (V_STALE if m.stale else 0)
        | (V_SOFT if m.soft_labels is not None else 0)
        | (V_BONUS if m.bonus else 0)
    )
    out = bytearray([FrameType.VERDICT, VERSION])
    out += _VERDICT_HEAD.pack(
        m.request_id, m.epoch, flags, int(m.finish_reason), m.new_len, min(m.verify_us, 0xFFFFFFFF)
    )
    out += _U16.pack(len(m.accepted))
    for a in m.accepted:
        out += _U16.pack(a)
    out += _U16.pack(len(m.tokens))
    for t in m.tokens:
        out += _U32.pack(t)
    if m.soft_labels is not None:
        _put_q(out, m.soft_labels)
    return bytes(out)


# ---------------------------------------------------------------------------- decode
def decode(buf: bytes) -> Message:
    if len(buf) < 2:
        raise ProtocolError("frame shorter than header")
    try:
        ftype = FrameType(buf[0])
    except ValueError as e:
        raise ProtocolError(f"unknown frame type 0x{buf[0]:02x}") from e
    if buf[1] != VERSION:
        raise ProtocolError(f"unsupported protocol version {buf[1]}")
    if ftype in CONTROL_TYPES:
        try:
            body = json.loads(buf[2:].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ProtocolError(f"bad control body: {e}") from e
        if not isinstance(body, dict):
            raise ProtocolError("control body must be a JSON object")
        return Control(ftype, body)
    r = _Reader(buf, 2)
    if ftype == FrameType.DRAFT_TREE:
        return _decode_tree(r)
    if ftype == FrameType.VERDICT:
        return _decode_verdict(r)
    if ftype == FrameType.POLICY:
        f = r.take(_POLICY)
        r.done()
        return PolicyMsg(f[0], f[1], f[2], f[3], bool(f[4]), f[5], f[6])
    if ftype == FrameType.HEARTBEAT:
        t, echo = r.take(_HEARTBEAT)
        r.done()
        return HeartbeatMsg(t, bool(echo))
    raise ProtocolError(f"unhandled frame type {ftype!r}")  # pragma: no cover


def _decode_tree(r: _Reader) -> DraftTreeMsg:
    request_id, epoch, base_len, flags, draft_us = r.take(_TREE_HEAD)
    conditional = bool(flags & TREE_CONDITIONAL)
    sampled = bool(flags & TREE_SAMPLED)
    assume = r.raw(16) if conditional else b""
    (rk,) = r.take(_U8)
    tree = DraftTree(root_q=_get_q(r, rk))
    (n,) = r.take(_U16)
    for i in range(n):
        parent, token, mult, drafter, qk = r.take(_NODE)
        if not (-1 <= parent < i):
            raise ProtocolError(f"node {i}: bad parent {parent}")
        try:
            j = tree.add(parent, token, multiplicity=mult, drafter=drafter)
        except ValueError as e:
            raise ProtocolError(str(e)) from e
        tree.nodes[j].child_q = _get_q(r, qk)
    r.done()
    if not sampled and (tree.root_q is not None or any(nd.child_q for nd in tree.nodes)):
        raise ProtocolError("greedy tree must not carry draft distributions")
    try:
        tree.validate(sampled=sampled)
    except ValueError as e:
        raise ProtocolError(str(e)) from e
    return DraftTreeMsg(request_id, epoch, base_len, tree, sampled, conditional, assume, draft_us)


def _decode_verdict(r: _Reader) -> VerdictMsg:
    request_id, epoch, flags, finish, new_len, verify_us = r.take(_VERDICT_HEAD)
    (na,) = r.take(_U16)
    accepted = [r.take(_U16)[0] for _ in range(na)]
    (nt,) = r.take(_U16)
    tokens = [r.take(_U32)[0] for _ in range(nt)]
    soft = None
    if flags & V_SOFT:
        (k,) = r.take(_U8)
        soft = _get_q(r, k)
    r.done()
    try:
        reason = FinishReason(finish)
    except ValueError as e:
        raise ProtocolError(f"bad finish reason {finish}") from e
    return VerdictMsg(
        request_id=request_id,
        epoch=epoch,
        new_len=new_len,
        accepted=accepted,
        tokens=tokens,
        finished=bool(flags & V_FINISHED),
        stale=bool(flags & V_STALE),
        bonus=bool(flags & V_BONUS),
        finish_reason=reason,
        verify_us=verify_us,
        soft_labels=soft,
    )


# ---------------------------------------------------------------------------- byte streams
def frame_stream(frame: bytes) -> bytes:
    """Length-prefix a frame for byte-stream transports (QUIC streams, TCP)."""
    return _U32.pack(len(frame)) + frame


MAX_FRAME = 1 << 20


class StreamDecoder:
    """Incremental splitter for length-prefixed frames."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buf += data
        out: list[bytes] = []
        while len(self._buf) >= 4:
            (n,) = _U32.unpack_from(self._buf, 0)
            if n > MAX_FRAME:
                raise ProtocolError("frame too large")
            if len(self._buf) < 4 + n:
                break
            out.append(bytes(self._buf[4 : 4 + n]))
            del self._buf[: 4 + n]
        return out


def control(ftype: FrameType, **body: Any) -> Control:
    return Control(ftype, body)
