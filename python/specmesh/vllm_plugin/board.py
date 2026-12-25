"""A shared-memory "draft board" between the SpecMesh server and vLLM workers.

The SpecMesh server process writes each request's latest draft chain; the speculator inside
vLLM's model-runner process reads it every step. Each slot is protected by a sequence lock
(an even version means stable), so a reader never sees a half-written draft and the writer
never blocks.

Slot layout, little-endian, ``SLOT_BYTES`` bytes:
    version u32 | key u64 | base_len u32 | n u16 | pad u16 | epoch u32 | tokens u32 * KMAX
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

KMAX = 32
_HEAD = struct.Struct("<IQIHHI")
SLOT_BYTES = _HEAD.size + 4 * KMAX
MAX_PROBE = 16


def _key(request_id: str) -> int:
    k = int.from_bytes(hashlib.blake2b(request_id.encode(), digest_size=8).digest(), "little")
    return k or 1  # 0 marks an empty slot


def lookup_ids(vllm_request_id: str) -> tuple[str, ...]:
    """Board ids a request inside vLLM may have been written under.

    vLLM appends ``-xxxxxxxx`` (8 random characters) to the id it was given, unless
    ``VLLM_DISABLE_REQUEST_ID_RANDOMIZATION`` is set.
    """
    head, sep, tail = vllm_request_id.rpartition("-")
    return (head, vllm_request_id) if sep and len(tail) == 8 else (vllm_request_id,)


@dataclass
class Draft:
    base_len: int
    tokens: list[int]
    epoch: int


class DraftBoard:
    def __init__(self, name: str, slots: int = 8192, create: bool = False) -> None:
        self.slots = slots
        size = slots * SLOT_BYTES
        if create:
            try:
                old = shared_memory.SharedMemory(name=name)
                old.close()
                old.unlink()
            except FileNotFoundError:
                pass
            self.shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            self.shm.buf[:size] = bytes(size)  # type: ignore[index]
        else:
            self.shm = shared_memory.SharedMemory(name=name)
        self.buf: Any = self.shm.buf
        self.owner = create

    def _slot(self, key: int, *, for_write: bool) -> int | None:
        start = key % self.slots
        empty: int | None = None
        for i in range(MAX_PROBE):
            s = (start + i) % self.slots
            off = s * SLOT_BYTES
            _, k, *_ = _HEAD.unpack_from(self.buf, off)
            if k == key:
                return s
            # keep looking past an empty slot: a neighbour that closed leaves a hole
            if k == 0 and empty is None:
                empty = s
        return empty if for_write else None

    def write(self, request_id: str, base_len: int, tokens: list[int], epoch: int = 0) -> bool:
        key = _key(request_id)
        s = self._slot(key, for_write=True)
        if s is None:
            return False
        off = s * SLOT_BYTES
        toks = [int(t) for t in tokens[:KMAX]]
        version = _HEAD.unpack_from(self.buf, off)[0]
        struct.pack_into("<I", self.buf, off, (version + 1) & 0xFFFFFFFF)  # odd: writing
        _HEAD.pack_into(
            self.buf, off, (version + 1) & 0xFFFFFFFF, key, base_len, len(toks), 0, epoch
        )
        struct.pack_into(f"<{len(toks)}I", self.buf, off + _HEAD.size, *toks)
        struct.pack_into("<I", self.buf, off, (version + 2) & 0xFFFFFFFF)  # even: stable
        return True

    def read_vllm(self, vllm_request_id: str) -> Draft | None:
        """The draft for a request, given the id vLLM's workers know it by."""
        return next((d for i in lookup_ids(vllm_request_id) if (d := self.read(i))), None)

    def read(self, request_id: str, retries: int = 4) -> Draft | None:
        key = _key(request_id)
        s = self._slot(key, for_write=False)
        if s is None:
            return None
        off = s * SLOT_BYTES
        for _ in range(retries):
            v1, k, base, n, _, epoch = _HEAD.unpack_from(self.buf, off)
            if v1 & 1 or k != key:
                continue
            toks = list(struct.unpack_from(f"<{n}I", self.buf, off + _HEAD.size))
            v2 = _HEAD.unpack_from(self.buf, off)[0]
            if v1 == v2:
                return Draft(base, toks, epoch)
        return None

    def clear(self, request_id: str) -> None:
        key = _key(request_id)
        s = self._slot(key, for_write=False)
        if s is None:
            return
        off = s * SLOT_BYTES
        version = _HEAD.unpack_from(self.buf, off)[0]
        _HEAD.pack_into(self.buf, off, (version + 2) & 0xFFFFFFFF & ~1, 0, 0, 0, 0, 0)

    @staticmethod
    def continuation(
        draft: Draft, committed_tail: list[int], cur_len: int, k: int
    ) -> list[int] | None:
        """Draft tokens for positions ``cur_len .. cur_len + k - 1``.

        ``committed_tail`` are the committed tokens at positions ``draft.base_len ..
        cur_len - 1``; the draft applies only if it predicted them exactly.
        """
        skip = cur_len - draft.base_len
        if skip < 0 or skip > len(draft.tokens):
            return None
        if draft.tokens[:skip] != committed_tail[:skip]:
            return None
        rest = draft.tokens[skip:]
        return rest[:k] if rest else None

    def close(self) -> None:
        self.buf = None  # type: ignore[assignment]
        self.shm.close()
        if self.owner:
            self.shm.unlink()
