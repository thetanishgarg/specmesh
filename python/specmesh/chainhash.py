"""Chain hash of a token sequence.

``h_0 = 16 zero bytes`` and ``h_{n+1} = BLAKE2b-128(h_n || u32_le(token_n))``. Client and
server both maintain it incrementally, so a conditional draft tree can name the exact
committed sequence it assumes with 16 bytes, and the server checks it in O(1).
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable

HASH_LEN = 16
ZERO = bytes(HASH_LEN)


def step(h: bytes, token: int) -> bytes:
    return hashlib.blake2b(h + struct.pack("<I", token & 0xFFFFFFFF), digest_size=HASH_LEN).digest()


def extend(h: bytes, tokens: Iterable[int]) -> bytes:
    for t in tokens:
        h = step(h, t)
    return h


def of(tokens: Iterable[int]) -> bytes:
    return extend(ZERO, tokens)


class ChainHash:
    """Incrementally maintained chain hash plus length."""

    __slots__ = ("digest", "length")

    def __init__(self, tokens: Iterable[int] = ()) -> None:
        self.digest = ZERO
        self.length = 0
        self.extend(tokens)

    def extend(self, tokens: Iterable[int]) -> None:
        for t in tokens:
            self.digest = step(self.digest, t)
            self.length += 1

    def copy(self) -> ChainHash:
        c = ChainHash()
        c.digest = self.digest
        c.length = self.length
        return c

    def peek(self, tokens: Iterable[int]) -> bytes:
        return extend(self.digest, tokens)
