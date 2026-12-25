"""Target-model backends: score draft trees and keep per-request state.

A backend owns the *pending chain* trick that gives one forward pass per round: the KV
cache holds the committed sequence except the tokens committed since the last pass
("pending"). Each pass feeds ``pending + tree nodes``; the root distribution comes from the
last pending position and each node's distribution from its own position. Afterwards the
cache is cropped back to the committed prefix, and the newly committed tokens become the
next pass's pending chain.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..tree import DraftTree


@dataclass
class TargetScores:
    root_logits: np.ndarray  # [V]
    node_logits: np.ndarray  # [n, V]


@dataclass
class BackendState:
    tokens: list[int]  # committed sequence (prompt + output)
    pending: list[int] = field(default_factory=list)
    data: Any = None  # backend-specific (KV cache, ...)


class TargetBackend(ABC):
    model_id: str = "target"
    vocab_size: int
    eos_token_ids: tuple[int, ...] = ()

    @abstractmethod
    def new_state(self, prompt: Sequence[int]) -> BackendState:
        """Prefill ``prompt`` (all but its last token go into the cache)."""

    @abstractmethod
    def score(self, state: BackendState, tree: DraftTree) -> TargetScores:
        """Root and per-node next-token logits for ``tree`` hanging off ``state.tokens``."""

    def score_batch(
        self, items: list[tuple[BackendState, DraftTree]]
    ) -> list[TargetScores | Exception]:
        """Score every item. A failure is returned in that item's place, so one request that
        cannot be scored does not take down the others sharing the step."""
        out: list[TargetScores | Exception] = []
        for s, t in items:
            try:
                out.append(self.score(s, t))
            except Exception as e:
                out.append(e)
        return out

    def commit(self, state: BackendState, tokens: Sequence[int]) -> None:
        state.tokens.extend(int(t) for t in tokens)
        state.pending.extend(int(t) for t in tokens)

    def release(self, state: BackendState) -> None:
        state.data = None

    def describe(self) -> dict[str, Any]:
        return {"model": self.model_id, "vocab_size": self.vocab_size}
