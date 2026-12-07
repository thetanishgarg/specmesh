"""Drafter interface.

A drafter maps a context (token ids) to a sparse next-token distribution.

* In **greedy** mode the distribution is the drafter's plain softmax (temperature 1),
  truncated to its top-k. The tree builder uses it to rank candidates and as a feature for
  the acceptance calibrator; the verifier ignores it.
* In **sampled** mode the distribution is processed with the request's sampling
  parameters, truncated and quantised to u16 weights. That exact object is sent to the
  server and is the distribution the client samples drafts from, which is what keeps
  verification lossless.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from ..sampling import SamplingParams, SparseDist, process_logits, softmax

GREEDY_VIEW = SamplingParams(temperature=1.0)


class Drafter(ABC):
    """Base class. Subclasses implement :meth:`logits` or override :meth:`dist`."""

    name: str = "drafter"
    drafter_id: int = 0
    top_k: int = 8

    def __init__(self) -> None:
        self.evals = 0

    def logits(self, context: Sequence[int]) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def dist(self, context: Sequence[int], params: SamplingParams) -> SparseDist:
        self.evals += 1
        lg = self.logits(context)
        if params.greedy:
            p = softmax(lg)
        else:
            p = process_logits(lg, params)
        return SparseDist.from_dense(p, k=self.top_k)

    def dists(self, contexts: list[Sequence[int]], params: SamplingParams) -> list[SparseDist]:
        return [self.dist(c, params) for c in contexts]

    def reset(self) -> None:
        """Forget any per-request state (caches, indices)."""

    def observe(self, tokens: Sequence[int]) -> None:
        """Called with committed tokens so stateful drafters (lookup) can index them."""


class SparseDrafter(Drafter):
    """A drafter that produces sparse distributions directly (no dense logits)."""

    @abstractmethod
    def propose(self, context: Sequence[int]) -> SparseDist | None:
        """A distribution, or ``None`` when the drafter has nothing to say here."""

    def dist(self, context: Sequence[int], params: SamplingParams) -> SparseDist:
        self.evals += 1
        d = self.propose(context)
        if d is None:
            raise LookupError("no proposal")
        return d

    def maybe_dist(self, context: Sequence[int]) -> SparseDist | None:
        self.evals += 1
        return self.propose(context)
