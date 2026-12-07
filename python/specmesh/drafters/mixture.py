"""Combining drafters.

:class:`MixtureDrafter` mixes the distributions of several drafters with fixed weights.
A mixture of valid draft distributions is a valid draft distribution, so the result can
be sampled from in sampled mode, and its arg max ranks candidates in greedy mode. Sparse
drafters that have nothing to say at a context simply drop out of the mixture there.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..sampling import SamplingParams, SparseDist, mixture
from .base import Drafter, SparseDrafter


class MixtureDrafter(Drafter):
    name = "mixture"

    def __init__(self, parts: Sequence[tuple[Drafter, float]], drafter_id: int = 4) -> None:
        super().__init__()
        if not parts:
            raise ValueError("need at least one drafter")
        self.parts = list(parts)
        self.drafter_id = drafter_id

    def dist(self, context: Sequence[int], params: SamplingParams) -> SparseDist:
        self.evals += 1
        dists: list[SparseDist] = []
        weights: list[float] = []
        for d, w in self.parts:
            if isinstance(d, SparseDrafter):
                q = d.maybe_dist(context)
                if q is None:
                    continue
            else:
                q = d.dist(context, params)
            dists.append(q)
            weights.append(w)
        if not dists:
            raise LookupError("no drafter had a proposal")
        if len(dists) == 1:
            return dists[0]
        return mixture(dists, weights)

    def reset(self) -> None:
        for d, _ in self.parts:
            d.reset()

    def observe(self, tokens: Sequence[int]) -> None:
        for d, _ in self.parts:
            d.observe(tokens)
