"""Drafter selection by contextual Thompson sampling (algorithm A5).

Before drafting each round, the client picks an *arm*: a drafter, a mixture, or ``none``
(send an empty tree and let the server decode one token). The choice is made from signals
that cost nothing to read - the regime belief, the recent copy rate, whether the request
is structured - because the preprint found that a rule which runs the drafter just to read
its confidence can be slower than not speculating at all on commodity hardware.

The reward is the round's throughput (committed tokens per second of wall time), so arms
that are accurate but slow on this device lose to cheaper ones automatically.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

NONE_ARM = "none"


@dataclass
class _Stats:
    n: float = 0.0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, x: float, discount: float) -> None:
        # exponentially discounted Welford update
        self.n = self.n * discount + 1.0
        self.m2 *= discount
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def var(self, prior: float) -> float:
        if self.n < 2:
            return prior
        return max(self.m2 / (self.n - 1), 1e-12)


class ThompsonBandit:
    def __init__(
        self,
        arms: Sequence[str],
        *,
        discount: float = 0.995,
        min_trials: int = 2,
        seed: int | None = None,
    ) -> None:
        if not arms:
            raise ValueError("need at least one arm")
        self.arms = list(arms)
        self.discount = discount
        self.min_trials = min_trials
        self.rng = np.random.default_rng(seed)
        self.stats: dict[tuple[Hashable, str], _Stats] = {}
        self.pulls: dict[str, int] = dict.fromkeys(self.arms, 0)

    def _s(self, ctx: Hashable, arm: str) -> _Stats:
        key = (ctx, arm)
        if key not in self.stats:
            self.stats[key] = _Stats()
        return self.stats[key]

    def choose(
        self,
        ctx: Hashable,
        allowed: Sequence[str] | None = None,
        known: dict[str, float] | None = None,
    ) -> str:
        """Pick an arm. ``known`` gives arms whose expected reward is computed, not learned.

        The ``none`` arm is the usual example: one token per round, so its throughput is
        one over the round's transport and server time, which every other arm's rounds
        already measure. Known arms are never explored.
        """
        known = known or {}
        arms = [a for a in self.arms if allowed is None or a in allowed] or self.arms
        learned = [a for a in arms if a not in known]
        # try every arm a few times overall; then use the context's own statistics once it
        # has enough of them, and the pooled statistics until then (no per-context
        # re-exploration, which would cost a full sweep of arms in every context)
        for a in learned:
            if self._s(None, a).n < self.min_trials:
                self.pulls[a] += 1
                return a
        if any(self._s(ctx, a).n < self.min_trials for a in learned):
            ctx = None
        scale = max([abs(self._s(ctx, a).mean) for a in learned] + [1e-9]) or 1.0
        prior_var = (0.5 * scale) ** 2
        best, best_v = arms[0], -np.inf
        for a in arms:
            if a in known:
                v = known[a]
            else:
                s = self._s(ctx, a)
                v = self.rng.normal(s.mean, np.sqrt(s.var(prior_var) / max(s.n, 1.0)))
            if v > best_v:
                best, best_v = a, v
        self.pulls[best] += 1
        return best

    def update(self, ctx: Hashable, arm: str, reward: float) -> None:
        self._s(ctx, arm).add(float(reward), self.discount)
        if ctx is not None:
            self._s(None, arm).add(float(reward), self.discount)

    def means(self, ctx: Hashable) -> dict[str, float]:
        return {a: self._s(ctx, a).mean for a in self.arms}


def context_key(sampled: bool, belief: float, copy_rate: float, structured: bool) -> tuple:
    return (sampled, belief > 0.5, copy_rate > 0.3, structured)
