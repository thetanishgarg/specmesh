"""A deterministic toy language model with persistent difficulty.

Used for tests, the CPU benchmark harness and the demo server. It is a hashed n-gram
model: the logits after a context depend on the last ``order`` tokens through a seeded
generator, so target and draft agree on structure but differ by controllable noise.

Difficulty persists like real text (preprint, Section 8.2): a hidden *regime* flips each
time a "switch" token is emitted. In the easy regime the target is sharp and the draft is
close to it; in the hard regime the target is flat and the draft is noisy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .base import Drafter


@dataclass(frozen=True)
class ToySpec:
    vocab_size: int = 512
    order: int = 2
    seed: int = 1234
    easy_scale: float = 4.0
    hard_scale: float = 1.2
    switch_fraction: float = 0.03  # share of the vocabulary that toggles the regime
    eos_token: int = 0


class ToyLM:
    def __init__(self, spec: ToySpec = ToySpec(), noise: float = 0.0, noise_seed: int = 99) -> None:
        self.spec = spec
        self.noise = noise
        self.noise_seed = noise_seed
        self.n_switch = max(1, int(spec.vocab_size * spec.switch_fraction))
        self._cached = lru_cache(maxsize=200_000)(self._logits_key)

    @property
    def vocab_size(self) -> int:
        return self.spec.vocab_size

    def regime(self, context: Sequence[int]) -> int:
        """0 = easy, 1 = hard: parity of switch tokens seen (prompt included)."""
        n = 0
        for t in context:
            if 1 <= t <= self.n_switch:
                n += 1
        return n & 1

    def _logits_key(self, suffix: tuple[int, ...], regime: int) -> np.ndarray:
        s = self.spec
        rng = np.random.default_rng([s.seed, regime, *suffix])
        base = rng.normal(size=s.vocab_size)
        scale = s.easy_scale if regime == 0 else s.hard_scale
        lg = base * scale
        # discourage EOS so generations have a useful length
        lg[s.eos_token] -= 6.0
        if self.noise > 0:
            nrng = np.random.default_rng([self.noise_seed, regime, *suffix])
            amp = self.noise * (0.5 if regime == 0 else 1.5)
            lg = lg + amp * nrng.normal(size=s.vocab_size)
        lg.setflags(write=False)
        return lg

    def logits(self, context: Sequence[int]) -> np.ndarray:
        suffix = tuple(int(t) for t in context[-self.spec.order :])
        return self._cached(suffix, self.regime(context))


class ToyDrafter(Drafter):
    """Draft side of the toy model: target logits plus regime-dependent noise."""

    name = "toy"

    def __init__(
        self, spec: ToySpec = ToySpec(), noise: float = 1.5, drafter_id: int = 1, top_k: int = 8
    ) -> None:
        super().__init__()
        self.lm = ToyLM(spec, noise=noise)
        self.drafter_id = drafter_id
        self.top_k = top_k

    def logits(self, context: Sequence[int]) -> np.ndarray:
        return self.lm.logits(context)
