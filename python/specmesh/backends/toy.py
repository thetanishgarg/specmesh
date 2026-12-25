"""CPU backend over the toy language model (tests, benchmarks, demo server).

``step_cost`` adds a simulated GPU step time of ``base + per_node * nodes`` so benchmarks
can reproduce the memory-bound regime where speculative verification pays off.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from ..drafters.toy import ToyLM, ToySpec
from ..tree import DraftTree
from .base import BackendState, TargetBackend, TargetScores


class ToyBackend(TargetBackend):
    def __init__(
        self,
        spec: ToySpec = ToySpec(),
        *,
        step_base_s: float = 0.0,
        step_per_node_s: float = 0.0,
        modelled_time: bool = False,
    ) -> None:
        """``modelled_time``: make each step take exactly the modelled time (sleeping only
        for what the toy computation did not already use), as a GPU step would."""
        self.modelled_time = modelled_time
        self.lm = ToyLM(spec)
        self.vocab_size = spec.vocab_size
        self.eos_token_ids = (spec.eos_token,)
        self.model_id = f"toy-{spec.vocab_size}"
        self.step_base_s = step_base_s
        self.step_per_node_s = step_per_node_s

    def new_state(self, prompt: Sequence[int]) -> BackendState:
        if not prompt:
            raise ValueError("prompt must contain at least one token")
        toks = [int(t) for t in prompt]
        return BackendState(tokens=toks, pending=[toks[-1]])

    def score(self, state: BackendState, tree: DraftTree) -> TargetScores:
        ctx = state.tokens
        root = np.asarray(self.lm.logits(ctx), dtype=np.float32)
        nodes = np.zeros((len(tree), self.vocab_size), dtype=np.float32)
        for i in range(len(tree)):
            nodes[i] = self.lm.logits(ctx + tree.path_tokens(i))
        state.pending = []
        return TargetScores(root, nodes)

    def score_batch(
        self, items: list[tuple[BackendState, DraftTree]]
    ) -> list[TargetScores | Exception]:
        t0 = time.perf_counter()
        out = super().score_batch(items)
        if self.step_base_s or self.step_per_node_s:
            n = sum(len(t) + 1 for _, t in items)
            model = self.step_base_s + self.step_per_node_s * n
            if self.modelled_time:
                model -= time.perf_counter() - t0
            if model > 0:
                time.sleep(model)
        return out
