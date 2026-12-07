"""Neural drafter on llama.cpp via ``llama-cpp-python`` (GGUF models; CPU, Metal, CUDA, Vulkan).

Reuses the longest common prefix with the previous call by removing the tail of the KV
cache (``kv_cache_seq_rm``) instead of re-evaluating the whole context.

Status: written against llama-cpp-python 0.3; not exercised in CI (the wheel builds
llama.cpp from source). Run ``tests/test_llamacpp_drafter.py`` locally with a GGUF file.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .base import Drafter


class LlamaCppDrafter(Drafter):
    name = "llamacpp"

    def __init__(
        self,
        model_path: str,
        *,
        n_ctx: int = 8192,
        n_gpu_layers: int = -1,
        drafter_id: int = 1,
        top_k: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            logits_all=False,
            verbose=False,
            **kwargs,
        )
        self.drafter_id = drafter_id
        self.top_k = top_k
        self._ctx: list[int] = []
        self._last: np.ndarray | None = None

    def reset(self) -> None:
        self.llm.reset()
        self._ctx = []
        self._last = None

    def logits(self, context: Sequence[int]) -> np.ndarray:
        ctx = [int(t) for t in context]
        if not ctx:
            raise ValueError("empty context")
        if ctx == self._ctx and self._last is not None:
            return self._last
        common = 0
        for a, b in zip(ctx, self._ctx, strict=False):
            if a != b:
                break
            common += 1
        common = min(common, len(ctx) - 1)
        if self.llm.n_tokens > common:
            self.llm._ctx.kv_cache_seq_rm(-1, common, -1)
            self.llm.n_tokens = common
        self.llm.eval(ctx[common:])
        lg = np.array(self.llm.scores[self.llm.n_tokens - 1], dtype=np.float32)
        self._ctx = ctx
        self._last = lg
        return lg
