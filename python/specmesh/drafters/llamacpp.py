"""Neural drafter on llama.cpp via ``llama-cpp-python`` (GGUF models; CPU, Metal, CUDA, Vulkan).

Reuses the longest common prefix with the previous call: ``Llama.eval`` drops everything in
its KV cache after ``n_tokens``, so moving that mark back is enough to jump to another branch.

Status: logits checked against Transformers on CPU with a tiny Llama model (llama-cpp-python
0.3.38). CI does not build llama.cpp; run ``tests/test_device_drafters.py`` with a GGUF file.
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
        self.llm.n_tokens = min(self.llm.n_tokens, common)
        self.llm.eval(ctx[common:])
        # `Llama.scores` stays zero unless logits_all is set; ask the context for the last row
        ptr = self.llm._ctx.get_logits_ith(-1)
        lg = np.array(np.ctypeslib.as_array(ptr, shape=(self.llm.n_vocab(),)), dtype=np.float32)
        self._ctx = ctx
        self._last = lg
        return lg
