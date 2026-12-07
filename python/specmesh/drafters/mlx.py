"""Neural drafter on Apple Silicon via MLX (``pip install "specmesh[mlx]"``).

Mirrors :class:`~specmesh.drafters.hf.HFDrafter`: one prompt cache, reusing the longest
common prefix between calls and trimming the cache when the tree builder jumps branches.

Status: written against the ``mlx_lm`` cache API (``make_prompt_cache`` /
``trim_prompt_cache``); not exercised in CI, which has no Apple hardware. Run
``tests/test_mlx_drafter.py`` on a Mac to check it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .base import Drafter


class MLXDrafter(Drafter):
    name = "mlx"

    def __init__(
        self, model: str, *, drafter_id: int = 1, top_k: int = 8, adapter: str | None = None
    ) -> None:
        super().__init__()
        from mlx_lm import load

        if adapter:
            self.model, self.tokenizer = load(model, adapter_path=adapter)
        else:
            self.model, self.tokenizer = load(model)
        self.drafter_id = drafter_id
        self.top_k = top_k
        self._cache: Any = None
        self._ctx: list[int] = []
        self._last: np.ndarray | None = None

    def reset(self) -> None:
        self._cache = None
        self._ctx = []
        self._last = None

    def logits(self, context: Sequence[int]) -> np.ndarray:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        ctx = [int(t) for t in context]
        if not ctx:
            raise ValueError("empty context")
        if ctx == self._ctx and self._last is not None:
            return self._last
        if self._cache is None:
            self._cache = make_prompt_cache(self.model)
            self._ctx = []
        common = 0
        for a, b in zip(ctx, self._ctx, strict=False):
            if a != b:
                break
            common += 1
        common = min(common, len(ctx) - 1)
        cached = len(self._ctx)
        if cached > common:
            trim_prompt_cache(self._cache, cached - common)
        new = ctx[common:]
        out = self.model(mx.array(new)[None], cache=self._cache)
        last = out[0, -1].astype(mx.float32)
        mx.eval(last)
        lg = np.array(last)
        self._ctx = ctx
        self._last = lg
        return lg
