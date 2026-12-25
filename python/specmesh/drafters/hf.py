"""Neural drafter on Hugging Face Transformers (CPU, CUDA or Apple MPS).

Keeps one KV cache and reuses the longest common prefix between consecutive calls, so
walking down a branch costs one token per step and jumping to another branch recomputes
only the part that differs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..backends.hf import crop_cache, forward_options
from .base import Drafter


class HFDrafter(Drafter):
    name = "hf"

    def __init__(
        self,
        model: str | Any,
        *,
        device: str | None = None,
        drafter_id: int = 1,
        top_k: int = 8,
        adapter: str | None = None,
    ) -> None:
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM

        self.model: Any
        if isinstance(model, str):
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype="auto")
        else:
            self.model = model
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        self.device = torch.device(device)
        self.model.to(self.device).eval()  # type: ignore[arg-type]
        self.drafter_id = drafter_id
        self.top_k = top_k
        self._cache: Any = None
        self._ctx: list[int] = []
        self._last_logits: np.ndarray | None = None

    def reset(self) -> None:
        self._cache = None
        self._ctx = []
        self._last_logits = None

    def _forward(self, ids, cache):
        import torch

        name, can_keep = forward_options(self.model)
        kwargs: dict[str, Any] = {name: cache, "use_cache": True}
        if can_keep:
            kwargs["logits_to_keep"] = 1
        with torch.no_grad():
            return self.model(input_ids=ids, **kwargs)

    def logits(self, context: Sequence[int]) -> np.ndarray:
        import torch
        from transformers import DynamicCache

        ctx = [int(t) for t in context]
        if not ctx:
            raise ValueError("empty context")
        if ctx == self._ctx and self._last_logits is not None:
            return self._last_logits
        if self._cache is None:
            self._cache = DynamicCache()
            self._ctx = []
        common = 0
        for a, b in zip(ctx, self._ctx, strict=False):
            if a != b:
                break
            common += 1
        common = min(common, len(ctx) - 1)  # always feed at least one token
        crop_cache(self._cache, common)
        new = ctx[common:]
        out = self._forward(torch.tensor([new], device=self.device), self._cache)
        lg = out.logits[0, -1].float().cpu().numpy()
        self._ctx = ctx
        self._last_logits = lg
        return lg
