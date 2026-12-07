"""Hugging Face Transformers backend: real models on CPU, CUDA or Apple MPS.

Tree verification uses one forward pass per round with a custom 4-D attention mask over
``pending + tree`` and explicit position ids, on top of the KV cache of the committed
prefix. Sessions are processed one after another; for batched GPU serving use the vLLM
integration (:mod:`specmesh.vllm_plugin`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..tree import DraftTree
from .base import BackendState, TargetBackend, TargetScores


def crop_cache(cache: Any, length: int) -> None:
    """Shrink a KV cache to ``length`` tokens (negative ``crop`` works across versions)."""
    cur = cache.get_seq_length()
    if cur > length:
        cache.crop(-(cur - length))


def tree_attention_mask(
    prefix_len: int, n_pending: int, tree: DraftTree, dtype: Any, device: Any
) -> Any:
    """4-D additive mask ``[1, 1, P + n, prefix + P + n]`` for pending tokens then tree nodes."""
    import torch

    n = len(tree)
    q = n_pending + n
    allowed = torch.zeros(q, prefix_len + q, dtype=torch.bool, device=device)
    allowed[:, :prefix_len] = True
    for i in range(n_pending):  # causal over the pending chain
        allowed[i, prefix_len : prefix_len + i + 1] = True
    anc = torch.from_numpy(tree.ancestor_mask()).to(device) if n else None
    for i in range(n):
        allowed[n_pending + i, prefix_len : prefix_len + n_pending] = True
    if anc is not None:
        allowed[n_pending:, prefix_len + n_pending :] = anc
    mask = torch.zeros(1, 1, q, prefix_len + q, dtype=dtype, device=device)
    mask.masked_fill_(~allowed[None, None], torch.finfo(dtype).min)
    return mask


class HFBackend(TargetBackend):
    def __init__(
        self,
        model: str | Any,
        *,
        device: str | None = None,
        dtype: str = "auto",
        tokenizer_eos: Sequence[int] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        if isinstance(model, str):
            torch_dtype = {
                "auto": "auto",
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }[dtype]
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype)
            self.model_id = model
        else:
            self.model = model
            self.model_id = getattr(model.config, "_name_or_path", "") or "hf-model"
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        self.device = torch.device(device)
        self.model.to(self.device).eval()  # type: ignore[arg-type]
        self.vocab_size = int(self.model.config.vocab_size)
        eos = tokenizer_eos if tokenizer_eos is not None else self.model.config.eos_token_id
        if eos is None:
            self.eos_token_ids = ()
        elif isinstance(eos, int):
            self.eos_token_ids = (eos,)
        else:
            self.eos_token_ids = tuple(int(e) for e in eos)
        self.dtype = next(self.model.parameters()).dtype

    # ------------------------------------------------------------------ helpers
    def _forward(self, ids, cache, mask=None, pos=None):
        import torch

        kwargs: dict[str, Any] = {"input_ids": ids, "use_cache": True}
        if mask is not None:
            kwargs["attention_mask"] = mask
        if pos is not None:
            kwargs["position_ids"] = pos
        with torch.no_grad():
            try:
                return self.model(**kwargs, cache=cache)
            except TypeError:
                return self.model(**kwargs, past_key_values=cache)

    def new_state(self, prompt: Sequence[int]) -> BackendState:
        import torch
        from transformers import DynamicCache

        if not prompt:
            raise ValueError("prompt must contain at least one token")
        toks = [int(t) for t in prompt]
        cache = DynamicCache()
        if len(toks) > 1:
            ids = torch.tensor([toks[:-1]], device=self.device)
            self._forward(ids, cache)
        return BackendState(tokens=toks, pending=[toks[-1]], data=cache)

    def score(self, state: BackendState, tree: DraftTree) -> TargetScores:
        import torch

        cache = state.data
        prefix = cache.get_seq_length()
        pend = list(state.pending)
        if not pend:
            raise RuntimeError("backend state has no pending token")
        if prefix + len(pend) != len(state.tokens):
            raise RuntimeError("KV cache and committed sequence are out of sync")
        n = len(tree)
        toks = pend + [nd.token for nd in tree.nodes]
        depth = [nd.depth for nd in tree.nodes]
        pos = list(range(prefix, prefix + len(pend))) + [prefix + len(pend) - 1 + d for d in depth]
        ids = torch.tensor([toks], device=self.device)
        position_ids = torch.tensor([pos], device=self.device)
        mask = tree_attention_mask(prefix, len(pend), tree, self.dtype, self.device)
        out = self._forward(ids, cache, mask, position_ids)
        logits = out.logits[0].float()
        root = logits[len(pend) - 1].cpu().numpy()
        nodes = (
            logits[len(pend) :].cpu().numpy() if n else np.zeros((0, self.vocab_size), np.float32)
        )
        crop_cache(cache, prefix + len(pend))
        state.pending = []
        return TargetScores(root, nodes)

    def release(self, state: BackendState) -> None:
        state.data = None
