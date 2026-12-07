"""Drafters that learn from verdicts (algorithm A6).

Every committed token is target output, and every verdict says where the drafter was
wrong. :class:`DrafterLearner` keeps the recent generations of this device, fine-tunes a
LoRA adapter on the drafter to predict the target's tokens (cross-entropy, plus KL to the
target's soft labels when the server sends them), and promotes the new adapter only if it
agrees with the target more often on held-out text (shadow evaluation).

Learning changes speed only, never correctness: the server verifies every token.
"""

from __future__ import annotations

import copy
import random
from collections import deque
from dataclasses import dataclass
from typing import Any

from ..sampling import SparseDist


@dataclass
class LearnConfig:
    rank: int = 8
    alpha: int = 16
    lr: float = 2e-3
    window: int = 128
    min_sequences: int = 16
    steps: int = 60
    batch: int = 8
    holdout: float = 0.25
    soft_weight: float = 0.5
    max_sequences: int = 2000
    seed: int = 0


class DrafterLearner:
    def __init__(self, drafter: Any, cfg: LearnConfig | None = None) -> None:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model

        self.cfg = cfg or LearnConfig()
        self.drafter = drafter
        model = drafter.model
        if not isinstance(model, PeftModel):
            lcfg = LoraConfig(
                r=self.cfg.rank,
                lora_alpha=self.cfg.alpha,
                target_modules="all-linear",
                lora_dropout=0.0,
            )
            model = get_peft_model(model, lcfg)
            drafter.model = model
        self.model = model
        self.device = drafter.device
        self.seqs: deque[tuple[list[int], int, dict[int, SparseDist]]] = deque(
            maxlen=self.cfg.max_sequences
        )
        self.new_since_train = 0
        self.rng = random.Random(self.cfg.seed)
        self.history: list[dict[str, float]] = []
        torch.manual_seed(self.cfg.seed)

    # ------------------------------------------------------------------ data
    def add_generation(
        self,
        prompt: list[int],
        output: list[int],
        soft: list[tuple[list[int], SparseDist]] | None = None,
    ) -> None:
        if not output:
            return
        seq = list(prompt) + list(output)
        soft_map: dict[int, SparseDist] = {}
        for ctx, dist in soft or []:
            soft_map[len(ctx)] = dist  # position of the token predicted after ctx
        self.seqs.append((seq, len(prompt), soft_map))
        self.new_since_train += 1

    def ready(self) -> bool:
        return len(self.seqs) >= self.cfg.min_sequences and self.new_since_train >= max(
            4, self.cfg.min_sequences // 4
        )

    # ------------------------------------------------------------------ helpers
    def _window(self, seq: list[int], start: int) -> tuple[list[int], int]:
        W = self.cfg.window + 1
        if len(seq) <= W:
            return seq, 0
        lo = max(0, min(len(seq) - W, start - 8))
        return seq[lo : lo + W], lo

    def _batch_loss(self, items):  # type: ignore[no-untyped-def]
        import torch
        import torch.nn.functional as F

        losses = []
        for seq, plen, soft in items:
            win, off = self._window(seq, plen)
            ids = torch.tensor([win[:-1]], device=self.device)
            labels = torch.tensor(win[1:], device=self.device)
            out = self.model(input_ids=ids).logits[0]
            # predict only output positions (index j predicts token at off + j + 1)
            pos = torch.arange(len(win) - 1, device=self.device) + off + 1
            mask = pos >= plen
            if not bool(mask.any()):
                continue
            ce = F.cross_entropy(out[mask], labels[mask])
            loss = ce
            if soft and self.cfg.soft_weight > 0:
                kls = []
                for j in range(len(win) - 1):
                    d = soft.get(off + j + 1)
                    if d is None:
                        continue
                    tgt = torch.zeros(out.shape[-1], device=self.device)
                    for t, p in zip(d.tokens, d.probs, strict=True):
                        if t < tgt.shape[0]:
                            tgt[t] = p
                    logq = F.log_softmax(out[j], dim=-1)
                    kls.append(-(tgt * logq).sum())
                if kls:
                    loss = loss + self.cfg.soft_weight * torch.stack(kls).mean()
            losses.append(loss)
        if not losses:
            return None
        return torch.stack(losses).mean()

    def agreement(self, items) -> float:  # type: ignore[no-untyped-def]
        """Share of output positions where the drafter's arg max equals the target token.

        Under greedy decoding this is exactly the per-position acceptance rate.
        """
        import torch

        hit = tot = 0
        self.model.eval()
        with torch.no_grad():
            for seq, plen, _ in items:
                win, off = self._window(seq, plen)
                ids = torch.tensor([win[:-1]], device=self.device)
                pred = self.model(input_ids=ids).logits[0].argmax(-1).tolist()
                for j, p in enumerate(pred):
                    if off + j + 1 >= plen:
                        hit += int(p == win[j + 1])
                        tot += 1
        return hit / tot if tot else 0.0

    def _lora_state(self) -> dict[str, Any]:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items() if "lora_" in k}

    # ------------------------------------------------------------------ train
    def train_and_maybe_promote(self) -> bool:
        import torch

        data = list(self.seqs)
        self.rng.shuffle(data)
        n_hold = max(1, int(len(data) * self.cfg.holdout))
        hold, train = data[:n_hold], data[n_hold:]
        if not train:
            return False
        before = self.agreement(hold)
        snapshot = self._lora_state()
        params = [p for n, p in self.model.named_parameters() if "lora_" in n]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=self.cfg.lr)
        self.model.train()
        for _ in range(self.cfg.steps):
            batch = [train[self.rng.randrange(len(train))] for _ in range(self.cfg.batch)]
            loss = self._batch_loss(batch)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        after = self.agreement(hold)
        promoted = after > before
        if not promoted:
            self.model.load_state_dict(snapshot, strict=False)
        self.model.eval()
        if hasattr(self.drafter, "reset"):
            self.drafter.reset()
        self.new_since_train = 0
        self.history.append({"before": before, "after": after, "promoted": float(promoted)})
        return promoted

    def adapter_state(self) -> dict[str, Any]:
        return copy.deepcopy(self._lora_state())

    def load_adapter_state(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state, strict=False)
        if hasattr(self.drafter, "reset"):
            self.drafter.reset()

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
