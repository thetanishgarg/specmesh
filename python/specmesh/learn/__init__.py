"""Drafter learning (A6): local LoRA adaptation and federated averaging.

``DrafterLearner`` needs ``pip install "specmesh[learn]"`` (torch, transformers, peft).
"""

from .federated import apply, clip, delta, fedavg, global_norm

__all__ = ["apply", "clip", "delta", "fedavg", "global_norm"]
