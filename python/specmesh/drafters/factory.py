"""Build a drafter from a short spec string (used by the CLI and the daemon).

``toy[:noise]``          toy model drafter (demo / tests)
``hf:<model or path>``   Transformers (CPU / CUDA / MPS)
``mlx:<model or path>``  MLX on Apple Silicon
``gguf:<file.gguf>``     llama.cpp
``none``                 no neural drafter (lookup drafting only)
"""

from __future__ import annotations

from .base import Drafter
from .toy import ToyDrafter, ToySpec


def make_drafter(spec: str, *, vocab_size: int = 512, adapter: str | None = None) -> Drafter | None:
    if spec in ("", "none"):
        return None
    kind, _, arg = spec.partition(":")
    if kind == "toy":
        return ToyDrafter(ToySpec(vocab_size=vocab_size), noise=float(arg) if arg else 0.8)
    if kind == "demo":  # demo[:device_ms]
        from ..demo import DemoDrafter

        return DemoDrafter(eval_latency_s=float(arg) / 1000 if arg else 0.0)
    if kind == "hf":
        from .hf import HFDrafter

        return HFDrafter(arg, adapter=adapter)
    if kind == "mlx":
        from .mlx import MLXDrafter

        return MLXDrafter(arg, adapter=adapter)
    if kind == "gguf":
        from .llamacpp import LlamaCppDrafter

        return LlamaCppDrafter(arg)
    raise ValueError(f"unknown drafter spec {spec!r}")
