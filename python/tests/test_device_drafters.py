"""Optional drafters that need hardware or downloads CI does not have.

Run on a Mac:
    SPECMESH_MLX_MODEL=mlx-community/Qwen2.5-0.5B-Instruct-4bit \
        pytest tests/test_device_drafters.py
With a GGUF:   SPECMESH_GGUF=/path/model.gguf pytest tests/test_device_drafters.py
"""

from __future__ import annotations

import os

import numpy as np
import pytest


def _check_prefix_reuse(d) -> None:
    a = d.logits([1, 2, 3])
    b = d.logits([1, 2, 3, 4])  # extends the cache by one token
    c = d.logits([1, 2, 5])  # jumps to another branch (cache trimmed)
    a2 = d.logits([1, 2, 3])
    assert a.shape == b.shape == c.shape
    np.testing.assert_allclose(a, a2, rtol=1e-3, atol=1e-3)
    d.reset()
    np.testing.assert_allclose(d.logits([1, 2, 3]), a, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(
    not os.environ.get("SPECMESH_MLX_MODEL"), reason="set SPECMESH_MLX_MODEL on Apple Silicon"
)
def test_mlx_drafter_prefix_cache() -> None:
    from specmesh.drafters.mlx import MLXDrafter

    _check_prefix_reuse(MLXDrafter(os.environ["SPECMESH_MLX_MODEL"]))


@pytest.mark.skipif(not os.environ.get("SPECMESH_GGUF"), reason="set SPECMESH_GGUF to a .gguf file")
def test_llamacpp_drafter_prefix_cache() -> None:
    from specmesh.drafters.llamacpp import LlamaCppDrafter

    _check_prefix_reuse(LlamaCppDrafter(os.environ["SPECMESH_GGUF"], n_ctx=512))
