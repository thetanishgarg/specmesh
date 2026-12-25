"""Federated averaging of adapter deltas with clipping and optional differential privacy.

Clients upload the *difference* between their locally trained adapter and the shared one,
never text. The server clips each delta to a maximum global L2 norm, averages them, and can
add Gaussian noise calibrated to the clipping norm (the Gaussian mechanism used by DP-FedAvg).
Tensors are plain numpy arrays keyed by parameter name, so this module has no torch
dependency and the wire format is a ``.npz`` file.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from urllib.parse import quote, unquote

import numpy as np

State = dict[str, np.ndarray]


def delta(new: State, base: State) -> State:
    missing = set(new) ^ set(base)
    if missing:
        raise KeyError(f"parameter sets differ: {sorted(missing)[:3]}")
    return {
        k: np.asarray(new[k], dtype=np.float32) - np.asarray(base[k], dtype=np.float32) for k in new
    }


def apply(base: State, d: State) -> State:
    return {k: np.asarray(base[k], dtype=np.float32) + d.get(k, 0.0) for k in base}


def global_norm(d: State) -> float:
    return float(np.sqrt(sum(float(np.sum(np.square(v, dtype=np.float64))) for v in d.values())))


def clip(d: State, max_norm: float) -> State:
    n = global_norm(d)
    if n <= max_norm or n == 0.0:
        return d
    s = max_norm / n
    return {k: v * s for k, v in d.items()}


def fedavg(
    deltas: Sequence[State],
    weights: Sequence[float] | None = None,
    *,
    clip_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    rng: np.random.Generator | None = None,
) -> State:
    if not deltas:
        raise ValueError("no deltas to average")
    keys = set(deltas[0])
    for d in deltas[1:]:
        if set(d) != keys:
            raise KeyError("deltas have different parameter sets")
    w = np.ones(len(deltas)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    clipped = [clip(d, clip_norm) for d in deltas]
    out = {
        k: np.asarray(
            np.sum([wi * c[k] for wi, c in zip(w, clipped, strict=True)], axis=0), dtype=np.float32
        )
        for k in keys
    }
    if noise_multiplier > 0:
        rng = rng or np.random.default_rng()
        # sensitivity of a weighted mean of clipped deltas is max(w) * clip_norm
        sigma = noise_multiplier * clip_norm * float(w.max())
        out = {
            k: v + np.asarray(rng.normal(0.0, sigma, size=v.shape), dtype=np.float32)
            for k, v in out.items()
        }
    return out


def to_npz(state: State) -> bytes:
    buf = io.BytesIO()
    arrays = {quote(k, safe="."): v for k, v in state.items()}
    np.savez_compressed(buf, **arrays)  # type: ignore[arg-type]
    return buf.getvalue()


def from_npz(data: bytes, max_bytes: int = 256 << 20) -> State:
    """Parse an uploaded adapter. Raises ``ValueError`` for anything but finite float arrays
    that unpack to at most ``max_bytes`` (a small zip can expand to gigabytes)."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if sum(i.file_size for i in zf.infolist()) > max_bytes:
                raise ValueError("adapter is too large when unpacked")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            out = {unquote(k): z[k] for k in z.files}
    except (zipfile.BadZipFile, EOFError, KeyError, OSError) as e:
        raise ValueError(f"not a valid .npz file: {e}") from e
    if not out:
        raise ValueError("adapter has no parameters")
    for k, v in out.items():
        if v.dtype.kind != "f" or not np.isfinite(v).all():
            raise ValueError(f"parameter {k!r} is not a finite float array")
    return out
