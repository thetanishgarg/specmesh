"""Sampling parameters, logit processing and sparse distributions.

Everything that decides *which* distribution a token is drawn from lives here, so the
server (target side) and the client (draft side) process logits identically.

Conventions
-----------
* A "dense" distribution is a 1-D float64 numpy array over the vocabulary that sums to 1.
* A :class:`SparseDist` is a distribution supported on a few tokens. Draft distributions
  travel over the wire as sparse distributions with **integer weights** (u16), and the
  canonical probability of token ``i`` is ``w_i / sum(w)`` evaluated in float64. Both sides
  compute exactly the same numbers from the same integers, which is what keeps sampled
  verification lossless even though the drafter's original float distribution is never sent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

U16_MAX = 65535
MAX_STOP = 16
MAX_STOP_CHARS = 256
MIN_TEMPERATURE = 1e-5  # below this, sampling is greedy decoding


@dataclass(frozen=True)
class SamplingParams:
    """Decoding parameters shared by target and draft.

    ``temperature == 0`` means greedy decoding. With a ``seed`` the server draws every token
    itself (coupled verification), so the same request gives the same text whatever was drafted.
    """

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None
    max_tokens: int = 256
    stop_token_ids: tuple[int, ...] = ()
    stop: tuple[str, ...] = ()

    @property
    def greedy(self) -> bool:
        return self.temperature < MIN_TEMPERATURE

    def validate(self) -> None:
        if not (math.isfinite(self.temperature) and self.temperature >= 0):
            raise ValueError("temperature must be a finite number >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError("seed must be an integer")
        if len(self.stop) > MAX_STOP or any(
            not isinstance(s, str) or not s or len(s) > MAX_STOP_CHARS for s in self.stop
        ):
            raise ValueError(
                f"stop must be at most {MAX_STOP} non-empty strings "
                f"of up to {MAX_STOP_CHARS} characters"
            )

    def rng(self, skip: int = 0) -> np.random.Generator:
        """The server's generator; ``skip`` draws were already used (a resumed request)."""
        if self.seed is None:
            return np.random.default_rng()
        g = np.random.default_rng(self.seed & 0xFFFFFFFFFFFFFFFF)
        if skip:
            g.random(skip)
        return g

    def to_json(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "stop_token_ids": list(self.stop_token_ids),
            "stop": list(self.stop),
        }

    @classmethod
    def from_json(cls, d: dict) -> SamplingParams:
        sp = cls(
            temperature=float(d.get("temperature") or 0.0),
            top_k=int(d.get("top_k", 0) or 0),
            top_p=float(d.get("top_p", 1.0) if d.get("top_p") is not None else 1.0),
            seed=d.get("seed"),
            max_tokens=int(d.get("max_tokens", 256)),
            stop_token_ids=tuple(int(t) for t in d.get("stop_token_ids", ()) or ()),
            stop=(d["stop"],) if isinstance(d.get("stop"), str) else tuple(d.get("stop") or ()),
        )
        sp.validate()
        return sp


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x)
    if not np.isfinite(m):
        raise ValueError("logits contain no finite value")
    e = np.exp(x - m)
    return e / e.sum()


def process_logits(logits: np.ndarray, params: SamplingParams) -> np.ndarray:
    """Turn raw logits into the dense distribution that sampling actually uses.

    For greedy decoding the result is a one-hot vector on the arg max (lowest index on
    ties), so greedy verification can reuse the sampling code path when convenient.
    """
    x = np.asarray(logits, dtype=np.float64)
    if params.greedy:
        out = np.zeros_like(x)
        out[int(np.argmax(x))] = 1.0
        return out
    x = x / params.temperature
    if params.top_k and params.top_k < x.shape[0]:
        kth = np.partition(x, -params.top_k)[-params.top_k]
        x = np.where(x < kth, -np.inf, x)
    p = softmax(x)
    if params.top_p < 1.0:
        order = np.argsort(-p, kind="stable")
        cum = np.cumsum(p[order])
        # keep the smallest prefix whose mass reaches top_p (always keep the first token)
        cutoff = int(np.searchsorted(cum, params.top_p, side="left")) + 1
        keep = order[:cutoff]
        mask = np.zeros_like(p, dtype=bool)
        mask[keep] = True
        p = np.where(mask, p, 0.0)
        p = p / p.sum()
    return p


def argmax_token(logits: np.ndarray) -> int:
    return int(np.argmax(np.asarray(logits)))


@dataclass(frozen=True)
class SparseDist:
    """A distribution on a handful of tokens, defined by integer weights.

    ``tokens`` are distinct token ids; ``weights`` are positive integers ``<= 65535``.
    """

    tokens: tuple[int, ...]
    weights: tuple[int, ...]
    _probs: tuple[float, ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.weights):
            raise ValueError("tokens and weights differ in length")
        if len(self.tokens) == 0:
            raise ValueError("empty distribution")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("duplicate tokens in sparse distribution")
        for w in self.weights:
            if not (1 <= w <= U16_MAX):
                raise ValueError(f"weight {w} out of range 1..65535")
        total = float(sum(self.weights))
        object.__setattr__(self, "_probs", tuple(float(w) / total for w in self.weights))

    @property
    def probs(self) -> tuple[float, ...]:
        return self._probs

    def prob(self, token: int) -> float:
        try:
            return self._probs[self.tokens.index(token)]
        except ValueError:
            return 0.0

    def as_dict(self) -> dict[int, float]:
        return dict(zip(self.tokens, self._probs, strict=True))

    def dense(self, vocab_size: int) -> np.ndarray:
        out = np.zeros(vocab_size, dtype=np.float64)
        for t, p in zip(self.tokens, self._probs, strict=True):
            out[t] = p
        return out

    def sample(self, rng: np.random.Generator) -> int:
        u = rng.random()
        acc = 0.0
        for t, p in zip(self.tokens, self._probs, strict=True):
            acc += p
            if u < acc:
                return t
        return self.tokens[-1]

    def top(self) -> tuple[int, float]:
        i = int(np.argmax(self._probs))
        return self.tokens[i], self._probs[i]

    def entropy(self) -> float:
        p = np.asarray(self._probs)
        return float(-(p * np.log(np.clip(p, 1e-300, 1.0))).sum())

    @classmethod
    def one_hot(cls, token: int) -> SparseDist:
        return cls((int(token),), (U16_MAX,))

    @classmethod
    def from_dense(cls, p: np.ndarray, k: int = 8, min_prob: float = 0.0) -> SparseDist:
        """Top-``k`` truncation of a dense distribution, quantised to u16 weights.

        The returned object *is* the distribution the drafter must sample from: its
        probabilities are the canonical ``w / sum(w)`` values, not the original floats.
        """
        p = np.asarray(p, dtype=np.float64)
        k = max(1, min(int(k), p.shape[0]))
        idx = np.argpartition(-p, k - 1)[:k]
        idx = idx[np.argsort(-p[idx], kind="stable")]
        vals = p[idx]
        keep = vals > max(min_prob, 0.0)
        if not keep.any():
            keep[0] = True
        idx, vals = idx[keep], vals[keep]
        return cls.from_pairs(idx.tolist(), vals.tolist())

    @classmethod
    def from_pairs(cls, tokens: list[int], probs: list[float]) -> SparseDist:
        """Quantise arbitrary positive masses to integer weights (largest gets 65535)."""
        if not tokens:
            raise ValueError("empty distribution")
        arr = np.asarray(probs, dtype=np.float64)
        if np.any(arr < 0) or not np.all(np.isfinite(arr)):
            raise ValueError("probabilities must be finite and non-negative")
        top = float(np.max(arr))
        if top <= 0:
            raise ValueError("all probabilities are zero")
        scaled = np.floor(arr / top * U16_MAX + 0.5).astype(np.int64)
        pairs = [(int(t), int(w)) for t, w in zip(tokens, scaled, strict=True) if w >= 1]
        # merge duplicate tokens defensively
        merged: dict[int, int] = {}
        for t, w in pairs:
            merged[t] = min(U16_MAX, merged.get(t, 0) + w)
        toks = tuple(merged.keys())
        return cls(toks, tuple(merged[t] for t in toks))


def mixture(dists: list[SparseDist], weights: list[float]) -> SparseDist:
    """Mixture of sparse distributions; still a valid distribution to sample drafts from."""
    if len(dists) != len(weights) or not dists:
        raise ValueError("need one weight per distribution")
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    acc: dict[int, float] = {}
    for d, wi in zip(dists, w, strict=True):
        for t, p in zip(d.tokens, d.probs, strict=True):
            acc[t] = acc.get(t, 0.0) + wi * p
    toks = sorted(acc, key=lambda t: -acc[t])
    return SparseDist.from_pairs(toks, [acc[t] for t in toks])


def sample_dense(p: np.ndarray, rng: np.random.Generator) -> int:
    """Inverse-CDF sampling from a dense distribution (float64, deterministic given rng)."""
    cdf = np.cumsum(p)
    u = rng.random() * cdf[-1]
    i = int(np.searchsorted(cdf, u, side="right"))
    return min(i, p.shape[0] - 1)
