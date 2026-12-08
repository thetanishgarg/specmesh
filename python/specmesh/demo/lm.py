"""Word-level n-gram target and drafter for demos (see the package docstring)."""

from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy as np

from ..backends.toy import ToyBackend
from ..drafters.base import Drafter
from ..sampling import SamplingParams, SparseDist

_TOKEN = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[0-9]+|[^\sA-Za-z0-9]")
_NO_SPACE_BEFORE = {".", ",", ":", ";", "!", "?", ")", "'s"}


@lru_cache(maxsize=1)
def load_corpus() -> str:
    return resources.files("specmesh.demo").joinpath("corpus.txt").read_text(encoding="utf-8")


class DemoTokenizer:
    """Words and punctuation of the corpus; token 0 is ``<eos>``, 1 is ``<unk>``."""

    def __init__(self, corpus: str | None = None) -> None:
        corpus = load_corpus() if corpus is None else corpus
        words = sorted(set(_TOKEN.findall(corpus)))
        self.words = ["<eos>", "<unk>", "\n", *words]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.vocab_size = len(self.words)
        self.eos_token_ids: tuple[int, ...] = (0,)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for para in text.split("\n\n"):
            if out:
                out.append(2)
            out.extend(self.index.get(w, 1) for w in _TOKEN.findall(para))
        return out

    def pieces(self, tokens: Sequence[int]) -> list[str]:
        """The text of each token as it appears in the decoded string (leading space kept)."""
        parts: list[str] = []
        prev = ""
        for t in tokens:
            if not 1 < t < self.vocab_size:
                parts.append("")
                continue
            w = self.words[t]
            if w == "\n":
                piece = "\n\n"
            elif not prev or prev == "\n\n" or w in _NO_SPACE_BEFORE:
                piece = w
            else:
                piece = " " + w
            parts.append(piece)
            prev = piece
        return parts

    def decode(self, tokens: Sequence[int]) -> str:
        return "".join(self.pieces(tokens))

    def chat(self, messages: list[dict[str, Any]]) -> list[int]:
        toks = self.encode(" ".join(str(m.get("content", "")) for m in messages))
        return toks or [2]

    @property
    def fingerprint(self) -> str:
        digest = hashlib.sha256("\x00".join(self.words).encode()).hexdigest()[:32]
        return "demo-" + digest


class NGramLM:
    """Interpolated n-gram model with dense log-probability output."""

    def __init__(
        self, tokens: Sequence[int], vocab_size: int, order: int, weights: Sequence[float]
    ) -> None:
        if len(weights) != order:
            raise ValueError("one interpolation weight per order")
        self.order = order
        self.vocab_size = vocab_size
        self.weights = np.asarray(weights, dtype=np.float64) / float(np.sum(weights))
        self.counts: list[dict[tuple[int, ...], dict[int, int]]] = [
            defaultdict(lambda: defaultdict(int)) for _ in range(order)
        ]
        toks = list(tokens)
        for i, t in enumerate(toks):
            for n in range(order):  # n = context length
                if i - n < 0:
                    break
                self.counts[n][tuple(toks[i - n : i])][t] += 1
        uni = np.full(vocab_size, 0.1)
        for t, c in self.counts[0][()].items():
            uni[t] += c
        self._uni = uni / uni.sum()
        self._cache: dict[tuple[int, ...], np.ndarray] = {}

    def probs(self, context: Sequence[int]) -> np.ndarray:
        key = tuple(int(t) for t in context[-(self.order - 1) :]) if self.order > 1 else ()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = self.weights[0] * self._uni
        missing = self.weights[0]
        total_w = self.weights[0]
        for n in range(1, self.order):
            if len(key) < n:
                missing += self.weights[n]
                continue
            nxt = self.counts[n].get(key[len(key) - n :])
            if not nxt:
                missing += self.weights[n]
                continue
            total = float(sum(nxt.values()))
            idx = np.fromiter(nxt.keys(), dtype=np.int64)
            val = np.fromiter(nxt.values(), dtype=np.float64) / total
            np.add.at(p, idx, self.weights[n] * val)
            total_w += self.weights[n]
        # orders with no data hand their weight to the ones that had some
        p = p / total_w if missing < 1.0 else self._uni.copy()
        if len(self._cache) > 100_000:
            self._cache.clear()
        self._cache[key] = p
        return p

    def logits(self, context: Sequence[int]) -> np.ndarray:
        return np.log(self.probs(context) + 1e-12).astype(np.float32)


def corpus_tokens(tok: DemoTokenizer) -> list[int]:
    """The corpus as token ids (paragraphs separated by the newline token)."""
    out: list[int] = []
    for para in load_corpus().strip().split("\n\n"):
        out.extend(tok.encode(para))
        out.append(2)
    return out


class DemoBackend(ToyBackend):
    """The demo target: a 6-gram model, on the same simulated GPU timing as ``ToyBackend``."""

    def __init__(
        self,
        *,
        step_base_s: float = 0.0,
        step_per_node_s: float = 0.0,
        modelled_time: bool = False,
    ) -> None:
        tok = DemoTokenizer()
        super().__init__(
            step_base_s=step_base_s, step_per_node_s=step_per_node_s, modelled_time=modelled_time
        )
        self.lm = NGramLM(  # type: ignore[assignment]
            corpus_tokens(tok), tok.vocab_size, 6, (0.005, 0.02, 0.05, 0.125, 0.3, 0.5)
        )
        self.vocab_size = tok.vocab_size
        self.eos_token_ids = (0,)
        self.model_id = "specmesh-demo-6gram"


class DemoDrafter(Drafter):
    """The demo drafter: a trigram model of the same text, with optional device latency."""

    name = "demo-trigram"
    drafter_id = 1

    def __init__(self, eval_latency_s: float = 0.0, top_k: int = 8) -> None:
        super().__init__()
        tok = DemoTokenizer()
        self.lm = NGramLM(corpus_tokens(tok), tok.vocab_size, 3, (0.05, 0.35, 0.6))
        self.eval_latency_s = eval_latency_s
        self.top_k = top_k
        self._dist_cache: dict[tuple, SparseDist] = {}

    def logits(self, context: Sequence[int]) -> np.ndarray:
        return self.lm.logits(context)

    def dist(self, context: Sequence[int], params: SamplingParams) -> SparseDist:
        if self.eval_latency_s > 0:
            time.sleep(self.eval_latency_s)
        key = (
            tuple(int(t) for t in context[-2:]),
            params.greedy,
            params.temperature,
            params.top_k,
            params.top_p,
        )
        d = self._dist_cache.get(key)
        if d is None:
            d = super().dist(context, params)
            self._dist_cache[key] = d
        else:
            self.evals += 1
        return d
