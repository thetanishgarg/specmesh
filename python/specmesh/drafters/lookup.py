"""Prompt and session lookup drafting.

When output copies input (code edits, RAG answers, quoting), the continuation of the
longest earlier occurrence of the current suffix is an excellent draft. This drafter keeps
an index from n-grams to the positions that followed them, over the prompt and everything
committed so far, and proposes the continuation of the longest matching n-gram (most
recent occurrence first). Its proposals are one-hot distributions, which are valid draft
distributions in both greedy and sampled mode.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from ..sampling import SparseDist
from .base import SparseDrafter


class LookupDrafter(SparseDrafter):
    name = "lookup"
    # one-hot proposals carry no confidence signal: start at ~50% and learn from verdicts
    calibration_prior = (0.0, 0.0, 0.0, 0.0, 0.0)

    def __init__(self, max_ngram: int = 4, min_ngram: int = 1, drafter_id: int = 2) -> None:
        super().__init__()
        if not 1 <= min_ngram <= max_ngram:
            raise ValueError("need 1 <= min_ngram <= max_ngram")
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self.drafter_id = drafter_id
        self.tokens: list[int] = []
        # n -> ngram tuple -> list of positions right after an occurrence
        self.index: dict[int, dict[tuple[int, ...], list[int]]] = {
            n: defaultdict(list) for n in range(min_ngram, max_ngram + 1)
        }
        self.hits = 0
        self.misses = 0

    def reset(self) -> None:
        self.tokens = []
        for n in self.index:
            self.index[n] = defaultdict(list)

    def observe(self, tokens: Sequence[int]) -> None:
        for t in tokens:
            self.tokens.append(int(t))
            end = len(self.tokens)
            for n in self.index:
                # n-gram ending at end-1 is followed by the token at position `end`
                # (registered when that token arrives); register the n-gram ending at end-2
                if end - 1 >= n:
                    key = tuple(self.tokens[end - 1 - n : end - 1])
                    self.index[n][key].append(end - 1)

    def propose(self, context: Sequence[int]) -> SparseDist | None:
        ctx = list(context)
        # the context usually extends the indexed history with drafted tokens; look up with
        # the context's own suffix, and continuations from the indexed history only
        for n in range(self.max_ngram, self.min_ngram - 1, -1):
            if len(ctx) < n:
                continue
            key = tuple(ctx[-n:])
            positions = self.index[n].get(key)
            if not positions:
                continue
            for pos in reversed(positions):
                if pos < len(self.tokens):
                    self.hits += 1
                    return SparseDist.one_hot(self.tokens[pos])
        self.misses += 1
        return None

    def continuation(self, context: Sequence[int], max_len: int) -> list[int]:
        """Greedy multi-token continuation (for drafting long copied spans quickly)."""
        out: list[int] = []
        ctx = list(context)
        for _ in range(max_len):
            d = self.propose(ctx)
            if d is None:
                break
            tok = d.tokens[0]
            out.append(tok)
            ctx.append(tok)
        return out
