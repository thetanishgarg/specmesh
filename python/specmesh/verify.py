"""Lossless verification of draft trees (algorithm A1).

Greedy mode accepts the longest root-to-node path whose every token equals the target's
arg max at that position, then appends the target's own next token. The output is the
same token sequence plain greedy decoding produces.

Sampled mode runs multi-step speculative sampling (SpecInfer-style recursive rejection
sampling) over the tree. At a node with target distribution ``p`` and child draws
``x_1, ..., x_m`` that are i.i.d. from the node's draft distribution ``q``:

    r <- p
    for each draw x_i (in a uniformly random order of the multiset):
        accept x_i with probability min(1, r(x_i) / q(x_i))  -> descend into x_i
        otherwise r <- max(0, r - q) / (1 - sum_x min(r(x), q(x)))
    if every draw was rejected, sample the next token from r

The proof needs ``q`` to be the distribution the drafts really were drawn from, which the
server cannot check. A client that lies about ``q`` can bias *its own* output within the
support of ``p``. :func:`verify_coupled` has no such assumption: the server samples each
token from ``p`` itself and uses the tree only to know which positions it already scored.
It accepts somewhat fewer drafts, is exact for any client, and with one random number per
token its output for a given seed does not depend on the drafts at all.

Each step of the rejection sampler is ordinary speculative sampling with target ``r`` and
proposal ``q`` (Leviathan et al., 2023, Lemma 1), so the emitted token is
distributed exactly as ``p``. Shuffling the collapsed multiset restores the exchangeable order
of the original i.i.d. draws.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .sampling import sample_dense
from .tree import DraftTree


@dataclass
class VerifyResult:
    accepted: list[int]
    """Indices of accepted tree nodes, root to deepest."""
    tokens: list[int]
    """Tokens to append: accepted draft tokens followed by one target token."""
    final_from: int
    """Node whose target distribution produced the last token (-1 = root)."""
    bonus: bool
    """True when the last token was a bonus token after an accepted leaf."""
    tried: list[tuple[int, bool]] = field(default_factory=list)
    """(node, accepted) for every draft the verifier actually tested."""

    @property
    def num_accepted(self) -> int:
        return len(self.accepted)


def verify_greedy(tree: DraftTree, root_argmax: int, node_argmax: np.ndarray) -> VerifyResult:
    """Greedy verification. ``node_argmax[i]`` is the target arg max after node ``i``."""
    cmap = tree.children_map()
    cur = -1
    target = int(root_argmax)
    accepted: list[int] = []
    tried: list[tuple[int, bool]] = []
    while True:
        match = -1
        for c in cmap.get(cur, []):
            ok = tree.nodes[c].token == target
            tried.append((c, ok))
            if ok and match < 0:
                match = c
        if match < 0:
            tokens = [tree.nodes[i].token for i in accepted] + [target]
            return VerifyResult(accepted, tokens, cur, bonus=not cmap.get(cur), tried=tried)
        accepted.append(match)
        cur = match
        target = int(node_argmax[cur])


NodeDists = np.ndarray | Callable[[int], np.ndarray]
"""Target distribution after each node: an ``[n, V]`` array, or a function of the node index
(so that a server only processes the logits of nodes the verifier actually reaches)."""


def _at(node_p: NodeDists, i: int) -> np.ndarray:
    return np.asarray(node_p(i) if callable(node_p) else node_p[i], dtype=np.float64)


def verify_coupled(
    tree: DraftTree, root_p: np.ndarray, node_p: NodeDists, rng: np.random.Generator
) -> VerifyResult:
    """Sampled verification that trusts nothing the client says.

    Draws every token from the target with exactly one ``rng`` call per emitted token, and
    follows the tree while the drawn token happens to have been drafted. The output is the
    same as plain sampling with the same generator, whatever the tree.
    """
    cmap = tree.children_map()
    cur = -1
    p = np.asarray(root_p, dtype=np.float64)
    accepted: list[int] = []
    tokens: list[int] = []
    tried: list[tuple[int, bool]] = []
    while True:
        tok = sample_dense(p, rng)
        tokens.append(tok)
        kids = cmap.get(cur, [])
        match = -1
        for c in kids:
            ok = tree.nodes[c].token == tok
            tried.append((c, ok))
            if ok:
                match = c
        if match < 0:
            return VerifyResult(accepted, tokens, cur, bonus=not kids, tried=tried)
        accepted.append(match)
        cur = match
        p = _at(node_p, cur)


def verify_sampled(
    tree: DraftTree,
    root_p: np.ndarray,
    node_p: NodeDists,
    rng: np.random.Generator,
) -> VerifyResult:
    """Sampled verification. ``node_p`` gives the processed target distribution after a node."""
    cmap = tree.children_map()
    cur = -1
    p = np.asarray(root_p, dtype=np.float64)
    accepted: list[int] = []
    tried: list[tuple[int, bool]] = []
    while True:
        kids = cmap.get(cur, [])
        if not kids:
            tok = sample_dense(p, rng)
            tokens = [tree.nodes[i].token for i in accepted] + [tok]
            return VerifyResult(accepted, tokens, cur, bonus=True, tried=tried)
        q = tree.child_q(cur)
        if q is None:
            raise ValueError(f"node {cur} has children but no draft distribution")
        trials = [c for c in kids for _ in range(tree.nodes[c].multiplicity)]
        order = rng.permutation(len(trials))
        r = p.copy()
        q_tok = np.asarray(q.tokens, dtype=np.int64)
        q_prob = np.asarray(q.probs, dtype=np.float64)
        chosen = -1
        for k in order:
            c = trials[int(k)]
            x = tree.nodes[c].token
            qx = q.prob(x)
            if qx <= 0.0:
                raise ValueError(f"draft token {x} has zero draft probability")
            a = min(1.0, r[x] / qx)
            if rng.random() < a:
                chosen = c
                tried.append((c, True))
                break
            tried.append((c, False))
            overlap = np.minimum(r[q_tok], q_prob)
            norm = 1.0 - float(overlap.sum())
            if norm > 1e-15:
                r[q_tok] = r[q_tok] - overlap
                r = np.maximum(r, 0.0) / norm
        if chosen < 0:
            tok = sample_dense(r, rng)
            tokens = [tree.nodes[i].token for i in accepted] + [tok]
            return VerifyResult(accepted, tokens, cur, bonus=False, tried=tried)
        accepted.append(chosen)
        cur = chosen
        p = _at(node_p, cur)
