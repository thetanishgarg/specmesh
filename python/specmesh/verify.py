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

Each step is ordinary speculative sampling with target ``r`` and proposal ``q`` (Leviathan
et al., 2023, Lemma 1), so the emitted token is distributed exactly as ``p``. Shuffling the
collapsed multiset restores the exchangeable order of the original i.i.d. draws.

The rule above is exact only if each draw really came from the ``q`` the client sent. The
server cannot check that, and a client that lies about ``q`` can steer the output: claiming
``q(x) = 1/65536`` for a rare token ``x`` makes it accepted whenever ``r(x) >= 1/65536``.
So by default (``trust_q=False``) each drafted token is treated as a point mass: try ``x_i``
with probability ``r(x_i)``; on rejection set ``r(x_i) = 0`` and renormalize. Because the
server's random numbers are private, every draft is fixed before they are drawn, and each
step is speculative sampling with a one-hot proposal, so the output is distributed exactly
as ``p`` whatever the client sends. Acceptance is ``r(x)`` instead of ``min(1, r(x)/q(x))``,
which is lower for honest clients; pass ``trust_q=True`` only when every client is trusted.
"""

from __future__ import annotations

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


def verify_sampled(
    tree: DraftTree,
    root_p: np.ndarray,
    node_p: np.ndarray,
    rng: np.random.Generator,
    *,
    trust_q: bool = False,
) -> VerifyResult:
    """Sampled verification. ``node_p[i]`` is the processed target distribution after node i.

    With ``trust_q=False`` (the default) the client's draft distributions are ignored and
    each drafted token is verified as a point mass, which keeps the output exact even if the
    client lies about ``q``. ``trust_q=True`` uses the client's ``q`` for higher acceptance.
    """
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
        trials = [c for c in kids for _ in range(tree.nodes[c].multiplicity)]
        order = rng.permutation(len(trials))
        r = p.copy()
        chosen = -1
        q = tree.child_q(cur) if trust_q else None
        if trust_q and q is None:
            raise ValueError(f"node {cur} has children but no draft distribution")
        if q is not None:
            q_tok = np.asarray(q.tokens, dtype=np.int64)
            q_prob = np.asarray(q.probs, dtype=np.float64)
        for k in order:
            c = trials[int(k)]
            x = tree.nodes[c].token
            if q is None:
                # one-hot proposal: exact for any token fixed before the server's coin flip
                if rng.random() < r[x]:
                    chosen = c
                    tried.append((c, True))
                    break
                tried.append((c, False))
                norm = 1.0 - float(r[x])
                if norm > 1e-15:
                    r[x] = 0.0
                    r = r / norm
                continue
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
        p = np.asarray(node_p[cur], dtype=np.float64)
