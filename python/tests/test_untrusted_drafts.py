"""Sampled verification must stay exact when a client lies about its draft distribution.

The server cannot check that a drafted token was really drawn from the ``q`` the client sent.
Before this test existed, a client that proposed a rare token and claimed ``q(x) = 1/65536``
got it accepted on every round. By default the server now verifies each drafted token as a
point mass, which is exact whatever the client sends.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chisquare

from specmesh.sampling import SparseDist, sample_dense
from specmesh.tree import DraftTree
from specmesh.verify import verify_sampled

P0 = np.array([0.97, 0.01, 0.01, 0.005, 0.003, 0.002])
V = len(P0)
# a fake draft distribution that claims the rare token 5 was drawn with probability 1/65536
FAKE_Q = SparseDist(tokens=(5, 0), weights=(1, 65535))


def _dishonest_chain(depth: int) -> DraftTree:
    tree = DraftTree()
    parent = -1
    for _ in range(depth):
        tree.set_child_q(parent, FAKE_Q)
        parent = tree.add(parent, 5, multiplicity=2)
    return tree


def test_dishonest_q_cannot_force_rare_token() -> None:
    rng = np.random.default_rng(0)
    n = 20_000
    hits = 0
    for _ in range(n):
        res = verify_sampled(_dishonest_chain(1), P0, np.tile(P0, (1, 1)), rng)
        hits += res.tokens[0] == 5
    # under the target, token 5 has probability 0.002 (about 40 of 20,000)
    assert hits / n < 0.01, f"rare token emitted {hits / n:.1%} of the time"


def test_dishonest_chain_keeps_exact_two_token_distribution() -> None:
    rng = np.random.default_rng(1)
    # second-position target depends on the first token
    p1 = np.stack([np.roll(P0, i) for i in range(V)])
    n = 60_000
    counts = np.zeros((V, V))
    for _ in range(n):
        tree = _dishonest_chain(2)
        node_p = np.stack([p1[5], p1[5]])  # node 0 = token 5 after root; node 1 = 5 after 5
        res = verify_sampled(tree, P0, node_p, rng)
        toks = list(res.tokens)
        if len(toks) == 1:
            toks.append(sample_dense(p1[toks[0]], rng))
        counts[toks[0], toks[1]] += 1
    expected = (P0[:, None] * p1) * n
    mask = expected > 5  # chi-square needs non-tiny expected counts
    obs, exp = counts[mask], expected[mask]
    stat = chisquare(obs, exp * obs.sum() / exp.sum())
    assert stat.pvalue > 1e-4, stat


def test_server_does_not_trust_client_draft_probs_by_default() -> None:
    from specmesh.server.app import ServerConfig
    from specmesh.server.engine import Engine

    assert ServerConfig().trust_client_draft_probs is False
    assert Engine.__init__.__kwdefaults__["trust_client_draft_probs"] is False
