"""Correctness of tree verification (A1): greedy identity and sampled exactness."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chisquare

from specmesh.sampling import SamplingParams, SparseDist, process_logits, sample_dense
from specmesh.tree import DraftTree
from specmesh.verify import verify_greedy, verify_sampled

V = 5


def _rand_dist(rng: np.random.Generator, sharp: float = 1.0) -> np.ndarray:
    x = rng.gamma(sharp, size=V)
    return x / x.sum()


class TwoLevelModel:
    """Target and draft over contexts of length 0 and 1 (and 2 for bonus tokens)."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.p0 = _rand_dist(rng)
        self.p1 = np.stack([_rand_dist(rng) for _ in range(V)])
        self.p2 = np.stack([[_rand_dist(rng) for _ in range(V)] for _ in range(V)])
        self.q0 = SparseDist.from_pairs(list(range(V)), list(_rand_dist(rng, 0.7)))
        self.q1 = [
            SparseDist.from_pairs(list(range(V)), list(_rand_dist(rng, 0.7))) for _ in range(V)
        ]


def _build_sampled_tree(
    m: TwoLevelModel, rng: np.random.Generator, draws0: int, draws1: int
) -> DraftTree:
    tree = DraftTree(root_q=m.q0)
    counts: dict[int, int] = {}
    for _ in range(draws0):
        x = m.q0.sample(rng)
        counts[x] = counts.get(x, 0) + 1
    for x, c in counts.items():
        i = tree.add(-1, x, multiplicity=c)
        if draws1:
            tree.nodes[i].child_q = m.q1[x]
            sub: dict[int, int] = {}
            for _ in range(draws1):
                y = m.q1[x].sample(rng)
                sub[y] = sub.get(y, 0) + 1
            for y, cy in sub.items():
                tree.add(i, y, multiplicity=cy)
    tree.validate(sampled=True)
    return tree


def _node_p(m: TwoLevelModel, tree: DraftTree) -> np.ndarray:
    out = np.zeros((len(tree), V))
    for i in range(len(tree.nodes)):
        toks = tree.path_tokens(i)
        out[i] = m.p1[toks[0]] if len(toks) == 1 else m.p2[toks[0], toks[1]]
    return out


@pytest.mark.parametrize("trust_q", [True, False])
@pytest.mark.parametrize("draws0,draws1,seed", [(1, 0, 1), (3, 0, 2), (2, 2, 3), (4, 3, 4)])
def test_sampled_verification_is_exact_on_two_tokens(
    draws0: int, draws1: int, seed: int, trust_q: bool
) -> None:
    m = TwoLevelModel(seed)
    rng = np.random.default_rng(100 + seed)
    n_trials = 60_000
    counts = np.zeros((V, V))
    for _ in range(n_trials):
        tree = _build_sampled_tree(m, rng, draws0, draws1)
        res = verify_sampled(tree, m.p0, _node_p(m, tree), rng, trust_q=trust_q)
        toks = res.tokens
        if len(toks) == 1:  # continue with plain sampling for the second token
            toks = [toks[0], sample_dense(m.p1[toks[0]], rng)]
        counts[toks[0], toks[1]] += 1
    expected = (m.p0[:, None] * m.p1) * n_trials
    stat = chisquare(counts.ravel(), expected.ravel())
    assert stat.pvalue > 1e-4, (stat, counts, expected)


def test_sampled_rejects_zero_mass_draft() -> None:
    tree = DraftTree(root_q=SparseDist.from_pairs([0], [1.0]))
    tree.add(-1, 1)
    with pytest.raises(ValueError):
        verify_sampled(
            tree, np.full(V, 1 / V), np.zeros((1, V)), np.random.default_rng(0), trust_q=True
        )


def test_identical_draft_always_accepted() -> None:
    """With q == p every draft is accepted, so a chain of length k yields k+1 tokens."""
    rng = np.random.default_rng(7)
    p = np.array([0.5, 0.25, 0.125, 0.125, 0.0])
    q = SparseDist.from_pairs([0, 1, 2, 3], [0.5, 0.25, 0.125, 0.125])
    pc = np.array((*q.probs, 0.0))
    for _ in range(200):
        tree = DraftTree(root_q=q)
        x = q.sample(rng)
        i = tree.add(-1, x)
        tree.nodes[i].child_q = q
        y = q.sample(rng)
        tree.add(i, y)
        res = verify_sampled(tree, pc, np.stack([pc, pc]), rng, trust_q=True)
        assert res.num_accepted == 2
        assert res.bonus
    assert p.sum() == pytest.approx(1.0)


def _greedy_target(seed: int, depth: int):
    rng = np.random.default_rng(seed)
    table: dict[tuple[int, ...], np.ndarray] = {}

    def logits(ctx: tuple[int, ...]) -> np.ndarray:
        if ctx not in table:
            table[ctx] = rng.normal(size=V)
        return table[ctx]

    return logits


def test_greedy_matches_plain_greedy_decoding() -> None:
    rng = np.random.default_rng(11)
    for seed in range(50):
        logits = _greedy_target(seed, 6)
        plain: list[int] = []
        for _ in range(8):
            plain.append(int(np.argmax(logits(tuple(plain)))))
        # random tree with branching 2 and depth 4
        tree = DraftTree()
        frontier = [-1]
        for _ in range(4):
            nxt = []
            for parent in frontier:
                toks = rng.choice(V, size=2, replace=False)
                for t in toks:
                    nxt.append(tree.add(parent, int(t)))
            frontier = nxt
        root_arg = int(np.argmax(logits(())))
        node_arg = np.array(
            [int(np.argmax(logits(tuple(tree.path_tokens(i))))) for i in range(len(tree))]
        )
        res = verify_greedy(tree, root_arg, node_arg)
        assert res.tokens == plain[: len(res.tokens)]
        assert len(res.tokens) == res.num_accepted + 1


def test_greedy_with_one_hot_processing() -> None:
    sp = SamplingParams(temperature=0.0)
    p = process_logits(np.array([0.1, 3.0, 3.0, -1.0]), sp)
    assert p.tolist() == [0.0, 1.0, 0.0, 0.0]  # lowest index wins ties


def test_tree_truncation_keeps_valid_prefix() -> None:
    tree = DraftTree.chain([1, 2, 3, 4])
    t2 = tree.truncated(2)
    assert [n.token for n in t2.nodes] == [1, 2]
    t3 = tree.truncated(10, max_depth=3)
    assert len(t3) == 3


def test_sampled_truncation_is_group_atomic() -> None:
    q = SparseDist.from_pairs([1, 2, 3], [0.5, 0.3, 0.2])
    tree = DraftTree(root_q=q)
    a = tree.add(-1, 1, multiplicity=2)
    tree.add(-1, 2, multiplicity=1)  # root group costs 3 draws
    tree.nodes[a].child_q = q
    tree.add(a, 3, multiplicity=2)  # child group costs 2 draws
    t = tree.truncated(4, sampled=True)
    assert [n.token for n in t.nodes] == [1, 2]
    assert t.nodes[0].child_q is None
    t = tree.truncated(2, sampled=True)
    assert len(t) == 0 and t.root_q is None
    t = tree.truncated(5, sampled=True)
    assert len(t) == 3
