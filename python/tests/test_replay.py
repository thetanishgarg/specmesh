"""Exact replay estimator and closed forms from the preprint."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import lambertw

from specmesh import replay as R
from specmesh.sampling import SparseDist, sample_dense
from specmesh.tree import DraftTree
from specmesh.verify import verify_sampled


def test_lambert_w_matches_scipy() -> None:
    for z in np.linspace(-1 / np.e + 1e-4, -1e-6, 200):
        assert R.lambert_w_minus1(float(z)) == pytest.approx(lambertw(z, -1).real, rel=1e-9)
    # near the branch point check the defining equation instead (SciPy loses precision there)
    for z in (-1 / np.e + 1e-9, -1 / np.e + 1e-7):
        w = R.lambert_w_minus1(z)
        assert w < -1 and w * np.exp(w) == pytest.approx(z, abs=1e-15)


def test_gamma_star_worked_example() -> None:
    # preprint: alpha = 0.8, c = 0.05 gives gamma* = 7.86 and best integer 8
    assert R.gamma_star(0.8, 0.05) == pytest.approx(7.86, abs=0.01)
    g, s = R.best_fixed_gamma(0.8, 0.05)
    assert g == 8 and s == pytest.approx(3.092, abs=1e-3)
    assert R.gamma_star(0.3, 0.5) == 0.0


def test_harmonic_example() -> None:
    # preprint, Section 4.2: half easy (0.95), half hard (0.40), gamma = 5
    assert R.harmonic_tokens([0.95, 0.40], [0.5, 0.5], 5) == pytest.approx(2.53, abs=0.01)
    assert R.landmark_tokens(0.675, 5) == pytest.approx(2.79, abs=0.01)


class ToyLM:
    """Context-dependent toy target and draft over a small vocabulary."""

    def __init__(self, V: int = 6, seed: int = 0) -> None:
        self.V = V
        self.seed = seed

    def _dist(self, ctx: tuple[int, ...], which: int) -> np.ndarray:
        h = hash((self.seed, which, ctx[-2:])) & 0xFFFFFFFF
        rng = np.random.default_rng(h)
        x = rng.gamma(0.6, size=self.V)
        return x / x.sum()

    def p(self, ctx):  # target
        return self._dist(tuple(ctx), 0)

    def q(self, ctx):  # draft: mixture with target, so acceptance is high but imperfect
        return 0.6 * self.p(ctx) + 0.4 * self._dist(tuple(ctx), 1)


def _speculative_tokens_per_round(lm: ToyLM, gamma: int, rng, rounds: int) -> float:
    ctx = [0]
    n = 0
    for _ in range(rounds):
        tree = DraftTree()
        parent = -1
        cur = list(ctx)
        node_p = []
        for _ in range(gamma):
            q = SparseDist.from_pairs(list(range(lm.V)), list(lm.q(cur)))
            tree.set_child_q(parent, q)
            x = q.sample(rng)
            parent = tree.add(parent, x)
            cur = [*cur, x]
            node_p.append(lm.p(cur))
        res = verify_sampled(tree, lm.p(ctx), np.array(node_p), rng, trust_q=True)
        ctx += res.tokens
        n += len(res.tokens)
    return n / rounds


def _replay_tokens_per_round(lm: ToyLM, gamma: int, rng, length: int) -> float:
    ctx = [0]
    a = []
    for _ in range(length):
        p = lm.p(ctx)
        x = sample_dense(p, rng)
        qd = SparseDist.from_pairs(list(range(lm.V)), list(lm.q(ctx))).dense(lm.V)
        a.append(min(1.0, qd[x] / p[x]))
        ctx.append(x)
    tpr, _ = R.replay(np.array(a), gamma, rng, replays=30)
    return tpr


@pytest.mark.parametrize("gamma", [2, 4])
def test_replay_matches_real_speculative_decoding(gamma: int) -> None:
    """Lemma 3: replay on target-written text has the law of speculative decoding."""
    lm = ToyLM()
    rng = np.random.default_rng(gamma)
    real = _speculative_tokens_per_round(lm, gamma, rng, rounds=6000)
    rep = _replay_tokens_per_round(lm, gamma, rng, length=6000)
    assert rep == pytest.approx(real, rel=0.03)


def test_replay_fixed_constant_acceptance_matches_formula() -> None:
    rng = np.random.default_rng(3)
    a = np.full(20000, 0.7)
    tpr, _ = R.replay(a, 5, rng, replays=5)
    assert tpr == pytest.approx(R.landmark_tokens(0.7, 5), rel=0.01)


def test_persistent_acceptance_makes_formula_optimistic() -> None:
    rng = np.random.default_rng(4)
    a = np.empty(50000)
    regime = 0
    for i in range(len(a)):
        if rng.random() < 0.01:
            regime ^= 1
        a[i] = 0.95 if regime == 0 else 0.4
    err = R.landmark_error([a], 5, rng, replays=5)
    assert err > 0.05  # formula too high under persistence (preprint, Proposition 3)


def test_threshold_rule_replay_and_static_tree() -> None:
    rng = np.random.default_rng(5)
    a = np.full(5000, 0.8)
    tpr_fixed, _ = R.replay(a, 3, rng, replays=5)
    tpr_rule, _ = R.replay(a, R.threshold_stop(a, 0.8**3 - 1e-9), rng, replays=5)
    assert tpr_rule == pytest.approx(tpr_fixed, rel=0.03)
    ranks = np.zeros(1000, dtype=int)
    assert R.replay_static_tree_greedy(ranks, [1, 1, 1]) == pytest.approx(4.0)
    ranks[::2] = 1
    # width 2 at depth 1 admits rank-1 tokens, width 1 below does not
    assert R.replay_static_tree_greedy(ranks, [2, 1]) < 3.0


def test_bootstrap_and_autocorr() -> None:
    rng = np.random.default_rng(6)
    lo, hi = R.bootstrap_ci(rng.normal(size=500), rng)
    assert lo < 0 < hi
    x = np.repeat(rng.random(200) < 0.5, 10).astype(float)
    assert R.lag_autocorr(x, 1) > 0.8
