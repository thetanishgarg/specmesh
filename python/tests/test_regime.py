"""The two-regime model reproduces the preprint's Table 2, and the online filter tracks regimes."""

from __future__ import annotations

import numpy as np
import pytest

from specmesh.algorithms.regime import (
    RegimeBelief,
    model_c_best_fixed,
    model_c_optimum,
    model_c_threshold_rule,
    model_c_throughput,
    solve_hidden,
)

ALPHAS = (0.95, 0.40)

# (c, s, best fixed speedup, gamma, threshold speedup, (gE, gH), optimum, (gE, gH), hard starts %)
TABLE2 = [
    (0.05, 0.01, 2.027, 5, 2.273, (35, 2), 2.323, (19, 2), 76),
    (0.05, 0.05, 2.046, 5, 2.257, (22, 2), 2.289, (14, 2), 75),
    (0.05, 0.20, 2.119, 5, 2.226, (10, 3), 2.231, (9, 3), 69),
    (0.05, 0.50, 2.229, 5, 2.249, (6, 4), 2.249, (6, 4), 50),
    (0.20, 0.01, 1.442, 2, 1.609, (18, 1), 1.653, (9, 1), 64),
    (0.20, 0.50, 1.524, 3, 1.580, (3, 1), 1.580, (3, 1), 50),
]


@pytest.mark.parametrize("c,s,fixed,g,thr,gthr,opt,gopt,hard", TABLE2)
def test_reproduces_preprint_table2(c, s, fixed, g, thr, gthr, opt, gopt, hard) -> None:
    bf = model_c_best_fixed(ALPHAS, s, c)
    assert bf.gammas == (g, g)
    assert bf.throughput == pytest.approx(fixed, abs=5e-4)
    assert round(100 * bf.hard_start_share) == hard
    tr = model_c_threshold_rule(ALPHAS, s, c)
    assert tr.throughput == pytest.approx(thr, abs=5e-4)
    assert tr.gammas == gthr
    op = model_c_optimum(ALPHAS, s, c)
    assert op.throughput == pytest.approx(opt, abs=5e-4)
    assert op.gammas == gopt


def test_independent_regimes_make_landmark_formula_exact() -> None:
    # s = 0.5: regime is redrawn every token, so acceptance is effectively constant 0.675
    a = 0.675
    for g in range(1, 8):
        r = model_c_throughput(ALPHAS, 0.5, (g, g), 0.05)
        landmark = (1 - a ** (g + 1)) / (1 - a) / (g * 0.05 + 1)
        assert r.throughput == pytest.approx(landmark, rel=1e-12)


def test_hidden_regime_optimum_beats_threshold_rule() -> None:
    sol = solve_hidden(ALPHAS, 0.01, 0.05, grid_points=161, gmax=40)
    # preprint: belief-state optimum beats the rule by about 3.2% at s=0.01, c=0.05
    assert 0.015 < sol.gain < 0.05
    # the optimum drafts less than the rule when it is confident text is easy
    hi = sol.grid > 0.9
    assert sol.policy[hi].mean() < sol.threshold_policy[hi].mean()


def test_filter_tracks_switching_regimes() -> None:
    rng = np.random.default_rng(0)
    f = RegimeBelief()
    regime = 0
    hits, ae, ah = [], [], []
    for t in range(40_000):
        if rng.random() < 0.01:
            regime ^= 1
        acc = rng.random() < (0.95 if regime == 0 else 0.4)
        guess = 0 if f.belief > 0.5 else 1
        if t > 2000:
            hits.append(guess == regime)
            ae.append(f.a_easy)
            ah.append(f.a_hard)
        f.observe(acc)
    assert np.mean(hits) > 0.85
    assert np.mean(ae) == pytest.approx(0.95, abs=0.05)
    assert np.mean(ah) == pytest.approx(0.40, abs=0.05)
