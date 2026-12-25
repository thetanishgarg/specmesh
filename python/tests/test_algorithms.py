"""Tree builder (A2), pipelining guess (A3), policy (A4), bandit (A5), calibrators."""

from __future__ import annotations

import numpy as np
import pytest

from specmesh.algorithms.bandit import ThompsonBandit
from specmesh.algorithms.calibration import IsotonicCalibrator, OnlineLogisticCalibrator
from specmesh.algorithms.policy import PolicyController
from specmesh.algorithms.tree_builder import (
    BuildLimits,
    CostModel,
    ThroughputTracker,
    TreeBuilder,
    guess_assumption,
    guess_outcomes,
)
from specmesh.drafters import LookupDrafter, MixtureDrafter, ToyDrafter, ToyLM, ToySpec
from specmesh.sampling import SamplingParams, process_logits
from specmesh.verify import verify_greedy, verify_sampled

SPEC = ToySpec(vocab_size=256)
GREEDY = SamplingParams(temperature=0.0)
SAMPLED = SamplingParams(temperature=1.0, seed=1)


# trees here are checked for shape, not speed: a generous time budget keeps slow CI
# runners from truncating them
def _run(
    builder: TreeBuilder, params: SamplingParams, lam: float, rounds: int = 60, learn: bool = True
):
    target = ToyLM(SPEC)
    drafter = ToyDrafter(SPEC, noise=1.0)
    cost = CostModel(t_eval=1e-3, t_vnode=1e-4, rtt=0.05)
    ctx = [5, 6, 7]
    rng = np.random.default_rng(0)
    tokens = 0
    sizes = []
    for _ in range(rounds):
        built = builder.build(ctx, drafter, params, lam=lam, belief=0.5, cost=cost)
        tree = built.tree
        tree.validate(sampled=not params.greedy)
        sizes.append(len(tree))
        if params.greedy:
            root = int(np.argmax(target.logits(ctx)))
            node = np.array(
                [int(np.argmax(target.logits(ctx + tree.path_tokens(i)))) for i in range(len(tree))]
            )
            res = verify_greedy(tree, root, node)
        else:
            rp = process_logits(target.logits(ctx), params)
            npd = np.array(
                [
                    process_logits(target.logits(ctx + tree.path_tokens(i)), params)
                    for i in range(len(tree))
                ]
            )
            res = verify_sampled(
                tree,
                rp,
                npd.reshape(len(tree), -1) if len(tree) else np.zeros((0, SPEC.vocab_size)),
                rng,
                trust_q=True,
            )
        if learn:
            per_node, _ = builder.outcomes(built, res.accepted, res.bonus, not params.greedy)
            builder.learn(built, per_node)
        ctx += res.tokens
        tokens += len(res.tokens)
    return tokens / rounds, float(np.mean(sizes))


def test_greedy_builder_accepts_multiple_tokens_per_round() -> None:
    tpr, size = _run(
        TreeBuilder(limits=BuildLimits(max_nodes=48, time_budget=30.0)), GREEDY, lam=20.0
    )
    assert size > 3
    assert tpr > 1.8


def test_sampled_builder_produces_valid_trees_and_gains() -> None:
    # A single 60-round run varies a lot with the builder's random draws (tokens per round
    # from about 1.2 to 2.7 across seeds), so average over fixed seeds to keep this stable.
    runs = [
        _run(
            TreeBuilder(limits=BuildLimits(max_nodes=48, draws=2, time_budget=30.0), seed=seed),
            SAMPLED,
            lam=20.0,
        )
        for seed in range(5)
    ]
    tpr = float(np.mean([r[0] for r in runs]))
    size = float(np.mean([r[1] for r in runs]))
    assert size > 2
    assert tpr > 1.3


def test_high_lambda_means_no_drafting() -> None:
    tpr, size = _run(TreeBuilder(), GREEDY, lam=1e9, rounds=5)
    assert size == 0 and tpr == 1.0


def test_lower_lambda_builds_bigger_trees() -> None:
    _, small = _run(TreeBuilder(), GREEDY, lam=400.0, rounds=20, learn=False)
    _, big = _run(TreeBuilder(), GREEDY, lam=10.0, rounds=20, learn=False)
    assert big > small


def test_limits_respected() -> None:
    lim = BuildLimits(max_nodes=10, max_depth=3)
    b = TreeBuilder(limits=lim)
    built = b.build([1, 2], ToyDrafter(SPEC), GREEDY, lam=1.0, belief=0.5, cost=CostModel())
    assert len(built.tree) <= 10 and built.tree.depth() <= 3
    built = b.build([1, 2], ToyDrafter(SPEC), SAMPLED, lam=1.0, belief=0.5, cost=CostModel())
    assert len(built.tree) <= 10 and built.tree.depth() <= 3
    built.tree.validate(sampled=True)


def test_lookup_drafter_copies_spans() -> None:
    lk = LookupDrafter(max_ngram=3)
    lk.observe([1, 2, 3, 4, 5, 9, 1, 2, 3])
    assert lk.continuation([1, 2, 3], 3) == [4, 5, 9]
    assert lk.propose([77, 78]) is None
    mix = MixtureDrafter([(lk, 0.7), (ToyDrafter(SPEC), 0.3)])
    d = mix.dist([1, 2, 3], SAMPLED)
    assert d.top()[0] == 4


def test_guess_assumption_follows_best_path() -> None:
    b = TreeBuilder()
    drafter = ToyDrafter(SPEC, noise=0.2)
    built = b.build([3, 4], drafter, GREEDY, lam=5.0, belief=0.5, cost=CostModel())
    g = guess_assumption(built, [3, 4], drafter, GREEDY, b.calib, min_prob=0.0)
    outs = guess_outcomes(built, [3, 4], drafter, GREEDY, b.calib, k=3, min_prob=0.0)
    assert len(outs) == 3 and outs[0][1] >= outs[1][1] >= outs[2][1]
    assert len({tuple(t) for t, _ in outs}) == 3
    assert g is not None
    toks, prob = g
    assert 0 < prob <= 1 and len(toks) >= 1


def test_online_calibrator_learns_monotone_map() -> None:
    rng = np.random.default_rng(0)
    cal = OnlineLogisticCalibrator()
    for _ in range(5000):
        q = rng.random()
        cal.update(q, 0.5, 0.5, 1, rng.random() < q**2)
    assert cal.predict(0.9) > cal.predict(0.5) > cal.predict(0.1)
    assert cal.predict(0.9) == pytest.approx(0.81, abs=0.1)


def test_isotonic_calibrator() -> None:
    rng = np.random.default_rng(1)
    x = rng.random(4000)
    y = (rng.random(4000) < x).astype(float)
    iso = IsotonicCalibrator().fit(x, y)
    pred = iso.predict(np.array([0.1, 0.5, 0.9]))
    assert np.all(np.diff(pred) >= 0)
    assert pred[1] == pytest.approx(0.5, abs=0.1)


def test_bandit_finds_best_arm() -> None:
    b = ThompsonBandit(["none", "a", "b"], seed=0)
    means = {"none": 1.0, "a": 3.0, "b": 2.0}
    rng = np.random.default_rng(0)
    for _ in range(600):
        arm = b.choose("ctx")
        b.update("ctx", arm, means[arm] + rng.normal(0, 0.5))
    assert max(b.pulls, key=b.pulls.get) == "a"


def test_policy_aimd_and_water_filling() -> None:
    pc = PolicyController(target_step_s=0.05, budget=100)
    pc.record_step(0.01, 50)
    assert pc.budget > 100
    pc.record_step(0.2, 50)
    assert pc.budget < 100
    for _ in range(10):
        pc.record_round("good", committed=6, verified_nodes=10)
        pc.record_round("bad", committed=1, verified_nodes=20)
        pc.record_round("mid", committed=3, verified_nodes=10)
    caps = pc.allocate(["good", "bad", "mid"])
    assert caps["good"] > caps["mid"] > caps["bad"]
    assert sum(caps.values()) <= pc.budget + 1


def test_policy_fits_step_model() -> None:
    pc = PolicyController()
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(0, 400))
        pc.record_step(0.01 + 2e-4 * n + rng.normal(0, 1e-4), n)
    base, per = pc.step_model()
    assert base == pytest.approx(0.01, rel=0.1)
    assert per == pytest.approx(2e-4, rel=0.1)


def test_throughput_tracker_is_state_dependent() -> None:
    tr = ThroughputTracker(initial=10.0)
    for _ in range(100):
        tr.update(1.0, 50, 1.0)
        tr.update(0.0, 5, 1.0)
    assert tr(1.0) > 40 and tr(0.0) < 10
