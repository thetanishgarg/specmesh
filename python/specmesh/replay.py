"""Analysis tools from the preprint (Garg and Soni, "When Acceptance Varies").

* the landmark formula, the best fixed draft length (Lambert W) and the harmonic-mean
  bound for persistent acceptance;
* the **exact replay estimator** (preprint, Lemma 3): replaying acceptance along text
  sampled from the target, accepting position t with probability
  ``a_t = min(1, q_t(x_t) / p_t(x_t))``, has the same law as speculative decoding for every
  draft length and stopping rule. One continuation and one pass of each model therefore
  evaluate every policy;
* exact greedy replay of **static rank trees** (a node is drafted when the drafter ranks its
  token within the level's width), which needs nothing beyond the same single pass.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


# ============================================================================ formulas
def landmark_tokens(alpha: float, gamma: int) -> float:
    """Leviathan et al.'s E[N] = (1 - alpha^(gamma+1)) / (1 - alpha)."""
    if alpha >= 1.0:
        return gamma + 1.0
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def landmark_speedup(alpha: float, gamma: int, c: float, v: float = 1.0) -> float:
    cost = 1.0 if gamma == 0 else gamma * c + v
    return landmark_tokens(alpha, gamma) / cost


def lambert_w_minus1(z: float) -> float:
    """Lower real branch W_{-1}(z) for z in [-1/e, 0), by Halley iteration."""
    if not (-1.0 / np.e <= z < 0.0):
        raise ValueError("W_-1 is real only on [-1/e, 0)")
    if z == -1.0 / np.e:
        return -1.0
    # initial guess from the branch-point / asymptotic series
    if z < -0.25:
        p = -np.sqrt(2.0 * (np.e * z + 1.0))
        w = -1.0 + p - p * p / 3.0 + 11.0 / 72.0 * p**3
    else:
        l1 = np.log(-z)
        l2 = np.log(-l1)
        w = l1 - l2 + l2 / l1
    for _ in range(100):
        ew = np.exp(w)
        f = w * ew - z
        wp1 = w + 1.0
        if wp1 == 0.0:
            break
        dw = f / (ew * wp1 - (w + 2.0) * f / (2.0 * wp1))
        w -= dw
        if abs(dw) < 1e-15 * (1 + abs(w)):
            break
    return float(w)


def gamma_star(alpha: float, c: float) -> float:
    """Real maximiser of the landmark speedup (preprint, Proposition 1(b)); 0 if alpha <= c."""
    if alpha <= c:
        return 0.0
    L = -np.log(alpha)
    z = -np.exp(-1.0 - L * (1.0 / c - 1.0))
    y = -c * lambert_w_minus1(z)
    return float((y - L - c) / (L * c))


def best_fixed_gamma(alpha: float, c: float, v: float = 1.0, gmax: int = 64) -> tuple[int, float]:
    best = max(range(gmax + 1), key=lambda g: landmark_speedup(alpha, g, c, v))
    return best, landmark_speedup(alpha, best, c, v)


def harmonic_tokens(alphas: Sequence[float], weights: Sequence[float], gamma: int) -> float:
    """Long-run tokens per round under persistent acceptance (preprint, Proposition 3)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    g = np.array([landmark_tokens(a, gamma) for a in alphas])
    return float(1.0 / np.sum(w / g))


# ============================================================================ acceptance traces
def acceptance_sampled(p_tok: np.ndarray, q_tok: np.ndarray) -> np.ndarray:
    """a_t = min(1, q_t(x_t) / p_t(x_t)) along text sampled from the target."""
    p = np.asarray(p_tok, dtype=np.float64)
    q = np.asarray(q_tok, dtype=np.float64)
    return np.minimum(1.0, q / np.maximum(p, 1e-300))


def acceptance_greedy(text: np.ndarray, draft_argmax: np.ndarray) -> np.ndarray:
    """Under greedy decoding a draft is accepted iff it equals the target's own token."""
    return (np.asarray(text) == np.asarray(draft_argmax)).astype(np.float64)


# ============================================================================ replay
StopRule = Callable[[int, int], bool]
"""stop(t, k): called before drafting the k-th token (k >= 1) of a round starting at t."""


def replay(
    a: np.ndarray,
    gamma: int | StopRule,
    rng: np.random.Generator,
    *,
    replays: int = 20,
    c: float = 0.0,
    v: float = 1.0,
) -> tuple[float, float]:
    """Exact replay along one passage. Returns (tokens per round, tokens per unit time).

    Only complete rounds are counted (a round that would run past the end is discarded),
    as in the preprint's Algorithm 1. ``gamma`` is a fixed draft length or a stop rule.
    Cost per round is ``1`` without drafts and ``k*c + v`` with k drafts.
    """
    a = np.asarray(a, dtype=np.float64)
    L = len(a)
    tot_n = 0
    tot_r = 0
    tot_cost = 0.0
    fixed = isinstance(gamma, int)
    for _ in range(replays):
        u = rng.random(L)
        acc = u < a
        t = 0
        while True:
            if fixed:
                g = int(gamma)  # type: ignore[arg-type]
                if t + g >= L:
                    break
                k = 0
                while k < g and acc[t + k]:
                    k += 1
                drafted = g
            else:
                k = 0
                drafted = 0
                stop: StopRule = gamma  # type: ignore[assignment]
                incomplete = False
                while True:
                    if stop(t, drafted + 1):
                        break
                    if t + drafted >= L - 1:
                        incomplete = True
                        break
                    drafted += 1
                    if not acc[t + drafted - 1]:
                        break
                    k += 1
                if incomplete or t + drafted >= L:
                    break
            tot_n += k + 1
            tot_r += 1
            tot_cost += 1.0 if drafted == 0 else drafted * c + v
            t += k + 1
    if tot_r == 0:
        return float("nan"), float("nan")
    return tot_n / tot_r, tot_n / tot_cost if tot_cost > 0 else float("nan")


def threshold_stop(a_hat: np.ndarray, lam_c: float) -> StopRule:
    """The calibrated threshold rule: draft token k while prod_{i<k} a_hat[t+i] >= lambda*c."""
    a_hat = np.asarray(a_hat, dtype=np.float64)

    def stop(t: int, k: int) -> bool:
        idx = t + k - 1
        if idx >= len(a_hat):
            return True
        prod = float(np.prod(a_hat[t : t + k]))
        return prod < lam_c

    return stop


def replay_static_tree_greedy(ranks: np.ndarray, widths: Sequence[int]) -> float:
    """Exact greedy tokens per round for a static rank tree.

    ``ranks[t]`` is the drafter's rank of the target token at position t (0 = its top
    choice) along the target's greedy text. A round starting at t accepts depth d when the
    tokens at t..t+d-1 all rank within ``widths[0..d-1]``.
    """
    ranks = np.asarray(ranks)
    L = len(ranks)
    D = len(widths)
    t = 0
    n = 0
    rounds = 0
    while t + D < L:
        k = 0
        while k < D and ranks[t + k] < widths[k]:
            k += 1
        n += k + 1
        rounds += 1
        t += k + 1
    return n / rounds if rounds else float("nan")


def landmark_error(
    passages: Sequence[np.ndarray], gamma: int, rng: np.random.Generator, replays: int = 20
) -> float:
    """Landmark formula at pooled mean acceptance over replayed tokens per round, minus one."""
    pooled = float(np.concatenate([np.asarray(p) for p in passages]).mean())
    num = 0.0
    den = 0
    for p in passages:
        tpr, _ = replay(p, gamma, rng, replays=replays)
        if np.isfinite(tpr):
            num += tpr
            den += 1
    return landmark_tokens(pooled, gamma) / (num / den) - 1.0


def bootstrap_ci(
    values: np.ndarray, rng: np.random.Generator, resamples: int = 2000, level: float = 0.95
) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(v), size=(resamples, len(v)))
    means = v[idx].mean(axis=1)
    lo = (1 - level) / 2
    return float(np.quantile(means, lo)), float(np.quantile(means, 1 - lo))


def lag_autocorr(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= lag + 1:
        return float("nan")
    a, b = x[:-lag] - x.mean(), x[lag:] - x.mean()
    den = float(np.sum((x - x.mean()) ** 2))
    return float(np.sum(a * b) / den) if den > 0 else float("nan")
