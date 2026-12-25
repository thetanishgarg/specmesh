"""Persistent acceptance: the easy/hard regime model of the preprint.

Garg and Soni (preprint, "When Acceptance Varies") show that acceptance in real text
persists across tokens, so rounds start disproportionately in hard text (the inspection
paradox) and the single-threshold drafting rule over-drafts in easy text. This module has

* :class:`RegimeBelief` - an online two-state hidden Markov filter the client runs on
  accept/reject outcomes. Its belief drives the state-dependent threshold in the builder.
* ``model_c_*`` - exact evaluation of the two-regime model with the regime observed at the
  start of each round (preprint, Appendix C): fixed draft lengths, the threshold rule and
  the exact optimum.
* :func:`solve_hidden` - the hidden-regime problem on a belief grid, solved by relative
  value iteration with a Dinkelbach search on the throughput.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EASY, HARD = 0, 1


# ============================================================================ online filter
@dataclass
class RegimeBelief:
    """Two-state HMM filter over per-token acceptance outcomes.

    ``belief`` is P(easy) for the *next* token position. Parameters ``a_easy`` and
    ``a_hard`` (acceptance probabilities) adapt online by a responsibility-weighted moving
    average; ``switch`` is the per-token regime switch probability.
    """

    a_easy: float = 0.9
    a_hard: float = 0.4
    switch: float = 0.05
    belief: float = 0.5
    rate: float = 0.005
    min_gap: float = 0.1
    history: list[float] = field(default_factory=list, repr=False)

    def advance(self, n: int = 1) -> None:
        """Let ``n`` positions pass without observing them."""
        s = self.switch
        for _ in range(n):
            self.belief = self.belief * (1 - s) + (1 - self.belief) * s

    def observe(self, accepted: bool) -> None:
        b = self.belief
        le = self.a_easy if accepted else 1 - self.a_easy
        lh = self.a_hard if accepted else 1 - self.a_hard
        den = b * le + (1 - b) * lh
        post = b * le / den if den > 0 else b
        # responsibility-weighted parameter update (online EM)
        y = 1.0 if accepted else 0.0
        self.a_easy += self.rate * post * (y - self.a_easy)
        self.a_hard += self.rate * (1 - post) * (y - self.a_hard)
        self.a_easy = float(min(max(self.a_easy, 0.05), 0.995))
        self.a_hard = float(min(max(self.a_hard, 0.005), self.a_easy - self.min_gap))
        self.belief = post
        self.advance(1)

    def observe_round(self, outcomes: list[bool], extra_positions: int = 0) -> None:
        """Feed one round: outcomes of tested drafts along the accepted path, in order."""
        for ok in outcomes:
            self.observe(ok)
        if extra_positions:
            self.advance(extra_positions)

    @property
    def expected_acceptance(self) -> float:
        return self.belief * self.a_easy + (1 - self.belief) * self.a_hard


# ============================================================================ model C, observed
def _switch_matrix(s: float) -> np.ndarray:
    return np.array([[1 - s, s], [s, 1 - s]])


def _round(alpha: np.ndarray, P: np.ndarray, start: np.ndarray, gamma: int):
    """E[N], end-regime distribution and survival A_1..A_gamma for one round."""
    v = start.astype(np.float64).copy()
    en = 0.0
    end = np.zeros(2)
    surv = []
    for j in range(1, gamma + 1):
        rej = v * (1 - alpha)
        en += j * rej.sum()
        end += rej
        v = (v * alpha) @ P
        surv.append(v.sum())
    en += (gamma + 1) * v.sum()
    end += v
    return en, end, np.asarray(surv)


def survival(alpha: np.ndarray, P: np.ndarray, start: np.ndarray, kmax: int) -> np.ndarray:
    """A_0..A_kmax: probability that the first k drafts of a round are all accepted."""
    _, _, s = _round(alpha, P, start, kmax)
    return np.concatenate([[1.0], s])


@dataclass(frozen=True)
class ModelCResult:
    throughput: float
    gammas: tuple[int, int]
    hard_start_share: float


def model_c_throughput(
    alphas: tuple[float, float], s: float, gammas: tuple[int, int], c: float, v: float = 1.0
) -> ModelCResult:
    """Exact throughput (tokens per target step) of a stationary regime-dependent policy."""
    alpha = np.asarray(alphas, dtype=np.float64)
    P = _switch_matrix(s)
    ens, starts = [], []
    for r in (EASY, HARD):
        e = np.zeros(2)
        e[r] = 1.0
        en, end, _ = _round(alpha, P, e, gammas[r])
        ens.append(en)
        starts.append(end @ P)
    M = np.stack(starts)  # round-start regime transition
    a, b = M[EASY, HARD], M[HARD, EASY]
    pi_h = a / (a + b) if a + b > 0 else 0.5
    pi = np.array([1 - pi_h, pi_h])
    cost = np.array([1.0 if g == 0 else g * c + v for g in gammas])
    g2 = (int(gammas[0]), int(gammas[1]))
    return ModelCResult(float(pi @ np.asarray(ens) / (pi @ cost)), g2, float(pi_h))


def model_c_best_fixed(
    alphas: tuple[float, float], s: float, c: float, gmax: int = 40
) -> ModelCResult:
    best = max(
        (model_c_throughput(alphas, s, (g, g), c) for g in range(gmax + 1)),
        key=lambda r: r.throughput,
    )
    return best


def model_c_optimum(
    alphas: tuple[float, float], s: float, c: float, gmax_easy: int = 60, gmax_hard: int = 30
) -> ModelCResult:
    best: ModelCResult | None = None
    for ge in range(gmax_easy + 1):
        for gh in range(gmax_hard + 1):
            r = model_c_throughput(alphas, s, (ge, gh), c)
            if best is None or r.throughput > best.throughput:
                best = r
    assert best is not None
    return best


def model_c_threshold_rule(
    alphas: tuple[float, float], s: float, c: float, kmax: int = 120, iters: int = 200
) -> ModelCResult:
    """Draft while A_k(regime) >= lambda*c, with lambda the rule's own throughput."""
    alpha = np.asarray(alphas, dtype=np.float64)
    P = _switch_matrix(s)
    surv = []
    for r in (EASY, HARD):
        e = np.zeros(2)
        e[r] = 1.0
        surv.append(survival(alpha, P, e, kmax))
    lam = 1.0
    res = model_c_throughput(alphas, s, (0, 0), c)
    seen: dict[tuple[int, int], ModelCResult] = {}
    for _ in range(iters):
        g = tuple(int(np.max(np.nonzero(a >= lam * c)[0])) for a in surv)
        if g in seen:
            res = seen[g]
            if abs(res.throughput - lam) < 1e-12:
                break
        res = model_c_throughput(alphas, s, g, c)  # type: ignore[arg-type]
        seen[g] = res  # type: ignore[index]
        if abs(res.throughput - lam) < 1e-12:
            break
        lam = res.throughput
    return res


# ============================================================================ hidden regime
@dataclass
class HiddenSolution:
    throughput_optimal: float
    throughput_threshold: float
    policy: np.ndarray  # optimal draft length per grid belief
    threshold_policy: np.ndarray
    grid: np.ndarray

    @property
    def gain(self) -> float:
        return self.throughput_optimal / self.throughput_threshold - 1.0

    def gamma_for(self, belief: float) -> int:
        return int(self.policy[int(np.argmin(np.abs(self.grid - belief)))])


def _belief_transitions(alpha: np.ndarray, P: np.ndarray, grid: np.ndarray, gmax: int):
    """For every action gamma: expected tokens per grid state and the grid transition matrix."""
    B = len(grid)
    EN = np.zeros((gmax + 1, B))
    T = np.zeros((gmax + 1, B, B))

    def put(row: np.ndarray, b_next: float, prob: float) -> None:
        x = min(max(b_next, 0.0), 1.0) * (B - 1)
        lo = int(np.floor(x))
        hi = min(lo + 1, B - 1)
        w = x - lo
        row[lo] += prob * (1 - w)
        row[hi] += prob * w

    for i, b in enumerate(grid):
        start = np.array([b, 1 - b])
        for g in range(gmax + 1):
            v = start.copy()
            en = 0.0
            for j in range(1, g + 1):
                rej = v * (1 - alpha)
                pr = rej.sum()
                if pr > 0:
                    en += j * pr
                    put(T[g, i], ((rej / pr) @ P)[EASY], pr)
                v = (v * alpha) @ P
            pr = v.sum()
            if pr > 0:
                en += (g + 1) * pr
                put(T[g, i], ((v / pr) @ P)[EASY], pr)
            EN[g, i] = en
    return EN, T


def _stationary(Pm: np.ndarray) -> np.ndarray:
    n = Pm.shape[0]
    A = Pm.T - np.eye(n)
    A[-1] = 1.0
    rhs = np.zeros(n)
    rhs[-1] = 1.0
    pi = np.linalg.lstsq(A, rhs, rcond=None)[0]
    pi = np.clip(pi, 0, None)
    return pi / pi.sum()


def _policy_throughput(EN: np.ndarray, T: np.ndarray, cost: np.ndarray, pol: np.ndarray) -> float:
    idx = np.arange(len(pol))
    Pm = T[pol, idx]
    pi = _stationary(Pm)
    return float(pi @ EN[pol, idx] / (pi @ cost[pol]))


def solve_hidden(
    alphas: tuple[float, float],
    s: float,
    c: float,
    *,
    grid_points: int = 201,
    gmax: int = 40,
    v: float = 1.0,
) -> HiddenSolution:
    """Optimal belief-dependent draft length vs. the threshold rule, regime hidden."""
    alpha = np.asarray(alphas, dtype=np.float64)
    P = _switch_matrix(s)
    grid = np.linspace(0.0, 1.0, grid_points)
    EN, T = _belief_transitions(alpha, P, grid, gmax)
    cost = np.array([1.0] + [g * c + v for g in range(1, gmax + 1)])

    # Dinkelbach: find lambda where the optimal average of (N - lambda * T) is zero.
    def gain_and_policy(lam: float) -> tuple[float, np.ndarray]:
        h = np.zeros(len(grid))
        g = 0.0
        for _ in range(5000):
            Q = EN - lam * cost[:, None] + T @ h
            best = Q.max(axis=0)
            g = float(best[0] - h[0])
            new = best - best[0]
            if np.max(np.abs(new - h)) < 1e-10:
                h = new
                break
            h = new
        Q = EN - lam * cost[:, None] + T @ h
        return g, Q.argmax(axis=0)

    lo, hi = 1.0, float(gmax + 1)
    pol = np.zeros(len(grid), dtype=np.int64)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        g, pol = gain_and_policy(mid)
        if g > 0:
            lo = mid
        else:
            hi = mid
    opt = _policy_throughput(EN, T, cost, pol)

    # threshold rule with belief-based survival, lambda at its own fixed point
    surv = np.stack([survival(alpha, P, np.array([b, 1 - b]), gmax) for b in grid])  # [B, gmax+1]
    lam = 1.0
    thr_pol: np.ndarray = np.zeros(len(grid), dtype=np.int64)
    thr = 0.0
    for _ in range(200):
        thr_pol = np.array([int(np.max(np.nonzero(row >= lam * c)[0])) for row in surv])
        thr = _policy_throughput(EN, T, cost, thr_pol)
        if abs(thr - lam) < 1e-10:
            break
        lam = thr
    return HiddenSolution(opt, thr, pol, thr_pol, grid)
