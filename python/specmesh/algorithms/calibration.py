"""Acceptance calibrators: map draft-side features to P(draft token is accepted).

* :class:`OnlineLogisticCalibrator` learns online from verdicts. Features are the draft
  probability of the token (as a logit), the draft distribution's entropy, the regime
  belief and the depth in the tree. It is what the tree builder uses at run time.
* :class:`IsotonicCalibrator` is the offline calibrator of the preprint (pool-adjacent-
  violators on the top draft probability), fitted on exact-replay traces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-4


def _logit(p: float) -> float:
    p = min(max(p, _EPS), 1 - _EPS)
    return float(np.log(p / (1 - p)))


N_FEATURES = 6


def features(
    q_tok: float, entropy: float, belief: float, depth: int, top: bool = False
) -> np.ndarray:
    """[bias, logit q, entropy, belief, depth, is-drafter-top-1].

    The top-1 indicator matters for greedy decoding, where the target accepts exactly its
    arg max: a drafter's favourite is often right even when the drafter is unsure.
    """
    return np.array(
        [1.0, _logit(q_tok), entropy, belief - 0.5, min(depth, 16) / 8.0, 1.0 if top else 0.0]
    )


@dataclass
class OnlineLogisticCalibrator:
    """Logistic regression trained by online gradient steps (AdaGrad step sizes).

    The initial weights encode the prior "acceptance ~= draft probability, a little higher
    for the drafter's top token", which is about right when draft and target agree, so the
    builder is sensible from round one.
    """

    lr: float = 0.3
    l2: float = 1e-4
    clip_lo: float = 0.01
    clip_hi: float = 0.999
    # acceptance ~= draft probability, nudged up for the drafter's favourite token
    prior: tuple[float, ...] = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        w = list(self.prior)[:N_FEATURES]
        self.w = np.array(w + [0.0] * (N_FEATURES - len(w)), dtype=np.float64)
        self._g2 = np.full(N_FEATURES, 1e-2)
        self.n = 0

    def predict_x(self, x: np.ndarray) -> float:
        z = float(self.w @ x)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        return float(min(max(p, self.clip_lo), self.clip_hi))

    def predict(
        self,
        q_tok: float,
        entropy: float = 0.0,
        belief: float = 0.5,
        depth: int = 1,
        top: bool = False,
    ) -> float:
        return self.predict_x(features(q_tok, entropy, belief, depth, top))

    def update_x(self, x: np.ndarray, accepted: bool) -> None:
        p = 1.0 / (1.0 + np.exp(-np.clip(float(self.w @ x), -30, 30)))
        g = (p - (1.0 if accepted else 0.0)) * x + self.l2 * self.w
        self._g2 += g * g
        self.w -= self.lr * g / np.sqrt(self._g2)
        self.n += 1

    def update(
        self,
        q_tok: float,
        entropy: float,
        belief: float,
        depth: int,
        accepted: bool,
        top: bool = False,
    ) -> None:
        self.update_x(features(q_tok, entropy, belief, depth, top), accepted)

    def state(self) -> dict:
        return {"w": self.w.tolist(), "n": self.n}


class IsotonicCalibrator:
    """Monotone non-decreasing fit of y on x (pool-adjacent violators), clipped to a range."""

    def __init__(self, clip_lo: float = 0.01, clip_hi: float = 0.999) -> None:
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.x_: np.ndarray | None = None
        self.y_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> IsotonicCalibrator:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)
        order = np.argsort(x, kind="stable")
        xs, ys, ws = x[order], y[order], w[order]
        # pool adjacent violators
        vals: list[float] = []
        wts: list[float] = []
        cnt: list[int] = []
        for yi, wi in zip(ys, ws, strict=True):
            vals.append(yi)
            wts.append(wi)
            cnt.append(1)
            while len(vals) > 1 and vals[-2] > vals[-1]:
                w2 = wts[-2] + wts[-1]
                v2 = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w2
                c2 = cnt[-2] + cnt[-1]
                vals[-2:] = [v2]
                wts[-2:] = [w2]
                cnt[-2:] = [c2]
        fitted = np.repeat(np.asarray(vals), cnt)
        # collapse equal x values to their block mean for interpolation
        ux, idx = np.unique(xs, return_index=True)
        sums = np.add.reduceat(fitted * ws, idx)
        wsum = np.add.reduceat(ws, idx)
        self.x_ = ux
        self.y_ = np.clip(sums / wsum, self.clip_lo, self.clip_hi)
        return self

    def predict(self, x: np.ndarray | float) -> np.ndarray:
        if self.x_ is None or self.y_ is None:
            raise RuntimeError("calibrator is not fitted")
        return np.interp(np.asarray(x, dtype=np.float64), self.x_, self.y_)
