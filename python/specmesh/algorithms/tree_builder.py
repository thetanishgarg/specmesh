"""Latency-optimal draft trees (algorithm A2).

The builder grows a tree best-first by *path value*, the estimated probability that the
verifier reaches a node. The expected number of accepted drafts is the sum of path values,
so for a fixed size the highest-value nodes form the optimal tree.

When to stop is a state-dependent threshold (preprint, Proposition 4 and Section 8.1):
a node is added only while its path value is worth more than the time it costs,

    path_value(n) >= lambda(b) * dt(n),

where ``lambda(b)`` is the expected throughput (tokens/second) in the current regime
belief ``b`` and ``dt`` is the node's marginal cost: server verification time per node,
plus the drafter evaluation needed to expand it. Using the regime's throughput rather than
the long-run average is what stops the rule over-drafting in easy text.

Sampled mode adds a sibling group (all draws at a node) atomically and decides it before
the draws are seen, which keeps server-side truncation and verification unbiased.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..drafters.base import Drafter
from ..sampling import SamplingParams, SparseDist
from ..tree import DraftTree
from .calibration import OnlineLogisticCalibrator, features


@dataclass
class CostModel:
    """Live estimates of every time cost a round pays, in seconds."""

    t_eval: float = 2e-3  # one drafter evaluation on this device
    t_vnode: float = 1e-4  # marginal server verification time per tree node
    t_vbase: float = 1e-2  # server time for a verification step with no nodes
    rtt: float = 0.05  # network round trip
    ema: float = 0.2

    def update_eval(self, seconds_per_eval: float) -> None:
        if seconds_per_eval > 0:
            self.t_eval += self.ema * (seconds_per_eval - self.t_eval)

    def update_rtt(self, seconds: float) -> None:
        if seconds > 0:
            self.rtt += self.ema * (seconds - self.rtt)

    def update_verify(self, base_s: float, per_node_s: float) -> None:
        if base_s > 0:
            self.t_vbase = base_s
        if per_node_s > 0:
            self.t_vnode = per_node_s

    @property
    def round_overhead(self) -> float:
        return self.rtt + self.t_vbase


@dataclass
class BuildLimits:
    max_nodes: int = 64
    max_depth: int = 16
    branching: int = 3  # greedy: children considered per expansion
    draws: int = 2  # sampled: i.i.d. draws per expansion
    time_budget: float = 0.25  # seconds of drafting per tree, hard cap


class ThroughputTracker:
    """lambda(b): moving estimates of committed tokens/second in easy and hard text."""

    def __init__(self, initial: float, ema: float = 0.15) -> None:
        self.easy = initial
        self.hard = initial
        self.ema = ema
        self.rounds = 0

    def __call__(self, belief: float) -> float:
        return belief * self.easy + (1 - belief) * self.hard

    def update(self, belief: float, tokens: int, seconds: float) -> None:
        if seconds <= 0:
            return
        rate = tokens / seconds
        self.easy += self.ema * belief * (rate - self.easy)
        self.hard += self.ema * (1 - belief) * (rate - self.hard)
        self.rounds += 1


@dataclass
class BuiltTree:
    tree: DraftTree
    feats: list[np.ndarray] = field(default_factory=list)
    evals: int = 0
    seconds: float = 0.0
    expected_accepted: float = 0.0
    lam: float = 0.0
    belief: float = 0.5
    calib: OnlineLogisticCalibrator | None = None
    # node -> context-free cache of the drafter distribution at that node (for pipelining)
    node_dists: dict[int, SparseDist] = field(default_factory=dict)


class TreeBuilder:
    def __init__(
        self,
        calibrator: OnlineLogisticCalibrator | None = None,
        limits: BuildLimits | None = None,
        seed: int | None = None,
    ) -> None:
        self.calib = calibrator or OnlineLogisticCalibrator()
        self.calibrators: dict[int, OnlineLogisticCalibrator] = {}
        self.limits = limits or BuildLimits()
        self._counter = itertools.count()
        self._rng = np.random.default_rng(seed)
        self._cal = self.calib
        self.vocab_size = 0  # the target's vocabulary; 0 = unknown

    def calib_for(self, drafter: Drafter) -> OnlineLogisticCalibrator:
        """One calibrator per drafter: their confidence scales mean different things."""
        did = drafter.drafter_id
        if did not in self.calibrators:
            prior = getattr(drafter, "calibration_prior", None)
            self.calibrators[did] = (
                OnlineLogisticCalibrator(prior=tuple(prior))
                if prior
                else OnlineLogisticCalibrator()
            )
        return self.calibrators[did]

    # ------------------------------------------------------------------ build
    def build(
        self,
        context: Sequence[int],
        drafter: Drafter,
        params: SamplingParams,
        *,
        lam: float,
        belief: float,
        cost: CostModel,
        limits: BuildLimits | None = None,
    ) -> BuiltTree:
        lim = limits or self.limits
        t0 = time.perf_counter()
        evals0 = drafter.evals
        self._cal = self.calib_for(drafter)
        if params.greedy:
            built = self._build_greedy(list(context), drafter, params, lam, belief, cost, lim, t0)
        else:
            built = self._build_sampled(list(context), drafter, params, lam, belief, cost, lim, t0)
        built.seconds = time.perf_counter() - t0
        built.evals = drafter.evals - evals0
        built.lam = lam
        built.belief = belief
        built.calib = self._cal
        built.expected_accepted = float(sum(n.path_value for n in built.tree.nodes))
        if built.evals:
            cost.update_eval(built.seconds / built.evals)
        return built

    def _dist(self, drafter: Drafter, ctx: list[int], params: SamplingParams) -> SparseDist | None:
        try:
            q = drafter.dist(ctx, params)
        except LookupError:
            return None
        if self.vocab_size and max(q.tokens) >= self.vocab_size:
            # a drafter with a padded or larger vocabulary: condition on tokens the target has.
            # This happens before any draw, so it is still the distribution drafts come from.
            keep = [i for i, t in enumerate(q.tokens) if t < self.vocab_size]
            if not keep:
                return None
            q = SparseDist(tuple(q.tokens[i] for i in keep), tuple(q.weights[i] for i in keep))
        return q

    def _build_greedy(self, ctx, drafter, params, lam, belief, cost, lim, t0) -> BuiltTree:
        out = BuiltTree(DraftTree())
        tree = out.tree
        q = self._dist(drafter, ctx, params)
        if q is None:
            return out
        out.node_dists[-1] = q
        heap: list = []
        self._push_children(heap, -1, q, 1.0, 1, belief, lim.branching)
        add_bar = lam * cost.t_vnode
        expand_bar = lam * (cost.t_eval + cost.t_vnode)
        while heap and len(tree) < lim.max_nodes:
            # the first draft is already paid for: a slow device must not throw it away
            if len(tree) and time.perf_counter() - t0 > lim.time_budget:
                break
            negv, _, parent, tok, est, feat = heapq.heappop(heap)
            value = -negv
            if value < add_bar:
                break
            i = tree.add(parent, tok, drafter=drafter.drafter_id, est_accept=est, path_value=value)
            out.feats.append(feat)
            depth = tree.nodes[i].depth
            if depth >= lim.max_depth or value * self._cal.clip_hi < expand_bar:
                continue
            if time.perf_counter() - t0 > lim.time_budget:
                continue
            q_i = self._dist(drafter, ctx + tree.path_tokens(i), params)
            if q_i is None:
                continue
            out.node_dists[i] = q_i
            self._push_children(heap, i, q_i, value, depth + 1, belief, lim.branching)
        return out

    def _push_children(self, heap, parent, q, value, depth, belief, branching) -> None:
        ent = q.entropy()
        order = np.argsort(-np.asarray(q.probs), kind="stable")[:branching]
        for j, k in enumerate(order):
            tok, qp = q.tokens[int(k)], q.probs[int(k)]
            feat = features(qp, ent, belief, depth, top=j == 0)
            est = self._cal.predict_x(feat)
            heapq.heappush(heap, (-(value * est), next(self._counter), parent, tok, est, feat))

    def _build_sampled(self, ctx, drafter, params, lam, belief, cost, lim, t0) -> BuiltTree:
        out = BuiltTree(DraftTree())
        tree = out.tree
        rng = self._rng
        m = max(1, lim.draws)
        # heap of nodes to expand: (-path_value, counter, node)
        heap: list = [(-1.0, next(self._counter), -1)]
        expand_bar = lam * cost.t_eval
        while heap:
            if time.perf_counter() - t0 > lim.time_budget:
                break
            negv, _, node = heapq.heappop(heap)
            value = -negv
            depth = 0 if node < 0 else tree.nodes[node].depth
            if depth >= lim.max_depth or len(tree) + m > lim.max_nodes:
                continue
            if value * self._cal.clip_hi < expand_bar + lam * cost.t_vnode:
                break
            q = self._dist(drafter, ctx + (tree.path_tokens(node) if node >= 0 else []), params)
            if q is None:
                continue
            out.node_dists[node] = q
            ent = q.entropy()
            top_i = int(np.argmax(q.probs))
            feats = [
                features(p, ent, belief, depth + 1, top=j == top_i) for j, p in enumerate(q.probs)
            ]
            ests = [self._cal.predict_x(f) for f in feats]
            single = float(np.dot(q.probs, ests))  # E_q[acceptance of one draw]
            p_any = 1.0 - (1.0 - single) ** m
            if value * p_any < lam * m * cost.t_vnode:
                continue
            draws: dict[int, int] = {}
            for _ in range(m):
                x = q.sample(rng)
                draws[x] = draws.get(x, 0) + 1
            tree.set_child_q(node, q)
            for x, mult in draws.items():
                xi = q.tokens.index(x)
                est = ests[xi]
                pv = value * p_any * mult / m
                i = tree.add(
                    node,
                    x,
                    multiplicity=mult,
                    drafter=drafter.drafter_id,
                    est_accept=est,
                    path_value=pv,
                )
                out.feats.append(feats[xi])
                heapq.heappush(heap, (-pv, next(self._counter), i))
        return out

    # ------------------------------------------------------------------ learning
    def outcomes(
        self, built: BuiltTree, accepted: Sequence[int], bonus: bool, sampled: bool
    ) -> tuple[list[tuple[int, bool]], list[bool]]:
        """Per-node outcomes the verdict reveals, and the ordered outcomes along the path.

        Greedy verification tests every child of every visited node. Sampled verification
        reveals the accepted path and, when the round ended by rejection, that all children
        of the last visited node were rejected; other siblings may not have been tried.
        """
        tree = built.tree
        cmap = tree.children_map()
        acc = set(accepted)
        visited = [-1, *accepted]
        per_node: list[tuple[int, bool]] = []
        if not sampled:
            for v in visited:
                for c in cmap.get(v, []):
                    per_node.append((c, c in acc))
        else:
            per_node.extend((a, True) for a in accepted)
            last = visited[-1]
            if not bonus:
                per_node.extend((c, False) for c in cmap.get(last, []))
        path = [True] * len(accepted)
        if not bonus and cmap.get(visited[-1]):
            path.append(False)
        return per_node, path

    def learn(self, built: BuiltTree, per_node: list[tuple[int, bool]]) -> None:
        cal = built.calib or self.calib
        for node, ok in per_node:
            if node < len(built.feats):
                cal.update_x(built.feats[node], ok)


def guess_outcomes(
    built: BuiltTree,
    context: Sequence[int],
    drafter: Drafter,
    params: SamplingParams,
    calib: OnlineLogisticCalibrator,
    *,
    k: int = 1,
    min_prob: float = 0.05,
    max_fresh_evals: int = 2,
    belief: float = 0.5,
) -> list[tuple[list[int], float]]:
    """The ``k`` most likely outcomes of verifying ``built`` (algorithm A3).

    An outcome is the token list the server will append: the accepted path to some node
    ``n`` followed by the target's next token ``y``. Its probability is about
    ``path_value(n) * P(target emits y after n)``, where ``y`` cannot be one of ``n``'s
    children (a child would have been accepted and the path would continue). Each outcome
    is a candidate assumption for a conditional tree.
    """
    calib = built.calib or calib
    tree = built.tree
    cmap = tree.children_map()
    cands = sorted(
        [(-1, 1.0)] + [(i, n.path_value) for i, n in enumerate(tree.nodes)],
        key=lambda x: -x[1],
    )
    found: list[tuple[list[int], float]] = []
    fresh = 0

    def kth_best() -> float:
        return sorted((p for _, p in found), reverse=True)[k - 1] if len(found) >= k else 0.0

    # P(path to n accepted, then rejection there) = pv(n) - sum of its children's pv
    child_pv: dict[int, float] = {}
    for n in tree.nodes:
        child_pv[n.parent] = child_pv.get(n.parent, 0.0) + n.path_value

    for node, pv in cands:
        if pv <= max(kth_best(), min_prob):
            break
        stop = max(pv - child_pv.get(node, 0.0), 0.0)
        if stop <= max(kth_best(), min_prob):
            continue
        q = built.node_dists.get(node)
        path = tree.path_tokens(node) if node >= 0 else []
        if q is None:
            if fresh >= max_fresh_evals:
                continue
            fresh += 1
            try:
                q = drafter.dist(list(context) + path, params)
            except LookupError:
                continue
            built.node_dists[node] = q
        kids = {tree.nodes[c].token for c in cmap.get(node, [])}
        ranked = sorted(zip(q.tokens, q.probs, strict=True), key=lambda x: -x[1])
        ent = q.entropy()
        depth = len(path) + 1
        # calibrated chance that the target emits each token here
        acc = [
            calib.predict(float(qp), ent, belief, depth, top=r == 0)
            for r, (_, qp) in enumerate(ranked)
        ]
        rest = max(1.0 - sum(a for (t, _), a in zip(ranked, acc, strict=True) if t in kids), 1e-3)
        taken = 0
        for (tok, _qp), a in zip(ranked, acc, strict=True):
            if tok in kids:
                continue
            # the target's next token, given that it rejected every child of this node
            found.append(([*path, tok], stop * min(a / rest, 1.0)))
            taken += 1
            if taken >= 2:
                break
    found.sort(key=lambda x: -x[1])
    return [f for f in found[:k] if f[1] >= min_prob]


def guess_assumption(
    built: BuiltTree,
    context: Sequence[int],
    drafter: Drafter,
    params: SamplingParams,
    calib: OnlineLogisticCalibrator,
    min_prob: float = 0.05,
) -> tuple[list[int], float] | None:
    """The single most likely outcome, or ``None`` below ``min_prob``."""
    out = guess_outcomes(built, context, drafter, params, calib, k=1, min_prob=min_prob)
    return out[0] if out else None
