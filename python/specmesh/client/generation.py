"""The client's draft-verify loop.

:class:`DraftSession` holds everything a client learns across requests: the acceptance
calibrator, the regime filter, per-regime throughput, the drafter bandit and the live cost
model. :class:`Generation` runs one request against a connection:

1. pick an arm (drafter, mixture or ``none``) before drafting (A5);
2. build a tree sized for the current regime belief, network and server cost (A2);
3. while that tree is in flight, guess its outcome and send a *conditional* tree built on
   the guess (A3), so a correct guess hides the round trip;
4. apply each verdict: stream tokens, update calibrator, regime, throughput and bandit.

Correctness never depends on any of this: the server verifies every token.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..algorithms.bandit import NONE_ARM, ThompsonBandit, context_key
from ..algorithms.calibration import OnlineLogisticCalibrator
from ..algorithms.regime import RegimeBelief
from ..algorithms.tree_builder import (
    BuildLimits,
    BuiltTree,
    CostModel,
    ThroughputTracker,
    TreeBuilder,
    guess_outcomes,
)
from ..chainhash import ChainHash
from ..drafters.base import Drafter
from ..drafters.lookup import LookupDrafter
from ..drafters.mixture import MixtureDrafter
from ..drafters.structured import StructuredDrafter
from ..protocol import DraftTreeMsg, FinishReason, VerdictMsg
from ..sampling import SamplingParams
from ..tree import DraftTree
from .connection import Connection


class DraftSession:
    """Long-lived client state shared by all generations on one device."""

    def __init__(
        self,
        drafter: Drafter | None = None,
        *,
        tokenizer: Any = None,
        pipelining: bool = True,
        use_lookup: bool = True,
        bandit_seed: int | None = None,
        builder: TreeBuilder | None = None,
        allowed_arms: list[str] | None = None,
    ) -> None:
        self.base_drafter = drafter
        self.tokenizer = tokenizer
        self.pipelining = pipelining
        self.use_lookup = use_lookup
        self.calib = OnlineLogisticCalibrator()
        self.builder = builder or TreeBuilder(self.calib, BuildLimits())
        self.regime = RegimeBelief()
        self.cost = CostModel()
        self.tracker = ThroughputTracker(initial=1.0 / self.cost.round_overhead)
        arms = [NONE_ARM]
        if drafter is not None:
            arms.append("neural")
        if use_lookup:
            arms.append("lookup")
        if drafter is not None and use_lookup:
            arms.append("mix")
        if allowed_arms is not None:
            arms = [a for a in arms if a in allowed_arms] or arms
        self.allowed_arms = arms
        self.bandit = ThompsonBandit(arms, seed=bandit_seed)
        # a single worker serialises access to the (stateful, non-thread-safe) drafters
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="specmesh-draft")
        self.stats = SessionStats()
        # conditional trees are sent only when their (hit-rate corrected) chance pays off
        self.cond_min_prob = 0.05
        self.cond_predicted = 0.0
        # moving estimate of a round's non-drafting time (network + server queue + step)
        self.transport_s: float | None = None

    def known_rewards(self) -> dict[str, float]:
        """Arms whose throughput is computed rather than explored (see the bandit)."""
        if self.transport_s is None:
            return {}
        return {NONE_ARM: 1.0 / max(self.transport_s, 1e-4)}

    def cond_correction(self) -> float:
        """Observed / predicted conditional hit rate, shrunk towards 1 with little data."""
        return min(2.0, max(0.1, (self.stats.conditional_hits + 1.0) / (self.cond_predicted + 1.0)))

    def apply_policy(self, conn: Connection) -> None:
        p = conn.policy
        lim = self.builder.limits
        lim.max_nodes = max(0, p.max_nodes)
        lim.max_depth = max(1, p.max_depth)
        self.cost.update_verify(p.verify_us_base / 1e6, p.verify_us_per_node / 1e6)
        if conn.rtt > 0:
            self.cost.rtt = conn.rtt


@dataclass
class SessionStats:
    rounds: int = 0
    tokens: int = 0
    accepted: int = 0
    nodes_sent: int = 0
    conditional_hits: int = 0
    conditional_sent: int = 0
    stale: int = 0
    arm_pulls: dict[str, int] = field(default_factory=dict)


@dataclass
class _Inflight:
    epoch: int
    built: BuiltTree
    arm: str
    drafter: Drafter | None
    base: list[int]  # context the tree hangs off
    belief: float
    sent: float
    conditional: bool
    assume_hash: bytes = b""
    valid: bool = True
    guess: tuple[list[int], float] | None = None
    guessed: bool = False
    depends_on: int = 0  # epoch whose outcome a conditional tree assumes


class Generation:
    def __init__(
        self,
        conn: Connection,
        ds: DraftSession,
        params: SamplingParams,
        *,
        prompt_tokens: list[int] | None = None,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        json_keys: Sequence[str] | None = None,
        want_soft_labels: bool = False,
    ) -> None:
        self.conn = conn
        self.ds = ds
        self.params = params
        self._prompt = (prompt_tokens, prompt, messages)
        self.json_keys = list(json_keys) if json_keys else None
        self.want_soft_labels = want_soft_labels
        self.finish_reason = FinishReason.NONE
        self.output: list[int] = []
        self.prompt_tokens: list[int] = []
        self.soft_labels: list[tuple[list[int], Any]] = []  # (context, SparseDist) for learning
        self.rounds = 0
        self.accepted = 0

    # ------------------------------------------------------------------ drafters
    def _arms(self) -> dict[str, Drafter | None]:
        arms: dict[str, Drafter | None] = {NONE_ARM: None}
        lookup = self._lookup
        base = self.ds.base_drafter
        if self._structured is not None:
            parts: list[tuple[Drafter, float]] = [(self._structured, 0.6)]
            if base is not None:
                parts.append((base, 0.4))
            if lookup is not None:
                parts.append((lookup, 0.2))
            struct_mix = MixtureDrafter(parts, drafter_id=4)
        else:
            struct_mix = None
        if base is not None:
            arms["neural"] = struct_mix or base
        if lookup is not None:
            arms["lookup"] = lookup
        if base is not None and lookup is not None:
            arms["mix"] = MixtureDrafter([(lookup, 0.5), (struct_mix or base, 0.5)], drafter_id=4)
        return arms

    # ------------------------------------------------------------------ main loop
    async def stream(self) -> AsyncIterator[list[int]]:
        ds = self.ds
        conn = self.conn
        pt, ptext, pmsgs = self._prompt
        opened = await conn.open_generation(
            self.params,
            prompt_tokens=pt,
            prompt=ptext,
            messages=pmsgs,
            want_soft_labels=self.want_soft_labels,
        )
        rid = opened.request_id
        self.prompt_tokens = list(opened.prompt_tokens)
        committed = list(self.prompt_tokens)
        chain = ChainHash(committed)
        self._lookup = LookupDrafter() if ds.use_lookup else None
        if self._lookup is not None:
            self._lookup.observe(committed)
        self._structured = None
        if self.json_keys and ds.tokenizer is not None:
            self._structured = StructuredDrafter(ds.tokenizer, self.json_keys)
            self._structured.start(len(committed))
        if ds.base_drafter is not None:
            ds.base_drafter.reset()
        arms = self._arms()
        inflight: OrderedDict[int, _Inflight] = OrderedDict()
        epoch = 0
        last_apply = time.perf_counter()
        loop = asyncio.get_running_loop()
        copy_rate = 0.0

        async def build(base: list[int], arm: str) -> BuiltTree:
            drafter = arms.get(arm)
            if drafter is None or ds.builder.limits.max_nodes <= 0:
                return BuiltTree(DraftTree())
            lam = ds.tracker(ds.regime.belief)
            belief = ds.regime.belief
            return await loop.run_in_executor(
                ds.pool,
                lambda: ds.builder.build(
                    base, drafter, self.params, lam=lam, belief=belief, cost=ds.cost
                ),
            )

        async def send(
            base: list[int], *, conditional: bool, assume_hash: bytes = b"", depends_on: int = 0
        ) -> None:
            nonlocal epoch
            ds.apply_policy(conn)
            ctx = context_key(
                not self.params.greedy, ds.regime.belief, copy_rate, self._structured is not None
            )
            allowed = [a for a in arms if a in ds.allowed_arms]
            # an arm whose drafter has nothing to propose here would waste a round:
            # checking the lookup index is free, so mask it before choosing
            if self._lookup is not None and self._lookup.propose(base) is None:
                allowed = [a for a in allowed if a not in ("lookup", "mix")] or allowed
            arm = ds.bandit.choose(ctx, allowed, known=ds.known_rewards())
            built = await build(base, arm)
            epoch += 1
            msg = DraftTreeMsg(
                request_id=rid,
                epoch=epoch,
                base_len=len(base),
                tree=built.tree,
                sampled=not self.params.greedy,
                conditional=conditional,
                assume_hash=assume_hash,
                draft_us=int(built.seconds * 1e6),
            )
            inflight[epoch] = _Inflight(
                epoch,
                built,
                arm,
                arms.get(arm),
                list(base),
                ds.regime.belief,
                time.perf_counter(),
                conditional,
                assume_hash,
                depends_on=depends_on,
            )
            ds.stats.nodes_sent += len(built.tree)
            ds.stats.arm_pulls[arm] = ds.stats.arm_pulls.get(arm, 0) + 1
            if conditional:
                ds.stats.conditional_sent += 1
            self._bandit_ctx[epoch] = ctx
            await conn.send_tree(msg)

        self._bandit_ctx: dict[int, Any] = {}
        try:
            while True:
                if not any(f.valid for f in inflight.values()):
                    await send(committed, conditional=False)
                # pipelining: speculate on the outcome of the newest real (or still-valid) tree
                newest = next(reversed(inflight.values())) if inflight else None
                room = max(1, conn.policy.max_inflight) - sum(f.valid for f in inflight.values())
                if (
                    ds.pipelining
                    and conn.policy.allow_conditional
                    and room > 0
                    and newest is not None
                    and newest.valid
                    and not newest.guessed
                    and newest.drafter is not None
                ):
                    newest.guessed = True
                    nf, k = newest, room

                    def guess(nf: _Inflight = nf, k: int = k) -> list[tuple[list[int], float]]:
                        assert nf.drafter is not None
                        return guess_outcomes(
                            nf.built,
                            nf.base,
                            nf.drafter,
                            self.params,
                            ds.calib,
                            k=k,
                            min_prob=ds.cond_min_prob / ds.cond_correction(),
                            belief=nf.belief,
                        )

                    guesses = await loop.run_in_executor(ds.pool, guess)
                    for toks, prob in guesses:
                        if not self._room_for(committed, newest.base, toks):
                            continue
                        ds.cond_predicted += prob
                        assumed = newest.base + toks
                        await send(
                            assumed,
                            conditional=True,
                            assume_hash=ChainHash(assumed).digest,
                            depends_on=newest.epoch,
                        )
                v: VerdictMsg = await opened.verdicts.get()
                if v.request_id == 0:  # connection lost
                    self.finish_reason = FinishReason.ERROR
                    return
                rec = inflight.pop(v.epoch, None)
                if v.stale or (rec is None and not v.tokens):
                    ds.stats.stale += v.stale
                    if v.finished:
                        self.finish_reason = v.finish_reason
                        return
                    continue
                now = time.perf_counter()
                committed += v.tokens
                chain.extend(v.tokens)
                self.output += v.tokens
                if self._lookup is not None:
                    self._lookup.observe(v.tokens)
                    hits = self._lookup.hits + self._lookup.misses
                    copy_rate = self._lookup.hits / hits if hits else 0.0
                self.rounds += 1
                self.accepted += len(v.accepted)
                if rec is not None:
                    # engines that generate autonomously (vLLM) may send output no tree asked for
                    if rec.conditional:
                        ds.stats.conditional_hits += 1
                    self._learn(rec, v, now - last_apply)
                last_apply = now
                # in-flight trees stay valid only while the outcomes they assume still hold
                for f in inflight.values():
                    if not f.conditional:
                        f.valid = False
                    elif f.depends_on == v.epoch:
                        f.valid = f.assume_hash == chain.digest
                    else:
                        dep = inflight.get(f.depends_on)
                        f.valid = dep is not None and dep.valid
                if v.tokens:
                    yield list(v.tokens)
                if v.finished:
                    self.finish_reason = v.finish_reason
                    return
        finally:
            await conn.close_generation(rid)

    def _room_for(self, committed: list[int], base: list[int], guess: list[int]) -> bool:
        # never guess past the token budget
        out_len = len(base) + len(guess) - len(self.prompt_tokens)
        return out_len < self.params.max_tokens

    def _learn(self, rec: _Inflight, v: VerdictMsg, seconds: float) -> None:
        ds = self.ds
        sampled = not self.params.greedy
        per_node, path = ds.builder.outcomes(rec.built, v.accepted, v.bonus, sampled)
        ds.builder.learn(rec.built, per_node)
        ds.regime.observe_round(path, extra_positions=1)
        ds.tracker.update(rec.belief, len(v.tokens), max(seconds, 1e-6))
        if not rec.conditional:
            t = max(seconds - rec.built.seconds, 1e-4)
            ds.transport_s = (
                t if ds.transport_s is None else ds.transport_s + 0.2 * (t - ds.transport_s)
            )
        ctx = self._bandit_ctx.pop(rec.epoch, None)
        if ctx is not None:
            ds.bandit.update(ctx, rec.arm, len(v.tokens) / max(seconds, 1e-6))
        if v.soft_labels is not None:
            ctx_tokens = rec.base + [rec.built.tree.nodes[i].token for i in v.accepted]
            self.soft_labels.append((ctx_tokens, v.soft_labels))
        ds.stats.rounds += 1
        ds.stats.tokens += len(v.tokens)
        ds.stats.accepted += len(v.accepted)

    async def run(self) -> list[int]:
        async for _ in self.stream():
            pass
        return self.output
