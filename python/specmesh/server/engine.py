"""The verification engine: queues draft trees from every session and verifies them in steps.

Each engine step takes at most one tree per session (a session's next tree depends on the
previous verdict), truncates it to the session's node cap from the policy controller,
scores all trees in one backend call, verifies each losslessly, commits the result and
sends a verdict. Conditional trees (algorithm A3) are checked against the committed chain
hash before any model work and verified in the very next step when their assumption holds,
which removes a network round trip from the critical path.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ..algorithms.policy import PolicyController
from ..backends.base import BackendState, TargetBackend
from ..chainhash import ChainHash
from ..protocol import DraftTreeMsg, FinishReason, Message, PolicyMsg, VerdictMsg
from ..sampling import SamplingParams, SparseDist, process_logits
from ..tokenizers import Tokenizer
from ..tree import DraftTree
from ..verify import verify_greedy, verify_sampled
from .metrics import Metrics

log = logging.getLogger("specmesh.engine")

Sender = Callable[[Message], None]


@dataclass
class GenSession:
    conn_id: str
    request_id: int
    params: SamplingParams
    rng: np.random.Generator
    state: BackendState
    prompt_len: int
    chain: ChainHash
    out: Sender
    stop_ids: frozenset[int]
    want_soft_labels: bool = False
    queue: deque[DraftTreeMsg] = field(default_factory=deque)
    generated: int = 0
    finished: bool = False
    finish_reason: FinishReason = FinishReason.NONE
    rounds: int = 0
    accepted: int = 0
    verified_nodes: int = 0
    cap: int = -1
    rounds_since_policy: int = 0
    created: float = field(default_factory=time.monotonic)

    @property
    def sid(self) -> str:
        return f"{self.conn_id}:{self.request_id}"


class EngineError(Exception):
    pass


class Engine:
    def __init__(
        self,
        backend: TargetBackend,
        tokenizer: Tokenizer,
        *,
        policy: PolicyController | None = None,
        metrics: Metrics | None = None,
        max_queue: int = 8,
        max_inflight: int = 3,
        max_context: int = 32768,
        max_sessions: int = 4096,
        trust_client_draft_probs: bool = False,
    ) -> None:
        self.backend = backend
        self.tokenizer = tokenizer
        self.policy = policy or PolicyController()
        self.metrics = metrics or Metrics()
        self.max_queue = max_queue
        self.max_inflight = max_inflight
        self.max_context = max_context
        self.max_sessions = max_sessions
        # Sampled verification uses client-sent draft distributions only when every client is
        # trusted; otherwise a client could steer the output by lying about them.
        self.trust_client_draft_probs = trust_client_draft_probs
        self.sessions: dict[tuple[str, int], GenSession] = {}
        self._recently_closed: deque[tuple[str, int]] = deque(maxlen=8192)
        self._recently_closed_set: set[tuple[str, int]] = set()
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="specmesh-backend")
        self._running = False

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self._task is None:
            self._running = True
            self._task = asyncio.create_task(self._loop(), name="specmesh-engine")

    async def stop(self) -> None:
        self._running = False
        self._wake.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ sessions
    async def open(
        self,
        conn_id: str,
        request_id: int,
        prompt: list[int],
        params: SamplingParams,
        out: Sender,
        *,
        want_soft_labels: bool = False,
    ) -> GenSession:
        key = (conn_id, request_id)
        if key in self.sessions:
            raise EngineError(f"request {request_id} already open on this connection")
        if not prompt:
            raise EngineError("empty prompt")
        if len(prompt) + params.max_tokens > self.max_context:
            raise EngineError("prompt plus max_tokens exceeds the model context")
        if len(self.sessions) >= self.max_sessions:
            raise EngineError("server is at its session limit")
        bad = [t for t in prompt if not 0 <= t < self.backend.vocab_size]
        if bad:
            raise EngineError(f"token id {bad[0]} outside the vocabulary")
        loop = asyncio.get_running_loop()
        state = await loop.run_in_executor(self._pool, self.backend.new_state, prompt)
        seed = (
            params.seed if params.seed is not None else int.from_bytes(np.random.bytes(8), "little")
        )
        stop_ids = (
            frozenset(params.stop_token_ids)
            | frozenset(self.backend.eos_token_ids)
            | frozenset(self.tokenizer.eos_token_ids)
        )
        s = GenSession(
            conn_id=conn_id,
            request_id=request_id,
            params=params,
            rng=np.random.default_rng(seed),
            state=state,
            prompt_len=len(prompt),
            chain=ChainHash(prompt),
            out=out,
            stop_ids=stop_ids,
            want_soft_labels=want_soft_labels,
        )
        self.sessions[key] = s
        self.metrics.sessions_opened += 1
        return s

    def submit(self, conn_id: str, msg: DraftTreeMsg) -> None:
        s = self.sessions.get((conn_id, msg.request_id))
        if s is None:
            if (conn_id, msg.request_id) in self._recently_closed_set:
                return  # a pipelined tree that crossed the client's CLOSE_GEN on the wire
            raise EngineError(f"unknown request {msg.request_id}")
        self.metrics.trees_received += 1
        if s.finished or len(s.queue) >= self.max_queue:
            s.out(self._stale(s, msg))
            return
        s.queue.append(msg)
        self._wake.set()

    def close(self, conn_id: str, request_id: int) -> None:
        s = self.sessions.pop((conn_id, request_id), None)
        if s is not None:
            self.backend.release(s.state)
            self.policy.drop(s.sid)
            key = (conn_id, request_id)
            if len(self._recently_closed) == self._recently_closed.maxlen:
                self._recently_closed_set.discard(self._recently_closed[0])
            self._recently_closed.append(key)
            self._recently_closed_set.add(key)

    def close_conn(self, conn_id: str) -> None:
        for key in [k for k in self.sessions if k[0] == conn_id]:
            self.close(*key)

    def policy_for(self, s: GenSession | None = None) -> PolicyMsg:
        base, _ = self.policy.step_model()
        per = self.policy.node_price()
        cap = self.policy.max_nodes_per_session if s is None or s.cap < 0 else s.cap
        return PolicyMsg(
            max_nodes=int(min(cap, 0xFFFF)),
            max_depth=int(self.policy.max_depth),
            max_inflight=self.max_inflight,
            load_level=round(255 * self.policy.load_level),
            allow_conditional=self.max_inflight > 1,
            verify_us_base=int(base * 1e6),
            verify_us_per_node=max(1, int(per * 1e6)),
        )

    # ------------------------------------------------------------------ loop
    async def _loop(self) -> None:
        while self._running:
            await self._wake.wait()
            self._wake.clear()
            while self._running and any(s.queue and not s.finished for s in self.sessions.values()):
                try:
                    await self.step()
                except Exception:  # pragma: no cover - never let one bad step kill serving
                    log.exception("engine step failed")
                    self.metrics.step_errors += 1

    @staticmethod
    def _stale(s: GenSession, msg: DraftTreeMsg) -> VerdictMsg:
        return VerdictMsg(
            request_id=msg.request_id,
            epoch=msg.epoch,
            new_len=len(s.state.tokens),
            stale=True,
            finished=s.finished,
            finish_reason=s.finish_reason,
        )

    async def step(self) -> int:
        """Run one verification step. Returns the number of trees verified."""
        ready = [s for s in self.sessions.values() if s.queue and not s.finished]
        if not ready:
            return 0
        caps = self.policy.allocate([s.sid for s in ready])
        work: list[tuple[GenSession, DraftTreeMsg, DraftTree]] = []
        for s in ready:
            msg = s.queue.popleft()
            if msg.conditional:
                ok = msg.assume_hash == s.chain.digest
            else:
                ok = msg.base_len == len(s.state.tokens)
            if not ok:
                self.metrics.stale_trees += 1
                s.out(self._stale(s, msg))
                continue
            sampled_req = not s.params.greedy
            tree = msg.tree
            if sampled_req and not msg.sampled and len(tree):
                # a sampled request needs draft distributions; without them decode plainly
                tree = DraftTree()
            cap = caps.get(s.sid, 0)
            tree = tree.truncated(cap, self.policy.max_depth, sampled=sampled_req and msg.sampled)
            s.rounds_since_policy += 1
            if (
                s.cap < 0
                or abs(cap - s.cap) > max(4, 0.25 * max(s.cap, 1))
                or s.rounds_since_policy >= 16
            ):
                s.cap = cap
                s.rounds_since_policy = 0
                s.out(self.policy_for(s))
            work.append((s, msg, tree))
        if not work:
            return 0
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        scores = await loop.run_in_executor(
            self._pool, self.backend.score_batch, [(s.state, t) for s, _, t in work]
        )
        dt = time.perf_counter() - t0
        n_nodes = sum(len(t) for _, _, t in work)
        self.policy.record_step(dt, n_nodes, len(work))
        self.metrics.record_step(dt, n_nodes, len(work))
        for (s, msg, tree), sc in zip(work, scores, strict=True):
            self._finish_round(s, msg, tree, sc, dt)
        return len(work)

    def _finish_round(
        self, s: GenSession, msg: DraftTreeMsg, tree: DraftTree, sc, dt: float
    ) -> None:
        p = s.params
        if p.greedy:
            res = verify_greedy(
                tree,
                int(np.argmax(sc.root_logits)),
                np.argmax(sc.node_logits, axis=1) if len(tree) else np.zeros(0, int),
            )
            final_dist = None
        else:
            root_p = process_logits(sc.root_logits, p)
            node_p = (
                np.stack([process_logits(row, p) for row in sc.node_logits])
                if len(tree)
                else np.zeros((0, len(root_p)))
            )
            res = verify_sampled(
                tree, root_p, node_p, s.rng, trust_q=self.trust_client_draft_probs
            )
            final_dist = root_p if res.final_from < 0 else node_p[res.final_from]
        kept: list[int] = []
        reason = FinishReason.NONE
        for t in res.tokens:
            kept.append(t)
            s.generated += 1
            if t in s.stop_ids:
                reason = FinishReason.STOP
                break
            if s.generated >= p.max_tokens:
                reason = FinishReason.LENGTH
                break
        if reason == FinishReason.NONE and p.stop:
            tail_tokens = s.state.tokens[s.prompt_len :][-64:] + kept
            tail = self.tokenizer.decode(tail_tokens)
            if any(stop in tail for stop in p.stop):
                reason = FinishReason.STOP
        self.backend.commit(s.state, kept)
        s.chain.extend(kept)
        accepted = res.accepted[: len(kept)]
        n_acc = min(len(accepted), len(kept))
        s.rounds += 1
        s.accepted += n_acc
        s.verified_nodes += len(tree)
        self.policy.record_round(s.sid, len(kept), len(tree))
        self.metrics.record_round(
            len(kept),
            n_acc,
            len(tree),
            msg.conditional,
            [tree.nodes[i].drafter for i in accepted],
            [n.drafter for n in tree.nodes],
        )
        soft = None
        if s.want_soft_labels and final_dist is not None:
            soft = SparseDist.from_dense(final_dist, k=8)
        elif s.want_soft_labels and p.greedy:
            row = sc.root_logits if res.final_from < 0 else sc.node_logits[res.final_from]
            soft = SparseDist.from_dense(process_logits(row, SamplingParams(temperature=1.0)), k=8)
        finished = reason != FinishReason.NONE
        if finished:
            s.finished = True
            s.finish_reason = reason
            s.queue.clear()
            self.metrics.sessions_finished += 1
        s.out(
            VerdictMsg(
                request_id=s.request_id,
                epoch=msg.epoch,
                new_len=len(s.state.tokens),
                accepted=accepted,
                tokens=kept,
                finished=finished,
                bonus=res.bonus and len(kept) == len(res.tokens),
                finish_reason=reason,
                verify_us=int(dt * 1e6),
                soft_labels=soft,
            )
        )
