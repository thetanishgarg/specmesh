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
from ..sampling import SamplingParams, SparseDist, process_logits, softmax
from ..tokenizers import Tokenizer
from ..tree import DraftTree
from ..verify import verify_coupled, verify_greedy, verify_sampled
from .metrics import Metrics

log = logging.getLogger("specmesh.engine")

Sender = Callable[[Message], None]
REAP_INTERVAL_S = 15.0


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
    last_active: float = field(default_factory=time.monotonic)
    created: float = field(default_factory=time.monotonic)

    @property
    def sid(self) -> str:
        return f"{self.conn_id}:{self.request_id}"


class EngineError(Exception):
    """A request the engine refuses; ``code`` is the SMP/1 ERROR code."""

    code = "request"


class Overloaded(EngineError):
    """The server is full; the same request may succeed later."""

    code = "overloaded"


def check_open(
    prompt: list[int], params: SamplingParams, resumed: int, *, vocab_size: int, max_context: int
) -> None:
    """Refuse a request that cannot be served, before any model work."""
    if not prompt:
        raise EngineError("empty prompt")
    if not 0 <= resumed < len(prompt):
        raise EngineError("resume_from must leave at least one prompt token")
    if resumed >= params.max_tokens:
        raise EngineError("resume_from must be below max_tokens")
    total = len(prompt) - resumed + params.max_tokens
    if total > max_context:
        raise EngineError(
            f"prompt plus max_tokens is {total} tokens; this server's context is {max_context}"
        )
    bad = next((t for t in prompt if not 0 <= t < vocab_size), None)
    if bad is not None:
        raise EngineError(f"token id {bad} outside the vocabulary")


def check_tree(tree: DraftTree, vocab_size: int) -> None:
    """Refuse trees naming tokens the target does not have (they would crash its forward)."""
    if any(n.token >= vocab_size for n in tree.nodes):
        raise EngineError("draft token outside the target's vocabulary")
    for q in (tree.root_q, *(n.child_q for n in tree.nodes)):
        if q is not None and max(q.tokens) >= vocab_size:
            raise EngineError("draft distribution outside the target's vocabulary")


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
        max_sessions_per_conn: int = 256,
        session_idle_s: float = 600.0,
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
        self.max_sessions_per_conn = max_sessions_per_conn
        self.session_idle_s = session_idle_s
        # Sampled requests are verified by coupled sampling (exact whatever a client sends)
        # unless the operator trusts every client's reported draft distributions.
        self.trust_client_draft_probs = trust_client_draft_probs
        self._opening: set[tuple[str, int]] = set()
        self._reaper: asyncio.Task | None = None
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
            self._reaper = asyncio.create_task(self._reap_loop(), name="specmesh-reaper")

    @property
    def healthy(self) -> bool:
        """False when the verification loop has died and no request can make progress."""
        return self._task is not None and not self._task.done()

    async def stop(self) -> None:
        self._running = False
        self._wake.set()
        for t in (self._task, self._reaper):
            if t is not None:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await t
        self._task = self._reaper = None
        for s in list(self.sessions.values()):
            if not s.finished:
                s.finished, s.finish_reason = True, FinishReason.ERROR
                s.out(
                    VerdictMsg(
                        s.request_id,
                        0,
                        len(s.state.tokens),
                        stale=True,
                        finished=True,
                        finish_reason=FinishReason.ERROR,
                    )
                )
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
        resumed: int = 0,
    ) -> GenSession:
        """Prefill ``prompt`` and register the generation.

        ``resumed``: the last ``resumed`` prompt tokens are output this request already
        produced on a connection that was lost. They count towards ``max_tokens``, stop
        strings and the seeded random stream, so the continuation is the one the original
        generation would have had.
        """
        key = (conn_id, request_id)
        if key in self.sessions or key in self._opening:
            raise EngineError(f"request {request_id} already open on this connection")
        check_open(
            prompt,
            params,
            resumed,
            vocab_size=self.backend.vocab_size,
            max_context=self.max_context,
        )
        if len(self.sessions) + len(self._opening) >= self.max_sessions:
            raise Overloaded("server is at its session limit")
        mine = sum(k[0] == conn_id for k in (*self.sessions, *self._opening))
        if conn_id != "openai" and mine >= self.max_sessions_per_conn:
            raise Overloaded("too many open generations on this connection")
        loop = asyncio.get_running_loop()
        self._opening.add(key)
        try:
            state = await loop.run_in_executor(self._pool, self.backend.new_state, prompt)
        except (ValueError, RuntimeError, MemoryError) as e:
            log.exception("prefill failed")
            raise EngineError(f"prefill failed: {type(e).__name__}") from e
        finally:
            self._opening.discard(key)
        stop_ids = (
            frozenset(params.stop_token_ids)
            | frozenset(self.backend.eos_token_ids)
            | frozenset(self.tokenizer.eos_token_ids)
        )
        s = GenSession(
            conn_id=conn_id,
            request_id=request_id,
            params=params,
            rng=params.rng(skip=resumed),
            state=state,
            prompt_len=len(prompt) - resumed,
            chain=ChainHash(prompt),
            out=out,
            stop_ids=stop_ids,
            want_soft_labels=want_soft_labels,
            generated=resumed,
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
        check_tree(msg.tree, self.backend.vocab_size)
        self.metrics.trees_received += 1
        s.last_active = time.monotonic()
        if s.finished or len(s.queue) >= self.max_queue:
            s.out(self._stale(s, msg))
            return
        s.queue.append(msg)
        self._wake.set()

    def close(self, conn_id: str, request_id: int) -> None:
        s = self.sessions.pop((conn_id, request_id), None)
        if s is not None:
            self._release(s)
            self.policy.drop(s.sid)
            key = (conn_id, request_id)
            if len(self._recently_closed) == self._recently_closed.maxlen:
                self._recently_closed_set.discard(self._recently_closed[0])
            self._recently_closed.append(key)
            self._recently_closed_set.add(key)

    def _release(self, s: GenSession) -> None:
        # on the backend thread, so it cannot free a cache that a running step is using
        with contextlib.suppress(RuntimeError):  # the pool is gone once the engine stops
            self._pool.submit(self.backend.release, s.state)

    def _fail(self, s: GenSession, msg: DraftTreeMsg, err: BaseException | None) -> None:
        """End one generation with an error verdict; the others carry on."""
        log.error("request %s failed", s.sid, exc_info=err)
        self.metrics.step_errors += 1
        self._finish(s, FinishReason.ERROR)
        s.out(self._stale(s, msg))

    def _finish(self, s: GenSession, reason: FinishReason) -> None:
        s.finished = True
        s.finish_reason = reason
        s.queue.clear()
        self.metrics.sessions_finished += 1
        self._release(s)  # do not hold a KV cache until the client says CLOSE_GEN

    def reap_idle(self, now: float | None = None) -> int:
        """End generations whose client stopped sending trees; frees their KV caches."""
        now = time.monotonic() if now is None else now
        idle = [
            s
            for s in self.sessions.values()
            if not s.queue and now - s.last_active > self.session_idle_s
        ]
        for s in idle:
            if not s.finished:
                self._finish(s, FinishReason.CANCELLED)
                s.out(
                    VerdictMsg(
                        s.request_id,
                        0,
                        len(s.state.tokens),
                        stale=True,
                        finished=True,
                        finish_reason=FinishReason.CANCELLED,
                    )
                )
            self.close(s.conn_id, s.request_id)
        return len(idle)

    async def _reap_loop(self) -> None:
        while self._running:
            await asyncio.sleep(REAP_INTERVAL_S)
            self.reap_idle()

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
            load_level=round(255 * self.policy.current_load()),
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
        scores: list
        try:
            scores = await loop.run_in_executor(
                self._pool, self.backend.score_batch, [(s.state, t) for s, _, t in work]
            )
        except Exception as e:  # the backend could not say which request was at fault
            scores = [e] * len(work)
        dt = time.perf_counter() - t0
        n_nodes = sum(len(t) for _, _, t in work)
        self.policy.record_step(dt, n_nodes, len(work))
        self.metrics.record_step(dt, n_nodes, len(work))
        for (s, msg, tree), sc in zip(work, scores, strict=True):
            if self.sessions.get((s.conn_id, s.request_id)) is not s:
                continue  # closed while the step was running
            if isinstance(sc, Exception):
                self._fail(s, msg, sc)
                continue
            try:
                self._finish_round(s, msg, tree, sc, dt)
            except Exception as e:
                self._fail(s, msg, e)
        return len(work)

    def _hits_stop(self, s: GenSession, new: list[int]) -> bool:
        """Checked token by token, so the output ends at the same token however it was drafted."""
        # every token adds at least one byte, so this tail covers the longest stop string
        n = 4 * max(len(x) for x in s.params.stop) + 8
        old = s.state.tokens[s.prompt_len :]
        text = self.tokenizer.decode((old[-n:] + new)[-n - 1 :])
        return any(x in text for x in s.params.stop)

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
            cache: dict[int, np.ndarray] = {}

            def node_p(i: int) -> np.ndarray:
                # sorting a 150k vocabulary per node adds up: only for nodes that are reached
                if i not in cache:
                    cache[i] = process_logits(sc.node_logits[i], p)
                return cache[i]

            coupled = not self.trust_client_draft_probs or p.seed is not None
            res = (verify_coupled if coupled else verify_sampled)(tree, root_p, node_p, s.rng)
            final_dist = root_p if res.final_from < 0 else node_p(res.final_from)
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
            if p.stop and self._hits_stop(s, kept):
                reason = FinishReason.STOP
            if reason != FinishReason.NONE:
                break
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
            soft = SparseDist.from_dense(softmax(row), k=8)
        finished = reason != FinishReason.NONE
        if finished:
            self._finish(s, reason)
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
