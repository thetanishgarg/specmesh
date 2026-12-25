"""SpecMesh server engine on top of vLLM (``specmesh serve --backend vllm``).

vLLM generates each request autonomously with continuous batching; SpecMesh's job is to
deliver client drafts to it in time and to stream its output back as SMP/1 verdicts:

* every incoming draft tree is reduced to its best chain (the builder lists each node's
  most valuable child first) and written to the shared draft board under the request id;
* vLLM's ``specmesh`` speculator reads the board each step and vLLM verifies the drafts
  with its own lossless rejection sampler;
* every output chunk becomes a verdict, tagged with the epoch of the newest tree so the
  client's bookkeeping, learning and pipelining work unchanged.

The engine never blocks generation on a client. It exposes the same interface as
:class:`specmesh.server.engine.Engine`, so the HTTP and SMP/1 front ends are shared.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

from ..algorithms.policy import PolicyController
from ..protocol import DraftTreeMsg, FinishReason, PolicyMsg, VerdictMsg
from ..sampling import SamplingParams
from ..server.engine import EngineError, Overloaded, Sender, check_open, check_tree
from ..server.metrics import Metrics
from ..tokenizers import Tokenizer
from ..tree import DraftTree
from .board import DraftBoard

log = logging.getLogger("specmesh.vllm")


def best_chain(tree: DraftTree, limit: int) -> list[int]:
    cmap = tree.children_map()
    out: list[int] = []
    cur = -1
    while cmap.get(cur) and len(out) < limit:
        cur = cmap[cur][0]
        out.append(tree.nodes[cur].token)
    return out


def to_vllm_params(sp: SamplingParams, stop_ids: list[int]) -> Any:
    from vllm import SamplingParams as VSP

    return VSP(
        temperature=sp.temperature,
        top_p=sp.top_p,
        top_k=sp.top_k if sp.top_k > 0 else 0,
        max_tokens=sp.max_tokens,
        seed=sp.seed,
        stop_token_ids=stop_ids,
        stop=list(sp.stop) or None,
    )


@dataclass
class VSession:
    conn_id: str
    request_id: int
    prompt: list[int]
    out: Sender
    key: str
    tokens: list[int] = field(default_factory=list)
    pending_epoch: int = 0
    pending_tree: DraftTree | None = None
    pending_base: int = -1
    task: asyncio.Task | None = None
    finished: bool = False
    reason: FinishReason = FinishReason.ERROR
    started: float = field(default_factory=time.monotonic)


class VLLMEngine:
    def __init__(
        self,
        llm: Any,
        tokenizer: Tokenizer,
        *,
        model_id: str,
        vocab_size: int,
        board: DraftBoard,
        num_speculative_tokens: int = 8,
        params_factory: Any = None,
        metrics: Metrics | None = None,
        max_context: int = 32768,
        max_sessions: int = 4096,
        capacity: int = 256,
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.backend = SimpleNamespace(
            model_id=model_id, vocab_size=vocab_size, eos_token_ids=tuple(tokenizer.eos_token_ids)
        )
        self.board = board
        self.k = num_speculative_tokens
        self.params_factory = params_factory or to_vllm_params
        self.metrics = metrics or Metrics()
        self.policy = PolicyController()
        self.max_context = max_context
        self.max_sessions = max_sessions
        self.capacity = capacity  # sequences vLLM batches at once (max_num_seqs)
        self.max_inflight = 1  # vLLM schedules itself; conditional trees bring nothing here
        self.sessions: dict[tuple[str, int], VSession] = {}
        self._closing: set[asyncio.Task] = set()
        self._closed: deque[tuple[str, int]] = deque(maxlen=1024)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        for s in list(self.sessions.values()):
            await self._cancel(s)
        shutdown = getattr(self.llm, "shutdown", None)
        if shutdown is not None:
            with contextlib.suppress(Exception):
                shutdown()

    @property
    def healthy(self) -> bool:
        return not getattr(self.llm, "errored", False)

    def _update_load(self) -> None:
        # vLLM schedules its own steps, so load is the share of its batch slots in use
        live = sum(not s.finished for s in self.sessions.values())
        self.policy.load_level = min(1.0, live / max(self.capacity, 1))
        self.policy._last_step = time.monotonic()

    def policy_for(self, s: Any = None) -> PolicyMsg:
        return PolicyMsg(
            max_nodes=self.k,
            max_depth=self.k,
            max_inflight=1,
            load_level=round(255 * self.policy.current_load()),
            allow_conditional=False,
            verify_us_base=10_000,
            verify_us_per_node=50,
        )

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
    ) -> VSession:
        key = (conn_id, request_id)
        if key in self.sessions:
            raise EngineError(f"request {request_id} already open on this connection")
        check_open(
            prompt,
            params,
            resumed,
            vocab_size=self.backend.vocab_size,
            max_context=self.max_context,
        )
        if len(self.sessions) >= self.max_sessions:
            raise Overloaded("server is at its session limit")
        if resumed:
            params = replace(params, max_tokens=params.max_tokens - resumed)
        s = VSession(conn_id, request_id, list(prompt), out, key=f"specmesh-{conn_id}-{request_id}")
        stop_ids = sorted(set(params.stop_token_ids) | set(self.tokenizer.eos_token_ids))
        vparams = self.params_factory(params, stop_ids)
        self.sessions[key] = s
        self.metrics.sessions_opened += 1
        self._update_load()
        s.task = asyncio.create_task(self._run(s, vparams))
        return s

    def _accepted(self, s: VSession, new: list[int], base_len: int) -> list[int]:
        """Tree nodes the new tokens confirm (for the client's calibration)."""
        tree = s.pending_tree
        if tree is None or base_len != len(s.prompt) + len(s.tokens) - len(new):
            return []
        cmap = tree.children_map()
        cur = -1
        acc: list[int] = []
        for t in new[:-1]:
            nxt = next((c for c in cmap.get(cur, []) if tree.nodes[c].token == t), None)
            if nxt is None:
                break
            acc.append(nxt)
            cur = nxt
        return acc

    async def _run(self, s: VSession, vparams: Any) -> None:
        reason = FinishReason.STOP
        try:
            async for ro in self.llm.generate(
                {"prompt_token_ids": s.prompt}, vparams, request_id=s.key
            ):
                out = ro.outputs[0]
                toks = list(out.token_ids)
                new = toks[len(s.tokens) :]
                s.tokens = toks
                finished = bool(ro.finished)
                if finished:
                    reason = (
                        FinishReason.LENGTH
                        if getattr(out, "finish_reason", "") == "length"
                        else FinishReason.STOP
                    )
                if not new and not finished:
                    continue
                acc = self._accepted(s, new, s.pending_base) if new else []
                epoch, s.pending_epoch, s.pending_tree = s.pending_epoch, 0, None
                self.metrics.record_round(len(new), len(acc), 0, False, [], [])
                s.out(
                    VerdictMsg(
                        request_id=s.request_id,
                        epoch=epoch,
                        new_len=len(s.prompt) + len(toks),
                        accepted=acc,
                        tokens=new,
                        finished=finished,
                        finish_reason=reason if finished else FinishReason.NONE,
                    )
                )
                if finished:
                    s.finished, s.reason = True, reason
                    self.metrics.sessions_finished += 1
                    break
        except asyncio.CancelledError:
            raise
        except Exception:  # surfaced to the client as an error verdict
            log.exception("vLLM generation failed")
            s.finished = True
            self.metrics.step_errors += 1
            s.out(
                VerdictMsg(
                    s.request_id,
                    s.pending_epoch,
                    len(s.prompt) + len(s.tokens),
                    finished=True,
                    finish_reason=FinishReason.ERROR,
                )
            )
        finally:
            self.board.clear(s.key)
            self._update_load()

    def submit(self, conn_id: str, msg: DraftTreeMsg) -> None:
        s = self.sessions.get((conn_id, msg.request_id))
        if s is None:
            if (conn_id, msg.request_id) in self._closed:
                return  # crossed the client's CLOSE_GEN on the wire
            raise EngineError(f"unknown request {msg.request_id}")
        check_tree(msg.tree, self.backend.vocab_size)
        self.metrics.trees_received += 1
        if s.finished:
            s.out(
                VerdictMsg(
                    s.request_id,
                    msg.epoch,
                    len(s.prompt) + len(s.tokens),
                    stale=True,
                    finished=True,
                    finish_reason=s.reason,
                )
            )
            return
        if s.pending_epoch:
            # superseded before vLLM produced output for it
            s.out(
                VerdictMsg(s.request_id, s.pending_epoch, len(s.prompt) + len(s.tokens), stale=True)
            )
        s.pending_epoch = msg.epoch
        s.pending_tree = msg.tree
        s.pending_base = msg.base_len
        chain = best_chain(msg.tree, self.k * 2)
        if chain:
            self.board.write(s.key, msg.base_len, chain, msg.epoch)
            self.metrics.nodes_verified += len(chain)

    async def _cancel(self, s: VSession) -> None:
        if s.task is not None and not s.task.done():
            s.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await s.task
            abort = getattr(self.llm, "abort", None)
            if abort is not None:
                with contextlib.suppress(Exception):
                    r = abort(s.key)
                    if asyncio.iscoroutine(r):
                        await r
        self.board.clear(s.key)

    def close(self, conn_id: str, request_id: int) -> None:
        s = self.sessions.pop((conn_id, request_id), None)
        if s is not None:
            self._closed.append((conn_id, request_id))
            self._update_load()
            task = asyncio.ensure_future(self._cancel(s))
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    def close_conn(self, conn_id: str) -> None:
        for key in [k for k in self.sessions if k[0] == conn_id]:
            self.close(*key)


def build_vllm_engine(
    model: str,
    tokenizer: Tokenizer,
    *,
    num_speculative_tokens: int = 8,
    board_name: str | None = None,
    engine_kwargs: dict[str, Any] | None = None,
    max_context: int | None = None,
) -> VLLMEngine:
    """Create the draft board, start vLLM with the ``specmesh`` speculator, wrap it."""
    import os

    from . import BOARD_NAME_ENV, DEFAULT_BOARD, register

    # one board per server process: a fixed name would let two servers on one host (one per
    # GPU, say) delete each other's
    name = board_name or os.environ.get(BOARD_NAME_ENV) or f"{DEFAULT_BOARD}-{os.getpid()}"
    os.environ[BOARD_NAME_ENV] = name  # inherited by vLLM worker processes
    board = DraftBoard(name, create=True)
    register()
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.worker.gpu.spec_decode.speculator_config import registered_speculative_methods

    if "specmesh" not in registered_speculative_methods():
        raise RuntimeError("could not register the specmesh speculator with this vLLM version")
    args = AsyncEngineArgs(
        model=model,
        speculative_config={"method": "specmesh", "num_speculative_tokens": num_speculative_tokens},
        **(engine_kwargs or {}),
    )
    llm = AsyncLLM.from_engine_args(args)
    model_len = int(getattr(llm.model_config, "max_model_len", 0) or 32768)
    sched = getattr(getattr(llm, "vllm_config", None), "scheduler_config", None)
    vocab = int(getattr(llm.model_config, "get_vocab_size", lambda: tokenizer.vocab_size)())
    return VLLMEngine(
        llm,
        tokenizer,
        model_id=model,
        vocab_size=vocab,
        board=board,
        num_speculative_tokens=num_speculative_tokens,
        max_context=min(model_len, max_context or model_len),
        capacity=int(getattr(sched, "max_num_seqs", 0) or 256),
    )
