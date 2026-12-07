"""Benchmark harness.

``run_sim`` runs the whole stack: a SpecMesh server (in its own process, standing in for the
GPU machine) over a toy backend whose step time models a memory-bound GPU
(``base + per_node * tokens`` per batched step), many concurrent clients behind emulated
network links, and several strategies:

* ``plain``     no drafting; every token costs a round trip and a target step
* ``naive``     remote speculative decoding as in the literature's baseline: a fixed-length
                linear draft, stop-and-wait, no pipelining, no adaptivity
* ``specmesh``  latency-optimal trees, pipelining, regime-aware stopping, drafter bandit

It reports per-user throughput, time per output token, tokens per round, verified nodes per
committed token, bytes per token and server utilisation, and finds the largest number of
concurrent users each strategy serves within a time-per-output-token target.

``run_remote`` drives a real server (for example vLLM on a GPU) with the same client.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..algorithms.tree_builder import BuildLimits, BuiltTree, CostModel, TreeBuilder
from ..client.connection import Connection, WSConnection
from ..client.generation import DraftSession, Generation, SessionStats
from ..drafters.base import Drafter
from ..drafters.toy import ToyDrafter, ToySpec
from ..sampling import SamplingParams
from ..tree import DraftTree
from .netem import PROFILES, DelayedConnection, LinkProfile


class ChainBuilder(TreeBuilder):
    """Fixed-length linear drafts (the naive remote speculative decoding baseline)."""

    def __init__(self, gamma: int) -> None:
        super().__init__(limits=BuildLimits(max_nodes=gamma, max_depth=gamma))
        self.gamma = gamma

    def build(self, context, drafter, params, *, lam, belief, cost, limits=None) -> BuiltTree:  # type: ignore[override]
        t0 = time.perf_counter()
        tree = DraftTree()
        ctx = list(context)
        parent = -1
        rng = np.random.default_rng()
        n = min(self.gamma, (limits or self.limits).max_nodes)
        for _ in range(n):
            try:
                q = drafter.dist(ctx, params)
            except LookupError:
                break
            if params.greedy:
                tok = q.top()[0]
            else:
                tree.set_child_q(parent, q)
                tok = q.sample(rng)
            parent = tree.add(parent, tok, drafter=drafter.drafter_id, path_value=1.0)
            ctx.append(tok)
        b = BuiltTree(tree, seconds=time.perf_counter() - t0)
        b.feats = []
        return b


@dataclass
class StrategyResult:
    strategy: str
    link: str
    users: int
    tokens: int = 0
    wall_s: float = 0.0
    tokens_per_s_total: float = 0.0
    tokens_per_s_user: float = 0.0
    tpot_ms_mean: float = 0.0
    tpot_ms_p95: float = 0.0
    tokens_per_round: float = 0.0
    nodes_per_token: float = 0.0
    bytes_per_token: float = 0.0
    server_busy: float = 0.0
    conditional_hit_rate: float = 0.0
    arms: dict[str, int] = field(default_factory=dict)


def _session(strategy: str, drafter: Drafter | None, gamma: int) -> DraftSession:
    if strategy == "plain":
        return DraftSession(None, use_lookup=False, pipelining=False, bandit_seed=0)
    if strategy == "naive":
        return DraftSession(
            drafter,
            use_lookup=False,
            pipelining=False,
            builder=ChainBuilder(gamma),
            allowed_arms=["neural"],
            bandit_seed=0,
        )
    if strategy == "specmesh":
        return DraftSession(drafter, pipelining=True, bandit_seed=0)
    raise ValueError(f"unknown strategy {strategy}")


async def _one_user(
    conn: Connection,
    ds: DraftSession,
    prompt: list[int],
    params: SamplingParams,
    tpots: list[float],
) -> int:
    gen = Generation(conn, ds, params, prompt_tokens=prompt)
    t0 = time.perf_counter()
    n = 0
    async for toks in gen.stream():
        n += len(toks)
    if n:
        tpots.append((time.perf_counter() - t0) / n)
    return n


async def run_strategy(
    url: str,
    strategy: str,
    link: LinkProfile,
    users: int,
    *,
    drafter_factory: Any,
    prompts: Sequence[list[int]],
    params: SamplingParams,
    gamma: int = 4,
    requests_per_user: int = 2,
    stats_fn: Any = None,
    warmup_requests: int = 0,
) -> StrategyResult:
    tpots: list[float] = []
    sessions: list[DraftSession] = []
    conns: list[Connection] = []
    for u in range(users):
        ws = await WSConnection(url).connect()
        conns.append(DelayedConnection(ws, link, seed=u))
        sessions.append(_session(strategy, drafter_factory(), gamma))
    if warmup_requests:
        # devices are long-lived: let each one learn (calibration, bandit) before timing
        async def warm(u: int) -> None:
            for w in range(warmup_requests):
                p = prompts[-1 - (u * warmup_requests + w) % len(prompts)]
                await _one_user(conns[u], sessions[u], p, params, [])

        await asyncio.gather(*(warm(u) for u in range(users)))
        for sess in sessions:
            sess.stats = SessionStats()
    before = await stats_fn() if stats_fn else None
    t0 = time.perf_counter()

    async def user(u: int) -> int:
        tot = 0
        for r in range(requests_per_user):
            prompt = prompts[(u * requests_per_user + r) % len(prompts)]
            tot += await _one_user(conns[u], sessions[u], prompt, params, tpots)
        return tot

    counts = await asyncio.gather(*(user(u) for u in range(users)))
    wall = time.perf_counter() - t0
    after = await stats_fn() if stats_fn else None
    for c in conns:
        await c.close()
    for s in sessions:
        s.pool.shutdown(wait=False)
    tokens = sum(counts)
    rounds = sum(s.stats.rounds for s in sessions) or 1
    nodes = sum(s.stats.nodes_sent for s in sessions)
    cond_sent = sum(s.stats.conditional_sent for s in sessions)
    cond_hit = sum(s.stats.conditional_hits for s in sessions)
    arms: dict[str, int] = {}
    for s in sessions:
        for k, v in s.stats.arm_pulls.items():
            arms[k] = arms.get(k, 0) + v
    tp = sorted(tpots)
    res = StrategyResult(
        strategy=strategy,
        link=link.name,
        users=users,
        tokens=tokens,
        wall_s=wall,
        tokens_per_s_total=tokens / wall,
        tokens_per_s_user=tokens / wall / users,
        tpot_ms_mean=1000 * statistics.fmean(tp) if tp else 0.0,
        tpot_ms_p95=1000 * tp[int(0.95 * (len(tp) - 1))] if tp else 0.0,
        tokens_per_round=tokens / rounds,
        nodes_per_token=nodes / max(tokens, 1),
        conditional_hit_rate=cond_hit / cond_sent if cond_sent else 0.0,
        arms=arms,
    )
    if before and after:
        res.bytes_per_token = (
            after["bytes_in"] + after["bytes_out"] - before["bytes_in"] - before["bytes_out"]
        ) / max(tokens, 1)
        res.server_busy = (
            (after["steps"] * after["mean_step_ms"] - before["steps"] * before["mean_step_ms"])
            / 1000
            / wall
        )
    return res


@dataclass
class SimConfig:
    vocab_size: int = 512
    step_base_ms: float = 20.0
    step_per_token_ms: float = 0.15
    drafter_noise: float = 0.3
    draft_ms: float = 3.0  # modelled drafter forward time on the device
    max_tokens: int = 64
    temperature: float = 0.0
    links: tuple[str, ...] = ("wifi", "4g")
    strategies: tuple[str, ...] = ("plain", "naive", "specmesh")
    users: tuple[int, ...] = (1, 4, 16)
    gamma: int = 4
    requests_per_user: int = 2
    warmup_requests: int = 1  # untimed, per user, before measuring (all strategies)
    tpot_target_ms: float = 60.0


async def run_sim(cfg: SimConfig) -> dict[str, Any]:
    spec = ToySpec(vocab_size=cfg.vocab_size)
    # the simulated GPU server runs in its own process, so client work cannot slow it down
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "specmesh.bench.toyserver",
        json.dumps(asdict(cfg)),
        stdout=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None
    line = await asyncio.wait_for(proc.stdout.readline(), 60)
    port = int(line.decode().strip())
    url = f"http://127.0.0.1:{port}/"
    import aiohttp

    http = aiohttp.ClientSession()

    async def stats() -> dict:
        async with http.get(url + "api/stats") as r:
            return dict(await r.json())

    rng = np.random.default_rng(0)
    prompts = [rng.integers(1, cfg.vocab_size, size=8).tolist() for _ in range(64)]
    params = SamplingParams(temperature=cfg.temperature, max_tokens=cfg.max_tokens, seed=0)
    results: list[StrategyResult] = []
    try:
        for link in cfg.links:
            for strategy in cfg.strategies:
                for users in cfg.users:
                    r = await run_strategy(
                        url,
                        strategy,
                        PROFILES[link],
                        users,
                        drafter_factory=lambda: ToyDrafter(
                            spec, noise=cfg.drafter_noise, eval_latency_s=cfg.draft_ms / 1000
                        ),
                        prompts=prompts,
                        params=params,
                        gamma=cfg.gamma,
                        requests_per_user=cfg.requests_per_user,
                        warmup_requests=cfg.warmup_requests,
                        stats_fn=stats,
                    )
                    results.append(r)
    finally:
        await http.close()
        proc.terminate()
        await proc.wait()
    capacity: dict[str, dict[str, int]] = {}
    for link in cfg.links:
        capacity[link] = {}
        for strategy in cfg.strategies:
            ok = [
                r.users
                for r in results
                if r.link == link and r.strategy == strategy and r.tpot_ms_p95 <= cfg.tpot_target_ms
            ]
            capacity[link][strategy] = max(ok) if ok else 0
    return {
        "config": asdict(cfg),
        "results": [asdict(r) for r in results],
        "capacity_at_tpot_target": capacity,
    }


async def run_remote(
    url: str,
    *,
    drafter: Drafter | None,
    prompts: Sequence[str],
    users: int,
    link: str = "lan",
    max_tokens: int = 128,
    temperature: float = 0.0,
    strategy: str = "specmesh",
    api_key: str | None = None,
) -> StrategyResult:
    """Benchmark a real server with real prompts (chat messages)."""
    tpots: list[float] = []
    ds = _session(strategy, drafter, 4)
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    ws = await WSConnection(url, api_key=api_key).connect()
    conn: Connection = DelayedConnection(ws, PROFILES[link]) if link != "lan" else ws
    t0 = time.perf_counter()

    async def one(p: str) -> int:
        gen = Generation(conn, ds, params, messages=[{"role": "user", "content": p}])
        t = time.perf_counter()
        n = 0
        async for toks in gen.stream():
            n += len(toks)
        if n:
            tpots.append((time.perf_counter() - t) / n)
        return n

    sem = asyncio.Semaphore(users)

    async def guarded(p: str) -> int:
        async with sem:
            return await one(p)

    counts = await asyncio.gather(*(guarded(p) for p in prompts))
    wall = time.perf_counter() - t0
    await conn.close()
    tokens = sum(counts)
    tp = sorted(tpots)
    return StrategyResult(
        strategy=strategy,
        link=link,
        users=users,
        tokens=tokens,
        wall_s=wall,
        tokens_per_s_total=tokens / wall,
        tokens_per_s_user=tokens / wall / users,
        tpot_ms_mean=1000 * statistics.fmean(tp) if tp else 0.0,
        tpot_ms_p95=1000 * tp[int(0.95 * (len(tp) - 1))] if tp else 0.0,
        tokens_per_round=tokens / max(ds.stats.rounds, 1),
        nodes_per_token=ds.stats.nodes_sent / max(tokens, 1),
        conditional_hit_rate=ds.stats.conditional_hits / max(ds.stats.conditional_sent, 1),
        arms=dict(ds.stats.arm_pulls),
    )


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "| link | strategy | users | tok/s per user | TPOT p95 (ms) | tokens/round "
        "| nodes/token | bytes/token | server busy |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['link']} | {r['strategy']} | {r['users']} | {r['tokens_per_s_user']:.1f} | "
            f"{r['tpot_ms_p95']:.1f} | {r['tokens_per_round']:.2f} | {r['nodes_per_token']:.2f} | "
            f"{r['bytes_per_token']:.0f} | {100 * r['server_busy']:.0f}% |"
        )
    cap = report.get("capacity_at_tpot_target", {})
    if cap:
        target = report["config"]["tpot_target_ms"]
        lines += [
            "",
            f"Users served within p95 TPOT <= {target:.0f} ms (largest tested level):",
            "",
        ]
        lines.append("| link | " + " | ".join(next(iter(cap.values())).keys()) + " |")
        lines.append("| --- |" + " --- |" * len(next(iter(cap.values()))))
        for link, row in cap.items():
            lines.append(f"| {link} | " + " | ".join(str(v) for v in row.values()) + " |")
    return "\n".join(lines) + "\n"


def main_sim(cfg: SimConfig, out_json: str | None = None) -> dict[str, Any]:
    report = asyncio.run(run_sim(cfg))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(report, f, indent=1)
    return report


__all__ = [
    "ChainBuilder",
    "CostModel",
    "SimConfig",
    "StrategyResult",
    "main_sim",
    "run_remote",
    "run_sim",
    "to_markdown",
]
