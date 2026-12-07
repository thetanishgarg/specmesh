"""Server metrics: Prometheus text exposition and a JSON snapshot for the dashboard."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class Metrics:
    started: float = field(default_factory=time.time)
    steps: int = 0
    step_seconds_total: float = 0.0
    nodes_verified: int = 0
    rounds: int = 0
    tokens_committed: int = 0
    drafts_accepted: int = 0
    conditional_rounds: int = 0
    trees_received: int = 0
    stale_trees: int = 0
    step_errors: int = 0
    sessions_opened: int = 0
    sessions_finished: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    http_requests: int = 0
    accepted_by_drafter: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    proposed_by_drafter: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    _recent: deque = field(default_factory=lambda: deque(maxlen=512))  # (t, tokens, seconds)
    _step_times: deque = field(default_factory=lambda: deque(maxlen=512))

    def record_step(self, seconds: float, nodes: int, trees: int) -> None:
        self.steps += 1
        self.step_seconds_total += seconds
        self.nodes_verified += nodes
        self._step_times.append(seconds)

    def record_round(
        self,
        committed: int,
        accepted: int,
        nodes: int,
        conditional: bool,
        accepted_drafters: list[int],
        proposed_drafters: list[int],
    ) -> None:
        self.rounds += 1
        self.tokens_committed += committed
        self.drafts_accepted += accepted
        if conditional:
            self.conditional_rounds += 1
        for d in accepted_drafters:
            self.accepted_by_drafter[d] += 1
        for d in proposed_drafters:
            self.proposed_by_drafter[d] += 1
        self._recent.append((time.time(), committed))

    def tokens_per_second(self, window: float = 10.0) -> float:
        now = time.time()
        toks = sum(c for t, c in self._recent if now - t <= window)
        return toks / window

    def snapshot(self, active_sessions: int = 0, extra: dict | None = None) -> dict:
        steps = max(self.steps, 1)
        rounds = max(self.rounds, 1)
        st = sorted(self._step_times)
        p95 = st[int(0.95 * (len(st) - 1))] if st else 0.0
        out = {
            "uptime_s": time.time() - self.started,
            "active_sessions": active_sessions,
            "sessions_opened": self.sessions_opened,
            "rounds": self.rounds,
            "tokens_committed": self.tokens_committed,
            "tokens_per_round": self.tokens_committed / rounds,
            "drafts_accepted": self.drafts_accepted,
            "nodes_verified": self.nodes_verified,
            "acceptance_per_node": self.drafts_accepted / max(self.nodes_verified, 1),
            "conditional_rounds": self.conditional_rounds,
            "stale_trees": self.stale_trees,
            "steps": self.steps,
            "mean_step_ms": 1000 * self.step_seconds_total / steps,
            "p95_step_ms": 1000 * p95,
            "tokens_per_second": self.tokens_per_second(),
            "target_steps_saved": max(self.tokens_committed - self.rounds, 0),
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "bytes_per_token": (self.bytes_in + self.bytes_out) / max(self.tokens_committed, 1),
            "acceptance_by_drafter": {
                str(d): self.accepted_by_drafter.get(d, 0) / n
                for d, n in self.proposed_by_drafter.items()
                if n
            },
        }
        if extra:
            out.update(extra)
        return out

    def prometheus(self, active_sessions: int = 0, extra: dict | None = None) -> str:
        s = self.snapshot(active_sessions, extra)
        lines = []

        def g(name: str, value: float, help_: str, kind: str = "gauge", labels: str = "") -> None:
            lines.append(f"# HELP specmesh_{name} {help_}")
            lines.append(f"# TYPE specmesh_{name} {kind}")
            lines.append(f"specmesh_{name}{labels} {value}")

        g("active_sessions", s["active_sessions"], "Open generations.")
        g("rounds_total", self.rounds, "Verification rounds.", "counter")
        g("tokens_committed_total", self.tokens_committed, "Tokens committed.", "counter")
        g("drafts_accepted_total", self.drafts_accepted, "Draft tokens accepted.", "counter")
        g("nodes_verified_total", self.nodes_verified, "Draft tree nodes verified.", "counter")
        g(
            "conditional_rounds_total",
            self.conditional_rounds,
            "Rounds verified from conditional trees.",
            "counter",
        )
        g("stale_trees_total", self.stale_trees, "Trees discarded as stale.", "counter")
        g("steps_total", self.steps, "Engine steps.", "counter")
        g("step_seconds_total", self.step_seconds_total, "Time spent in engine steps.", "counter")
        g("tokens_per_round", s["tokens_per_round"], "Mean committed tokens per round.")
        g("p95_step_seconds", s["p95_step_ms"] / 1000, "p95 engine step time.")
        g("bytes_total", self.bytes_in + self.bytes_out, "Protocol bytes in and out.", "counter")
        for k in ("budget", "load_level"):
            if extra and k in extra:
                g(f"policy_{k}", extra[k], f"Policy controller {k}.")
        for d, rate in s["acceptance_by_drafter"].items():
            lines.append(f'specmesh_acceptance_by_drafter{{drafter="{d}"}} {rate}')
        return "\n".join(lines) + "\n"
