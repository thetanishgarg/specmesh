"""Load-aware server policy (algorithm A4).

Speculation pays when the GPU is memory-bound and loses when it is compute-bound, so the
server rations verification work:

1. a global per-step budget of verified tree nodes follows additive-increase /
   multiplicative-decrease control around a target step time;
2. the budget is split across sessions by water-filling on *round-weighted* efficiency
   (committed tokens per verified node, averaged over rounds). Under persistent acceptance
   the round average is what governs throughput (preprint, Proposition 3);
3. sessions whose efficiency is too low to pay for verification are moved to the
   no-draft path, with an occasional probe so they can earn their way back;
4. a linear model ``step_time = base + per_node * nodes`` is fitted online and sent to
   clients, which use it as the server cost in their tree builders.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class SessionEff:
    eff: float = 1.0  # committed tokens per verified node (round-weighted EMA)
    rounds: int = 0
    probe_in: int = 0


@dataclass
class PolicyController:
    target_step_s: float = 0.05
    max_budget: int = 4096
    min_budget: int = 8
    additive: float = 16.0
    multiplicative: float = 0.7
    max_nodes_per_session: int = 128
    max_depth: int = 16
    min_efficiency: float = 0.08
    probe_every: int = 20
    ema: float = 0.1
    budget: float = 256.0
    sessions: dict[str, SessionEff] = field(default_factory=dict)
    # online least squares for step_time = base + per_node * nodes
    _sxx: float = 0.0
    _sx: float = 0.0
    _sy: float = 0.0
    _sxy: float = 0.0
    _n: float = 0.0
    load_level: float = 0.0
    sessions_per_step: float = 1.0
    load_half_life_s: float = 5.0
    _last_step: float = field(default_factory=time.monotonic)

    def current_load(self) -> float:
        """``load_level``, fading while no steps run. Without the fade an idle server would
        report its last busy step forever and an autoscaler would never scale down."""
        idle = max(time.monotonic() - self._last_step - 1.0, 0.0)
        return self.load_level * 0.5 ** (idle / self.load_half_life_s)

    def record_step(self, seconds: float, nodes: int, sessions: int = 1) -> None:
        """AIMD on the budget after every engine step that verified ``nodes`` nodes."""
        self.sessions_per_step += 0.1 * (max(sessions, 1) - self.sessions_per_step)
        if seconds > self.target_step_s:
            self.budget = max(self.min_budget, self.budget * self.multiplicative)
        elif seconds < 0.9 * self.target_step_s:
            self.budget = min(self.max_budget, self.budget + self.additive)
        self.load_level = min(1.0, seconds / self.target_step_s)
        self._last_step = time.monotonic()
        d = 0.99
        self._n = self._n * d + 1
        self._sx = self._sx * d + nodes
        self._sy = self._sy * d + seconds
        self._sxx = self._sxx * d + nodes * nodes
        self._sxy = self._sxy * d + nodes * seconds

    def step_model(self) -> tuple[float, float]:
        """(base seconds, seconds per node) from the online fit."""
        n = self._n
        if n < 2:
            return self.target_step_s * 0.5, 1e-4
        var = self._sxx / n - (self._sx / n) ** 2
        if var <= 1e-9:
            return self._sy / n, 1e-4
        slope = (self._sxy / n - (self._sx / n) * (self._sy / n)) / var
        slope = max(slope, 1e-7)
        base = max(self._sy / n - slope * self._sx / n, 1e-5)
        return base, slope

    def node_price(self) -> float:
        """Seconds of *user* time one extra verified node costs.

        In a batched step every session waits for every node, so a node's price is the
        per-node step time multiplied by the number of sessions sharing the step. Clients
        use it as the server cost in their tree builders, which makes trees shrink as load
        grows (the shadow price of the shared GPU).
        """
        _, per = self.step_model()
        return per * max(self.sessions_per_step, 1.0)

    def record_round(self, sid: str, committed: int, verified_nodes: int) -> None:
        s = self.sessions.setdefault(sid, SessionEff())
        if verified_nodes > 0:
            # committed includes the one token every round yields; credit drafts only
            x = max(committed - 1, 0) / verified_nodes
            s.eff += self.ema * (x - s.eff)
        s.rounds += 1

    def drop(self, sid: str) -> None:
        self.sessions.pop(sid, None)

    def allocate(self, active: list[str]) -> dict[str, int]:
        """Per-session node caps for the next step (water-filling on efficiency)."""
        caps: dict[str, int] = {}
        weights: dict[str, float] = {}
        for sid in active:
            s = self.sessions.setdefault(sid, SessionEff())
            if s.rounds >= 5 and s.eff < self.min_efficiency:
                s.probe_in -= 1
                if s.probe_in <= 0:
                    s.probe_in = self.probe_every
                    caps[sid] = 4  # probe
                else:
                    caps[sid] = 0
            else:
                weights[sid] = max(s.eff, 1e-3)
        remaining = max(self.budget - sum(caps.values()), 0.0)
        pending = dict(weights)
        while pending and remaining > 1e-9:
            total = sum(pending.values())
            done = []
            spent = 0.0
            for sid, w in pending.items():
                share = remaining * w / total
                room = self.max_nodes_per_session - caps.get(sid, 0)
                give = min(share, room)
                caps[sid] = caps.get(sid, 0) + give  # type: ignore[assignment]
                spent += give
                if give >= room - 1e-9:
                    done.append(sid)
            remaining -= spent
            for sid in done:
                pending.pop(sid)
            if not done:
                break
        return {sid: int(caps.get(sid, 0)) for sid in active}
