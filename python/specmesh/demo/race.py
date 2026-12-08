"""``specmesh demo``: plain decoding and SpecMesh race on the same server, side by side.

Everything runs in this process: a SpecMesh server over the demo model with a simulated GPU
step, and two clients behind the same emulated network link. One decodes plainly (one token
per round trip); the other drafts on "this device" and lets the server verify. Tokens that
were drafted here and accepted are highlighted. At the end the two outputs are compared.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import textwrap
import time
from dataclasses import dataclass, field

from ..bench.netem import PROFILES, DelayedConnection
from ..client import DraftSession, Generation, WSConnection
from ..sampling import SamplingParams
from .lm import DemoBackend, DemoDrafter, DemoTokenizer

GREEN_BG = "\x1b[48;5;28;97m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
GREEN = "\x1b[32m"
CYAN = "\x1b[36m"
RESET = "\x1b[0m"


@dataclass
class Lane:
    label: str
    tokens: list[int] = field(default_factory=list)
    drafted: list[bool] = field(default_factory=list)  # per token: drafted here and accepted
    rounds: int = 0
    started: float = 0.0
    finished: float = 0.0

    def rate(self, now: float) -> float:
        end = self.finished or now
        return len(self.tokens) / max(end - self.started, 1e-6) if self.started else 0.0


async def _run_lane(
    lane: Lane, url: str, link: str, drafter: DemoDrafter | None, prompt: str, n: int
) -> None:
    ws = await WSConnection(url).connect()
    conn = DelayedConnection(ws, PROFILES[link], seed=1)
    ds = DraftSession(
        drafter,
        use_lookup=drafter is not None,
        pipelining=drafter is not None,
        bandit_seed=0,
        allowed_arms=None if drafter is not None else ["none"],
    )
    gen = Generation(
        conn,
        ds,
        SamplingParams(temperature=0.0, max_tokens=n),
        messages=[{"role": "user", "content": prompt}],
    )
    lane.started = time.perf_counter()
    seen_accepted = 0
    async for toks in gen.stream():
        acc = gen.accepted - seen_accepted
        seen_accepted = gen.accepted
        lane.tokens += toks
        lane.drafted += [i < acc for i in range(len(toks))]
        lane.rounds = gen.rounds
    lane.finished = time.perf_counter()
    await conn.close()


def _render(
    tok: DemoTokenizer, lane: Lane, width: int, lines: int, color: bool, now: float
) -> list[str]:
    """Wrap the lane's text token by token so drafted tokens can be highlighted."""
    rows: list[list[tuple[str, bool]]] = [[]]
    used = 0
    for piece, drafted in zip(tok.pieces(lane.tokens), lane.drafted, strict=True):
        if piece == "\n\n":
            piece = " ¶ "
        if not piece:
            continue
        if used + len(piece) > width and used:
            rows.append([])
            used = 0
            piece = piece.lstrip()
        rows[-1].append((piece, drafted))
        used += len(piece)
    shown = []
    for row in rows[-lines:]:
        if color:
            text = ""
            for piece, d in row:
                if d:
                    lead = piece[: len(piece) - len(piece.lstrip())]
                    text += f"{lead}{GREEN_BG}{piece.lstrip()}{RESET}"
                else:
                    text += piece
        else:
            text = "".join(p for p, _ in row)
        shown.append("  " + text)
    shown += ["  "] * (lines - len(shown))
    tpr = len(lane.tokens) / max(lane.rounds, 1)
    head = f"{lane.label:<16} {lane.rate(now):6.1f} tokens/s   {tpr:4.2f} tokens/round"
    return [f"{BOLD}{head}{RESET}" if color else head, *shown]


async def run_race(
    *,
    link: str = "4g",
    tokens: int = 160,
    prompt: str = "Speculative decoding is",
    step_ms: float = 20.0,
) -> int:
    import logging

    from aiohttp.test_utils import TestServer

    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)

    from ..server.app import ServerConfig, create_app

    tok = DemoTokenizer()
    backend = DemoBackend(
        step_base_s=step_ms / 1000, step_per_node_s=step_ms / 1000 / 200, modelled_time=True
    )
    server = TestServer(create_app(backend, tok, ServerConfig(keys_db=":memory:")))
    await server.start_server()
    url = str(server.make_url("/"))
    tty = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    color = tty and "NO_COLOR" not in os.environ
    width = max(40, min(shutil.get_terminal_size((100, 30)).columns, 110) - 4)
    lines = 5
    plain = Lane("plain decoding")
    spec = Lane("SpecMesh")
    title = (
        f"SpecMesh demo · demo model on a simulated GPU ({step_ms:.0f} ms per step) · "
        f"{link} link (~{PROFILES[link].one_way_s * 2000:.0f} ms round trip)"
    )
    print(f"{BOLD}{title}{RESET}" if color else title)
    print(f'prompt: "{prompt}"\n')
    task = asyncio.gather(
        _run_lane(plain, url, link, None, prompt, tokens),
        _run_lane(spec, url, link, DemoDrafter(eval_latency_s=0.002), prompt, tokens),
    )
    drawn = 0

    def frame() -> None:
        nonlocal drawn
        now = time.perf_counter()
        rows = [*_render(tok, plain, width, lines, color, now), ""]
        rows += _render(tok, spec, width, lines, color, now)
        if drawn:
            sys.stdout.write(f"\x1b[{drawn}F")
        sys.stdout.write("".join(f"\x1b[2K{r}\n" for r in rows))
        sys.stdout.flush()
        drawn = len(rows)

    try:
        while not task.done():
            if tty:
                frame()
            await asyncio.sleep(0.05)
        await task
        if tty:
            frame()
        else:
            for lane in (plain, spec):
                print(f"{lane.label}: {lane.rate(0):.1f} tokens/s")
                print(textwrap.indent(textwrap.fill(tok.decode(lane.tokens), width), "  "))
                print()
    finally:
        await server.close()

    same = plain.tokens == spec.tokens
    speedup = spec.rate(0) / max(plain.rate(0), 1e-9)
    drafted = sum(spec.drafted)
    check = "✓" if same else "✗"
    n_out = len(spec.tokens)
    verdict = f"{check} identical output ({n_out} tokens)" if same else f"{check} outputs differ"
    summary = f"\n{verdict} · {speedup:.1f}x faster"
    detail = f"{drafted} of {n_out} tokens were drafted on this device and accepted by the server"
    if color:
        summary = summary.replace(verdict, f"{GREEN if same else ''}{BOLD}{verdict}{RESET}")
        detail = f"{detail} {DIM}(highlighted){RESET}"
    print(summary)
    print(detail)
    print("\nnext:  specmesh serve --backend demo --simulate-rtt-ms 60")
    print("       then open http://localhost:8642/demo and race in your browser")
    return 0 if same else 1
