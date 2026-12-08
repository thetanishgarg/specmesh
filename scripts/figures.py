# ruff: noqa: E501
"""Regenerate the README figures from real runs.

    pip install matplotlib scipy
    python scripts/figures.py            # writes docs/assets/*.svg

* bench-throughput / bench-capacity: from docs/bench/sim-results.json (`specmesh bench sim`).
* proof-sampled: runs sampled verification 60,000 times and compares the distribution of
  the first output token with the target model's and the draft model's distributions.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chisquare

from specmesh.sampling import SparseDist, sample_dense
from specmesh.tree import DraftTree
from specmesh.verify import verify_sampled

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"

THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        # categorical slots 1-3 of the reference palette (validated as a set)
        "specmesh": "#257de0",
        "naive": "#f47230",
        "plain": "#00b894",
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2a2f36",
        "specmesh": "#338ced",
        "naive": "#e76624",
        "plain": "#00a888",
    },
}
LABELS = {"plain": "No drafting", "naive": "Fixed 4-token chain", "specmesh": "SpecMesh"}


def style(ax, t) -> None:  # type: ignore[no-untyped-def]
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=9)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def throughput(results: list[dict], mode: str) -> None:
    t = THEMES[mode]
    links = [
        ("wifi", "Wi-Fi (~15 ms RTT)"),
        ("4g", "4G (~60 ms)"),
        ("cross-region", "Cross-region (~80 ms)"),
    ]
    users = [1, 4, 16]
    strategies = ["plain", "naive", "specmesh"]
    R = {(r["link"], r["strategy"], r["users"]): r["tokens_per_s_user"] for r in results}
    ymax = max(R.values()) * 1.18
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, facecolor=t["surface"])
    w = 0.26
    for ax, (link, title) in zip(axes, links, strict=True):
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.6, len(users) - 0.4)
        style(ax, t)
        for k, s in enumerate(strategies):
            xs = [i + (k - 1) * (w + 0.02) for i in range(len(users))]
            hs = [R[(link, s, u)] for u in users]
            ax.bar(
                xs, hs, width=w, color=t[s], edgecolor=t["surface"], linewidth=1.5, label=LABELS[s]
            )
            if s == "specmesh":
                for x, h in zip(xs, hs, strict=True):
                    ax.text(
                        x,
                        h + ymax * 0.015,
                        f"{h:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color=t["text"],
                        fontweight="bold",
                    )
        ax.set_xticks(range(len(users)), [f"{u} user" + ("s" if u > 1 else "") for u in users])
        ax.set_title(title, color=t["text"], fontsize=10.5, loc="left", pad=8)
    axes[0].set_ylabel("tokens / s per user", color=t["muted"], fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=t["text"],
        bbox_to_anchor=(0.99, 1.0),
    )
    fig.text(
        0.01, 0.97, "Throughput per user", color=t["text"], fontsize=12, fontweight="bold", va="top"
    )
    fig.text(
        0.01,
        0.025,
        "CPU simulator: real server, client and protocol; simulated 20 ms GPU step and 3 ms device drafter. Higher is better.",
        color=t["muted"],
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(OUT / f"bench-throughput-{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def capacity(cap: dict, mode: str) -> None:
    t = THEMES[mode]
    links = [("wifi", "Wi-Fi"), ("4g", "4G"), ("cross-region", "Cross-region")]
    strategies = ["plain", "naive", "specmesh"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), facecolor=t["surface"])
    style(ax, t)
    w = 0.26
    top = max(cap[link][s] for link, _ in links for s in strategies)
    ax.set_ylim(0, top * 1.25 + 1)
    for k, s in enumerate(strategies):
        xs = [i + (k - 1) * (w + 0.02) for i in range(len(links))]
        hs = [cap[link][s] for link, _ in links]
        ax.bar(xs, hs, width=w, color=t[s], edgecolor=t["surface"], linewidth=1.5, label=LABELS[s])
        for x, h in zip(xs, hs, strict=True):
            ax.text(
                x,
                h + 0.3,
                str(h),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=t["text"],
                fontweight="bold" if s == "specmesh" else "normal",
            )
    ax.set_xticks(range(len(links)), [name for _, name in links])
    ax.set_ylabel("users served", color=t["muted"], fontsize=9)
    ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.5,
        labelcolor=t["text"],
        ncol=3,
        bbox_to_anchor=(0, 1.02),
    )
    fig.text(
        0.01,
        0.97,
        "Users one GPU serves at p95 under 60 ms per token",
        color=t["text"],
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.01,
        0.025,
        "Largest tested load (1, 4 or 16 users) meeting the target. CPU simulator.",
        color=t["muted"],
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.savefig(OUT / f"bench-capacity-{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def sampled_proof(trials: int = 60_000, seed: int = 7) -> dict:
    """First output token under sampled verification vs the target and draft distributions."""
    rng = np.random.default_rng(seed)
    V = 6
    p0 = np.array([0.34, 0.24, 0.17, 0.12, 0.08, 0.05])  # target model
    q0 = np.array([0.08, 0.12, 0.40, 0.10, 0.25, 0.05])  # a poor draft model
    p1 = np.stack([rng.dirichlet(np.ones(V)) for _ in range(V)])
    q1 = [SparseDist.from_pairs(list(range(V)), list(rng.dirichlet(np.ones(V)))) for _ in range(V)]
    qd = SparseDist.from_pairs(list(range(V)), list(q0))
    counts = np.zeros(V)
    for _ in range(trials):
        tree = DraftTree(root_q=qd)
        draws: dict[int, int] = {}
        for _ in range(3):
            x = qd.sample(rng)
            draws[x] = draws.get(x, 0) + 1
        for x, c in draws.items():
            i = tree.add(-1, x, multiplicity=c)
            tree.nodes[i].child_q = q1[x]
            y = q1[x].sample(rng)
            tree.add(i, y)
        node_p = np.zeros((len(tree), V))
        for i in range(len(tree)):
            toks = tree.path_tokens(i)
            node_p[i] = p1[toks[0]] if len(toks) == 1 else p1[toks[1]]
        res = verify_sampled(tree, p0, node_p, rng)
        counts[res.tokens[0]] += 1
    _ = sample_dense
    stat = chisquare(counts, p0 * trials)
    return {
        "p": p0,
        "q": np.asarray(qd.probs),
        "obs": counts / trials,
        "pvalue": float(stat.pvalue),
        "trials": trials,
    }


def proof_chart(d: dict, mode: str) -> None:
    t = THEMES[mode]
    V = len(d["p"])
    fig, ax = plt.subplots(figsize=(6.4, 3.2), facecolor=t["surface"])
    style(ax, t)
    w = 0.26
    series = [
        ("q", "Draft model proposes", t["naive"]),
        ("p", "Target model alone", t["plain"]),
        ("obs", "SpecMesh output (measured)", t["specmesh"]),
    ]
    for k, (key, label, color) in enumerate(series):
        xs = [i + (k - 1) * (w + 0.02) for i in range(V)]
        ax.bar(xs, d[key], width=w, color=color, edgecolor=t["surface"], linewidth=1.5, label=label)
    ax.set_xticks(range(V), [f"token {i + 1}" for i in range(V)])
    ax.set_ylabel("probability", color=t["muted"], fontsize=9)
    ax.set_ylim(0, max(d["q"].max(), d["p"].max()) * 1.3)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=t["text"])
    fig.text(
        0.01,
        0.97,
        "Sampling stays exact, even with a poor draft model",
        color=t["text"],
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.01,
        0.025,
        f"First token over {d['trials']:,} sampled verifications of 3-draw trees. Chi-square vs target: p = {d['pvalue']:.2f}.",
        color=t["muted"],
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.savefig(OUT / f"proof-sampled-{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["font.family"] = "DejaVu Sans"
    bench = json.loads((ROOT / "docs" / "bench" / "sim-results.json").read_text())
    proof = sampled_proof()
    print(f"sampled proof: chi-square p = {proof['pvalue']:.3f}")
    for mode in THEMES:
        throughput(bench["results"], mode)
        capacity(bench["capacity_at_tpot_target"], mode)
        proof_chart(proof, mode)
        architecture(mode)
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


def architecture(mode: str) -> None:
    """How the pieces fit: devices draft, the edge routes, the GPU only verifies."""
    t = THEMES[mode]
    box = "#f4f6f9" if mode == "light" else "#161b22"
    edge = "#d0d7de" if mode == "light" else "#30363d"
    accent = t["specmesh"]
    good = "#1a7f52" if mode == "light" else "#4cc98a"

    def rect(x, y, w, h, fill=box, stroke=edge, r=10):  # type: ignore[no-untyped-def]
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}"/>'

    def text(x, y, s, size=13, color=None, weight=400, anchor="start"):  # type: ignore[no-untyped-def]
        c = color or t["text"]
        return (
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{s}</text>'
        )

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="360" viewBox="0 0 960 360" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="960" height="360" fill="{t["surface"]}"/>',
        "<defs>",
        f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{t["muted"]}"/></marker>',
        "</defs>",
        # columns
        text(20, 30, "YOUR USERS' DEVICES · untrusted", 11, t["muted"], 600),
        text(400, 30, "EDGE · Rust", 11, t["muted"], 600),
        text(640, 30, "YOUR GPU SERVER", 11, t["muted"], 600),
    ]
    devices = [
        ("Mac / laptop", "MLX, llama.cpp or PyTorch drafter"),
        ("Phone / browser", "WebGPU drafter, @specmesh/web"),
        ("Any app", "specmesh connect = OpenAI API"),
    ]
    for i, (name, sub) in enumerate(devices):
        y = 46 + i * 78
        parts += [
            rect(20, y, 300, 64),
            text(36, y + 26, name, 14, weight=600),
            text(36, y + 46, sub, 12, t["muted"]),
        ]
    parts += [
        rect(400, 92, 170, 120),
        text(416, 120, "specmesh-gateway", 14, weight=600),
        text(416, 142, "QUIC + WebSocket", 12, t["muted"]),
        text(416, 160, "API keys, frame checks", 12, t["muted"]),
        text(416, 178, "sticky routing to the", 12, t["muted"]),
        text(416, 194, "replica with your cache", 12, t["muted"]),
        rect(640, 46, 300, 220, stroke=accent),
        text(656, 74, "specmesh serve", 14, weight=600),
        text(656, 96, "verifies every draft tree in one", 12, t["muted"]),
        text(656, 113, "batched step of the big model", 12, t["muted"]),
        rect(656, 128, 268, 40, fill=t["surface"], r=8),
        text(670, 153, "vLLM  ·  Transformers", 13, weight=600),
        text(656, 192, "publishes a price per guess:", 12, t["muted"]),
        text(656, 209, "devices send smaller trees", 12, t["muted"]),
        text(656, 226, "when the GPU is busy", 12, t["muted"]),
        text(656, 252, "dashboard · Prometheus metrics", 12, accent, 600),
    ]
    # arrows
    for y in (78, 156, 234):
        parts.append(
            f'<path d="M322 {y} C 360 {y}, 360 {150}, 398 {150}" fill="none" stroke="{t["muted"]}" '
            f'stroke-width="1.5" marker-end="url(#a)"/>'
        )
    parts += [
        f'<path d="M572 140 L638 140" stroke="{t["muted"]}" stroke-width="1.5" marker-end="url(#a)"/>',
        f'<path d="M638 166 L572 166" stroke="{t["muted"]}" stroke-width="1.5" marker-end="url(#a)"/>',
        text(605, 132, "draft trees", 10.5, t["muted"], anchor="middle"),
        text(605, 182, "verdicts", 10.5, t["muted"], anchor="middle"),
        # guarantee
        rect(20, 290, 920, 52, fill=t["surface"], stroke=good),
        text(
            40,
            314,
            "✓ The output is exactly what the big model alone would produce.",
            14,
            good,
            700,
        ),
        text(
            40,
            332,
            "A draft is kept only if the server's model agrees, so a slow, wrong or malicious device can never change the answer.",
            12,
            t["muted"],
        ),
        "</svg>",
    ]
    (OUT / f"architecture-{mode}.svg").write_text("\n".join(parts))


if __name__ == "__main__":
    main()
