"""Golden test vectors shared by the Python, Rust and TypeScript implementations.

``python -m specmesh.protocol.vectors > proto/testvectors/smp1.json`` regenerates the file;
the test suite fails if the committed file and this generator disagree.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from .. import chainhash
from ..sampling import SparseDist
from ..tree import DraftTree
from .frames import (
    Control,
    DraftTreeMsg,
    FinishReason,
    FrameType,
    HeartbeatMsg,
    Message,
    PolicyMsg,
    VerdictMsg,
    encode,
)


def _q(d: SparseDist | None) -> list[list[int]] | None:
    return None if d is None else [[t, w] for t, w in zip(d.tokens, d.weights, strict=True)]


def to_json(msg: Message) -> dict[str, Any]:
    """Canonical JSON description of a message, used to compare decoders."""
    if isinstance(msg, Control):
        return {"kind": "control", "type": int(msg.type), "body": msg.body}
    if isinstance(msg, DraftTreeMsg):
        return {
            "kind": "draft_tree",
            "request_id": msg.request_id,
            "epoch": msg.epoch,
            "base_len": msg.base_len,
            "sampled": msg.sampled,
            "conditional": msg.conditional,
            "assume_hash": msg.assume_hash.hex(),
            "draft_us": msg.draft_us,
            "root_q": _q(msg.tree.root_q) if msg.sampled else None,
            "nodes": [
                {
                    "parent": n.parent,
                    "token": n.token,
                    "multiplicity": n.multiplicity,
                    "drafter": n.drafter,
                    "child_q": _q(n.child_q) if msg.sampled else None,
                }
                for n in msg.tree.nodes
            ],
        }
    if isinstance(msg, VerdictMsg):
        return {
            "kind": "verdict",
            "request_id": msg.request_id,
            "epoch": msg.epoch,
            "new_len": msg.new_len,
            "accepted": msg.accepted,
            "tokens": msg.tokens,
            "finished": msg.finished,
            "stale": msg.stale,
            "bonus": msg.bonus,
            "finish_reason": int(msg.finish_reason),
            "verify_us": msg.verify_us,
            "soft_labels": _q(msg.soft_labels),
        }
    if isinstance(msg, PolicyMsg):
        return {
            "kind": "policy",
            "max_nodes": msg.max_nodes,
            "max_depth": msg.max_depth,
            "max_inflight": msg.max_inflight,
            "load_level": msg.load_level,
            "allow_conditional": msg.allow_conditional,
            "verify_us_base": msg.verify_us_base,
            "verify_us_per_node": msg.verify_us_per_node,
        }
    if isinstance(msg, HeartbeatMsg):
        return {"kind": "heartbeat", "t_ns": msg.t_ns, "echo": msg.echo}
    raise TypeError(type(msg))


def _messages() -> list[tuple[str, Message]]:
    greedy = DraftTree()
    a = greedy.add(-1, 101, drafter=1)
    greedy.add(a, 202, drafter=1)
    greedy.add(-1, 303, drafter=2)

    q0 = SparseDist((7, 9, 70000), (65535, 1000, 3))
    q1 = SparseDist((5,), (65535,))
    sampled = DraftTree(root_q=q0)
    s = sampled.add(-1, 7, multiplicity=3)
    sampled.add(-1, 9, multiplicity=1)
    sampled.nodes[s].child_q = q1
    sampled.add(s, 5, multiplicity=2)

    h = chainhash.of([1, 2, 3])
    return [
        ("hello", Control(FrameType.HELLO, {"protocol": 1, "client": "test", "api_key": "sk-x"})),
        ("welcome", Control(FrameType.WELCOME, {"session": "abc", "model": "toy"})),
        ("empty_tree", DraftTreeMsg(1, 0, 10, DraftTree(), sampled=False)),
        ("greedy_tree", DraftTreeMsg(42, 7, 123, greedy, sampled=False, draft_us=1500)),
        (
            "sampled_conditional_tree",
            DraftTreeMsg(
                3, 9, 4, sampled, sampled=True, conditional=True, assume_hash=h, draft_us=77
            ),
        ),
        (
            "verdict",
            VerdictMsg(42, 7, 126, [0, 1], [101, 202, 5], bonus=True, verify_us=2100),
        ),
        (
            "verdict_finished_soft",
            VerdictMsg(
                3,
                9,
                9,
                [],
                [11],
                finished=True,
                finish_reason=FinishReason.STOP,
                soft_labels=SparseDist((11, 12), (65535, 300)),
            ),
        ),
        ("verdict_stale", VerdictMsg(5, 2, 50, stale=True)),
        ("policy", PolicyMsg(64, 8, 2, 128, True, 9000, 120)),
        ("heartbeat", HeartbeatMsg(1_700_000_000_123_456_789, echo=True)),
    ]


def generate() -> dict[str, Any]:
    frames = [{"name": n, "hex": encode(m).hex(), "value": to_json(m)} for n, m in _messages()]
    hashes = [
        {"tokens": toks, "hash": chainhash.of(toks).hex()}
        for toks in ([], [0], [1, 2, 3], [4294967295, 7, 151643], list(range(50)))
    ]
    return {"version": 1, "frames": frames, "chain_hash": hashes}


def main() -> None:
    json.dump(generate(), sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
