"""SMP/1 codec: round trips, golden vectors, and rejection of malformed frames."""

from __future__ import annotations

import contextlib
import json
import struct
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from specmesh import chainhash
from specmesh.protocol import (
    Control,
    DraftTreeMsg,
    FrameType,
    ProtocolError,
    StreamDecoder,
    VerdictMsg,
    decode,
    encode,
    frame_stream,
)
from specmesh.protocol.vectors import generate, to_json
from specmesh.sampling import SparseDist
from specmesh.tree import DraftTree

VECTORS = Path(__file__).resolve().parents[2] / "proto" / "testvectors" / "smp1.json"


def test_committed_vectors_match_generator() -> None:
    assert VECTORS.exists(), (
        "run: python -m specmesh.protocol.vectors > proto/testvectors/smp1.json"
    )
    committed = json.loads(VECTORS.read_text())
    assert committed == json.loads(json.dumps(generate()))


def test_vectors_round_trip() -> None:
    data = generate()
    for f in data["frames"]:
        msg = decode(bytes.fromhex(f["hex"]))
        assert to_json(msg) == json.loads(json.dumps(f["value"])), f["name"]
        assert encode(msg).hex() == f["hex"], f["name"]
    for h in data["chain_hash"]:
        assert chainhash.of(h["tokens"]).hex() == h["hash"]


@st.composite
def trees(draw: st.DrawFn) -> tuple[DraftTree, bool]:
    sampled = draw(st.booleans())
    n = draw(st.integers(0, 40))
    tree = DraftTree()
    used: set[tuple[int, int]] = set()
    for _ in range(n):
        parent = draw(st.integers(-1, len(tree) - 1))
        tok = draw(st.integers(0, 2**32 - 1))
        if (parent, tok) in used:
            continue
        used.add((parent, tok))
        mult = draw(st.integers(1, 5)) if sampled else 1
        tree.add(parent, tok, multiplicity=mult, drafter=draw(st.integers(0, 255)))
    if sampled:
        cmap = tree.children_map()
        for parent, kids in cmap.items():
            if kids:
                toks = [tree.nodes[k].token for k in kids]
                extra = draw(st.lists(st.integers(0, 2**32 - 1), max_size=3))
                allt = list(dict.fromkeys(toks + extra))[:255]
                q = SparseDist.from_pairs(allt, [draw(st.floats(0.01, 1.0)) for _ in allt])
                # ensure drafted tokens kept positive weight
                if any(q.prob(t) == 0 for t in toks):
                    continue
                tree.set_child_q(parent, q)
        try:
            tree.validate(sampled=True)
        except ValueError:
            return DraftTree(), sampled
    return tree, sampled


@settings(max_examples=150, deadline=None)
@given(trees(), st.integers(0, 2**32 - 1), st.booleans())
def test_tree_round_trip(tt: tuple[DraftTree, bool], epoch: int, cond: bool) -> None:
    tree, sampled = tt
    msg = DraftTreeMsg(
        request_id=1,
        epoch=epoch,
        base_len=5,
        tree=tree,
        sampled=sampled,
        conditional=cond,
        assume_hash=bytes(range(16)) if cond else b"",
    )
    out = decode(encode(msg))
    assert to_json(out) == to_json(msg)


@settings(max_examples=300, deadline=None)
@given(st.binary(max_size=200))
def test_decoder_never_crashes_on_garbage(buf: bytes) -> None:
    with contextlib.suppress(ProtocolError):
        decode(buf)


def test_truncated_frames_are_rejected() -> None:
    frame = encode(VerdictMsg(1, 2, 3, [0], [9, 8]))
    for cut in range(2, len(frame)):
        with pytest.raises(ProtocolError):
            decode(frame[:cut])
    with pytest.raises(ProtocolError):
        decode(frame + b"\x00")


def test_bad_parent_rejected() -> None:
    frame = bytearray(encode(DraftTreeMsg(1, 1, 1, DraftTree.chain([5, 6]), sampled=False)))
    # second node's parent field sits right after the first node record
    head = 2 + struct.calcsize("<IIIBI") + 1 + 2
    second = head + struct.calcsize("<hIBBB")
    struct.pack_into("<h", frame, second, 1)  # parent == own index
    with pytest.raises(ProtocolError):
        decode(bytes(frame))


def test_greedy_tree_with_distribution_rejected() -> None:
    t = DraftTree(root_q=SparseDist.one_hot(4))
    t.add(-1, 4)
    raw = encode(DraftTreeMsg(1, 1, 1, t, sampled=True))
    flagged = bytearray(raw)
    flagged[2 + 12] = 0  # clear the sampled flag
    with pytest.raises(ProtocolError):
        decode(bytes(flagged))


def test_control_round_trip_and_errors() -> None:
    m = Control(FrameType.OPEN_GEN, {"request_id": 3, "prompt": "hi"})
    assert decode(encode(m)) == m
    with pytest.raises(ProtocolError):
        decode(bytes([FrameType.HELLO, 1]) + b"[1,2]")
    with pytest.raises(ProtocolError):
        decode(bytes([0x7F, 1]))
    with pytest.raises(ProtocolError):
        decode(bytes([FrameType.HELLO, 9]) + b"{}")


def test_stream_decoder_reassembles() -> None:
    frames = [encode(VerdictMsg(i, i, i, [], [i])) for i in range(5)]
    blob = b"".join(frame_stream(f) for f in frames)
    dec = StreamDecoder()
    got: list[bytes] = []
    for i in range(0, len(blob), 3):
        got += dec.feed(blob[i : i + 3])
    assert got == frames
