//! The shared SMP/1 golden vectors: decode, re-encode, and compare with the Python output.

use serde_json::{json, Value};
use specmesh_core::chainhash;
use specmesh_core::frames::{decode, encode, Frame, StreamDecoder};
use specmesh_core::tree::{DraftTree, SparseDist};
use specmesh_core::verify::verify_greedy;
use specmesh_core::{frame_stream, ProtocolError};

const VECTORS: &str = include_str!("../../../proto/testvectors/smp1.json");

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn q(d: &Option<SparseDist>) -> Value {
    match d {
        None => Value::Null,
        Some(d) => Value::Array(
            d.tokens
                .iter()
                .zip(&d.weights)
                .map(|(t, w)| json!([t, w]))
                .collect(),
        ),
    }
}

fn to_json(f: &Frame) -> Value {
    match f {
        Frame::Control { kind, body } => {
            json!({"kind": "control", "type": *kind as u8, "body": body})
        }
        Frame::DraftTree(m) => json!({
            "kind": "draft_tree",
            "request_id": m.request_id,
            "epoch": m.epoch,
            "base_len": m.base_len,
            "sampled": m.sampled,
            "conditional": m.conditional,
            "assume_hash": hex(&m.assume_hash),
            "draft_us": m.draft_us,
            "root_q": if m.sampled { q(&m.tree.root_q) } else { Value::Null },
            "nodes": m.tree.nodes.iter().map(|n| json!({
                "parent": n.parent, "token": n.token, "multiplicity": n.multiplicity,
                "drafter": n.drafter, "child_q": if m.sampled { q(&n.child_q) } else { Value::Null },
            })).collect::<Vec<_>>(),
        }),
        Frame::Verdict(m) => json!({
            "kind": "verdict",
            "request_id": m.request_id,
            "epoch": m.epoch,
            "new_len": m.new_len,
            "accepted": m.accepted,
            "tokens": m.tokens,
            "finished": m.finished,
            "stale": m.stale,
            "bonus": m.bonus,
            "finish_reason": m.finish_reason as u8,
            "verify_us": m.verify_us,
            "soft_labels": q(&m.soft_labels),
        }),
        Frame::Policy(p) => json!({
            "kind": "policy",
            "max_nodes": p.max_nodes, "max_depth": p.max_depth, "max_inflight": p.max_inflight,
            "load_level": p.load_level, "allow_conditional": p.allow_conditional,
            "verify_us_base": p.verify_us_base, "verify_us_per_node": p.verify_us_per_node,
        }),
        Frame::Heartbeat { t_ns, echo } => json!({"kind": "heartbeat", "t_ns": t_ns, "echo": echo}),
    }
}

#[test]
fn golden_vectors_round_trip() {
    let data: Value = serde_json::from_str(VECTORS).unwrap();
    let frames = data["frames"].as_array().unwrap();
    assert!(frames.len() >= 10);
    for f in frames {
        let name = f["name"].as_str().unwrap();
        let bytes = unhex(f["hex"].as_str().unwrap());
        let frame = decode(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(to_json(&frame), f["value"], "{name}: decoded value");
        assert_eq!(
            hex(&encode(&frame).unwrap()),
            f["hex"].as_str().unwrap(),
            "{name}: re-encoding"
        );
    }
}

#[test]
fn chain_hash_vectors() {
    let data: Value = serde_json::from_str(VECTORS).unwrap();
    for h in data["chain_hash"].as_array().unwrap() {
        let toks: Vec<u32> = h["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(hex(&chainhash::of(&toks)), h["hash"].as_str().unwrap());
    }
}

#[test]
fn truncation_and_garbage_are_rejected() {
    let data: Value = serde_json::from_str(VECTORS).unwrap();
    for f in data["frames"].as_array().unwrap() {
        let bytes = unhex(f["hex"].as_str().unwrap());
        if bytes[0] >= 0x10 {
            for cut in 2..bytes.len() {
                assert!(decode(&bytes[..cut]).is_err(), "{} cut at {cut}", f["name"]);
            }
            let mut extra = bytes.clone();
            extra.push(0);
            assert!(matches!(decode(&extra), Err(ProtocolError::Trailing(1))));
        }
    }
    assert!(decode(&[0x7f, 1]).is_err());
    assert!(decode(&[0x01, 9, b'{', b'}']).is_err());
    assert!(decode(&[0x01, 1, b'[', b']']).is_err());
    // deterministic pseudo-random garbage never panics
    let mut x: u64 = 0x9e3779b97f4a7c15;
    for _ in 0..20000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let len = (x % 64) as usize;
        let mut buf = Vec::with_capacity(len);
        let mut y = x;
        for _ in 0..len {
            y = y
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            buf.push((y >> 56) as u8);
        }
        if !buf.is_empty() {
            buf[0] = [0x10u8, 0x11, 0x12, 0x13][(x % 4) as usize];
        }
        if buf.len() > 1 {
            buf[1] = 1;
        }
        let _ = decode(&buf);
    }
}

#[test]
fn stream_decoder_reassembles() {
    let frames: Vec<Vec<u8>> = (0..5u64)
        .map(|i| {
            encode(&Frame::Heartbeat {
                t_ns: i,
                echo: i % 2 == 0,
            })
            .unwrap()
        })
        .collect();
    let blob: Vec<u8> = frames.iter().flat_map(|f| frame_stream(f)).collect();
    let mut dec = StreamDecoder::default();
    let mut got = Vec::new();
    for chunk in blob.chunks(3) {
        got.extend(dec.feed(chunk).unwrap());
    }
    assert_eq!(got, frames);
}

#[test]
fn greedy_verification() {
    // tree: 5 -> 6 -> 7, and 5 -> 9; target greedy continuation is 5, 6, 8
    let mut t = DraftTree::chain(&[5, 6, 7]);
    t.add(0, 9);
    let r = verify_greedy(&t, 5, &[6, 8, 1, 2]);
    assert_eq!(r.accepted, vec![0, 1]);
    assert_eq!(r.tokens, vec![5, 6, 8]);
    assert!(!r.bonus);
    let r = verify_greedy(&t, 4, &[0, 0, 0, 0]);
    assert_eq!(r.tokens, vec![4]);
    let r = verify_greedy(&t, 5, &[6, 7, 3, 0]);
    assert_eq!(r.tokens, vec![5, 6, 7, 3]);
    assert!(r.bonus);
}

#[test]
fn canonical_json_matches_python() {
    let body = json!({"b": 1, "a": "héllo ✓", "c": [1, {"z": true, "y": null}]});
    let f = Frame::Control {
        kind: specmesh_core::FrameType::Hello,
        body,
    };
    let enc = encode(&f).unwrap();
    // python: json.dumps(..., sort_keys=True, separators=(",", ":"))
    let want = concat!(
        r#"{"a":"h"#,
        "\\u00e9",
        r#"llo "#,
        "\\u2713",
        r#"","b":1,"c":[1,{"y":null,"z":true}]}"#
    );
    assert_eq!(&enc[2..], want.as_bytes());
}
