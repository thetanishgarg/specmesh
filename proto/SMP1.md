# SMP/1 — the SpecMesh Protocol, version 1

SMP/1 carries draft trees from clients to a verification server and verdicts back. This
document is normative. Three implementations follow it and are checked against the same
golden vectors in [`testvectors/smp1.json`](testvectors/smp1.json):

| Implementation | Path |
| --- | --- |
| Python (reference) | `python/specmesh/protocol/frames.py` |
| Rust | `crates/specmesh-core/src/frames.rs` |
| TypeScript | `web/packages/specmesh-web/src/frames.ts` |

All integers are little-endian. "u16 weight" means an integer in `1..=65535`.

## 1. Transport and framing

A frame is a byte string. The transport delimits frames:

- **WebSocket**: one binary message per frame.
- **Byte streams** (a QUIC bidirectional stream, TCP): each frame is prefixed with its length
  as `u32`. Frames larger than 1 MiB are a protocol error.

One WebSocket connection or one QUIC stream is one *session*. A session can multiplex any
number of generations, identified by `request_id`.

## 2. Frame header

```
offset 0: type     u8
offset 1: version  u8   (= 1)
offset 2: payload
```

| Type | Name | Direction | Payload |
| --- | --- | --- | --- |
| `0x01` | HELLO | client → server | JSON |
| `0x02` | WELCOME | server → client | JSON |
| `0x03` | OPEN_GEN | client → server | JSON |
| `0x04` | PREFILLED | server → client | JSON |
| `0x05` | CLOSE_GEN | client → server | JSON |
| `0x06` | ERROR | server → client | JSON |
| `0x10` | DRAFT_TREE | client → server | binary |
| `0x11` | VERDICT | server → client | binary |
| `0x12` | POLICY | server → client | binary |
| `0x13` | HEARTBEAT | both | binary |

An unknown type or a version other than 1 is a protocol error.

## 3. Control frames (JSON)

The payload is a UTF-8 JSON **object**. Senders write keys sorted, with no whitespace and
non-ASCII characters escaped as `\uXXXX` (Python's `json.dumps(sort_keys=True,
separators=(",", ":"))`), which makes encodings byte-identical across implementations.
Receivers must ignore unknown keys.

**HELLO** — first frame of every session.
`{"protocol": 1, "client": str, "client_version": str, "api_key": str, "session"?: str}`.
`session` is an optional stable key a gateway uses to send a client to the same server again.

**WELCOME** — `{"session": str, "protocol": 1, "server_version": str, "model": str,
"tokenizer": str, "vocab_size": int, "eos_token_ids": [int], "features"?: [str]}`. `tokenizer` is a fingerprint;
a client whose tokenizer fingerprint differs must not draft (its token ids would mean
different text). `features` lists optional abilities; `"resume"` means `resume_from` works.

**OPEN_GEN** — `{"request_id": int, "sampling": {...}, "prompt_tokens"?: [int],
"messages"?: [{"role", "content"}], "prompt"?: str, "soft_labels"?: bool,
"resume_from"?: int}`. Exactly one
prompt form. `sampling` = `{"temperature", "top_k", "top_p", "seed", "max_tokens",
"stop_token_ids", "stop"}`; `temperature = 0` means greedy.
`resume_from = k` (with `prompt_tokens`, `k` below `max_tokens`) says that the last `k` prompt
tokens are output this request already received on a connection that was lost: they count
towards `max_tokens` and stop strings, and a seeded request continues its random stream.

**PREFILLED** — `{"request_id", "prompt_tokens": [int], "base_len": int,
"eos_token_ids": [int]}`. The server's tokenisation of the prompt; drafting starts from it.

**CLOSE_GEN** — `{"request_id": int}`. Frees the generation. Trees for it that arrive later
are ignored.

**ERROR** — `{"code": str, "message": str, "request_id"?: int}`. Codes: `bad_hello`,
`unauthorized`, `protocol`, `open`, `request`, `unexpected`, `overloaded` (a limit was
reached: retry later), `unavailable` (a gateway found no server: treat it as a lost
connection). An ERROR without `request_id` after WELCOME means that a frame was refused and
will not be answered; a client must fail the generations it has in flight.

## 4. Sparse distributions

```
k        u8                      number of entries (0 = absent)
entries  k × (token u32, weight u16)
```

Tokens are distinct. The canonical probability of entry `i` is `weight_i / Σ weight`,
computed in IEEE double precision. **A sampled-mode drafter must sample its drafts from this
canonical distribution**, not from the floating-point distribution it was quantised from;
this is what keeps sampled verification exact.

## 5. DRAFT_TREE (0x10)

```
request_id  u32
epoch       u32      client-chosen, increasing per request
base_len    u32      length of the committed sequence the tree hangs off
flags       u8       bit 0: conditional, bit 1: sampled
draft_us    u32      client time spent drafting (statistics only)
assume_hash 16 bytes present only if conditional
root_q      sparse   sampled mode: distribution the root's children were drawn from
n           u16      number of nodes
nodes       n × node
node:
  parent        i16  -1 for children of the root; otherwise an index < own index
  token         u32
  multiplicity  u8   1..255; sampled mode: number of i.i.d. draws that produced this token
  drafter       u8   drafter id (statistics)
  child_q       sparse  sampled mode: distribution this node's children were drawn from
```

Validity (violations are protocol errors):

1. Nodes are in topological order: `-1 <= parent < index`.
2. Siblings have distinct tokens.
3. Greedy trees (`sampled = 0`) carry no distributions and every multiplicity is 1.
4. Sampled trees: every node with children has a distribution, and every child token has
   positive mass in it.
5. A sibling group in a sampled tree is *all* the draws taken at that node: the drafter fixed
   the number of draws before sampling and included every draw. Servers may drop whole
   groups to meet a budget (charging a group its total multiplicity) but never part of one.

**Staleness.** A non-conditional tree is verified only if `base_len` equals the committed
length; a conditional tree only if `assume_hash` equals the chain hash (§8) of the committed
sequence when the server reaches it. Otherwise the server replies with a stale VERDICT.

## 6. VERDICT (0x11)

```
request_id   u32
epoch        u32     the tree this answers (0: output no tree asked for)
flags        u8      bit 0 finished, bit 1 stale, bit 2 soft labels present, bit 3 bonus
finish       u8      0 none, 1 stop, 2 length, 3 cancelled, 4 error
new_len      u32     committed length after applying this verdict
verify_us    u32     server step time
n_acc        u16
accepted     n_acc × u16   accepted node indices, root to deepest
n_tok        u16
tokens       n_tok × u32   tokens appended to the committed sequence
soft_labels  sparse        only if flag bit 2: target distribution at the last position
```

`tokens` is normally the accepted draft tokens followed by one target token, but may be
shorter when a stop condition truncates it. A client appends `tokens` and must not apply a
stale verdict. Engines that generate autonomously (the vLLM integration) may send verdicts
with `epoch = 0`; clients append their tokens too.

## 7. POLICY (0x12) and HEARTBEAT (0x13)

```
POLICY:    max_nodes u16 | max_depth u8 | max_inflight u8 | load_level u8 (0-255)
           | allow_conditional u8 | verify_us_base u32 | verify_us_per_node u32
HEARTBEAT: t_ns u64 | echo u8
```

`verify_us_per_node` is the server's *price* of one tree node in user time (per-node step
time times the sessions sharing a step); clients use it as the verification cost when
sizing trees. A HEARTBEAT with `echo = 0` is answered with the same `t_ns` and `echo = 1`.

## 8. Chain hash

```
h0      = 16 zero bytes
h(n+1)  = BLAKE2b(h(n) || u32_le(token_n), digest_size = 16)
```

Both sides maintain it over the full committed sequence (prompt included).

## 9. Verification (server)

Greedy: accept the longest path whose tokens equal the target's arg max, then append the
target's arg max after it. Sampled: multi-step speculative sampling over the tree, trying the
draws of a group in a uniformly random order of the multiset, with the residual update
`r ← max(0, r − q) / (1 − Σ min(r, q))` after each rejection and a final sample from the
residual when all draws fail. This preserves the target's distribution exactly if rule §4
holds for the client. A server that does not rely on that may instead sample each token from
the target itself and follow the tree while it contains the sampled token. See
`python/specmesh/verify.py` and its tests.
