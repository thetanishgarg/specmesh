# Architecture

```
 drafting devices (untrusted)            edge                         GPU servers
 ┌───────────────────────────┐   ┌───────────────────────┐   ┌────────────────────────────┐
 │ specmesh connect / SDK     │   │ specmesh-gateway (Rust)│   │ specmesh serve              │
 │  drafters: MLX, HF,        │   │  QUIC :4433 + WS :8640 │   │  SMP/1 endpoint  /smp       │
 │  llama.cpp, lookup, JSON   │──▶│  API-key check         │──▶│  verification engine        │
 │  tree builder (A2)         │◀──│  rendezvous routing    │◀──│  policy controller (A4)     │
 │  pipelining (A3), bandit   │   │  frame validation      │   │  backend: vLLM | HF | toy   │
 │  (A5), learning (A6)       │   └───────────────────────┘   │  OpenAI API, metrics, hub   │
 ├───────────────────────────┤                               └────────────────────────────┘
 │ browser: @specmesh/web     │── WebSocket ────────────────────────────▲
 └───────────────────────────┘
```

## The pieces

| Component | Code | Role |
| --- | --- | --- |
| SMP/1 | `proto/SMP1.md`, codecs in Python, Rust, TypeScript | wire format, golden vectors |
| Verification engine | `python/specmesh/server/engine.py` | batches trees from all sessions, verifies losslessly, commits, sends verdicts |
| Backends | `python/specmesh/backends/` | `ToyBackend` (tests, demo), `HFBackend` (tree attention on Transformers), vLLM via `specmesh/vllm_plugin` |
| vLLM integration | `python/specmesh/vllm_plugin/` | custom speculative method `specmesh`; drafts reach vLLM's model runner through a shared-memory draft board |
| Client loop | `python/specmesh/client/generation.py` | A2 + A3 + A5 + learning, over any `Connection` |
| Daemon | `python/specmesh/client/daemon.py` | `specmesh connect`: local OpenAI endpoint |
| Gateway | `crates/specmesh-gateway` | QUIC/WebSocket front door, auth, sticky routing |
| Browser | `web/packages/specmesh-web` | client, codec, tree builder, drafters, React hook |
| Learning | `python/specmesh/learn/` | LoRA from verdicts, clipped DP-FedAvg, adapter hub endpoints |
| Analysis | `python/specmesh/replay.py`, `algorithms/regime.py` | the preprint's replay estimator, Model C, hidden-regime solver |

## Life of a request

1. The app calls `/v1/chat/completions` on the daemon (or the browser hook).
2. The client sends `OPEN_GEN`; the server tokenises, prefills, and returns `PREFILLED`.
3. The bandit picks an arm (a drafter, a mixture, or none) *before* drafting.
4. The tree builder grows a tree best-first by path value until a node is worth less than
   its time: `path_value ≥ λ(belief) × cost`.
5. While that tree is in flight, the client guesses its most likely outcomes and sends
   *conditional* trees that assume them; the server checks the chain hash in O(1) and
   verifies a matching one in its very next step.
6. The engine verifies each tree in one batched step (greedy: arg-max path; sampled:
   multi-step speculative sampling), commits, and replies with a `VERDICT`.
7. The client streams the tokens and updates its calibrator, regime filter, throughput
   estimates and bandit.

## Why correctness never depends on the client

Verification accepts a drafted token only when the target model would have produced it
(greedy), or with exactly the target's probability (sampled). In sampled mode the server
does not use the draft distributions clients send unless it is started with
`--trust-client-draft-probs`, because a client that lies about them could otherwise steer
the output; each drafted token is verified as a point mass instead. A buggy or malicious client
can waste its own rounds, never change the output — so drafting can run on untrusted
devices, including strangers' browsers. The tests check this directly: greedy output is
compared token for token with plain greedy decoding, and sampled output distributions are
compared with plain sampling by a chi-square test.

## The pending-chain trick (one forward pass per round)

The target's KV cache holds the committed sequence except the tokens committed since the
last pass. Each pass feeds `pending + tree nodes` with a tree-attention mask and explicit
positions; the root distribution comes from the last pending position. Afterwards the cache
is cropped to the committed prefix and the new tokens become the next pass's pending chain
(`backends/base.py`, `backends/hf.py`).
