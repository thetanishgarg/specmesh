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

With greedy decoding, a drafted token is accepted only when it is the target's own next
token, so nothing a client sends can change the output.

With sampling there are two verifiers:

- **Coupled sampling** (the default, and always when a request has a `seed`) draws every
  token from the target on the server and only follows the tree while it happens to contain
  the drawn token. It trusts nothing, so it is exact for any client, and a seeded request
  gives the same text with or without drafting.
- **Rejection sampling** (`--trust-client-draft-probs`) accepts more drafts. Its output has
  exactly the target's distribution provided the client reports the distribution `q` it
  really drew its drafts from. A client that lies about `q` can steer its own output towards
  tokens the target rates as unlikely, such as past a refusal, so this mode is for devices
  you control.

The tests check this directly: greedy output is
compared token for token with plain greedy decoding, and sampled output distributions are
compared with plain sampling by a chi-square test.

## When something fails

- **A bad tree or a failing model step** ends the requests that caused it with an error; other
  sessions in the same step carry on. If the engine itself dies, `/healthz` returns 503.
- **A lost connection:** the Python client reconnects and reopens the request with
  `resume_from`, sending the prompt plus the tokens it already has. The server prefills them
  again (its KV cache went with the connection) and continues; greedy and seeded output is
  the same as without the interruption. The vLLM backend also resumes, but a *seeded* sampled
  request does not continue the same random stream there. The browser client does not resume:
  `generate()` throws, and the page decides.
- **A server that goes away:** the gateway tries the next one. Every client error, including a
  half-finished answer, is reported as an error and never as a normal end.
- **A drafter that fails** (out of memory, lost GPU) is dropped for that request, which goes on
  without it.
- **A client that vanishes:** its generations are freed when the socket closes, or after
  `--session-idle-s` without a tree.

## The pending-chain trick (one forward pass per round)

The target's KV cache holds the committed sequence except the tokens committed since the
last pass. Each pass feeds `pending + tree nodes` with a tree-attention mask and explicit
positions; the root distribution comes from the last pending position. Afterwards the cache
is cropped to the committed prefix and the new tokens become the next pass's pending chain
(`backends/base.py`, `backends/hf.py`).
