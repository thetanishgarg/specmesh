# SpecMesh

**Serve more users on the same GPU: your users' laptops, phones and browsers draft tokens, your server only verifies. Output is identical to the big model alone.**

SpecMesh is a layer on top of your inference server. Client devices run a small draft model
and send *trees* of candidate tokens; the server verifies them in one batched forward pass
with lossless speculative verification. A buggy or malicious client can only slow down its
own request — it can never change the output — so drafting is safe on untrusted devices.

```bash
pip install specmesh
specmesh demo
```
```
       no drafting:   11.7 tokens/s  1.00 tokens/round  (link 4g, simulated 20 ms target step)
 SpecMesh drafting:   49.9 tokens/s  5.33 tokens/round  (link 4g, simulated 20 ms target step)
```

## Why it's different

Edge–cloud speculative decoding is an active research area (PicoSpec, DSD, FlexSpec, PipeSD).
SpecMesh is the usable system, and adds:

| | |
| --- | --- |
| **Latency-optimal draft trees** | trees sized against live network, server and device cost, with a state-dependent threshold that does not over-draft in easy text |
| **Speculating on the speculation** | while a tree is in flight the client sends *conditional* trees for its likely outcomes; a hit hides a full round trip |
| **Load-aware server policy** | AIMD node budget, water-filling by efficiency, a per-node price that shrinks trees as load grows |
| **Hybrid drafters + bandit** | neural, prompt-lookup and JSON-structure drafters, chosen per round *before* drafting |
| **Drafters that learn** | LoRA adaptation from verdicts, promoted only if it helps, with clipped DP federated averaging |
| **One-line adoption** | `specmesh connect` exposes an OpenAI-compatible endpoint on the device |

## How it fits together

```
 devices (untrusted)               edge (Rust)                    GPU server
 specmesh connect / @specmesh/web  specmesh-gateway               specmesh serve
   drafters + tree builder  ──▶   QUIC + WebSocket, auth,   ──▶   verification engine
   pipelining, bandit       ◀──   sticky routing            ◀──   vLLM | Transformers
```

Details: [architecture](docs/architecture.md) · [algorithms](docs/algorithms.md) ·
[protocol SMP/1](proto/SMP1.md) · [deployment](docs/deployment.md) ·
[devices](docs/devices.md) · [benchmarks](docs/benchmarks.md)

## Quickstart

```bash
# GPU server (vLLM)
pip install "specmesh[vllm]"
specmesh serve --backend vllm --model Qwen/Qwen3-8B

# a drafting device (Mac shown; hf: and gguf: drafters work anywhere)
pip install "specmesh[mlx]"
specmesh connect ws://gpu-host:8642 --drafter mlx:mlx-community/Qwen2.5-0.5B-Instruct-4bit --tokenizer Qwen/Qwen3-8B

# any OpenAI client, one line changed
export OPENAI_BASE_URL=http://localhost:8643/v1
```

Browser:

```ts
import { SpecMeshClient, TransformersDrafter } from "@specmesh/web";
const drafter = new TransformersDrafter("onnx-community/Qwen2.5-0.5B-Instruct");
await drafter.load();
const client = await SpecMeshClient.connect("wss://gpu.example.com");
for await (const tokens of client.generate({ messages, params: { temperature: 0, maxTokens: 256 }, drafter })) { ... }
```

Full walkthrough: [docs/quickstart.md](docs/quickstart.md).

## Benchmarks

See [docs/benchmarks.md](docs/benchmarks.md) for the method and full tables. Reproduce with
`specmesh bench sim` (CPU, toy target with a simulated memory-bound GPU step) or
`specmesh bench remote <url>` against a real server.

Tokens per second per user (simulated GPU step, toy model, greedy):

| link | users | plain | naive chain | **SpecMesh** | vs plain | vs naive |
| --- | --- | --- | --- | --- | --- | --- |
| wifi | 1 | 25.5 | 42.5 | **54.2** | 2.1× | +28% |
| wifi | 4 | 23.0 | 37.3 | **43.2** | 1.9× | +16% |
| wifi | 16 | 21.9 | 25.4 | **27.0** | 1.2× | +6% |
| 4g | 1 | 11.8 | 23.0 | **30.0** | 2.5× | +31% |
| 4g | 4 | 11.1 | 22.3 | **28.2** | 2.5× | +26% |
| 4g | 16 | 10.3 | 16.6 | **17.0** | 1.7× | +2% |
| cross-region | 1 | 9.5 | 19.1 | **25.4** | 2.7× | +33% |
| cross-region | 4 | 9.4 | 19.0 | **24.2** | 2.6× | +27% |
| cross-region | 16 | 8.7 | 13.7 | **16.0** | 1.8× | +17% |

These are CPU-simulator numbers, not GPU numbers; see the method before quoting them.

## Correctness is tested, not assumed

- Greedy output equals plain greedy decoding token for token — with a real transformer
  (tiny Qwen2 on CPU), over real sockets, through the Rust gateway, and from the TypeScript client.
- Sampled verification preserves the target distribution: chi-square tests on the joint law
  of the first two tokens, with multiplicities and multi-level trees.
- The two-regime analysis reproduces the preprint's Table 2 to three decimals.
- One SMP/1 golden-vector file is checked by the Python, Rust and TypeScript codecs; every
  decoder is fuzzed.

## Status

| Part | State |
| --- | --- |
| Protocol, verification, algorithms A1–A6, server, client, daemon, OpenAI API | tested on CPU (toy model and tiny real transformers) |
| Rust gateway (QUIC + WebSocket) | tested, including Python ↔ gateway ↔ server interop |
| Browser package and demo | tested in Node and headless Chrome against a live server |
| vLLM integration | engine and draft board tested with a simulated vLLM; the in-vLLM speculator needs a GPU run |
| MLX and llama.cpp drafters | written against their cache APIs; validate with `tests/test_device_drafters.py` on device |
| Docker images (CPU server, gateway) | built and smoke-tested in CI |
| Helm chart, Terraform, vLLM image | linted and validated in CI (`helm lint`, `terraform validate`, hadolint); not yet deployed |

## Research

SpecMesh builds on Garg and Soni, *When Acceptance Varies: Memory, Optimality, and Cost in
Speculative Decoding* (preprint): the exact replay estimator, the persistence result behind
the state-dependent threshold, and the cost analysis behind deciding to draft before drafting.

```bibtex
@misc{garg2026acceptance,
  title  = {When Acceptance Varies: Memory, Optimality, and Cost in Speculative Decoding},
  author = {Garg, Tanish and Soni, Ananya},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Apache-2.0. Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
