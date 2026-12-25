<h1 align="center">SpecMesh</h1>

<p align="center">
  <b>Your users' devices draft tokens. Your GPU only verifies.</b><br>
  The same answers as your model alone: faster, and more users per GPU.
</p>

<p align="center">
  <a href="https://github.com/thetanishgarg/specmesh/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/thetanishgarg/specmesh/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="Status: pre-release" src="https://img.shields.io/badge/status-pre--release-orange">
</p>

<p align="center">
  <img src="docs/assets/demo-browser.gif" alt="Browser demo: plain decoding on the left crawls at about 10 tokens per second; SpecMesh on the right, with tokens drafted in the browser highlighted, finishes the same 160 tokens at about 75 tokens per second and reports identical output" width="900">
</p>
<p align="center"><sub>Left: the server decodes alone, one token per round trip. Right: SpecMesh; highlighted tokens were drafted in the browser and accepted. Both produce the same 160 tokens. Built-in demo model, simulated GPU and a simulated 60 ms network.</sub></p>

## Try it in one minute

No GPU, no model download, no account.

```bash
pip install "git+https://github.com/thetanishgarg/specmesh#subdirectory=python"
specmesh demo
```

<p align="center"><img src="docs/assets/demo-terminal.gif" alt="specmesh demo in a terminal: plain decoding and SpecMesh stream the same text side by side; SpecMesh is about 3x faster and the run ends with 'identical output (160 tokens)'" width="820"></p>

Then race in your browser:

```bash
specmesh serve --simulate-rtt-ms 60     # demo model on a simulated GPU, 4G-like latency
# open http://localhost:8642
```

> SpecMesh is not on PyPI or npm yet; `pip install specmesh` and `npm i @specmesh/web` arrive
> with the first release. Everything below works from a git install today.

## Why this exists

A large model on a GPU spends most of each decoding step moving its weights through memory,
so checking ten guessed tokens costs about the same as producing one. That is why
speculative decoding works: a small model guesses, the large model checks all of the guesses
at once, and every guess it agrees with is free.

SpecMesh moves the small model off your GPU and onto the devices of the people using it:
laptops, phones and browsers that already have spare compute. Your server stops generating
and starts verifying, so each GPU step serves more users.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Devices (Mac, phone or browser, any app) send draft trees through the Rust gateway to the GPU server, which verifies them in batched steps on vLLM or Transformers and sends verdicts back. The output is exactly what the big model alone would produce." width="900">
</picture>

Running drafts on other people's hardware raises three problems, and SpecMesh is built
around them:

- **The network is slower than the GPU.** A phone's round trip (~60 ms) is longer than a
  model step (~20 ms). Devices send *trees* of guesses sized against the real network,
  server and device costs, and start the next tree before the verdict arrives.
- **Many users share one GPU.** Every extra guess slows the step for everyone, so the server
  publishes a price per guess that rises with load, and devices shrink their trees when it
  is busy.
- **Devices are untrusted.** Every token is checked by the server, so a slow, wrong or
  malicious device only wastes its own time. With sampling, the server draws each token
  itself and never relies on what a device reports about its drafts, so no device can steer
  the output. (`--trust-client-draft-probs` accepts more drafts for fleets of devices you
  control; see [the security model](docs/deployment.md#security-model).)

## Proof

### The answer does not change

Greedy decoding gives the same tokens as the model alone. This is checked in CI end to end:

| What is compared | Where |
| --- | --- |
| A real transformer (tiny Qwen2, tree attention, KV-cache crop) | [`test_hf_backend.py`](python/tests/test_hf_backend.py) |
| Python client ↔ server over WebSocket, with simulated network delay | [`test_e2e.py`](python/tests/test_e2e.py) |
| Python client → Rust gateway → server | [`test_gateway_interop.py`](python/tests/test_gateway_interop.py) |
| TypeScript client ↔ Python server, including the browser drafter | [`interop.test.ts`](web/packages/specmesh-web/test/interop.test.ts), [`demo-interop.test.ts`](web/packages/specmesh-web/test/demo-interop.test.ts) |
| The demo above (`specmesh demo` exits non-zero if outputs differ) | [`test_demo.py`](python/tests/test_demo.py) |

With sampling (temperature > 0), outputs are random, so the guarantee is about the
distribution: SpecMesh samples from exactly the model's distribution, however bad the draft.
With a `seed`, the text is the same with and without drafting.
Here the draft model favours tokens 3 and 5; SpecMesh's output follows the target instead:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/proof-sampled-dark.svg">
  <img src="docs/assets/proof-sampled-light.svg" alt="Bar chart of six tokens: the draft model's proposals differ sharply from the target model, while SpecMesh's measured output frequencies match the target model's probabilities; chi-square p = 0.26 over 60,000 trials" width="640">
</picture>

On a real GPU, "the same" has the usual limit: batch size and shape change the last bits of
floating-point logits, so when two tokens are almost exactly tied, any two runs of the same
model can differ, with or without SpecMesh.

[`test_verify.py`](python/tests/test_verify.py) runs chi-square tests like this on trees with
repeated draws and several levels. The SMP/1 wire format has one set of
[golden vectors](proto/testvectors/smp1.json) checked by the Python, Rust and TypeScript
codecs.

### It is faster, and it holds up under load

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-throughput-dark.svg">
  <img src="docs/assets/bench-throughput-light.svg" alt="Grouped bars of tokens per second per user for 1, 4 and 16 users on Wi-Fi, 4G and cross-region links: SpecMesh is highest in every group, for example 30 versus 23 for a fixed 4-token chain and 12 without drafting on 4G with one user" width="900">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-capacity-dark.svg">
  <img src="docs/assets/bench-capacity-light.svg" alt="Users served at p95 under 60 ms per token: on 4G, no drafting serves 0, a fixed chain 4, SpecMesh 16" width="640">
</picture>

Against no drafting, SpecMesh is 1.2–2.7× faster per user. Against the usual approach of a
fixed 4-token draft chain, it is ahead in all nine settings, by 2–33%. On a 4G link it keeps
16 users under 60 ms per token where the fixed chain manages 4.

> These numbers come from the CPU simulator: the real server, client, protocol and
> algorithms, with a simulated 20 ms GPU step and a 3 ms device drafter. They are not GPU
> measurements. Method, full tables and how to reproduce: [docs/benchmarks.md](docs/benchmarks.md).

### What you see when it runs

Every server has a live dashboard at `/dashboard` and Prometheus metrics at `/metrics`:

<p align="center"><img src="docs/assets/dashboard.png" alt="SpecMesh dashboard: 427 target steps saved by client drafting, 9.06 tokens per verification round, acceptance per draft node, step times and acceptance by drafter" width="820"></p>

## Use it with your own model

**1. On the GPU machine**, serve an open-weight model with vLLM:

```bash
pip install "specmesh[vllm] @ git+https://github.com/thetanishgarg/specmesh#subdirectory=python"
specmesh serve --backend vllm --model Qwen/Qwen3-8B
```

**2. On each device**, run a small model from the same family. Your apps talk to a local
OpenAI-compatible endpoint, so the only change is the base URL:

```bash
pip install "specmesh[mlx] @ git+https://github.com/thetanishgarg/specmesh#subdirectory=python"   # Apple Silicon
specmesh connect ws://gpu-host:8642 --drafter mlx:mlx-community/Qwen2.5-0.5B-Instruct-4bit --tokenizer Qwen/Qwen3-8B

export OPENAI_BASE_URL=http://localhost:8643/v1   # any OpenAI SDK, LangChain, Open WebUI...
```

**3. In a web app**, let visitors draft in their browser:

```ts
import { SpecMeshClient, TransformersDrafter } from "@specmesh/web";

const drafter = new TransformersDrafter("onnx-community/Qwen2.5-0.5B-Instruct");
await drafter.load();
const client = await SpecMeshClient.connect("wss://gpu.example.com");
for await (const tokens of client.generate({ messages, params: { temperature: 0, maxTokens: 256 }, drafter })) {
  render(tokens);
}
```

More: [quickstart](docs/quickstart.md) · [deployment](docs/deployment.md) (Docker Compose,
Helm, Terraform) · [devices](docs/devices.md) (Mac, iPhone, browsers) ·
[architecture](docs/architecture.md) · [algorithms](docs/algorithms.md) ·
[protocol](proto/SMP1.md) · [GPU test plan](docs/gpu-test-plan.md)

## What is in the box

| | |
| --- | --- |
| `specmesh serve` | Verification server for vLLM or Transformers; OpenAI API, dashboard, metrics, API keys |
| `specmesh connect` | Device daemon: drafting with MLX, llama.cpp, PyTorch or prompt lookup; local OpenAI endpoint |
| `@specmesh/web` | Browser client with WebGPU drafting and a React hook |
| `specmesh-gateway` | Rust edge: QUIC and WebSocket, key checks, sticky routing, failover between servers |
| Deploy kit | Docker images, Compose with Prometheus and Grafana, Helm chart, Terraform for one AWS GPU VM |
| `specmesh bench`, `specmesh replay` | Simulator and real-server benchmarks; the exact replay estimator from the paper |

## Status

SpecMesh is pre-release. What has and has not been run:

| Part | State |
| --- | --- |
| Verification, protocol, server, client, daemon, OpenAI API, algorithms | Tested on CPU with the demo model, a synthetic model and a tiny real transformer, including lost connections, failing backends and hostile input |
| Rust gateway | Tested, including Python ↔ gateway ↔ server |
| Browser package and demo | Tested in Node and headless Chrome against a live server |
| Docker images (server, gateway) | Built and smoke-tested in CI |
| vLLM integration | Written for vLLM 0.36 and tested against a simulated vLLM; **not yet run on a GPU** |
| MLX and llama.cpp drafters | Logits checked against PyTorch on a Linux CPU with a tiny model; **not yet run on Apple hardware** ([how to check yours](docs/devices.md)) |
| Helm chart, Terraform | Linted and validated in CI; not yet deployed |

If you run it on a GPU or a Mac, please open an issue with what you saw, good or bad.

## Research

SpecMesh builds on Garg and Soni, *When Acceptance Varies: Memory, Optimality, and Cost in
Speculative Decoding* (preprint): the exact replay estimator, the persistence result behind
the state-dependent stopping rule, and the cost analysis behind deciding whether to draft
before drafting.

```bibtex
@misc{garg2026acceptance,
  title  = {When Acceptance Varies: Memory, Optimality, and Cost in Speculative Decoding},
  author = {Garg, Tanish and Soni, Ananya},
  year   = {2026},
  note   = {Preprint}
}
```

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Changes: [CHANGELOG.md](CHANGELOG.md). Security
reports: [SECURITY.md](SECURITY.md). Licensed under [Apache-2.0](LICENSE).
