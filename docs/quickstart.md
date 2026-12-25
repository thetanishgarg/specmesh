# Quickstart

Five minutes from `pip install` to an accelerated chat. Every path gives the output of the
target model alone: the server verifies every drafted token.

## 1. Try it without a GPU

Until the first release is on PyPI, install from git (the `[extra] @ git+...` form works for
every extra below, e.g. `"specmesh[vllm] @ git+https://github.com/thetanishgarg/specmesh#subdirectory=python"`):

```bash
pip install "git+https://github.com/thetanishgarg/specmesh#subdirectory=python"
specmesh demo
```

`specmesh demo` starts a server over the built-in demo model (a small n-gram model of a
bundled text, so it prints real sentences) on a simulated GPU, and races plain decoding
against SpecMesh over an emulated 4G link. Drafted-and-accepted tokens are highlighted, and
it checks the two outputs are identical. `--link wifi|4g|cross-region|3g`, `--prompt`,
`--tokens` change the setup.

The same race in a browser:

```bash
specmesh serve --simulate-rtt-ms 60   # demo backend is the default
# open http://localhost:8642 (redirects to /demo)
```

## 2. Run a real server

On a machine with an NVIDIA GPU:

```bash
pip install "specmesh[vllm]"
specmesh serve --backend vllm --model Qwen/Qwen3-8B --spec-tokens 8
```

Without vLLM (any machine; CPU, CUDA or Apple MPS via Transformers). This backend runs requests
one after another, so it suits a single user or a test, not production load:

```bash
pip install "specmesh[server]"
# refuses to start with a model that cannot do tree verification (sliding-window or
# state-space caches), instead of giving wrong text
specmesh serve --backend hf --model Qwen/Qwen2.5-1.5B-Instruct
```

The vLLM backend is written for vLLM 0.36 and has not been run on a GPU yet. Extra vLLM engine
arguments go in `--engine-args '{"tensor_parallel_size": 2}'`.

The server exposes:

| URL | What |
| --- | --- |
| `ws://host:8642/smp` | SMP/1 for drafting devices |
| `http://host:8642/v1` | OpenAI-compatible API (server-side lookup drafting) |
| `http://host:8642/dashboard` | live dashboard |
| `http://host:8642/demo` | browser race demo (draft in your browser) |
| `http://host:8642/metrics` | Prometheus metrics |

## 3. Connect a drafting device

The device needs a small model **with the same tokenizer** as the target (same family):

```bash
# Apple Silicon (Mac): MLX
pip install "specmesh[mlx]"
specmesh connect ws://gpu-host:8642 --drafter mlx:Qwen/Qwen2.5-0.5B-Instruct --tokenizer Qwen/Qwen3-8B

# Any machine: Transformers
specmesh connect ws://gpu-host:8642 --drafter hf:Qwen/Qwen2.5-0.5B-Instruct --tokenizer Qwen/Qwen3-8B

# GGUF via llama.cpp
specmesh connect ws://gpu-host:8642 --drafter gguf:qwen2.5-0.5b-q8_0.gguf --tokenizer Qwen/Qwen3-8B
```

If the server uses `--auth`, set `SPECMESH_API_KEY` for the device (or pass `--api-key`).

`specmesh connect` serves an OpenAI-compatible endpoint on `http://localhost:8643/v1`.
Point any OpenAI client at it — that's the one-line change:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8643/v1", api_key="unused")
print(client.chat.completions.create(model="specmesh", messages=[{"role": "user", "content": "Hi"}]))
```

`curl http://localhost:8643/status` shows tokens per round, acceptance and the drafter bandit.

## 4. In the browser

```ts
import { SpecMeshClient, LookupDrafter, TransformersDrafter, type Drafter } from "@specmesh/web";

const client = await SpecMeshClient.connect("wss://gpu.example.com");
let drafter: Drafter = new LookupDrafter(); // no download
if (TransformersDrafter.webgpuAvailable()) {
  const neural = new TransformersDrafter("onnx-community/Qwen2.5-0.5B-Instruct");
  await neural.load();
  drafter = neural;
}
for await (const tokens of client.generate({ messages, params: { temperature: 0, maxTokens: 256 }, drafter })) {
  // token ids, verified by the server
}
// throws SpecMeshError if the server refuses the request or the connection drops
```

The live demo page is in `web/apps/demo` (`npm run build`, then serve `web/apps/demo/dist`).

### What the OpenAI-compatible API supports

Chat and text completions, streaming, `temperature`, `top_p`, `top_k`, `seed`, `stop`,
`max_tokens`, `stream_options.include_usage`, and text content parts. Anything that would
change the answer but is not implemented (`tools`, `n > 1`, `logprobs`, penalties,
`logit_bias`, images, `response_format: json_object`) is refused with a 400 rather than ignored.
A `response_format: json_schema` without `"strict": true` is accepted, but it only helps drafting:
it does **not** force valid JSON.

## 5. Check your setup

```bash
specmesh doctor --server ws://gpu-host:8642 --tokenizer Qwen/Qwen3-8B
```

It prints installed backends, the round-trip time to the server and whether your tokenizer
matches the server's.
