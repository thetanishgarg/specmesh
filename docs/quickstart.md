# Quickstart

Five minutes from `pip install` to an accelerated chat. Every path keeps output identical to
the target model alone: the server verifies every drafted token.

## 1. Try it without a GPU (toy model)

```bash
pip install specmesh
specmesh demo                 # toy server + drafting client in one process, over an emulated 4G link
```

```
       no drafting:   11.6 tokens/s  1.00 tokens/round  (link 4g, simulated 20 ms target step)
 SpecMesh drafting:   33.4 tokens/s  3.31 tokens/round  (link 4g, simulated 20 ms target step)
```

## 2. Run a real server

On a machine with an NVIDIA GPU:

```bash
pip install "specmesh[vllm]"
specmesh serve --backend vllm --model Qwen/Qwen3-8B --spec-tokens 8
```

Without vLLM (any machine; CPU, CUDA or Apple MPS via Transformers, one request at a time):

```bash
pip install "specmesh[server]"
specmesh serve --backend hf --model Qwen/Qwen2.5-1.5B-Instruct
```

The server exposes:

| URL | What |
| --- | --- |
| `ws://host:8642/smp` | SMP/1 for drafting devices |
| `http://host:8642/v1` | OpenAI-compatible API (server-side lookup drafting) |
| `http://host:8642/dashboard` | live dashboard |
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
import { SpecMeshClient, LookupDrafter, TransformersDrafter } from "@specmesh/web";

const client = await SpecMeshClient.connect("wss://gpu.example.com");
const drafter = TransformersDrafter.webgpuAvailable()
  ? new TransformersDrafter("onnx-community/Qwen2.5-0.5B-Instruct")
  : new LookupDrafter();
await (drafter as any).load?.();
for await (const tokens of client.generate({ messages, params: { temperature: 0, maxTokens: 256 }, drafter })) {
  // token ids, verified by the server
}
```

The live demo page is in `web/apps/demo` (`npm run build`, then serve `web/apps/demo/dist`).

## 5. Check your setup

```bash
specmesh doctor --server ws://gpu-host:8642 --tokenizer Qwen/Qwen3-8B
```

It prints installed backends, the round-trip time to the server and whether your tokenizer
matches the server's.
