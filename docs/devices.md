# Drafting devices: Macs, iPhones, browsers

The drafter must share the target model's tokenizer. Pick a small model from the same family
(for a Qwen3 target, a 0.5–1.5B Qwen model; for Llama 3.x, Llama 3.2 1B).

## Mac (Apple Silicon)

```bash
pip install "specmesh[mlx]"
specmesh connect wss://gpu.example.com --drafter mlx:mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --tokenizer Qwen/Qwen3-8B
```

`MLXDrafter` keeps one prompt cache and trims it when the tree builder jumps between
branches, so walking down a branch costs one token per step. Without MLX,
`--drafter hf:<model>` runs on the GPU through PyTorch's MPS backend.

`MLXDrafter` and `LlamaCppDrafter` were checked against PyTorch on a Linux CPU (same logits up
to rounding, tiny Llama model). They have not run on Apple hardware yet, so check yours:

```bash
pip install "specmesh[mlx,dev]"
python -c "from specmesh.drafters.mlx import MLXDrafter; d = MLXDrafter('mlx-community/Qwen2.5-0.5B-Instruct-4bit'); \
import numpy as np; a = d.logits([1, 2, 3]); b = d.logits([1, 2, 3, 4]); c = d.logits([1, 2, 5]); print(a.shape, np.argmax(b), np.argmax(c))"
```

## iPhone and iPad

Safari supports WebGPU on recent iOS versions, so the browser package drafts on the phone's
GPU with no app install: open a page that uses `@specmesh/web` with `TransformersDrafter`.
On devices without WebGPU the client falls back to `LookupDrafter` (no model download) or to
plain decoding; correctness is unaffected.

## Browsers in general

`TransformersDrafter.webgpuAvailable()` tells you whether WebGPU is present. The bandit on
the native clients (and the server's node price on all clients) keeps slow devices from
slowing anyone down: if drafting doesn't pay on a device, it stops drafting.
