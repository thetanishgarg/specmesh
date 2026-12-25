# GPU test plan

SpecMesh has only run on CPU so far. This plan is the first real-hardware run: it checks that
the output is exactly the target model's, then measures speed against plain decoding and
against vLLM's own speculative decoding. Run the stages in order; each one has a pass
condition, and a failure stops the run until it is understood.

## Setup

| Item | Choice | Why |
| --- | --- | --- |
| GPU | 1× NVIDIA L4 24 GB (AWS `g6.xlarge`) or A10G 24 GB (`g5.xlarge`) | The class the simulator models; Qwen3-8B fits in bf16 |
| OS and driver | Ubuntu 22.04, NVIDIA driver 550 or newer, CUDA 12.x | What the vLLM image expects |
| vLLM | 0.36.x, the version `specmesh[vllm]` pins (image `vllm/vllm-openai:v0.36.0` in `deploy/docker/Dockerfile.server-vllm`) | The speculator targets 0.36's V2 model runner |
| Target | `Qwen/Qwen3-8B` | About 16 GB in bf16 |
| Drafter | `Qwen/Qwen3-0.6B` | Same family and tokenizer as the target |
| Drafting device | An Apple-silicon Mac (`--drafter hf:` on MPS, or MLX if a 4-bit Qwen3-0.6B build is at hand); otherwise the GPU box's CPU | The real deployment shape |
| SpecMesh | This repository at the commit under test | Record the commit SHA with every result |

Two vLLM servers do not fit on one 24 GB GPU together: start and stop them one at a time.
Write down for every stage: GPU model, driver, vLLM version, SpecMesh commit, and the files
produced.

```bash
git clone https://github.com/thetanishgarg/specmesh && cd specmesh
python -m venv .venv && . .venv/bin/activate
pip install -e "python[vllm,dev]"          # GPU box
# on the Mac:  pip install -e "python[hf]"   (or "python[mlx]")
```

## Stage 1: Transformers backend, exact greedy and seeded output

The Transformers backend checks at start-up that tree scoring matches plain decoding and
refuses the model if it does not. Use a smaller model so the stage is quick.

```bash
cd python && pytest -q -m "torch or gpu"            # GPU tests, including tree attention
specmesh serve --backend hf --model Qwen/Qwen3-1.7B --dtype bfloat16
# second terminal: device drafting through the local daemon
specmesh connect ws://localhost:8642 --drafter hf:Qwen/Qwen3-0.6B --tokenizer Qwen/Qwen3-1.7B
```

Greedy: the daemon (device drafting) against the server's own endpoint (no device drafts):

```bash
python scripts/compare_outputs.py --a http://localhost:8643/v1 --b http://localhost:8642/v1 \
  --prompts scripts/gpu-prompts.txt --max-tokens 256
```

Seeded sampling: coupled sampling makes a seeded request give the same text with or without
drafting, so the same command with a seed must also match exactly:

```bash
python scripts/compare_outputs.py --a http://localhost:8643/v1 --b http://localhost:8642/v1 \
  --prompts scripts/gpu-prompts.txt --max-tokens 256 --temperature 0.8 --seed 1
```

**Pass:** the start-up self-check passes, the GPU tests pass, and both comparisons report 20 of
20 identical.

## Stage 2: vLLM backend starts and uses client drafts

```bash
specmesh serve --backend vllm --model Qwen/Qwen3-8B --spec-tokens 8 \
  --engine-args '{"max_model_len": 8192, "gpu_memory_utilization": 0.85}'
curl -s localhost:8642/healthz
specmesh connect ws://GPU_HOST:8642 --drafter hf:Qwen/Qwen3-0.6B --tokenizer Qwen/Qwen3-8B
curl -s localhost:8643/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "specmesh", "prompt": "Explain speculative decoding.", "max_tokens": 128, "temperature": 0}'
curl -s localhost:8643/status
```

**Pass:** the vLLM log shows the `specmesh` speculative method registered, `/healthz` returns
`ok: true`, and `/status` on the daemon shows `tokens_per_round` above 1 and accepted drafts.
If `tokens_per_round` stays at 1, client drafts are not reaching vLLM: check the draft board
(`SPECMESH_BOARD`) and the request-id matching in `vllm_plugin/speculator.py` before going on.

## Stage 3: vLLM backend, exact greedy output

Run the same prompts through SpecMesh (device drafting) and through plain vLLM with no
speculation. Stop the SpecMesh server first, then:

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000
```

Save the plain outputs, stop plain vLLM, restart the SpecMesh server and daemon from Stage 2,
and compare against the saved file:

```bash
python scripts/compare_outputs.py --a http://localhost:8000/v1 --model-a Qwen/Qwen3-8B \
  --prompts scripts/gpu-prompts.txt --max-tokens 256 --save plain-greedy.json
# ...stop plain vLLM, start SpecMesh (Stage 2)...
python scripts/compare_outputs.py --a http://localhost:8643/v1 --reference plain-greedy.json \
  --prompts scripts/gpu-prompts.txt --max-tokens 256 --out greedy-vllm.json
```

**Pass:** 20 of 20 identical. vLLM in bf16 can change a near-tie between two tokens when the
batch shape changes, with or without speculation. If outputs differ, rerun the plain server
twice: if plain vLLM also disagrees with itself at the same places, record the cases; if only
SpecMesh differs, treat it as a bug.

## Stage 4: vLLM backend, sampled output

vLLM verifies client drafts as single tokens with its own rejection sampler, which is exact
without trusting the client. Check the first-token distribution of one prompt:

```bash
for i in $(seq 1000); do curl -s localhost:8643/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "specmesh", "prompt": "My favourite fruit is", "max_tokens": 1, "temperature": 1}' \
  | jq -r '.choices[0].text'; done | sort | uniq -c | sort -rn > sampled-specmesh.txt
# the same loop against the plain vLLM server (port 8000, model Qwen/Qwen3-8B) > sampled-plain.txt
```

**Pass:** a chi-square test over the ten most frequent first tokens gives p > 0.01.

## Stage 5: speed

All with greedy decoding, 256 new tokens, the prompts above, at 1, 4 and 16 concurrent users.
Use the Mac as the drafting device over Wi-Fi for the headline row; repeat over a throttled
link (for example macOS Network Link Conditioner's 4G profile) if time allows.

SpecMesh (plain, naive chain and SpecMesh strategies, from the device):

```bash
specmesh bench remote ws://GPU_HOST:8642 --strategies plain,naive,specmesh --users 1,4,16 \
  --drafter hf:Qwen/Qwen3-0.6B --tokenizer Qwen/Qwen3-8B \
  --prompts scripts/gpu-prompts.txt --max-tokens 256 --out bench-specmesh.json
```

vLLM's own speculative decoding with the same drafter on the GPU, the baseline buyers will
compare against (check the flags against the vLLM 0.36 documentation):

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000 \
  --speculative-config '{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 4}'
vllm bench serve --model Qwen/Qwen3-8B --base-url http://localhost:8000 \
  --dataset-name random --random-input-len 128 --random-output-len 256 \
  --num-prompts 64 --max-concurrency 16          # repeat with 1 and 4
```

Record for each row: tokens per second per user, time per output token (p50 and p95), tokens
per verification round, GPU utilisation (`nvidia-smi dmon`), and cost per million tokens
(instance price per hour ÷ tokens per hour).

**Go or no-go:** SpecMesh should beat plain decoding at 1 user and match or beat vLLM's own
speculative decoding in users served per GPU at 16 users. If it does not, publish the numbers
as they are and position SpecMesh for cases where the drafter cannot run on the server.

## Results to keep

Commit `bench-specmesh.json`, `greedy-vllm.json`, the sampled counts and a short summary
(hardware, versions, commit, pass or fail per stage) under `docs/bench/gpu-YYYY-MM-DD/`, and
update the Status table in the README.
