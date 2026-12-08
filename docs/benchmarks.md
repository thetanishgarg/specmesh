# Benchmarks

## What is measured

`specmesh bench sim` runs the real server, client, protocol and algorithms on CPU. Only two
things are simulated:

- **The target model's step time.** The toy backend sleeps `20 ms + 0.15 ms × nodes` per
  batched step, the shape of a memory-bound GPU decode step (an 8B model on one A10G-class
  GPU is in this range). Its tokens come from a deterministic toy language model with
  persistent easy/hard regimes, like real text.
- **The device and the network.** Each simulated user has a toy drafter whose forward pass
  takes 3 ms (a 0.5B 4-bit model on a laptop is in this range) and a link with the round-trip
  time and jitter of the named profile (`wifi` ≈ 15 ms, `4g` ≈ 60 ms, `cross-region` ≈ 80 ms
  RTT; see `specmesh/bench/netem.py`).

Three strategies, same server, same prompts, greedy decoding, 64 tokens per request, 2
timed requests per user after one untimed warm-up request (devices are long-lived, so the
calibrators and the bandit are measured warm; the baselines have nothing to learn):

- **plain** — no speculation; one token per round trip.
- **naive** — a fixed 4-token draft chain every round (what most edge–cloud systems do).
- **specmesh** — everything on: latency-optimal trees, the bandit, load-aware pricing,
  pipelining.

Every run checks that outputs are correct (greedy outputs equal plain decoding).

## Results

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

Full table (`docs/bench/sim-results.md`, raw data in `sim-results.json`):

| link | strategy | users | tok/s per user | TPOT p95 (ms) | tokens/round | nodes/token | bytes/token | server busy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wifi | plain | 1 | 25.5 | 39.2 | 1.00 | 0.00 | 56 | 53% |
| wifi | plain | 4 | 23.0 | 43.4 | 1.00 | 0.00 | 56 | 98% |
| wifi | plain | 16 | 21.9 | 45.6 | 1.00 | 0.00 | 56 | 98% |
| wifi | naive | 1 | 42.5 | 17.3 | 2.37 | 1.69 | 46 | 38% |
| wifi | naive | 4 | 37.3 | 28.5 | 2.80 | 1.43 | 40 | 89% |
| wifi | naive | 16 | 25.4 | 38.4 | 3.02 | 1.33 | 38 | 82% |
| wifi | specmesh | 1 | 54.2 | 13.7 | 2.98 | 3.60 | 59 | 41% |
| wifi | specmesh | 4 | 43.2 | 25.9 | 3.71 | 6.01 | 84 | 85% |
| wifi | specmesh | 16 | 27.0 | 38.1 | 3.02 | 3.31 | 69 | 91% |
| 4g | plain | 1 | 11.8 | 84.5 | 1.00 | 0.00 | 57 | 25% |
| 4g | plain | 4 | 11.1 | 90.4 | 1.00 | 0.00 | 57 | 88% |
| 4g | plain | 16 | 10.3 | 97.4 | 1.00 | 0.00 | 57 | 97% |
| 4g | naive | 1 | 23.0 | 31.8 | 2.37 | 1.69 | 46 | 21% |
| 4g | naive | 4 | 22.3 | 46.6 | 2.80 | 1.43 | 40 | 66% |
| 4g | naive | 16 | 16.6 | 61.2 | 3.02 | 1.33 | 39 | 78% |
| 4g | specmesh | 1 | 30.0 | 22.5 | 3.37 | 5.28 | 72 | 21% |
| 4g | specmesh | 4 | 28.2 | 41.5 | 4.53 | 7.61 | 93 | 58% |
| 4g | specmesh | 16 | 17.0 | 56.1 | 3.94 | 5.26 | 77 | 72% |
| cross-region | plain | 1 | 9.5 | 105.3 | 1.00 | 0.00 | 57 | 20% |
| cross-region | plain | 4 | 9.4 | 106.1 | 1.00 | 0.00 | 57 | 78% |
| cross-region | plain | 16 | 8.7 | 113.7 | 1.00 | 0.00 | 57 | 96% |
| cross-region | naive | 1 | 19.1 | 38.7 | 2.37 | 1.69 | 46 | 17% |
| cross-region | naive | 4 | 19.0 | 56.1 | 2.80 | 1.43 | 40 | 55% |
| cross-region | naive | 16 | 13.7 | 71.2 | 3.02 | 1.33 | 39 | 74% |
| cross-region | specmesh | 1 | 25.4 | 25.6 | 3.56 | 6.11 | 79 | 17% |
| cross-region | specmesh | 4 | 24.2 | 46.8 | 4.61 | 7.68 | 93 | 50% |
| cross-region | specmesh | 16 | 16.0 | 60.1 | 4.34 | 6.09 | 82 | 74% |

Users served within p95 TPOT <= 60 ms (largest tested level):

| link | plain | naive | specmesh |
| --- | --- | --- | --- |
| wifi | 16 | 16 | 16 |
| 4g | 0 | 4 | 16 |
| cross-region | 0 | 4 | 4 |

## How to read this

- **tokens/round** is how many tokens each verification round commits; **nodes/token** is
  the server work spent per committed token; **bytes/token** is protocol traffic.
- SpecMesh is ahead of the fixed chain in every cell. The margin is largest for one to four
  users on slow links (bigger trees amortise the round trip) and smallest at 16 users, where
  the server's node price shrinks trees towards the chain.
- These are simulator numbers on a 2-core machine: the server runs in its own process, but
  all simulated clients share one process, so client CPU is shared between users. Real
  numbers need a GPU run (below).

## Reproduce

```bash
pip install "git+https://github.com/thetanishgarg/specmesh#subdirectory=python"   # PyPI: pip install specmesh
specmesh bench sim --links wifi,4g,cross-region --users 1,4,16 --out results.json
```

Against a real server, from a real device:

```bash
specmesh bench remote ws://gpu-host:8642 --drafter mlx:mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --tokenizer Qwen/Qwen3-8B --strategies plain,naive,specmesh --users 1,4 --link lan
```
