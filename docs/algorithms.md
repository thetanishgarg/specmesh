# Algorithms

Six algorithms, each a module with its own tests. A2–A6 change only speed; A1 alone decides
what is output, and it is lossless.

## A1. Lossless tree verification — `verify.py`

- **Greedy:** accept the longest path whose tokens equal the target's arg max; append the
  target's own next token. Output equals plain greedy decoding (`tests/test_verify.py`,
  `tests/test_hf_backend.py` with real transformers, `tests/test_e2e.py` over sockets).
- **Sampled:** multi-step speculative sampling. Draws at a node are i.i.d. from the node's
  draft distribution `q`; duplicates are collapsed with a multiplicity and replayed in a
  uniformly random order of the multiset (exchangeability restores the i.i.d. order). After a
  rejection the target becomes the residual `max(0, r − q)/(1 − Σ min(r, q))`. A chi-square
  test over 60,000 trials per configuration checks the joint law of the first two tokens.
- **Untrusted clients (sampled, the default):** the rule above is exact only if every draw
  really came from the `q` the client sent, which the server cannot check. A client that
  claims `q(x) = 1/65536` for a rare token would get it accepted almost every time. So by
  default the server ignores client `q` and verifies each drafted token as a point mass:
  accept `x` with probability `r(x)`, otherwise set `r(x) = 0` and renormalize. Drafts are
  fixed before the server draws its private random numbers, so this is exact whatever the
  client sends (`tests/test_untrusted_drafts.py`). Acceptance is `r(x)` rather than
  `min(1, r(x)/q(x))`; `specmesh serve --trust-client-draft-probs` restores the higher rate
  for deployments where every client is trusted. Greedy verification never used `q`.
- **Truncation:** a server may drop whole sibling groups (charged by draws) but never part
  of one — dropping selected draws would bias verification.

## A2. Latency-optimal draft trees — `algorithms/tree_builder.py`

Best-first growth by *path value* (estimated probability of reaching a node). For a fixed
size the highest-value nodes are optimal, since expected accepted length is their sum. A node
is added while

```
path_value(n) ≥ λ(b) · dt(n)
```

`dt` is the node's server price (per-node step time × sessions sharing the step, from the
server's POLICY) plus the drafter evaluation needed to expand it. `λ(b)` is the throughput
expected in the current regime belief `b`, tracked separately for easy and hard text. Using a
state-dependent λ instead of the average is the preprint's correction: a single threshold
over-drafts in easy text (Garg and Soni, §5 and §8.1). Acceptance probabilities come from an
online logistic calibrator per drafter (features: draft probability, entropy, belief, depth,
and whether the token is the drafter's favourite — under greedy decoding the target accepts
exactly its arg max, so a drafter's top choice is often right even when the drafter is unsure).

## A3. Speculating on the speculation — `client/generation.py`, `guess_outcomes`

While tree *k* is in flight, the client enumerates the most likely outcomes of verifying it
(accepted path to node *n*, rejection of all of *n*'s children, then a non-child token *y*:
probability ≈ `(path_value(n) − Σ path_value(children)) · P(y | no child)`) and sends conditional trees built on them, tagged with the chain hash
of the assumed sequence. The server checks the hash before any model work. A hit hides a
full round trip; a miss costs a stale verdict and some idle device time. A guess is sent only
when its probability, corrected by the observed hit rate, clears a floor (5% by default).
Conditional trees can chain (`depends_on`). Pipelining pays when outcomes are predictable
(easy text, copying); with wide trees the outcome mass is spread thin, and the gate keeps
the client from wasting effort.

## A4. Load-aware server policy — `algorithms/policy.py`

AIMD on a global per-step node budget around a step-time target; water-filling of the budget
across sessions by round-weighted efficiency (committed draft tokens per verified node);
sessions too inefficient to pay for verification are moved to the no-draft path with periodic
probes; an online least-squares fit of `step_time = base + per_node · nodes` supplies the node
price clients use.

## A5. Drafter selection — `algorithms/bandit.py`

Contextual Thompson sampling over arms `{none, neural, lookup, mix}` (plus a structured-output
drafter mixed in when a JSON schema is given). The decision is made before drafting from free
signals (regime belief, copy rate, mode). Arms that cannot propose anything at this position
(the lookup drafter with no n-gram match) are masked first, since checking costs nothing. The reward is round throughput, so an accurate but
slow drafter loses to cheaper ones on slow devices — the preprint's finding that draft cost,
not acceptance, decides on commodity hardware. Context statistics fall back to pooled
statistics until a context has enough data.

## A6. Drafters that learn — `learn/lora.py`, `learn/federated.py`, `server/adapters.py`

The client keeps recent generations, fine-tunes a LoRA adapter on the drafter (cross-entropy
on the target's tokens plus KL to soft labels when the server sends them), and promotes it
only if held-out agreement improves. Federated mode uploads clipped adapter deltas; the hub
averages them (optionally with Gaussian DP noise) once enough clients contribute and serves
the result with a SHA-256 digest.

## Analysis tools from the preprint

- `replay.py`: the exact replay estimator (Lemma 3), the landmark formula, the Lambert-W best
  fixed length, the harmonic-mean bound, bootstrap intervals; `specmesh replay traces.npz`.
- `algorithms/regime.py`: exact evaluation of the two-regime Model C — `tests/test_regime.py`
  reproduces the preprint's Table 2 to three decimals — and a belief-grid solver for the
  hidden-regime case.
