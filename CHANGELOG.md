# Changelog

## Unreleased

### Fixed

- Sampled verification trusted the draft distribution each client reported, so a client could
  make the server emit tokens the model rates as unlikely. Sampled requests now use coupled
  sampling by default.
- One malformed draft tree or one failing request no longer stalls every session in the same
  verification step.
- A dropped connection no longer ends an answer early with `finish_reason: "stop"`. The Python
  client reconnects and resumes; whatever cannot finish is reported as an error.
- vLLM: client drafts were never found, because vLLM adds a random suffix to request ids; and
  a request that closed could hide another request's drafts.
- llama.cpp drafter: it read an empty logits buffer, so its drafts were arbitrary.
- Chat prompts with transformers 5 were built from the wrong object.
- `temperature: NaN` hung a request forever; over-long prompts and negative seeds gave HTTP 500.
- Text ending in an incomplete UTF-8 character was lost.
- Per-key rate limits counted connections, not requests; revoked keys kept working on open
  connections.
- An idle server kept reporting its last load, so autoscalers never scaled down.
- The browser client ignored errors and lost connections, and could wait forever.
- Gateway: tries other servers when one is down, times out silent peers, limits sessions and
  message sizes, shuts down cleanly.
- Helm: GPU and memory limits overwrote each other; the autoscaling query scaled in under load;
  the gateway did not know autoscaled servers. Docker: `--auth` could not write its database.
- AWS: the gateway was open to the internet without authentication by default, and the Hugging
  Face token was written to the boot log.

### Added

- Coupled sampling, now the default for sampled requests: the server draws every token itself,
  so the output is exact even if a client lies about its drafts. Seeded requests always use
  it, so a seed gives the same text with and without drafting.
- `--trust-client-draft-probs`: rejection sampling with the client's draft distribution, for
  higher acceptance with trusted devices only.
- SMP/1: `resume_from` in OPEN_GEN, `features` in WELCOME, error codes `overloaded` and
  `unavailable`. Older peers keep working.
- `--engine-args`, `--session-idle-s`, `SPECMESH_API_KEY`; `/metrics` on the gateway.
- `docs/gpu-test-plan.md` and `scripts/compare_outputs.py`: the first real-GPU run, step by step.
- With `--auth`, `/metrics`, `/api/stats` and `/dashboard` need a key; `--public-metrics` keeps
  them open for private-network scrapers.
- The Transformers backend checks at start that tree scoring matches plain decoding, and
  refuses models where it does not.

### Changed

- The OpenAI API refuses parameters it does not implement instead of ignoring them.
- `@specmesh/web`: `generate()` throws `SpecMeshError` when a request fails or the connection
  drops, and an `AbortError` when aborted.
- Requires `transformers >= 4.56` and, for the vLLM backend, vLLM 0.36.
- Terraform: `clients_cidr` defaults to `allowed_cidr`; API keys are required by default.
