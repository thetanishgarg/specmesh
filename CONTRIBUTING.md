# Contributing to SpecMesh

Thanks for helping. The short version:

1. **Correctness first.** Nothing merges if greedy output differs from plain greedy decoding by
   a single token, or if the sampled-distribution tests fail. These tests are the project's
   credibility and are never skipped.
2. **Protocol changes** update `proto/SMP1.md`, all three codecs (Python, Rust, TypeScript) and
   the golden vectors (`python -m specmesh.protocol.vectors > proto/testvectors/smp1.json`).
3. **Run the checks** before opening a pull request:

```bash
# Python
cd python && pip install -e ".[dev,learn]" && ruff check specmesh tests && ruff format --check specmesh tests && mypy specmesh && pytest -q
# Rust
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo test
# TypeScript (interop tests need SPECMESH_PYTHON pointing at a Python with specmesh installed)
cd web && npm ci && npm run typecheck && npm test
```

4. Commits follow Conventional Commits (`feat:`, `fix:`, `perf:`, `docs:` ...).
5. Performance claims come with a reproducible command (`specmesh bench ...`) and its output.

Good first issues are labelled `good first issue`. Questions: open a GitHub Discussion.
