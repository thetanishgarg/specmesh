# specmesh (Python)

Server, client, daemon, drafters, algorithms and the vLLM plugin for
[SpecMesh](https://github.com/thetanishgarg/specmesh): distributed speculative decoding where
client devices draft and the server verifies losslessly.

```bash
# until the first PyPI release, install from git; extras work the same way:
#   pip install "specmesh[server] @ git+https://github.com/thetanishgarg/specmesh#subdirectory=python"
pip install specmesh            # core: protocol, algorithms, demo backend, client
pip install "specmesh[server]"  # Transformers backend
pip install "specmesh[vllm]"    # vLLM backend (GPU)
pip install "specmesh[mlx]"     # Apple Silicon drafter
specmesh demo
```

See the [main README](https://github.com/thetanishgarg/specmesh#readme) and `docs/`.
