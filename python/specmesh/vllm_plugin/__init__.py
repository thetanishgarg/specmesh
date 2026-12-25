"""vLLM integration.

Installing SpecMesh registers a vLLM *general plugin* (entry point ``vllm.general_plugins``)
that registers a custom speculative method named ``specmesh``. Start vLLM with::

    vllm serve Qwen/Qwen3-32B \\
        --speculative-config '{"method": "specmesh", "num_speculative_tokens": 8}'

or let ``specmesh serve --backend vllm`` do it. Inside vLLM's model runner, the
:class:`~specmesh.vllm_plugin.speculator.RemoteDraftSpeculator` reads each request's latest
client draft from a shared-memory :class:`~specmesh.vllm_plugin.board.DraftBoard` and hands
it to vLLM's own (lossless) rejection sampler. vLLM never waits for a client: a draft that
has not arrived yet costs nothing, because the speculator falls back to a cheap filler that
is simply rejected.

Status: the board and the server-side engine are tested on CPU with a fake vLLM; the
speculator class is written against vLLM 0.36.0's V2 model runner ``BaseSpeculator`` interface
and needs a GPU run to validate.
"""

from __future__ import annotations

BOARD_NAME_ENV = "SPECMESH_BOARD"
DEFAULT_BOARD = "specmesh-board"


def register() -> None:
    """vLLM general-plugin entry point. Safe to call when vLLM is missing or older."""
    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method
    except Exception:  # pragma: no cover - vLLM absent or without custom methods
        return
    import contextlib

    with contextlib.suppress(ValueError):  # already registered in this process
        register_speculative_method(
            "specmesh", "specmesh.vllm_plugin.config.SpecMeshSpeculatorConfig"
        )
