"""vLLM ``SpeculatorConfig`` for the ``specmesh`` method (no draft model on the server)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:  # pragma: no cover
    from vllm.config import SpeculativeConfig


class SpecMeshSpeculatorConfig(SpeculatorConfig):
    base_method = None
    speculator_class = "specmesh.vllm_plugin.speculator.RemoteDraftSpeculator"
    supported_options = frozenset({"speculator_options"})
    prefer_dense_token_history = True  # propose() reads each request's recent tokens

    @classmethod
    def configure(cls, spec: SpeculativeConfig) -> None:
        # drafts come from clients, so there is no draft model to load
        spec.prompt_lookup_max = 0
        spec.prompt_lookup_min = 0
        spec.draft_model_config = spec.target_model_config
        spec.draft_parallel_config = spec.target_parallel_config
