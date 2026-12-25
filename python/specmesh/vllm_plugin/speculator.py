"""Speculator that feeds client drafts into vLLM's V2 model runner.

Each step, for every request in the batch, it reads the request's latest draft from the
shared draft board, keeps it only if it predicted every token committed since the draft was
written, and returns the next ``num_speculative_tokens`` drafted tokens. Requests without a
usable draft get the last sampled token repeated, which vLLM verifies and rejects like any
other draft (the same fallback vLLM's own n-gram speculator uses), so correctness and
latency never depend on a client.

Status: checked against the source of vLLM 0.36.0 (``BaseSpeculator``, V2 model runner, an
interface vLLM calls experimental); requires a GPU run to validate.
The draft board and continuation logic it relies on are unit-tested on CPU.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from . import BOARD_NAME_ENV, DEFAULT_BOARD
from .board import DraftBoard


class RemoteDraftSpeculator(BaseSpeculator):
    def __init__(self, vllm_config: Any, device: torch.device, req_states: Any) -> None:
        spec = vllm_config.speculative_config
        self.k: int = spec.num_speculative_tokens
        self.device = device
        self.req_states = req_states
        self.max_num_reqs: int = vllm_config.scheduler_config.max_num_seqs
        self.drafts = torch.zeros((self.max_num_reqs, self.k), dtype=torch.int64, device=device)
        self._host = np.zeros((self.max_num_reqs, self.k), dtype=np.int64)
        self.board = DraftBoard(os.environ.get(BOARD_NAME_ENV, DEFAULT_BOARD))
        self.hits = 0
        self.misses = 0

    def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
        del cudagraph_mode

    def capture(self) -> None:
        return None

    @torch.inference_mode()
    def propose(
        self,
        input_batch: Any,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: Any,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: Any = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        n = input_batch.num_reqs
        if dummy_run or n == 0:
            return self.drafts[:n]
        idx = input_batch.idx_mapping
        lens = self.req_states.total_len.gpu[idx].to("cpu", non_blocking=False).numpy()
        last = last_sampled.view(-1)[idx].to("cpu").numpy()
        host = self._host[:n]
        host[:] = last[:, None]
        token_ids = self.req_states.all_token_ids.gpu
        for i, rid in enumerate(input_batch.req_ids[:n]):
            d = self.board.read_vllm(rid)
            if d is None:
                self.misses += 1
                continue
            cur = int(lens[i])
            skip = cur - d.base_len
            if skip < 0 or skip > len(d.tokens):
                self.misses += 1
                continue
            tail = token_ids[int(idx[i]), d.base_len : cur].tolist() if skip else []
            cont = DraftBoard.continuation(d, tail, cur, self.k)
            if not cont:
                self.misses += 1
                continue
            host[i, : len(cont)] = cont
            self.hits += 1
        self.drafts[:n].copy_(torch.from_numpy(host), non_blocking=True)
        return self.drafts[:n]
