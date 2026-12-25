"""vLLM integration on CPU: the draft board, and the vLLM engine driven by a fake AsyncLLM
that performs greedy speculative decoding with drafts read from the board, exactly as the
real ``specmesh`` speculator does inside vLLM."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import numpy as np
from aiohttp.test_utils import TestServer

from specmesh.client import DraftSession, Generation, WSConnection
from specmesh.drafters import ToyDrafter, ToyLM, ToySpec
from specmesh.sampling import SamplingParams
from specmesh.server import ServerConfig, create_app
from specmesh.tokenizers import ToyTokenizer
from specmesh.tree import DraftTree
from specmesh.vllm_plugin.board import KMAX, DraftBoard
from specmesh.vllm_plugin.engine import VLLMEngine, best_chain

SPEC = ToySpec(vocab_size=512)


def test_board_round_trip_and_continuation() -> None:
    name = "sm-test-" + uuid.uuid4().hex[:8]
    board = DraftBoard(name, slots=64, create=True)
    reader = DraftBoard(name, slots=64)
    try:
        assert reader.read("req-1") is None
        assert board.write("req-1", 10, [1, 2, 3, 4], epoch=7)
        d = reader.read("req-1")
        assert d is not None and d.base_len == 10 and d.tokens == [1, 2, 3, 4] and d.epoch == 7
        board.write("req-1", 12, list(range(100)))  # truncated to KMAX
        assert reader.read("req-1").tokens == list(range(KMAX))
        # many keys coexist
        for i in range(40):
            board.write(f"k{i}", i, [i])
        assert all(reader.read(f"k{i}").tokens == [i] for i in range(40))
        board.clear("k3")
        assert reader.read("k3") is None
        # continuation: the draft applies only if it predicted the committed tokens
        d = SimpleNamespace(base_len=10, tokens=[5, 6, 7, 8], epoch=1)
        assert DraftBoard.continuation(d, [], 10, 3) == [5, 6, 7]
        assert DraftBoard.continuation(d, [5, 6], 12, 8) == [7, 8]
        assert DraftBoard.continuation(d, [5, 9], 12, 8) is None
        assert DraftBoard.continuation(d, [5, 6, 7, 8], 14, 4) is None
        assert DraftBoard.continuation(d, [], 9, 4) is None
    finally:
        reader.close()
        board.close()


def test_best_chain_follows_first_children() -> None:
    t = DraftTree()
    a = t.add(-1, 1)
    t.add(-1, 2)
    b = t.add(a, 3)
    t.add(a, 4)
    t.add(b, 5)
    assert best_chain(t, 10) == [1, 3, 5]
    assert best_chain(t, 2) == [1, 3]


class FakeAsyncLLM:
    """Greedy speculative decoding over the toy target, with drafts from the board."""

    def __init__(self, board_name: str, k: int = 8) -> None:
        self.lm = ToyLM(SPEC)
        self.board = DraftBoard(board_name)
        self.k = k
        self.hits = 0
        self.steps = 0

    async def generate(self, prompt: dict, params, request_id: str):
        seq = list(prompt["prompt_token_ids"])
        out: list[int] = []
        request_id = f"{request_id}-{uuid.uuid4().hex[:8]}"  # as vLLM's input processor does
        while True:
            await asyncio.sleep(0.003)  # one batched GPU step
            self.steps += 1
            d = self.board.read_vllm(request_id)
            drafts: list[int] = []
            if d is not None:
                tail = seq[d.base_len :] if d.base_len <= len(seq) else []
                drafts = DraftBoard.continuation(d, tail, len(seq), self.k) or []
            new: list[int] = []
            for x in [*drafts, None]:
                t = int(np.argmax(self.lm.logits(seq + new)))
                new.append(t)
                if (
                    x is None
                    or x != t
                    or t in params.stop_token_ids
                    or len(out) + len(new) >= params.max_tokens
                ):
                    break
                self.hits += 1
            room = params.max_tokens - len(out)
            new = new[:room]
            stop_at = next((i for i, t in enumerate(new) if t in params.stop_token_ids), None)
            if stop_at is not None:
                new = new[: stop_at + 1]
            seq += new
            out += new
            done = stop_at is not None or len(out) >= params.max_tokens
            reason = "stop" if stop_at is not None else ("length" if done else None)
            yield SimpleNamespace(
                outputs=[SimpleNamespace(token_ids=list(out), finish_reason=reason)], finished=done
            )
            if done:
                return


def _params(sp: SamplingParams, stop_ids):
    return SimpleNamespace(max_tokens=sp.max_tokens, stop_token_ids=set(stop_ids))


def plain_greedy(prompt, n):
    lm = ToyLM(SPEC)
    out = list(prompt)
    for _ in range(n):
        t = int(np.argmax(lm.logits(out)))
        out.append(t)
        if t == SPEC.eos_token:
            break
    return out[len(prompt) :]


async def test_vllm_engine_end_to_end_with_fake_llm(tmp_path) -> None:
    name = "sm-test-" + uuid.uuid4().hex[:8]
    board = DraftBoard(name, create=True)
    fake = FakeAsyncLLM(name)
    tok = ToyTokenizer(SPEC.vocab_size)
    engine = VLLMEngine(
        fake,
        tok,
        model_id="fake-vllm",
        vocab_size=SPEC.vocab_size,
        board=board,
        params_factory=_params,
    )
    app = create_app(None, tok, ServerConfig(keys_db=str(tmp_path / "k.db")), engine=engine)
    server = TestServer(app)
    await server.start_server()
    try:
        conn = await WSConnection(str(server.make_url("/"))).connect()
        assert conn.info.model == "fake-vllm"
        ds = DraftSession(ToyDrafter(SPEC, noise=0.2), bandit_seed=0)
        for prompt in ([5, 6, 7], [77, 1]):
            gen = Generation(
                conn, ds, SamplingParams(temperature=0.0, max_tokens=50), prompt_tokens=prompt
            )
            out = await gen.run()
            assert out == plain_greedy(prompt, 50)
        assert fake.hits > 0  # client drafts were consumed by the "vLLM" speculator
        assert fake.steps < 100  # fewer steps than tokens
        await conn.close()
    finally:
        await server.close()
        fake.board.close()
        board.close()
