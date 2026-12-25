"""What must still hold when something goes wrong: bad trees, lost connections, restarts,
exhausted limits, failing drafters, dishonest clients."""

from __future__ import annotations

import asyncio
import collections
import sqlite3
import uuid

import aiohttp
import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from specmesh.algorithms.policy import PolicyController
from specmesh.algorithms.tree_builder import CostModel, TreeBuilder
from specmesh.backends import ToyBackend
from specmesh.client import DraftSession, Generation, WSConnection
from specmesh.client.daemon import Daemon, DaemonConfig
from specmesh.drafters import Drafter, ToyDrafter, ToySpec
from specmesh.errors import ConnectionLost, GenerationRejected, ServerError
from specmesh.protocol import DraftTreeMsg, FinishReason, FrameType, control
from specmesh.sampling import SamplingParams, SparseDist
from specmesh.server import ServerConfig, create_app
from specmesh.server.adapters import AdapterHub
from specmesh.server.app import ENGINE
from specmesh.server.auth import KeyStore
from specmesh.tokenizers import ToyTokenizer
from specmesh.tree import DraftTree
from specmesh.verify import verify_coupled, verify_sampled
from specmesh.vllm_plugin.board import DraftBoard, _key

from .test_e2e import SPEC, plain_greedy, start

GREEDY = SamplingParams(temperature=0.0, max_tokens=40)


async def connect(server: TestServer, key: str = "") -> WSConnection:
    return await WSConnection(str(server.make_url("/")), api_key=key).connect()


def session(noise: float | None = 0.2, **kw) -> DraftSession:
    d = None if noise is None else ToyDrafter(SPEC, noise=noise)
    return DraftSession(d, bandit_seed=0, **kw)


# ------------------------------------------------------------------ isolation between users
async def test_a_bad_tree_only_ends_its_own_request(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        bad, good = await connect(server), await connect(server)
        a = await bad.open_generation(GREEDY, prompt_tokens=[1])
        b = await good.open_generation(GREEDY, prompt_tokens=[2])
        t = DraftTree()
        t.add(-1, 9999)  # not in the vocabulary
        await bad.send_tree(DraftTreeMsg(a.request_id, 1, 1, t, False))
        await good.send_tree(DraftTreeMsg(b.request_id, 1, 1, DraftTree(), False))
        v = await asyncio.wait_for(b.verdicts.get(), 5)
        assert v.tokens == plain_greedy([2], 1)
        v = await asyncio.wait_for(a.verdicts.get(), 5)
        assert v.finished and v.finish_reason == FinishReason.ERROR
        await bad.close()
        await good.close()
    finally:
        await server.close()


async def test_a_backend_failure_ends_requests_but_not_the_server(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        backend = server.app[ENGINE].backend
        real, backend.score_batch = backend.score_batch, lambda items: 1 / 0
        conn = await connect(server)
        gen = Generation(conn, session(None), GREEDY, prompt_tokens=[3])
        assert await gen.run() == []
        assert gen.finish_reason == FinishReason.ERROR and gen.error
        backend.score_batch = real
        gen = Generation(conn, session(None), GREEDY, prompt_tokens=[3])
        assert await gen.run() == plain_greedy([3], 40)
        await conn.close()
    finally:
        await server.close()


async def test_idle_generations_are_reaped(tmp_path) -> None:
    server = await start(tmp_path, session_idle_s=100)
    try:
        engine = server.app[ENGINE]
        conn = await connect(server)
        o = await conn.open_generation(GREEDY, prompt_tokens=[3])
        assert engine.reap_idle() == 0
        assert engine.reap_idle(now=1e12) == 1
        assert not engine.sessions
        v = await asyncio.wait_for(o.verdicts.get(), 5)
        assert v.finished and v.finish_reason == FinishReason.CANCELLED
        await conn.close()
    finally:
        await server.close()


# ------------------------------------------------------------------ lost connections
@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(temperature=0.0, max_tokens=80),
        SamplingParams(temperature=1.0, seed=7, max_tokens=80),
    ],
    ids=["greedy", "seeded"],
)
async def test_generation_resumes_after_a_lost_connection(tmp_path, params) -> None:
    server = await start(tmp_path, step_base_s=0.002)
    try:
        conn = await connect(server)
        want = await Generation(conn, session(None), params, prompt_tokens=[5, 6]).run()
        gen = Generation(conn, session(), params, prompt_tokens=[5, 6])
        got: list[int] = []
        cuts = 0
        async for toks in gen.stream():
            got += toks
            if cuts < 2 and len(got) > 15 * (cuts + 1):
                cuts += 1
                await conn._ws.close()
        assert cuts == 2 and gen.resumes == 2
        assert got == want
        assert gen.finish_reason in (FinishReason.LENGTH, FinishReason.STOP)
        await conn.close()
    finally:
        await server.close()


async def test_a_dead_server_is_an_error_not_a_short_answer(tmp_path) -> None:
    server = await start(tmp_path, step_base_s=0.005)
    daemon = Daemon(
        DaemonConfig(server=str(server.make_url("/"))), ToyTokenizer(SPEC.vocab_size), None
    )
    local = TestServer(daemon.app())
    await local.start_server()
    try:
        async with aiohttp.ClientSession() as http:
            url = local.make_url("/v1/completions")
            body = {"prompt": "ka lo", "temperature": 0, "max_tokens": 5}
            async with http.post(url, json=body) as r:
                assert r.status == 200
            await server.close()
            async with http.post(url, json=body) as r:
                assert r.status == 502
                assert (await r.json())["error"]["message"]
    finally:
        await local.close()


async def test_protocol_error_without_an_id_fails_what_is_in_flight(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        conn = await connect(server)
        gen = Generation(conn, session(None), GREEDY, prompt_tokens=[3])
        async for _ in gen.stream():
            conn._dispatch(control(FrameType.ERROR, code="protocol", message="bad frame"))
        assert gen.finish_reason == FinishReason.ERROR and "bad frame" in gen.error
        await conn.close()
    finally:
        await server.close()


async def test_no_server_behind_the_gateway_is_retried_like_a_lost_connection() -> None:
    conn = WSConnection("ws://unused")
    conn._welcome = asyncio.get_running_loop().create_future()
    conn._dispatch(control(FrameType.ERROR, code="unavailable", message="no server"))
    with pytest.raises(ConnectionLost, match="no server"):
        await conn._welcome


# ------------------------------------------------------------------ limits
async def test_the_rate_limit_counts_generations_not_sockets(tmp_path) -> None:
    server = await start(tmp_path, require_auth=True)
    try:
        store = KeyStore(str(tmp_path / "keys.db"))
        key = store.create("a", rpm=2)
        conn = await connect(server, key)
        for _ in range(2):
            await conn.open_generation(GREEDY, prompt_tokens=[1])
        with pytest.raises(GenerationRejected) as e:
            await conn.open_generation(GREEDY, prompt_tokens=[1])
        assert e.value.overloaded
        # revoking a key also stops sockets that are already open
        other = store.create("b", rpm=100)
        conn2 = await connect(server, other)
        await conn2.open_generation(GREEDY, prompt_tokens=[1])
        store.revoke("b")
        with pytest.raises(GenerationRejected, match="API key"):
            await conn2.open_generation(GREEDY, prompt_tokens=[1])
        await conn.close()
        await conn2.close()
    finally:
        await server.close()


async def test_requests_that_cannot_be_served_are_refused_at_open(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        conn = await connect(server)
        for prompt, kw in (
            ([], {}),
            ([99999], {}),
            ([1, 2], {"resume_from": 2}),
            ([1] * 60, {"resume_from": 40}),
        ):
            with pytest.raises(ServerError):
                await conn.open_generation(GREEDY, prompt_tokens=prompt, **kw)
        with pytest.raises(ServerError):
            await conn.open_generation(SamplingParams(max_tokens=10**7), prompt_tokens=[1])
        await conn.close()
    finally:
        await server.close()


def test_key_database_can_be_read_only(tmp_path) -> None:
    path = tmp_path / "keys.db"
    key = KeyStore(str(path)).create("a")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.close()
    path.chmod(0o444)
    assert KeyStore(str(path)).check(key) is not None


def test_reported_load_fades_when_idle() -> None:
    p = PolicyController()
    p.load_level = 1.0
    assert p.current_load() == pytest.approx(1.0)
    p._last_step -= 60
    assert p.current_load() < 0.01


def test_adapter_hub_refuses_poisoned_deltas() -> None:
    hub = AdapterHub(min_clients=2)
    hub.submit("m", "a", {"w": np.ones(2)})
    with pytest.raises(ValueError):
        hub.submit("m", "b", {"w": np.array([np.nan, 1.0])})
    with pytest.raises(KeyError):
        hub.submit("m", "b", {"w": np.ones(3)})


# ------------------------------------------------------------------ sampling guarantees
async def test_a_seed_gives_the_same_text_with_and_without_drafting(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        conn = await connect(server)
        p = SamplingParams(temperature=1.0, top_p=0.95, seed=11, max_tokens=60)
        outs = [
            await Generation(conn, session(n), p, prompt_tokens=[5]).run() for n in (None, 0.0, 0.5)
        ]
        assert outs[0] == outs[1] == outs[2]
        await conn.close()
    finally:
        await server.close()


def test_coupled_verification_is_exact_even_if_the_client_lies() -> None:
    """The client drafts token 2 every time and claims it was a rare draw from q."""
    p = np.array([0.4, 0.3, 0.2, 0.1])
    lie = SparseDist.from_dense(np.array([0.5, 0.4, 0.05, 0.05]))
    tree = DraftTree(root_q=lie)
    tree.add(-1, 2)
    node_p = np.array([[0.25, 0.25, 0.25, 0.25]])
    n = 20000

    def freq(verify) -> np.ndarray:
        rng = np.random.default_rng(0)
        first = collections.Counter(verify(tree, p, node_p, rng).tokens[0] for _ in range(n))
        return np.array([first[i] / n for i in range(4)])

    # 5 standard deviations of a 20000-sample frequency is below 0.02
    assert np.abs(freq(verify_coupled) - p).max() < 0.02
    # ... which is what the rejection sampler cannot promise
    assert freq(verify_sampled)[2] > 0.5


async def test_sampling_uses_the_coupled_verifier_by_default(tmp_path, monkeypatch) -> None:
    import specmesh.server.engine as engine_mod

    monkeypatch.setattr(engine_mod, "verify_sampled", lambda *a: pytest.fail("trusted q"))
    server = await start(tmp_path)
    try:
        conn = await connect(server)
        p = SamplingParams(temperature=1.0, max_tokens=20)
        gen = Generation(conn, session(), p, prompt_tokens=[5])
        assert await gen.run() and gen.finish_reason != FinishReason.ERROR
        await conn.close()
    finally:
        await server.close()


async def test_trusted_clients_get_rejection_sampling_unless_seeded(tmp_path, monkeypatch) -> None:
    import specmesh.server.engine as engine_mod

    used: list[str] = []
    real_sampled, real_coupled = engine_mod.verify_sampled, engine_mod.verify_coupled

    def sampled(*a):
        used.append("sampled")
        return real_sampled(*a)

    def coupled(*a):
        used.append("coupled")
        return real_coupled(*a)

    monkeypatch.setattr(engine_mod, "verify_sampled", sampled)
    monkeypatch.setattr(engine_mod, "verify_coupled", coupled)
    server = await start(tmp_path, trust_client_draft_probs=True)
    try:
        conn = await connect(server)
        for seed, want in ((None, "sampled"), (7, "coupled")):
            used.clear()
            p = SamplingParams(temperature=1.0, max_tokens=20, seed=seed)
            gen = Generation(conn, session(), p, prompt_tokens=[5])
            assert await gen.run() and gen.finish_reason != FinishReason.ERROR
            assert used and set(used) == {want}
        await conn.close()
    finally:
        await server.close()


async def test_stop_strings_end_at_the_same_token_however_drafted(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        conn = await connect(server)
        ref = plain_greedy([9, 9], 30)
        word = ToyTokenizer(SPEC.vocab_size).decode([ref[6]])
        p = SamplingParams(temperature=0.0, max_tokens=30, stop=(word,))
        a, b = [
            await Generation(conn, session(n), p, prompt_tokens=[9, 9]).run() for n in (None, 0.0)
        ]
        assert a == b == ref[: len(a)]
        assert len(a) <= 7
        await conn.close()
    finally:
        await server.close()


# ------------------------------------------------------------------ drafters
class BrokenDrafter(Drafter):
    name = "broken"
    drafter_id = 1

    def dist(self, context, params):
        raise RuntimeError("out of memory")


async def test_a_failing_drafter_does_not_fail_the_request(tmp_path) -> None:
    server = await start(tmp_path)
    try:
        conn = await connect(server)
        ds = DraftSession(BrokenDrafter(), allowed_arms=["neural"], bandit_seed=0)
        gen = Generation(conn, ds, GREEDY, prompt_tokens=[5, 6])
        assert await gen.run() == plain_greedy([5, 6], 40)
        await conn.close()
    finally:
        await server.close()


class FixedDrafter(Drafter):
    name = "fixed"
    drafter_id = 1

    def dist(self, context, params):
        return SparseDist((600, 5, 7), (70, 20, 10))


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_tokens_outside_the_target_vocabulary_are_never_drafted(temperature: float) -> None:
    b = TreeBuilder()
    b.vocab_size = 512
    params = SamplingParams(temperature=temperature, max_tokens=8)
    tree = b.build([1], FixedDrafter(), params, lam=1.0, belief=0.5, cost=CostModel()).tree
    assert len(tree) > 0
    assert all(n.token < 512 for n in tree.nodes)


# ------------------------------------------------------------------ vLLM draft board
def test_board_keeps_a_draft_when_a_colliding_request_closes() -> None:
    board = DraftBoard("sm-test-" + uuid.uuid4().hex[:8], slots=256, create=True)
    try:
        by_slot = collections.defaultdict(list)
        for i in range(2000):
            by_slot[_key(f"r{i}") % 256].append(f"r{i}")
        x, y = next(v for v in by_slot.values() if len(v) > 1)[:2]
        board.write(x, 1, [1])
        board.write(y, 1, [2])
        board.clear(x)
        d = board.read(y)
        assert d is not None and d.tokens == [2]
        # vLLM's workers see the id with a random suffix
        assert board.read_vllm(f"{y}-0a1b2c3d") is not None
        assert board.read(f"{y}-0a1b2c3d") is None
    finally:
        board.close()


async def test_health_reports_a_dead_engine(tmp_path) -> None:
    app = create_app(
        ToyBackend(ToySpec(vocab_size=64)),
        ToyTokenizer(64),
        ServerConfig(keys_db=str(tmp_path / "k.db")),
    )
    server = TestServer(app)
    await server.start_server()
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(server.make_url("/healthz")) as r:
                assert r.status == 200
            app[ENGINE]._task.cancel()
            await asyncio.sleep(0.01)
            async with http.get(server.make_url("/healthz")) as r:
                assert r.status == 503
    finally:
        await server.close()
