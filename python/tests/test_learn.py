"""Drafter learning (A6) and federated averaging."""

from __future__ import annotations

import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from specmesh.backends import ToyBackend
from specmesh.drafters import ToySpec
from specmesh.learn.federated import apply, clip, delta, fedavg, from_npz, global_norm, to_npz
from specmesh.server import ServerConfig, create_app
from specmesh.tokenizers import ToyTokenizer


def test_fedavg_clips_and_averages() -> None:
    a = {"w": np.array([3.0, 4.0], np.float32)}  # norm 5
    b = {"w": np.array([0.0, 1.0], np.float32)}
    assert global_norm(a) == pytest.approx(5.0)
    assert global_norm(clip(a, 1.0)) == pytest.approx(1.0)
    avg = fedavg([a, b], clip_norm=10.0)
    np.testing.assert_allclose(avg["w"], [1.5, 2.5])
    avg = fedavg([a, b], clip_norm=1.0)
    np.testing.assert_allclose(avg["w"], [0.3, 0.9], atol=1e-6)
    noisy = fedavg([a, b], clip_norm=1.0, noise_multiplier=1.0, rng=np.random.default_rng(0))
    assert not np.allclose(noisy["w"], avg["w"])
    base = {"w": np.zeros(2, np.float32)}
    np.testing.assert_allclose(apply(base, delta(a, base))["w"], a["w"])
    with pytest.raises(KeyError):
        fedavg([a, {"v": np.zeros(2)}])
    assert from_npz(to_npz({"x.y": np.arange(3.0)}))["x.y"].tolist() == [0, 1, 2]


async def test_adapter_hub_publishes_after_min_clients(tmp_path) -> None:
    import aiohttp

    app = create_app(
        ToyBackend(ToySpec(vocab_size=64)),
        ToyTokenizer(64),
        ServerConfig(keys_db=str(tmp_path / "k.db"), federated_min_clients=2),
    )
    server = TestServer(app)
    await server.start_server()
    try:
        url = server.make_url("/v1/specmesh/adapters/delta")
        async with aiohttp.ClientSession() as s:
            r = await s.get(server.make_url("/v1/specmesh/adapters/latest?drafter=d"))
            assert r.status == 404
            r = await s.post(
                f"{url}?drafter=d&client=a", data=to_npz({"w": np.ones(3, np.float32) * 0.2})
            )
            assert (await r.json())["published"] is False
            r = await s.post(
                f"{url}?drafter=d&client=b", data=to_npz({"w": np.ones(3, np.float32) * 0.4})
            )
            assert (await r.json())["published"] is True
            r = await s.get(server.make_url("/v1/specmesh/adapters/latest?drafter=d"))
            assert r.status == 200 and r.headers["X-SpecMesh-Version"] == "1"
            body = await r.read()
            import hashlib

            assert hashlib.sha256(body).hexdigest() == r.headers["X-SpecMesh-Digest"]
            np.testing.assert_allclose(from_npz(body)["w"], 0.3, atol=1e-6)
            r = await s.post(f"{url}?drafter=d&client=c", data=b"not an npz")
            assert r.status == 400
    finally:
        await server.close()


def _tiny(seed: int, layers: int, hidden: int):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=259,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg).eval()


def _language(learner, n: int = 60) -> None:
    """Text from a 'target' whose next token is a fixed function of the previous one."""

    def f(x: int) -> int:
        return (x * 7 + 3) % 40 + 1

    rng = np.random.default_rng(0)
    for _ in range(n):
        seq = [int(rng.integers(1, 41))]
        for _ in range(32):
            seq.append(f(seq[-1]))
        learner.add_generation(seq[:2], seq[2:])


@pytest.mark.torch
def test_lora_learner_improves_agreement_and_promotes() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from specmesh.drafters.hf import HFDrafter
    from specmesh.learn.lora import DrafterLearner, LearnConfig

    drafter = HFDrafter(_tiny(4, 1, 64), device="cpu")
    learner = DrafterLearner(
        drafter, LearnConfig(steps=150, batch=8, lr=1e-2, min_sequences=8, window=64)
    )
    _language(learner)
    assert learner.ready()
    promoted = learner.train_and_maybe_promote()
    h = learner.history[-1]
    assert promoted
    assert h["after"] > h["before"] + 0.5, h
    assert drafter.model is learner.model
    # the adapted drafter now predicts the language through the normal drafter interface
    assert int(np.argmax(drafter.logits([5]))) == (5 * 7 + 3) % 40 + 1


@pytest.mark.torch
def test_lora_learner_keeps_old_adapter_without_improvement() -> None:
    pytest.importorskip("peft")
    from specmesh.drafters.hf import HFDrafter
    from specmesh.learn.lora import DrafterLearner, LearnConfig

    drafter = HFDrafter(_tiny(5, 1, 48), device="cpu")
    learner = DrafterLearner(drafter, LearnConfig(steps=5, lr=0.0, min_sequences=8))
    _language(learner, 20)
    before = learner.adapter_state()
    assert not learner.train_and_maybe_promote()
    after = learner.adapter_state()
    for k in before:
        assert (before[k] == after[k]).all()
