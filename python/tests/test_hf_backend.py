"""Real transformer models (tiny, randomly initialised, CPU): tree scoring and greedy identity."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from specmesh.algorithms.tree_builder import CostModel, TreeBuilder  # noqa: E402
from specmesh.backends.hf import HFBackend  # noqa: E402
from specmesh.drafters.hf import HFDrafter  # noqa: E402
from specmesh.sampling import SamplingParams  # noqa: E402
from specmesh.tree import DraftTree  # noqa: E402
from specmesh.verify import verify_greedy  # noqa: E402

pytestmark = pytest.mark.torch


def tiny_qwen(seed: int, layers: int = 2, hidden: int = 64):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=259,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
    )
    m = Qwen2ForCausalLM(cfg).eval()
    # sharpen the output so greedy has clear winners (random init is nearly uniform)
    with torch.no_grad():
        m.model.embed_tokens.weight.mul_(8.0)
    return m


def plain_greedy(model, prompt: list[int], n: int) -> list[int]:
    out = list(prompt)
    with torch.no_grad():
        for _ in range(n):
            lg = model(torch.tensor([out])).logits[0, -1]
            out.append(int(torch.argmax(lg)))
    return out[len(prompt) :]


def test_tree_scores_match_sequential_logits() -> None:
    m = tiny_qwen(0)
    be = HFBackend(m, device="cpu")
    st = be.new_state([5, 9, 13, 77])
    tree = DraftTree()
    a = tree.add(-1, 20)
    tree.add(-1, 30)
    tree.add(a, 40)
    sc = be.score(st, tree)

    def ref(seq):
        with torch.no_grad():
            return m(torch.tensor([seq])).logits[0, -1].numpy()

    base = [5, 9, 13, 77]
    np.testing.assert_allclose(sc.root_logits, ref(base), atol=1e-4)
    np.testing.assert_allclose(sc.node_logits[0], ref([*base, 20]), atol=1e-4)
    np.testing.assert_allclose(sc.node_logits[1], ref([*base, 30]), atol=1e-4)
    np.testing.assert_allclose(sc.node_logits[2], ref([*base, 20, 40]), atol=1e-4)
    # after commit the next pass uses the pending chain
    be.commit(st, [20, 40, 7])
    sc2 = be.score(st, DraftTree.chain([8]))
    np.testing.assert_allclose(sc2.root_logits, ref([*base, 20, 40, 7]), atol=1e-4)
    np.testing.assert_allclose(sc2.node_logits[0], ref([*base, 20, 40, 7, 8]), atol=1e-4)


def test_speculative_greedy_is_identical_to_plain_greedy() -> None:
    target = tiny_qwen(1, layers=3, hidden=96)
    draft_model = tiny_qwen(1, layers=3, hidden=96)
    # make the drafter an imperfect copy of the target
    with torch.no_grad():
        for p in draft_model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    be = HFBackend(target, device="cpu")
    dr = HFDrafter(draft_model, device="cpu")
    builder = TreeBuilder()
    params = SamplingParams(temperature=0.0)
    for prompt in ([1, 2, 3, 4], [200, 17, 5], [99]):
        want = plain_greedy(target, prompt, 40)
        st = be.new_state(prompt)
        got: list[int] = []
        accepted = 0
        rounds = 0
        while len(got) < 40:
            built = builder.build(st.tokens, dr, params, lam=10.0, belief=0.5, cost=CostModel())
            sc = be.score(st, built.tree)
            res = verify_greedy(
                built.tree, int(np.argmax(sc.root_logits)), sc.node_logits.argmax(axis=1)
            )
            be.commit(st, res.tokens)
            got += res.tokens
            accepted += res.num_accepted
            rounds += 1
        assert got[:40] == want, prompt
        assert accepted > 0  # the imperfect copy does get drafts accepted
        assert rounds < 40


def test_models_that_ignore_the_tree_mask_are_refused(monkeypatch) -> None:
    real = HFBackend._forward

    def ignores_mask(self, ids, cache, mask=None, pos=None, last_only=False):
        return real(self, ids, cache, None, pos, last_only)

    monkeypatch.setattr(HFBackend, "_forward", ignores_mask)
    with pytest.raises(RuntimeError, match="cannot be served"):
        HFBackend(tiny_qwen(0), device="cpu")


def test_end_tokens_come_from_the_generation_config_too() -> None:
    m = tiny_qwen(0)
    m.generation_config.eos_token_id = [7, 9]
    assert {7, 9} <= set(HFBackend(m, device="cpu").eos_token_ids)
