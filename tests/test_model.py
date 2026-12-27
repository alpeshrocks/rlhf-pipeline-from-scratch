from __future__ import annotations

import torch

from rlhf_scratch.model import GPT, ScalarModel


def test_cached_steps_match_full_forward(tiny: GPT) -> None:
    tiny.eval()
    idx = torch.randint(0, tiny.cfg.vocab_size, (3, 12))
    full = tiny(idx)
    logits, past = tiny.step(idx[:, :5], None)
    assert torch.allclose(logits, full[:, 4], atol=1e-5)
    for t in range(5, 12):
        logits, past = tiny.step(idx[:, t : t + 1], past)
        assert torch.allclose(logits, full[:, t], atol=1e-5)


def test_attention_is_causal(tiny: GPT) -> None:
    tiny.eval()
    idx = torch.randint(0, tiny.cfg.vocab_size, (1, 10))
    changed = idx.clone()
    changed[0, 7] = (changed[0, 7] + 1) % tiny.cfg.vocab_size
    a, b = tiny(idx), tiny(changed)
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-6)
    assert not torch.allclose(a[:, 7], b[:, 7])


def test_scalar_model_reads_the_requested_position(tiny: GPT) -> None:
    rm = ScalarModel.from_gpt(tiny)
    torch.nn.init.normal_(rm.score.weight)
    idx = torch.randint(0, tiny.cfg.vocab_size, (2, 9))
    per_pos = rm.per_position(idx)
    last = torch.tensor([3, 8])
    assert torch.allclose(rm.at(idx, last), per_pos[torch.arange(2), last])
    assert torch.equal(rm.body.tok.weight, tiny.tok.weight)
