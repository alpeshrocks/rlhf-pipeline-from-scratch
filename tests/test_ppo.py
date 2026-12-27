from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from rlhf_scratch.model import GPT, ScalarModel
from rlhf_scratch.ppo import PPOConfig, RewardFn, _whiten, gae, run_ppo
from rlhf_scratch.sampling import Rollout
from rlhf_scratch.tokenizer import Tokenizer


def test_gae_matches_hand_computation() -> None:
    rewards = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    values = torch.tensor([[0.5, 0.6, 0.7, 9.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    adv, ret = gae(rewards, values, mask, lam=0.9)
    d2 = 1.0 - 0.7
    d1 = 0.0 + 0.7 - 0.6
    d0 = 0.0 + 0.6 - 0.5
    a2 = d2
    a1 = d1 + 0.9 * a2
    a0 = d0 + 0.9 * a1
    assert torch.allclose(adv[0, :3], torch.tensor([a0, a1, a2]), atol=1e-6)
    assert adv[0, 3] == 0
    assert torch.allclose(ret[0, :3], adv[0, :3] + values[0, :3])


def test_whiten_ignores_padding() -> None:
    x = torch.tensor([[1.0, 2.0, 3.0, 100.0]])
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    w = _whiten(x, m)
    assert w[0, 3] == 0
    assert abs(float(w[0, :3].mean())) < 1e-5


def test_reward_fn_modes(tiny: GPT) -> None:
    a, b = ScalarModel.from_gpt(tiny), ScalarModel.from_gpt(tiny)
    torch.nn.init.constant_(a.score.bias, 1.0)
    torch.nn.init.constant_(b.score.bias, 3.0)
    roll = Rollout(torch.zeros((2, 3), dtype=torch.long), torch.ones((2, 2), dtype=torch.long),
                   torch.tensor([2, 1]), torch.tensor([True, False]))  # fmt: skip
    norms = [(0.0, 1.0), (1.0, 2.0)]
    assert torch.allclose(RewardFn([a, b], "ensemble_min", norms)(roll), torch.tensor([1.0, 1.0]))
    assert torch.allclose(RewardFn([a, b], "ensemble_mean", norms)(roll), torch.tensor([1.0, 1.0]))
    assert torch.allclose(RewardFn([b], "single", [(1.0, 2.0)])(roll), torch.tensor([1.0, 1.0]))
    with pytest.raises(ValueError, match="exactly one"):
        RewardFn([a, b], "single", norms)


def test_ppo_resumes_without_duplicate_rows(tiny: GPT, tok: Tokenizer, tmp_path: Path) -> None:
    rm = ScalarModel.from_gpt(tiny)
    reward = RewardFn([rm], "single", [(0.0, 1.0)])
    cfg = PPOConfig(steps=3, batch=4, minibatch=2, eval_every=2, eval_prompts=4, max_new=12)
    device = torch.device("cpu")
    assert run_ppo(tiny, reward, rm, tok, cfg, tmp_path, device, 0, max_seconds=0.0) is False
    rows = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1]
    while not run_ppo(tiny, reward, rm, tok, cfg, tmp_path, device, 0, max_seconds=0.0):
        pass
    rows = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    evals = [json.loads(x) for x in (tmp_path / "eval.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3]
    assert [r["step"] for r in evals] == [0, 2, 3]
    assert (tmp_path / "policy.pt").exists()
