from __future__ import annotations

import torch
import torch.nn.functional as F

from rlhf_scratch.data import eval_requests, prompt_tensor
from rlhf_scratch.model import GPT
from rlhf_scratch.sampling import Rollout, generate, response_logprobs
from rlhf_scratch.tokenizer import Tokenizer


def test_generation_stops_and_pads_after_end(tiny: GPT, tok: Tokenizer) -> None:
    with torch.no_grad():
        tiny.head.weight[tok.end] += 0.5  # make <end> likely so some rows finish
    prompts = prompt_tensor(list(eval_requests()[:16]), tok, torch.device("cpu"))
    roll = generate(tiny, prompts, tok, 40, 1.0, torch.Generator().manual_seed(0))
    assert roll.finished.any()
    for row, n, done in zip(
        roll.responses.tolist(), roll.lengths.tolist(), roll.finished.tolist(), strict=True
    ):
        assert all(t == tok.pad for t in row[n:])
        if done:
            assert row[n - 1] == tok.end
            assert tok.end not in row[: n - 1]
    assert roll.mask().sum().item() == roll.lengths.sum().item()


def test_response_logprobs_match_manual(tiny: GPT, tok: Tokenizer) -> None:
    prompts = prompt_tensor(list(eval_requests()[:2]), tok, torch.device("cpu"))
    roll = generate(tiny, prompts, tok, 6, 1.0, torch.Generator().manual_seed(1))
    lp = response_logprobs(tiny, roll)
    full = roll.full
    p = prompts.shape[1]
    logits = tiny(full)
    for b in range(2):
        for t in range(int(roll.lengths[b])):
            want = F.log_softmax(logits[b, p - 1 + t], -1)[full[b, p + t]]
            assert torch.isclose(lp[b, t], want, atol=1e-5)
    assert (lp * (1 - roll.mask())).abs().sum() == 0


def test_rollout_words_strip_end(tok: Tokenizer) -> None:
    ids = tok.encode(["the", "sun", "<end>", "<pad>"])
    roll = Rollout(
        torch.zeros((1, 2), dtype=torch.long),
        torch.tensor([ids]),
        torch.tensor([3]),
        torch.tensor([True]),
    )
    assert roll.words(tok) == [["the", "sun"]]
