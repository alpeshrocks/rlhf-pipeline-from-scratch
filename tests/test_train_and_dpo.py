from __future__ import annotations

import random
from pathlib import Path

import torch

from rlhf_scratch.data import eval_requests, pretrain_set, sft_set, train_requests
from rlhf_scratch.dpo import _reply_logprob
from rlhf_scratch.model import GPT, GPTConfig
from rlhf_scratch.reward_model import Pair, batch_encode, pair_accuracy, train_reward_model
from rlhf_scratch.tokenizer import Tokenizer
from rlhf_scratch.train_lm import TrainConfig, train_lm
from rlhf_scratch.world import CLEAN, Request, write_story


def _model(tok: Tokenizer) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(tok.size, n_layer=1, n_head=2, d_model=32, max_len=192))


def test_eval_prompts_never_appear_in_training_pools() -> None:
    held = set(eval_requests())
    assert len(held) == 256
    assert held.isdisjoint(train_requests(5000, 3))


def test_sft_loss_covers_only_the_reply(tok: Tokenizer) -> None:
    ids, mask = sft_set(4, 0, tok)
    for row, m in zip(ids.tolist(), mask.tolist(), strict=True):
        bot = row.index(tok.bot)
        assert sum(m[: bot + 1]) == 0
        assert m[bot + 1] == 1


def test_resumed_training_equals_uninterrupted(tok: Tokenizer, tmp_path: Path) -> None:
    data, val = pretrain_set(64, 0, tok), pretrain_set(8, 1, tok)
    cfg = TrainConfig(steps=6, batch=4, lr=1e-3, warmup=2, eval_every=3)
    a = _model(tok)
    assert train_lm(a, data, val, cfg, tmp_path / "a", torch.device("cpu"), 0)
    b = _model(tok)
    chunks = 0
    while not train_lm(b, data, val, cfg, tmp_path / "b", torch.device("cpu"), 0, max_seconds=0.0):
        b = _model(tok)
        chunks += 1
    assert chunks == 5
    final = torch.load(tmp_path / "b" / "model.pt", weights_only=True)["state"]
    for k, v in a.state_dict().items():
        assert torch.allclose(v, final[k], atol=1e-6), k


def test_reply_logprob_counts_only_reply_tokens(tok: Tokenizer) -> None:
    model = _model(tok)
    req = Request("mia", "kite", "beach", "happy")
    ids, last = batch_encode(
        tok, [(req, ["the", "sun", "was", "warm", "."], True)], torch.device("cpu")
    )
    prompt_len = 15
    full = _reply_logprob(model, ids, last, prompt_len)
    logits = torch.log_softmax(model(ids[:, :-1]), -1)
    want = sum(
        float(logits[0, t - 1, ids[0, t]].detach()) for t in range(prompt_len, int(last) + 1)
    )
    assert abs(float(full) - want) < 1e-4


def test_reward_model_learns_a_clear_preference(tok: Tokenizer, tmp_path: Path) -> None:
    rng = random.Random(0)
    pairs = []
    for req in train_requests(96, 4):
        good = " ".join(write_story(req, rng, CLEAN)).split()
        bad = " ".join(write_story(req, rng, CLEAN)[:3]).split()  # far too short
        first = rng.random() < 0.5
        a, b = (good, bad) if first else (bad, good)
        pairs.append(Pair(req, a, b, True, True, first))
    rm = train_reward_model(
        _model(tok),
        tok,
        pairs[:80],
        pairs[80:],
        tmp_path,
        torch.device("cpu"),
        0,
        epochs=6,
        batch=16,
        lr=3e-3,
    )
    acc = pair_accuracy(rm, tok, pairs[80:], torch.device("cpu"))
    assert acc["label_accuracy"] >= 0.8
    assert (tmp_path / "metrics.json").exists()


def test_pair_sampling_resumes_to_identical_rows(tok: Tokenizer, tmp_path: Path) -> None:
    from rlhf_scratch.reward_model import sample_pairs
    from rlhf_scratch.world import Labeller

    model = _model(tok)
    reqs = train_requests(150, 9)
    full = tmp_path / "full.jsonl"
    sample_pairs(model, tok, reqs, 9, torch.device("cpu"), full, Labeller())
    part = tmp_path / "part.jsonl"
    lines = full.read_text().splitlines(keepends=True)
    part.write_text("".join(lines[:100]))  # stopped mid-batch: rows 64..99 are dropped and redone
    sample_pairs(model, tok, reqs, 9, torch.device("cpu"), part, Labeller())
    assert part.read_text() == full.read_text()
