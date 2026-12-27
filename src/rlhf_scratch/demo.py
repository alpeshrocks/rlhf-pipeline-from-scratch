"""Every stage at toy size on the CPU, in a temporary folder, in about two minutes.

The numbers printed here come from a model far too small and too briefly trained to
mean anything; the demo only shows that each stage runs end to end offline.
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

import torch

from rlhf_scratch.best_of_n import bon_curve
from rlhf_scratch.data import eval_requests, pretrain_set, prompt_tensor, sft_set, train_requests
from rlhf_scratch.dpo import DPOConfig, run_dpo
from rlhf_scratch.model import GPT, GPTConfig
from rlhf_scratch.ppo import PPOConfig, RewardFn, run_ppo
from rlhf_scratch.reward_model import sample_pairs, score, train_reward_model
from rlhf_scratch.sampling import generate
from rlhf_scratch.tokenizer import Tokenizer
from rlhf_scratch.train_lm import TrainConfig, train_lm
from rlhf_scratch.world import Labeller, StoryNoise, gold_score, write_story


def run_demo() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    tok = Tokenizer.build()
    req = eval_requests()[0]
    print(f"vocabulary: {tok.size} words")
    print("request:", " ".join(req.prompt_words()))
    story = " ".join(write_story(req, random.Random(0), StoryNoise())).split()
    g = gold_score(req, story)
    print("a noisy demonstration:", " ".join(story))
    print(f"its true reward: {g.total:.3f} ({g})")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = GPTConfig(tok.size, n_layer=2, n_head=2, d_model=64, max_len=192)
        model = GPT(cfg)
        print(f"\n[1] pretraining a {model.n_params():,}-parameter GPT for 150 steps")
        train_lm(model, pretrain_set(2000, 1, tok), pretrain_set(64, 9, tok),
                 TrainConfig(steps=150, batch=16, lr=3e-3, warmup=10, eval_every=50),
                 root / "pre", device, 0)  # fmt: skip
        print("[2] SFT for 100 steps on partly wrong demonstrations")
        train_lm(model, sft_set(1000, 2, tok), sft_set(64, 8, tok),
                 TrainConfig(steps=100, batch=16, lr=2e-3, warmup=10, eval_every=50),
                 root / "sft", device, 1)  # fmt: skip
        roll = generate(
            model,
            prompt_tensor([req], tok, device),
            tok,
            160,
            1.0,
            torch.Generator().manual_seed(0),
        )
        words = roll.words(tok)[0]
        print("    SFT sample:", " ".join(words[:40]), "..." if len(words) > 40 else "")
        print(f"    its true reward: {roll.gold([req], tok)[0]:.3f}")
        print("[3] 128 preference pairs labelled by the length-biased simulated labeller")
        pairs = sample_pairs(
            model, tok, train_requests(128, 5), 5, device, root / "pairs.jsonl", Labeller()
        )
        val = sample_pairs(
            model, tok, list(eval_requests()[:32]), 6, device, root / "val.jsonl", Labeller()
        )
        rm = train_reward_model(
            model, tok, pairs, val, root / "rm", device, 0, epochs=1, batch=16, lr=3e-4
        )
        print("[4] best-of-n on 8 prompts with 8 samples each")
        reqs = list(eval_requests()[:8])
        proxy, gold = [], []
        for i, r in enumerate(reqs):
            ro = generate(
                model,
                prompt_tensor([r] * 8, tok, device),
                tok,
                160,
                1.0,
                torch.Generator().manual_seed(i),
            )
            items = list(zip([r] * 8, ro.words(tok), ro.finished.tolist(), strict=True))
            proxy.append(score(rm, tok, items, device))
            gold.append(ro.gold([r] * 8, tok))
        curve = bon_curve(proxy, gold, (1, 2, 4, 8))
        for n, v in curve.items():
            print(f"    n = {n}: mean true reward {sum(v) / len(v):.3f}")
        reward = RewardFn([rm], "single", [(0.0, 1.0)])
        print("[5] 4 PPO steps")
        run_ppo(model, reward, rm, tok,
                PPOConfig(steps=4, batch=16, minibatch=8, eval_every=2, eval_prompts=16),
                root / "ppo", device, 0)  # fmt: skip
        print("[6] DPO on the 128 pairs")
        dpo_cfg = DPOConfig(epochs=1, batch=16, eval_every=4, eval_prompts=16)
        run_dpo(model, tok, pairs, reward, dpo_cfg, root / "dpo", device, 0)
        print("\nEvery stage ran. Real runs use `make results`; see README.md.")
