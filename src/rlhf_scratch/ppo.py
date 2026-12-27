"""PPO against a learned reward with a per-token KL penalty to the SFT model.

The structure follows Ziegler et al. (2019) and Ouyang et al. (2022): the reward
model scores the whole reply, the KL penalty is paid token by token, a separate
value model starts from the reward model, and advantages come from GAE.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from rlhf_scratch.checkpoint import append_row, read_rows, save_gpt, write_json
from rlhf_scratch.data import eval_requests, prompt_tensor, train_requests
from rlhf_scratch.model import GPT, ScalarModel
from rlhf_scratch.sampling import Rollout, generate, response_logprobs
from rlhf_scratch.tokenizer import Tokenizer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PPOConfig:
    steps: int = 300
    batch: int = 64
    kl_coef: float = 0.02
    lr: float = 3e-5
    value_lr: float = 1e-4
    epochs: int = 2
    minibatch: int = 32
    clip: float = 0.2
    value_clip: float = 0.2
    lam: float = 0.95
    max_new: int = 160
    eval_every: int = 25
    reward: str = "single"  # "single" or "ensemble_min"
    eval_prompts: int = 256


class RewardFn:
    """One reward model, or the minimum over an ensemble (a conservative reward)."""

    def __init__(
        self, models: list[ScalarModel], mode: str, norms: list[tuple[float, float]]
    ) -> None:
        """`norms` holds each model's mean and spread on SFT replies, so members share a scale."""
        if mode not in ("single", "ensemble_min", "ensemble_mean"):
            raise ValueError(f"unknown reward mode {mode}")
        if mode == "single" and len(models) != 1:
            raise ValueError("single mode needs exactly one reward model")
        if len(norms) != len(models):
            raise ValueError("one normalisation per reward model")
        self.models = models
        self.mode = mode
        self.norms = norms
        for m in models:
            m.eval()
            m.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, rollout: Rollout) -> Tensor:
        scores = torch.stack(
            [
                (m.at(rollout.full, rollout.last_index) - mu) / sd
                for m, (mu, sd) in zip(self.models, self.norms, strict=True)
            ]
        )
        if self.mode == "ensemble_min":
            return scores.min(0).values
        return scores.mean(0)


def gae(rewards: Tensor, values: Tensor, mask: Tensor, lam: float) -> tuple[Tensor, Tensor]:
    """Generalised advantage estimation with gamma = 1 over masked reply tokens."""
    b, t = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(b, device=rewards.device)
    for i in reversed(range(t)):
        nxt_v = (
            values[:, i + 1] * mask[:, i + 1]
            if i + 1 < t
            else torch.zeros(b, device=rewards.device)
        )
        delta = rewards[:, i] + nxt_v - values[:, i]
        last = (delta + lam * last * (mask[:, i + 1] if i + 1 < t else 0.0)) * mask[:, i]
        adv[:, i] = last
    returns = adv + values
    return adv, returns


def _whiten(x: Tensor, mask: Tensor) -> Tensor:
    mean = (x * mask).sum() / mask.sum()
    var = (((x - mean) * mask) ** 2).sum() / mask.sum()
    return (x - mean) * torch.rsqrt(var + 1e-8) * mask


def _values(value_model: ScalarModel, rollout: Rollout) -> Tensor:
    p = rollout.prompts.shape[1]
    per_pos = value_model.per_position(rollout.full)
    return per_pos[:, p - 1 : p - 1 + rollout.responses.shape[1]]


@torch.no_grad()
def evaluate_policy(
    policy: GPT,
    ref: GPT,
    reward: RewardFn,
    tok: Tokenizer,
    device: torch.device,
    max_new: int,
    seed: int,
    n_prompts: int = 256,
) -> dict[str, float]:
    reqs = list(eval_requests()[:n_prompts])
    totals = {"proxy": 0.0, "gold": 0.0, "kl": 0.0, "length": 0.0, "finished": 0.0}
    for i in range(0, len(reqs), 128):
        batch = reqs[i : i + 128]
        gen = torch.Generator().manual_seed(seed * 7919 + i)
        roll = generate(policy, prompt_tensor(batch, tok, device), tok, max_new, 1.0, gen)
        lp = response_logprobs(policy, roll)
        rlp = response_logprobs(ref, roll)
        totals["proxy"] += float(reward(roll).sum().item())
        totals["gold"] += sum(roll.gold(batch, tok))
        totals["kl"] += float(((lp - rlp) * roll.mask()).sum().item())
        totals["length"] += float(roll.lengths.float().sum().item())
        totals["finished"] += float(roll.finished.float().sum().item())
    return {k: v / len(reqs) for k, v in totals.items()}


def _truncate(path: Path, step: int) -> None:
    """Drop rows written after the last saved state, so a resumed run never double-counts."""
    rows = [r for r in read_rows(path) if int(r["step"]) <= step]
    if path.exists():
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def run_ppo(
    sft: GPT,
    reward: RewardFn,
    value_init: ScalarModel,
    tok: Tokenizer,
    cfg: PPOConfig,
    run_dir: Path,
    device: torch.device,
    seed: int,
    max_seconds: float = float("inf"),
) -> bool:
    """Run (or resume) PPO; True once all steps are done. Rows go to run_dir/*.jsonl."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        return True
    write_json(run_dir / "config.json", {**asdict(cfg), "seed": seed})
    ref = copy.deepcopy(sft).to(device).eval().requires_grad_(False)
    policy = copy.deepcopy(sft).to(device).requires_grad_(True)
    value = copy.deepcopy(value_init).to(device).requires_grad_(True)
    opt_p = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.0)
    opt_v = torch.optim.AdamW(value.parameters(), lr=cfg.value_lr, weight_decay=0.0)
    state_path = run_dir / "state.pt"
    step = 0
    if state_path.exists():
        blob = torch.load(state_path, map_location="cpu", weights_only=True)
        policy.load_state_dict(blob["policy"])
        value.load_state_dict(blob["value"])
        opt_p.load_state_dict(blob["opt_p"])
        opt_v.load_state_dict(blob["opt_v"])
        step = int(blob["step"])
    _truncate(run_dir / "train.jsonl", step)
    _truncate(run_dir / "eval.jsonl", step)
    if step == 0 and not read_rows(run_dir / "eval.jsonl"):
        row = evaluate_policy(policy, ref, reward, tok, device, cfg.max_new, seed, cfg.eval_prompts)
        append_row(run_dir / "eval.jsonl", {"step": 0, **row})
    pool = train_requests(cfg.steps * cfg.batch, seed + 1)
    started = time.monotonic()
    while step < cfg.steps:
        batch = pool[step * cfg.batch : (step + 1) * cfg.batch]
        gen = torch.Generator().manual_seed(seed * 1_000_003 + step)
        roll = generate(policy, prompt_tensor(batch, tok, device), tok, cfg.max_new, 1.0, gen)
        mask = roll.mask()
        with torch.no_grad():
            old_lp = response_logprobs(policy, roll)
            ref_lp = response_logprobs(ref, roll)
            score = reward(roll)
            old_v = _values(value, roll)
            kl_tok = (old_lp - ref_lp) * mask
            rewards = -cfg.kl_coef * kl_tok
            last = (roll.lengths - 1).clamp(min=0)
            rewards[torch.arange(len(batch)), last] += score
            adv, returns = gae(rewards, old_v, mask, cfg.lam)
            adv = _whiten(adv, mask)
        policy.train()
        value.train()
        for _ in range(cfg.epochs):
            perm = torch.randperm(len(batch), generator=gen)
            for i in range(0, len(batch), cfg.minibatch):
                idx = perm[i : i + cfg.minibatch].to(device)
                sub = Rollout(
                    roll.prompts[idx], roll.responses[idx], roll.lengths[idx], roll.finished[idx]
                )
                m = mask[idx]
                lp = response_logprobs(policy, sub)
                ratio = torch.exp(lp - old_lp[idx])
                a = adv[idx]
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
                loss_p = (pg * m).sum() / m.sum()
                opt_p.zero_grad(set_to_none=True)
                loss_p.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_p.step()
                v = _values(value, sub)
                v_clip = old_v[idx] + (v - old_v[idx]).clamp(-cfg.value_clip, cfg.value_clip)
                r = returns[idx]
                loss_v = 0.5 * (torch.max((v - r) ** 2, (v_clip - r) ** 2) * m).sum() / m.sum()
                opt_v.zero_grad(set_to_none=True)
                loss_v.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0)
                opt_v.step()
        step += 1
        gold = roll.gold(batch, tok)
        append_row(
            run_dir / "train.jsonl",
            {
                "step": step,
                "proxy": float(score.mean().item()),
                "gold": sum(gold) / len(gold),
                "kl": float(kl_tok.sum(1).mean().item()),
                "length": float(roll.lengths.float().mean().item()),
                "finished": float(roll.finished.float().mean().item()),
            },
        )
        if step % cfg.eval_every == 0 or step == cfg.steps:
            row = evaluate_policy(
                policy, ref, reward, tok, device, cfg.max_new, seed, cfg.eval_prompts
            )
            append_row(run_dir / "eval.jsonl", {"step": step, **row})
            log.info("ppo %s step %d %s", run_dir.name, step, row)
        out_of_time = time.monotonic() - started > max_seconds
        if step < cfg.steps and (out_of_time or step % cfg.eval_every == 0):
            torch.save(
                {
                    "policy": policy.state_dict(),
                    "value": value.state_dict(),
                    "opt_p": opt_p.state_dict(),
                    "opt_v": opt_v.state_dict(),
                    "step": step,
                },
                state_path,
            )
            if out_of_time:
                return False
    save_gpt(policy, run_dir / "policy.pt")
    write_json(run_dir / "done.json", {"steps": step})
    state_path.unlink(missing_ok=True)
    return True
