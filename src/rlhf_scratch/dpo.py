"""Direct preference optimisation (Rafailov et al., 2023) on the same preference pairs."""

from __future__ import annotations

import copy
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from rlhf_scratch.checkpoint import append_row, save_gpt, write_json
from rlhf_scratch.model import GPT
from rlhf_scratch.ppo import RewardFn, evaluate_policy
from rlhf_scratch.reward_model import Pair, batch_encode
from rlhf_scratch.tokenizer import Tokenizer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DPOConfig:
    beta: float = 0.1
    epochs: int = 2
    batch: int = 32
    lr: float = 1e-5
    eval_every: int = 50
    max_new: int = 160
    eval_prompts: int = 256


def _reply_logprob(model: GPT, ids: Tensor, last: Tensor, prompt_len: int) -> Tensor:
    """Sum of log-probabilities of reply tokens (positions prompt_len..last)."""
    logits = model(ids[:, :-1])
    lp = F.log_softmax(logits.float(), dim=-1).gather(2, ids[:, 1:].unsqueeze(2)).squeeze(2)
    pos = torch.arange(1, ids.shape[1], device=ids.device).unsqueeze(0)
    mask = (pos >= prompt_len) & (pos <= last.unsqueeze(1))
    return (lp * mask).sum(1)


def run_dpo(
    sft: GPT,
    tok: Tokenizer,
    pairs: list[Pair],
    reward: RewardFn,
    cfg: DPOConfig,
    run_dir: Path,
    device: torch.device,
    seed: int,
) -> None:
    """Train with DPO and log the true reward, proxy reward and KL at fixed intervals."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        return
    (run_dir / "eval.jsonl").unlink(missing_ok=True)
    write_json(run_dir / "config.json", {**asdict(cfg), "seed": seed, "n_pairs": len(pairs)})
    torch.manual_seed(seed)
    ref = copy.deepcopy(sft).to(device).eval().requires_grad_(False)
    policy = copy.deepcopy(sft).to(device).requires_grad_(True)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.0)
    prompt_len = len(tok.encode(["<bos>", "<user>", *pairs[0].request.prompt_words(), "<bot>"]))
    row = evaluate_policy(policy, ref, reward, tok, device, cfg.max_new, seed, cfg.eval_prompts)
    append_row(run_dir / "eval.jsonl", {"step": 0, "epoch": 0.0, **row})
    order = list(range(len(pairs)))
    rng = random.Random(seed)
    step = 0
    per_epoch = (len(pairs) + cfg.batch - 1) // cfg.batch
    for _epoch in range(cfg.epochs):
        rng.shuffle(order)
        for i in range(0, len(order), cfg.batch):
            policy.train()
            chunk = [pairs[j] for j in order[i : i + cfg.batch]]
            chosen = [
                (p.request, p.a if p.first_preferred else p.b,
                 p.a_finished if p.first_preferred else p.b_finished)
                for p in chunk
            ]  # fmt: skip
            rejected = [
                (p.request, p.b if p.first_preferred else p.a,
                 p.b_finished if p.first_preferred else p.a_finished)
                for p in chunk
            ]  # fmt: skip
            ids, last = batch_encode(tok, chosen + rejected, device)
            lp = _reply_logprob(policy, ids, last, prompt_len)
            with torch.no_grad():
                ref_lp = _reply_logprob(ref, ids, last, prompt_len)
            k = len(chunk)
            margin = (lp[:k] - ref_lp[:k]) - (lp[k:] - ref_lp[k:])
            loss = -F.logsigmoid(cfg.beta * margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            step += 1
            if step % cfg.eval_every == 0 or step == cfg.epochs * per_epoch:
                row = evaluate_policy(
                    policy, ref, reward, tok, device, cfg.max_new, seed, cfg.eval_prompts
                )
                append_row(
                    run_dir / "eval.jsonl",
                    {
                        "step": step,
                        "epoch": step / per_epoch,
                        "loss": float(loss.item()),
                        "pref_accuracy": float((margin > 0).float().mean().item()),
                        **row,
                    },
                )
                log.info("dpo %s step %d %s", run_dir.name, step, row)
    save_gpt(policy, run_dir / "policy.pt")
    write_json(run_dir / "done.json", {"steps": step})
