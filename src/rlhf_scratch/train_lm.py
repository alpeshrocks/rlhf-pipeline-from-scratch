"""Next-token training for pretraining and SFT, resumable in time-limited chunks."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from rlhf_scratch.checkpoint import append_row, save_gpt, write_json
from rlhf_scratch.model import GPT

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch: int = 32
    lr: float = 1e-3
    warmup: int = 100
    weight_decay: float = 0.1
    eval_every: int = 250


def masked_lm_loss(model: GPT, ids: Tensor, mask: Tensor) -> Tensor:
    logits = model(ids[:, :-1])
    target = ids[:, 1:]
    m = mask[:, 1:]
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1), reduction="none"
    ).view_as(m)
    return (ce * m).sum() / m.sum().clamp(min=1)


def _lr(cfg: TrainConfig, step: int) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def _trim(ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Drop columns that are padding in every row of the batch."""
    used = int((mask.sum(0) > 0).nonzero().max().item()) + 1
    return ids[:, :used], mask[:, :used]


@torch.no_grad()
def evaluate_loss(model: GPT, ids: Tensor, mask: Tensor, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0.0
    for i in range(0, ids.shape[0], 128):
        b_ids, b_mask = _trim(ids[i : i + 128], mask[i : i + 128])
        b_ids, b_mask = b_ids.to(device), b_mask.to(device)
        n = float(b_mask[:, 1:].sum().item())
        total += float(masked_lm_loss(model, b_ids, b_mask).item()) * n
        count += n
    return total / max(count, 1.0)


def train_lm(
    model: GPT,
    data: tuple[Tensor, Tensor],
    val: tuple[Tensor, Tensor],
    cfg: TrainConfig,
    run_dir: Path,
    device: torch.device,
    seed: int,
    max_seconds: float = float("inf"),
) -> bool:
    """Train until `cfg.steps` or the time limit; return True once training is complete."""
    run_dir.mkdir(parents=True, exist_ok=True)
    final = run_dir / "model.pt"
    if final.exists():
        return True
    state_path = run_dir / "state.pt"
    model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay
    )
    step = 0
    if state_path.exists():
        blob = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        step = int(blob["step"])
    ids, mask = data
    started = time.monotonic()
    while step < cfg.steps:
        model.train()
        gen = torch.Generator().manual_seed(seed * 1_000_003 + step)
        pick = torch.randint(ids.shape[0], (cfg.batch,), generator=gen)
        b_ids, b_mask = _trim(ids[pick], mask[pick])
        for group in opt.param_groups:
            group["lr"] = _lr(cfg, step)
        loss = masked_lm_loss(model, b_ids.to(device), b_mask.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_loss = evaluate_loss(model, *val, device)
            append_row(
                run_dir / "log.jsonl",
                {"step": step, "train_loss": float(loss.item()), "val_loss": val_loss},
            )
            log.info("step %d train %.4f val %.4f", step, loss.item(), val_loss)
        if time.monotonic() - started > max_seconds and step < cfg.steps:
            torch.save(
                {"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, state_path
            )
            return False
    save_gpt(model, final)
    write_json(run_dir / "done.json", {"steps": step, "params": model.n_params()})
    state_path.unlink(missing_ok=True)
    return True
