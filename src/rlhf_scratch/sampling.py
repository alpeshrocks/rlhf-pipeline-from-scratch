"""Batched sampling with a key-value cache, and log-probabilities of sampled replies."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from rlhf_scratch.model import GPT
from rlhf_scratch.tokenizer import Tokenizer
from rlhf_scratch.world import Request, gold_score


@dataclass
class Rollout:
    """Replies to a batch of same-length prompts, padded after the end token."""

    prompts: Tensor
    responses: Tensor
    lengths: Tensor
    finished: Tensor

    @property
    def full(self) -> Tensor:
        return torch.cat([self.prompts, self.responses], dim=1)

    @property
    def last_index(self) -> Tensor:
        return self.prompts.shape[1] + self.lengths.clamp(min=1) - 1

    def mask(self) -> Tensor:
        r = torch.arange(self.responses.shape[1], device=self.responses.device)
        return (r.unsqueeze(0) < self.lengths.unsqueeze(1)).float()

    def words(self, tokenizer: Tokenizer) -> list[list[str]]:
        out: list[list[str]] = []
        for row, n, done in zip(
            self.responses.tolist(), self.lengths.tolist(), self.finished.tolist(), strict=True
        ):
            ids = row[: n - 1] if done else row[:n]
            out.append(tokenizer.decode(ids))
        return out

    def gold(self, requests: list[Request], tokenizer: Tokenizer) -> list[float]:
        words = self.words(tokenizer)
        return [
            gold_score(r, w, bool(f)).total
            for r, w, f in zip(requests, words, self.finished.tolist(), strict=True)
        ]


@torch.no_grad()
def generate(
    model: GPT,
    prompts: Tensor,
    tokenizer: Tokenizer,
    max_new: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> Rollout:
    model.eval()
    b = prompts.shape[0]
    device = prompts.device
    max_new = min(max_new, model.cfg.max_len - prompts.shape[1])
    out = torch.full((b, max_new), tokenizer.pad, dtype=torch.long, device=device)
    lengths = torch.zeros(b, dtype=torch.long, device=device)
    finished = torch.zeros(b, dtype=torch.bool, device=device)
    logits, past = model.step(prompts, None)
    for t in range(max_new):
        if temperature <= 0:
            nxt = logits.argmax(-1)
        else:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            nxt = torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(1).to(device)
        active = ~finished
        out[:, t] = torch.where(active, nxt, torch.full_like(nxt, tokenizer.pad))
        lengths += active.long()
        finished |= active & (nxt == tokenizer.end)
        if bool(finished.all()):
            break
        logits, past = model.step(out[:, t : t + 1], past)
    used = int(lengths.max().item())
    return Rollout(prompts, out[:, : max(1, used)], lengths, finished)


def response_logprobs(model: GPT, rollout: Rollout) -> Tensor:
    """Log-probability of each reply token under `model` (zero at padding)."""
    full = rollout.full
    p = rollout.prompts.shape[1]
    logits = model(full[:, :-1])[:, p - 1 :]
    lp = F.log_softmax(logits.float(), dim=-1)
    chosen = lp.gather(2, rollout.responses.unsqueeze(2)).squeeze(2)
    return chosen * rollout.mask()


def sequence_kl(policy_lp: Tensor, ref_lp: Tensor, mask: Tensor) -> Tensor:
    """Per-reply sum of log(pi/ref) over sampled tokens: an unbiased KL estimate."""
    return ((policy_lp - ref_lp) * mask).sum(1)
