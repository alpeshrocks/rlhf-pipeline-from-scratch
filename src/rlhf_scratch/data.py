"""Datasets for each stage: pretraining stories, demonstrations and prompts.

Evaluation prompts are drawn once from their own seed and removed from every
training pool, so no stage trains on a request it is later scored on.
"""

from __future__ import annotations

import random
from functools import cache

import torch
from torch import Tensor

from rlhf_scratch.tokenizer import Tokenizer
from rlhf_scratch.world import Request, StoryNoise, random_request, write_story

EVAL_SEED = 12345
N_EVAL_PROMPTS = 256


@cache
def eval_requests() -> tuple[Request, ...]:
    rng = random.Random(EVAL_SEED)
    seen: set[Request] = set()
    out: list[Request] = []
    while len(out) < N_EVAL_PROMPTS:
        r = random_request(rng)
        if r not in seen:
            seen.add(r)
            out.append(r)
    return tuple(out)


def train_requests(n: int, seed: int) -> list[Request]:
    held_out = set(eval_requests())
    rng = random.Random(seed)
    out: list[Request] = []
    while len(out) < n:
        r = random_request(rng)
        if r not in held_out:
            out.append(r)
    return out


def prompt_ids(req: Request, tok: Tokenizer) -> list[int]:
    return tok.encode(["<bos>", "<user>", *req.prompt_words(), "<bot>"])


def prompt_tensor(reqs: list[Request], tok: Tokenizer, device: torch.device) -> Tensor:
    return torch.tensor([prompt_ids(r, tok) for r in reqs], dtype=torch.long, device=device)


def _pad(rows: list[list[int]], masks: list[list[int]], pad: int) -> tuple[Tensor, Tensor]:
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    loss = torch.zeros((len(rows), width), dtype=torch.float)
    for i, (r, m) in enumerate(zip(rows, masks, strict=True)):
        ids[i, : len(r)] = torch.tensor(r)
        loss[i, : len(m)] = torch.tensor(m, dtype=torch.float)
    return ids, loss


def pretrain_set(n: int, seed: int, tok: Tokenizer) -> tuple[Tensor, Tensor]:
    """Unconditional noisy stories; the loss covers every token after `<bos>`."""
    rng = random.Random(seed)
    rows: list[list[int]] = []
    masks: list[list[int]] = []
    for req in train_requests(n, seed):
        words = " ".join(write_story(req, rng, StoryNoise())).split()
        ids = tok.encode(["<bos>", *words, "<end>"])
        rows.append(ids)
        masks.append([0] + [1] * (len(ids) - 1))
    return _pad(rows, masks, tok.pad)


def sft_set(n: int, seed: int, tok: Tokenizer) -> tuple[Tensor, Tensor]:
    """Prompted demonstrations that are only partly right; loss on the reply only."""
    rng = random.Random(seed)
    rows: list[list[int]] = []
    masks: list[list[int]] = []
    for req in train_requests(n, seed):
        p = prompt_ids(req, tok)
        reply = tok.encode([*" ".join(write_story(req, rng, StoryNoise())).split(), "<end>"])
        rows.append(p + reply)
        masks.append([0] * len(p) + [1] * len(reply))
    return _pad(rows, masks, tok.pad)
