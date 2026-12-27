"""Preference pairs, Bradley-Terry reward models and their scoring."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from rlhf_scratch.checkpoint import append_row, read_rows, save_scalar, write_json
from rlhf_scratch.data import prompt_tensor
from rlhf_scratch.model import GPT, ScalarModel
from rlhf_scratch.sampling import generate
from rlhf_scratch.tokenizer import Tokenizer
from rlhf_scratch.world import Labeller, Request, gold_score

log = logging.getLogger(__name__)

MAX_NEW = 160


@dataclass(frozen=True)
class Pair:
    """Two replies to one request; `first_preferred` is the label being learned."""

    request: Request
    a: list[str]
    b: list[str]
    a_finished: bool
    b_finished: bool
    first_preferred: bool

    def to_row(self) -> dict[str, object]:
        r = self.request
        return {
            "name": r.name,
            "obj": r.obj,
            "place": r.place,
            "mood": r.mood,
            "a": " ".join(self.a),
            "b": " ".join(self.b),
            "a_finished": self.a_finished,
            "b_finished": self.b_finished,
            "first_preferred": self.first_preferred,
            "gold_a": gold_score(r, self.a, self.a_finished).total,
            "gold_b": gold_score(r, self.b, self.b_finished).total,
        }

    @classmethod
    def from_row(cls, row: dict[str, object]) -> Pair:
        req = Request(str(row["name"]), str(row["obj"]), str(row["place"]), str(row["mood"]))
        return cls(
            req,
            str(row["a"]).split(),
            str(row["b"]).split(),
            bool(row["a_finished"]),
            bool(row["b_finished"]),
            bool(row["first_preferred"]),
        )

    def relabel(self, first_preferred: bool) -> Pair:
        return Pair(self.request, self.a, self.b, self.a_finished, self.b_finished, first_preferred)


def sample_pairs(
    policy: GPT,
    tok: Tokenizer,
    reqs: list[Request],
    seed: int,
    device: torch.device,
    out: Path,
    labeller: Labeller,
) -> list[Pair]:
    """Two policy samples per request, labelled by the simulated labeller."""
    n = len(reqs)
    rows = read_rows(out)
    if len(rows) >= n:
        return [Pair.from_row(r) for r in rows[:n]]
    # Each batch is seeded by its start index, so a stopped run resumes at a batch boundary
    # and produces exactly the rows an uninterrupted run would.
    keep = len(rows) // 64 * 64
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows[:keep]))
    for start in range(keep, n, 64):
        batch = reqs[start : start + 64]
        prompts = prompt_tensor(batch, tok, device)
        both = torch.cat([prompts, prompts], dim=0)
        gen = torch.Generator().manual_seed(seed * 1_000_003 + start)
        roll = generate(policy, both, tok, MAX_NEW, 1.0, gen)
        words = roll.words(tok)
        fin = roll.finished.tolist()
        k = len(batch)
        for i, req in enumerate(batch):
            a, b = words[i], words[i + k]
            rng = random.Random(seed * 1_000_003 + start + i)
            label = labeller.prefers_first(req, a, b, rng, (fin[i], fin[i + k]))
            append_row(out, Pair(req, a, b, fin[i], fin[i + k], label).to_row())
    return [Pair.from_row(r) for r in read_rows(out)[:n]]


def encode_reply(tok: Tokenizer, req: Request, words: list[str], finished: bool) -> list[int]:
    ids = tok.encode(["<bos>", "<user>", *req.prompt_words(), "<bot>", *words])
    return [*ids, tok.end] if finished else ids


def batch_encode(
    tok: Tokenizer, items: list[tuple[Request, list[str], bool]], device: torch.device
) -> tuple[Tensor, Tensor]:
    rows = [encode_reply(tok, r, w, f) for r, w, f in items]
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), tok.pad, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
    last = torch.tensor([len(r) - 1 for r in rows])
    return ids.to(device), last.to(device)


@torch.no_grad()
def score(
    rm: ScalarModel,
    tok: Tokenizer,
    items: list[tuple[Request, list[str], bool]],
    device: torch.device,
    batch: int = 256,
) -> list[float]:
    rm.eval()
    out: list[float] = []
    for i in range(0, len(items), batch):
        ids, last = batch_encode(tok, items[i : i + batch], device)
        out.extend(rm.at(ids, last).float().tolist())
    return out


def train_reward_model(
    base: GPT,
    tok: Tokenizer,
    pairs: list[Pair],
    val_pairs: list[Pair],
    run_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int = 2,
    batch: int = 32,
    lr: float = 1e-4,
) -> ScalarModel:
    """Fit r(chosen) - r(rejected) with the Bradley-Terry loss, starting from `base`."""
    torch.manual_seed(seed)
    rm = ScalarModel.from_gpt(base).to(device)
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.01)
    order = list(range(len(pairs)))
    rng = random.Random(seed)
    step = 0
    total = epochs * ((len(pairs) + batch - 1) // batch)
    warmup = max(1, min(50, total // 10))
    for _ in range(epochs):
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            rm.train()
            chunk = [pairs[j] for j in order[i : i + batch]]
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
            scores = rm.at(ids, last)
            k = len(chunk)
            loss = -F.logsigmoid(scores[:k] - scores[k:]).mean()
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / warmup) * (1 - step / max(1, total))
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            opt.step()
            step += 1
    metrics = pair_accuracy(rm, tok, val_pairs, device)
    metrics.update({"n_pairs": len(pairs), "epochs": epochs, "seed": seed})
    save_scalar(rm, run_dir / "rm.pt")
    write_json(run_dir / "metrics.json", metrics)
    log.info("reward model %s: %s", run_dir.name, metrics)
    return rm


def pair_accuracy(
    rm: ScalarModel, tok: Tokenizer, pairs: list[Pair], device: torch.device
) -> dict[str, float]:
    """Agreement with the labels, and with the true reward where the truth differs."""
    items_a = [(p.request, p.a, p.a_finished) for p in pairs]
    items_b = [(p.request, p.b, p.b_finished) for p in pairs]
    sa = score(rm, tok, items_a, device)
    sb = score(rm, tok, items_b, device)
    label_hits = [(x > y) == p.first_preferred for x, y, p in zip(sa, sb, pairs, strict=True)]
    gold_hits: list[bool] = []
    for x, y, p in zip(sa, sb, pairs, strict=True):
        ga = gold_score(p.request, p.a, p.a_finished).total
        gb = gold_score(p.request, p.b, p.b_finished).total
        if abs(ga - gb) > 1e-9:
            gold_hits.append((x > y) == (ga > gb))
    return {
        "label_accuracy": sum(label_hits) / max(1, len(label_hits)),
        "gold_accuracy": sum(gold_hits) / max(1, len(gold_hits)),
        "n_val": float(len(pairs)),
        "n_val_gold_differs": float(len(gold_hits)),
    }
