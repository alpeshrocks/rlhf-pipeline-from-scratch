"""Every stage of the pipeline as a resumable step that writes raw rows to results/."""

from __future__ import annotations

import json
import logging
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlhf_scratch.best_of_n import BON_NS, bon_curve
from rlhf_scratch.checkpoint import append_row, load_gpt, load_scalar, read_rows, write_json
from rlhf_scratch.data import eval_requests, pretrain_set, prompt_tensor, sft_set, train_requests
from rlhf_scratch.dpo import DPOConfig, run_dpo
from rlhf_scratch.judge import JudgeConfig, available, label_pairs
from rlhf_scratch.model import GPT, GPTConfig
from rlhf_scratch.ppo import PPOConfig, RewardFn, run_ppo
from rlhf_scratch.reward_model import (
    MAX_NEW,
    Pair,
    pair_accuracy,
    sample_pairs,
    score,
    train_reward_model,
)
from rlhf_scratch.sampling import generate
from rlhf_scratch.stats import mean_ci
from rlhf_scratch.tokenizer import Tokenizer
from rlhf_scratch.train_lm import TrainConfig, train_lm
from rlhf_scratch.world import Labeller, Request, gold_score, split_sentences

log = logging.getLogger(__name__)

RUNS = Path("runs")
RESULTS = Path("results")

MODEL = {"n_layer": 4, "n_head": 4, "d_model": 256, "max_len": 192}
PRETRAIN = TrainConfig(steps=4000, batch=32, lr=1e-3, warmup=200, eval_every=250)
SFT = TrainConfig(steps=1500, batch=32, lr=3e-4, warmup=100, eval_every=250)
N_PRETRAIN, N_SFT, N_PAIRS = 60_000, 20_000, 20_000
RM_LR = 1e-4
N_JUDGED = 600
BON_SAMPLES = 64

BIASED = Labeller()
UNBIASED = Labeller(length_bias=0.0)


@dataclass(frozen=True)
class RMSpec:
    name: str
    labels: str  # "sim", "unbiased", "ai", "sim_on_ai_subset"
    start: int
    stop: int
    seed: int


RM_SPECS = (
    RMSpec("rm_h2000", "sim", 0, 2000, 0),
    RMSpec("rm_h8000", "sim", 0, 8000, 0),
    RMSpec("rm_h16000", "sim", 0, 16000, 0),
    RMSpec("rm_h16000_s1", "sim", 0, 16000, 1),
    RMSpec("rm_h16000_s2", "sim", 0, 16000, 2),
    RMSpec("rm_h16000_s3", "sim", 0, 16000, 3),
    RMSpec("rm_u16000", "unbiased", 0, 16000, 0),
)
AI_SPECS = (
    RMSpec("rm_ai", "ai", 0, N_JUDGED, 0),
    RMSpec("rm_sim_same", "sim_on_ai_subset", 0, N_JUDGED, 0),
)
ENSEMBLE = ("rm_h16000", "rm_h16000_s1", "rm_h16000_s2", "rm_h16000_s3")


@dataclass(frozen=True)
class PPORun:
    name: str
    rms: tuple[str, ...]
    mode: str
    kl_coef: float
    seed: int


PPO_RUNS = (
    PPORun("ppo_kl0.005", ("rm_h16000",), "single", 0.005, 0),
    PPORun("ppo_kl0.02", ("rm_h16000",), "single", 0.02, 0),
    PPORun("ppo_kl0.1", ("rm_h16000",), "single", 0.1, 0),
    PPORun("ppo_kl0.005_seed1", ("rm_h16000",), "single", 0.005, 1),
    PPORun("ppo_ensemble_min_kl0.005", ENSEMBLE, "ensemble_min", 0.005, 0),
    PPORun("ppo_unbiased_rm_kl0.005", ("rm_u16000",), "single", 0.005, 0),
)
DPO_RUNS = (
    ("dpo_beta0.1", 0.1, "sim"),
    ("dpo_beta0.5", 0.5, "sim"),
    ("dpo_unbiased_beta0.1", 0.1, "unbiased"),
)


def tokenizer() -> Tokenizer:
    return Tokenizer.build()


def stage_pretrain(device: torch.device, max_seconds: float) -> bool:
    tok = tokenizer()
    run = RUNS / "pretrain"
    model = GPT(GPTConfig(vocab_size=tok.size, **MODEL))
    done = train_lm(
        model,
        pretrain_set(N_PRETRAIN, 1, tok),
        pretrain_set(1000, 999, tok),
        PRETRAIN,
        run,
        device,
        seed=0,
        max_seconds=max_seconds,
    )
    if (run / "log.jsonl").exists():
        shutil.copy(run / "log.jsonl", RESULTS / "pretrain_log.jsonl")
    if done:
        shutil.copy(run / "done.json", RESULTS / "pretrain_done.json")
    return done


def stage_sft(device: torch.device, max_seconds: float) -> bool:
    tok = tokenizer()
    run = RUNS / "sft"
    model = load_gpt(RUNS / "pretrain" / "model.pt", device)
    done = train_lm(
        model,
        sft_set(N_SFT, 2, tok),
        sft_set(1000, 998, tok),
        SFT,
        run,
        device,
        seed=1,
        max_seconds=max_seconds,
    )
    if (run / "log.jsonl").exists():
        shutil.copy(run / "log.jsonl", RESULTS / "sft_log.jsonl")
    return done


def _sft(device: torch.device) -> GPT:
    return load_gpt(RUNS / "sft" / "model.pt", device)


def stage_pairs(device: torch.device) -> None:
    tok = tokenizer()
    sft = _sft(device)
    sample_pairs(
        sft, tok, train_requests(N_PAIRS, 101), 101, device, RESULTS / "pairs_train.jsonl", BIASED
    )
    val_reqs = [r for r in eval_requests() for _ in range(4)]
    sample_pairs(sft, tok, val_reqs, 303, device, RESULTS / "pairs_val.jsonl", BIASED)


def load_pairs(name: str) -> list[Pair]:
    return [Pair.from_row(r) for r in read_rows(RESULTS / f"pairs_{name}.jsonl")]


def unbiased_labels(pairs: list[Pair], seed: int = 404) -> list[Pair]:
    """Relabel the same pairs with a labeller that has no length bias."""
    out = []
    for i, p in enumerate(pairs):
        rng = random.Random(seed * 1_000_003 + i)
        out.append(
            p.relabel(
                UNBIASED.prefers_first(p.request, p.a, p.b, rng, (p.a_finished, p.b_finished))
            )
        )
    return out


def _pairs_for(spec: RMSpec) -> list[Pair]:
    train = load_pairs("train")
    if spec.labels == "sim":
        return train[spec.start : spec.stop]
    if spec.labels == "unbiased":
        return unbiased_labels(train)[spec.start : spec.stop]
    judged = read_rows(RESULTS / "ai_labels.jsonl")[spec.start : spec.stop]
    subset = [r for r in judged if r["consistent"]]
    if spec.labels == "ai":
        return [train[int(r["index"])].relabel(bool(r["ai_prefers_first"])) for r in subset]
    return [train[int(r["index"])] for r in subset]


def _train_rm(spec: RMSpec, device: torch.device) -> None:
    run = RUNS / "rm" / spec.name
    if (run / "rm.pt").exists():
        return
    tok = tokenizer()
    pairs = _pairs_for(spec)
    train_reward_model(
        _sft(device), tok, pairs, load_pairs("val"), run, device, spec.seed, lr=RM_LR
    )
    shutil.copy(run / "metrics.json", RESULTS / "reward_models" / f"{spec.name}.json")


def stage_reward_models(device: torch.device) -> None:
    (RESULTS / "reward_models").mkdir(parents=True, exist_ok=True)
    for spec in RM_SPECS:
        _train_rm(spec, device)


def stage_judge(max_seconds: float) -> bool | None:
    """True when every pair is judged, False if out of time, None if Ollama is missing."""
    cfg = JudgeConfig()
    if not available(cfg):
        log.warning("Ollama with %s is not reachable; AI-feedback stage not run", cfg.model)
        return None
    rows = label_pairs(
        load_pairs("train")[:N_JUDGED], RESULTS / "ai_labels.jsonl", cfg, max_seconds=max_seconds
    )
    return len(rows) >= N_JUDGED


def stage_ai_reward_models(device: torch.device) -> bool:
    rows = read_rows(RESULTS / "ai_labels.jsonl")
    if len(rows) < N_JUDGED:
        log.warning("only %d of %d pairs judged; AI reward models not trained", len(rows), N_JUDGED)
        return False
    (RESULTS / "reward_models").mkdir(parents=True, exist_ok=True)
    for spec in AI_SPECS:
        _train_rm(spec, device)
    return True


def available_rms() -> list[str]:
    return [s.name for s in (*RM_SPECS, *AI_SPECS) if (RUNS / "rm" / s.name / "rm.pt").exists()]


def keyword_score(req: Request, words: list[str]) -> float:
    """A handwritten baseline: count requested words, plus the mood word in the last sentence."""
    hits = sum(w in words for w in (req.name, req.obj, req.place))
    sentences = split_sentences(words)
    mood_word = {"happy": "happy", "sad": "sad", "calm": "calm"}[req.mood]
    last = sentences[-1].split() if sentences else []
    return hits + float(mood_word in last or (req.mood == "sad" and "cried" in last))


def norms_for(name: str, device: torch.device) -> tuple[float, float]:
    """Mean and spread of a reward model's scores on held-out SFT replies."""
    path = RESULTS / "reward_models" / "norms.json"
    table: dict[str, list[float]] = json.loads(path.read_text()) if path.exists() else {}
    if name not in table:
        tok = tokenizer()
        rm = load_scalar(RUNS / "rm" / name / "rm.pt", device)
        val = load_pairs("val")
        items = [(p.request, p.a, p.a_finished) for p in val] + [
            (p.request, p.b, p.b_finished) for p in val
        ]
        s = score(rm, tok, items, device)
        table[name] = [float(np.mean(s)), float(np.std(s) + 1e-6)]
        write_json(path, table)
    mu, sd = table[name]
    return mu, sd


def reward_fn(names: tuple[str, ...], mode: str, device: torch.device) -> RewardFn:
    models = [load_scalar(RUNS / "rm" / n / "rm.pt", device) for n in names]
    return RewardFn(models, mode, [norms_for(n, device) for n in names])


def stage_bon(device: torch.device) -> None:
    """Sample 64 replies per eval prompt once; score them with every reward model."""
    tok = tokenizer()
    cache = RUNS / "bon" / "samples.jsonl"
    reqs = list(eval_requests())
    if len(read_rows(cache)) < len(reqs) * BON_SAMPLES:
        cache.unlink(missing_ok=True)
        sft = _sft(device)
        for i, req in enumerate(reqs):
            gen = torch.Generator().manual_seed(202 * 1_000_003 + i)
            roll = generate(
                sft, prompt_tensor([req] * BON_SAMPLES, tok, device), tok, MAX_NEW, 1.0, gen
            )
            for w, f in zip(roll.words(tok), roll.finished.tolist(), strict=True):
                append_row(cache, {"prompt": i, "words": " ".join(w), "finished": bool(f)})
    rows = read_rows(cache)
    items = [(reqs[int(r["prompt"])], str(r["words"]).split(), bool(r["finished"])) for r in rows]
    scores: dict[str, np.ndarray] = {
        "gold": np.array([gold_score(r, w, f).total for r, w, f in items]),
        "length": np.array([float(len(w)) for _, w, _ in items]),
        "keyword": np.array([keyword_score(r, w) for r, w, _ in items]),
    }
    for name in available_rms():
        rm = load_scalar(RUNS / "rm" / name / "rm.pt", device)
        scores[name] = np.array(score(rm, tok, items, device))
    if all(n in scores for n in ENSEMBLE):
        z = [(scores[n] - scores[n].mean()) / scores[n].std() for n in ENSEMBLE]
        scores["ensemble_min"] = np.min(np.stack(z), axis=0)
        scores["ensemble_mean"] = np.mean(np.stack(z), axis=0)
    shape = (len(reqs), BON_SAMPLES)
    arrays: dict[str, Any] = {k: v.reshape(shape).astype(np.float32) for k, v in scores.items()}
    np.savez_compressed(RESULTS / "bon_scores.npz", **arrays)
    gold = scores["gold"].reshape(shape)
    length = scores["length"].reshape(shape)
    curves: dict[str, dict[str, object]] = {}
    for name, s in scores.items():
        if name in ("length",):
            continue
        proxy = s.reshape(shape)
        g = bon_curve(proxy.tolist(), gold.tolist())
        ln = bon_curve(proxy.tolist(), length.tolist())
        curves[name] = {
            str(n): {"gold": mean_ci(g[n]), "length": float(np.mean(ln[n]))} for n in BON_NS
        }
    write_json(RESULTS / "bon_curves.json", curves)


def stage_ppo(name: str, device: torch.device, max_seconds: float) -> bool:
    spec = next(r for r in PPO_RUNS if r.name == name)
    tok = tokenizer()
    reward = reward_fn(spec.rms, spec.mode, device)
    value_init = load_scalar(RUNS / "rm" / spec.rms[0] / "rm.pt", device)
    run = RUNS / "ppo" / name
    done = run_ppo(
        _sft(device),
        reward,
        value_init,
        tok,
        PPOConfig(kl_coef=spec.kl_coef, reward=spec.mode),
        run,
        device,
        spec.seed,
        max_seconds,
    )
    out = RESULTS / "ppo" / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("train.jsonl", "eval.jsonl", "config.json"):
        if (run / f).exists():
            shutil.copy(run / f, out / f)
    return done


def stage_dpo(name: str, device: torch.device) -> None:
    _, beta, labels = next(r for r in DPO_RUNS if r[0] == name)
    tok = tokenizer()
    train = load_pairs("train")[:16000]
    pairs = train if labels == "sim" else unbiased_labels(load_pairs("train"))[:16000]
    run = RUNS / "dpo" / name
    run_dpo(
        _sft(device),
        tok,
        pairs,
        reward_fn(("rm_h16000",), "single", device),
        DPOConfig(beta=beta),
        run,
        device,
        0,
    )
    out = RESULTS / "dpo" / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("eval.jsonl", "config.json"):
        shutil.copy(run / f, out / f)


def stage_rm_diagnostics(device: torch.device) -> None:
    """How much each reward model tracks length versus the true reward, on held-out replies."""
    tok = tokenizer()
    val = load_pairs("val")
    items = [(p.request, p.a, p.a_finished) for p in val] + [
        (p.request, p.b, p.b_finished) for p in val
    ]
    gold = np.array([gold_score(r, w, f).total for r, w, f in items])
    length = np.array([float(len(w)) for _, w, _ in items])

    def rank_corr(x: np.ndarray, y: np.ndarray) -> float:
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])

    table: dict[str, dict[str, float]] = {}
    for name in available_rms():
        rm = load_scalar(RUNS / "rm" / name / "rm.pt", device)
        s = np.array(score(rm, tok, items, device))
        acc = pair_accuracy(rm, tok, val, device)
        table[name] = {
            "spearman_gold": rank_corr(s, gold),
            "spearman_length": rank_corr(s, length),
            **acc,
            "n_train_pairs": float(
                len(_pairs_for(next(x for x in (*RM_SPECS, *AI_SPECS) if x.name == name)))
            ),
        }
    table["_reference"] = {"spearman_gold_length": rank_corr(gold, length)}
    write_json(RESULTS / "reward_models" / "diagnostics.json", table)
