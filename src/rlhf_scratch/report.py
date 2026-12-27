"""Tables and figures built only from the raw files in results/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rlhf_scratch.best_of_n import BON_NS, bon_kl
from rlhf_scratch.checkpoint import read_rows
from rlhf_scratch.experiments import AI_SPECS, DPO_RUNS, N_JUDGED, PPO_RUNS, RESULTS, RM_SPECS

README = Path("README.md")
FIG = RESULTS / "figures"

RM_LABELS = {
    "sim": "simulated, length-biased",
    "unbiased": "simulated, no length bias",
    "ai": "llama3.2 judge",
    "sim_on_ai_subset": "simulated, length-biased",
}
SCORER_NAMES = {
    "gold": "true reward (oracle)",
    "keyword": "keyword count (handwritten)",
    "ensemble_min": "ensemble of 4, minimum",
    "ensemble_mean": "ensemble of 4, mean",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _f(x: float | None, digits: int = 3) -> str:
    return "not yet run" if x is None else f"{x:.{digits}f}"


def _ci(t: list[float]) -> str:
    return f"{t[0]:.3f} ({t[1]:.3f} to {t[2]:.3f})"


def _stage_table() -> list[str]:
    pre = read_rows(RESULTS / "pretrain_log.jsonl")
    sft = read_rows(RESULTS / "sft_log.jsonl")
    done = _load(RESULTS / "pretrain_done.json")
    bon = _load(RESULTS / "bon_curves.json")
    sft_gold = bon["gold"]["1"]["gold"] if bon else None
    lines = [
        "| Stage | Result | Status |",
        "| --- | --- | --- |",
        f"| Pretraining ({done['params']:,} parameters) | validation loss {pre[-1]['val_loss']:.3f} after {pre[-1]['step']} steps | complete |"
        if pre and done
        else "| Pretraining | not yet run | not yet run |",
        f"| SFT on partly wrong demonstrations | validation loss {sft[-1]['val_loss']:.3f} after {sft[-1]['step']} steps | {'complete' if sft[-1]['step'] >= 1500 else 'partial'} |"
        if sft
        else "| SFT | not yet run | not yet run |",
        f"| SFT model, true reward of one sample | {_ci(sft_gold)} | complete |"
        if sft_gold
        else "| SFT model, true reward | not yet run | not yet run |",
    ]
    return lines


def _rm_table() -> list[str]:
    diag = _load(RESULTS / "reward_models" / "diagnostics.json") or {}
    lines = [
        "| Reward model | Labels | Training pairs | Agrees with labels | Agrees with true reward | Rank corr. with true reward | Rank corr. with length |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for spec in (*RM_SPECS, *AI_SPECS):
        d = diag.get(spec.name)
        if d is None:
            lines.append(f"| `{spec.name}` | {RM_LABELS[spec.labels]} | not yet run | | | | |")
            continue
        lines.append(
            f"| `{spec.name}` | {RM_LABELS[spec.labels]} | {int(d['n_train_pairs'])} | "
            f"{d['label_accuracy']:.1%} | {d['gold_accuracy']:.1%} | "
            f"{d['spearman_gold']:+.2f} | {d['spearman_length']:+.2f} |"
        )
    ref = diag.get("_reference")
    if ref:
        lines.append("")
        lines.append(
            f"For reference, the true reward itself has a rank correlation of "
            f"{ref['spearman_gold_length']:+.2f} with length on the same held-out replies."
        )
    return lines


def _bon_table() -> list[str]:
    bon = _load(RESULTS / "bon_curves.json")
    if not bon:
        return ["Best-of-n: not yet run."]
    cols = (1, 4, 16, 64)
    lines = [
        "| Picked by | " + " | ".join(f"n = {n}" for n in cols) + " | Best n | Length at n = 64 |",
        "| --- | " + " | ".join("---" for _ in cols) + " | --- | --- |",
    ]
    order = ["gold", "keyword", "rm_h2000", "rm_h8000", "rm_h16000", "rm_h16000_s1", "rm_h16000_s2",
             "rm_h16000_s3", "ensemble_mean", "ensemble_min", "rm_u16000", "rm_sim_same", "rm_ai"]  # fmt: skip
    names = [n for n in order if n in bon] + [n for n in bon if n not in order]
    for name in names:
        curve = bon[name]
        golds = {int(n): v["gold"] for n, v in curve.items()}
        best = max(golds, key=lambda n: golds[n][0])
        lines.append(
            f"| {SCORER_NAMES.get(name, f'`{name}`')} | "
            + " | ".join(_ci(golds[n]) for n in cols)
            + f" | {best} | {curve['64']['length']:.1f} |"
        )
    return lines


def _run_rows(kind: str, name: str) -> list[dict[str, Any]]:
    return read_rows(RESULTS / kind / name / "eval.jsonl")


def _ppo_table() -> list[str]:
    lines = [
        "| Run | Steps | True reward at start | Best true reward (step) | True reward at end | Proxy at end | KL at end | Length at end | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for spec in PPO_RUNS:
        rows = _run_rows("ppo", spec.name)
        if not rows:
            lines.append(f"| `{spec.name}` | 0 | | | | | | | not yet run |")
            continue
        best = max(rows, key=lambda r: r["gold"])
        end = rows[-1]
        status = "complete" if end["step"] >= 300 else f"partial, step {end['step']} of 300"
        lines.append(
            f"| `{spec.name}` | {end['step']} | {rows[0]['gold']:.3f} | {best['gold']:.3f} ({best['step']}) | "
            f"{end['gold']:.3f} | {end['proxy']:+.2f} | {end['kl']:.1f} | {end['length']:.1f} | {status} |"
        )
    return lines


def _dpo_table() -> list[str]:
    lines = [
        "| Run | Steps | True reward at start | Best true reward (step) | True reward at end | KL at end | Length at end | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, _, _ in DPO_RUNS:
        rows = _run_rows("dpo", name)
        if not rows:
            lines.append(f"| `{name}` | 0 | | | | | | not yet run |")
            continue
        best = max(rows, key=lambda r: r["gold"])
        end = rows[-1]
        lines.append(
            f"| `{name}` | {end['step']} | {rows[0]['gold']:.3f} | {best['gold']:.3f} ({best['step']}) | "
            f"{end['gold']:.3f} | {end['kl']:.1f} | {end['length']:.1f} | complete |"
        )
    return lines


def ai_feedback_summary() -> dict[str, float] | None:
    rows = read_rows(RESULTS / "ai_labels.jsonl")
    pairs = read_rows(RESULTS / "pairs_train.jsonl")[: len(rows)]
    if not rows:
        return None
    consistent = [r for r in rows if r["consistent"]]
    gold_agree, gold_n, sim_agree = 0, 0, 0
    for r in consistent:
        p = pairs[int(r["index"])]
        if abs(p["gold_a"] - p["gold_b"]) > 1e-9:
            gold_n += 1
            gold_agree += (p["gold_a"] > p["gold_b"]) == r["ai_prefers_first"]
        sim_agree += r["sim_prefers_first"] == r["ai_prefers_first"]
    sim_gold, sim_n = 0, 0
    for r in rows:
        p = pairs[int(r["index"])]
        if abs(p["gold_a"] - p["gold_b"]) > 1e-9:
            sim_n += 1
            sim_gold += (p["gold_a"] > p["gold_b"]) == r["sim_prefers_first"]
    first = sum(1 for r in rows if r["order_ab"] == "A") / len(rows)
    return {
        "judged": float(len(rows)),
        "target": float(N_JUDGED),
        "consistent": len(consistent) / len(rows),
        "n_consistent": float(len(consistent)),
        "ai_gold_agreement": gold_agree / max(1, gold_n),
        "ai_gold_n": float(gold_n),
        "ai_sim_agreement": sim_agree / max(1, len(consistent)),
        "sim_gold_agreement": sim_gold / max(1, sim_n),
        "sim_gold_n": float(sim_n),
        "picked_a_first_order": first,
    }


def _ai_table() -> list[str]:
    s = ai_feedback_summary()
    if s is None:
        return ["AI feedback: not yet run (needs a local Ollama server with `llama3.2`)."]
    return [
        "| Quantity | Value |",
        "| --- | --- |",
        f"| Pairs judged (both orders) | {int(s['judged'])} of {int(s['target'])} |",
        f"| Same answer in both orders | {s['consistent']:.1%} ({int(s['n_consistent'])} pairs) |",
        f"| Judge picked the first story shown (A, original order) | {s['picked_a_first_order']:.1%} |",
        f"| Judge agrees with the true reward (consistent pairs, true reward differs) | {s['ai_gold_agreement']:.1%} of {int(s['ai_gold_n'])} |",
        f"| Simulated labeller agrees with the true reward (all judged pairs, true reward differs) | {s['sim_gold_agreement']:.1%} of {int(s['sim_gold_n'])} |",
        f"| Judge agrees with the simulated labeller | {s['ai_sim_agreement']:.1%} |",
    ]


def _figures() -> list[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    bon = _load(RESULTS / "bon_curves.json")
    if bon:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, curve in bon.items():
            xs = [bon_kl(n) for n in BON_NS]
            ys = [curve[str(n)]["gold"][0] for n in BON_NS]
            ax.plot(xs, ys, marker="o", label=SCORER_NAMES.get(name, name))
        ax.set_xlabel("KL from the SFT model (nats), best-of-n")
        ax.set_ylabel("true reward")
        ax.set_title("Best-of-n: true reward of the reply each scorer picks")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "best_of_n.png", dpi=130)
        plt.close(fig)
        made.append("best_of_n.png")
    for kind, names in (("ppo", [r.name for r in PPO_RUNS]), ("dpo", [r[0] for r in DPO_RUNS])):
        runs = {n: _run_rows(kind, n) for n in names}
        runs = {n: r for n, r in runs.items() if r}
        if not runs:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for n, rows in runs.items():
            steps = [r["step"] for r in rows]
            axes[0].plot(
                [max(r["kl"], 0.0) for r in rows], [r["gold"] for r in rows], marker=".", label=n
            )
            axes[1].plot(steps, [r["proxy"] for r in rows], label=n)
            axes[2].plot(steps, [r["length"] for r in rows], label=n)
        axes[0].set_xlabel("KL from SFT (nats)")
        axes[0].set_ylabel("true reward")
        axes[1].set_xlabel("step")
        axes[1].set_ylabel("reward model score (normalised)")
        axes[2].set_xlabel("step")
        axes[2].set_ylabel("reply length (tokens)")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{kind.upper()}: true reward, proxy reward and length")
        fig.tight_layout()
        fig.savefig(FIG / f"{kind}.png", dpi=130)
        plt.close(fig)
        made.append(f"{kind}.png")
    return made


def build_markdown() -> str:
    parts = [
        "### Pipeline stages",
        "",
        *_stage_table(),
        "",
        "### Reward models (held-out pairs from evaluation prompts)",
        "",
        *_rm_table(),
        "",
        "### Best-of-n on 256 held-out prompts, 64 SFT samples each",
        "",
        "True reward of the reply each scorer picks, with 95% bootstrap intervals over prompts.",
        "",
        *_bon_table(),
        "",
        "### PPO (evaluated on 256 held-out prompts every 25 steps)",
        "",
        *_ppo_table(),
        "",
        "### DPO on the same preference pairs",
        "",
        *_dpo_table(),
        "",
        "### AI feedback from a local judge",
        "",
        *_ai_table(),
    ]
    return "\n".join(parts) + "\n"


def write_report() -> None:
    figures = _figures()
    body = build_markdown()
    fig_md = "\n".join(f"![{f}](figures/{f})" for f in figures)
    (RESULTS / "RESULTS.md").write_text(
        "# Results\n\nGenerated by `rlhf report` from the raw files in this folder.\n\n"
        + body
        + "\n"
        + fig_md
        + "\n"
    )
    if README.exists():
        text = README.read_text()
        pattern = re.compile(r"(<!-- results:start -->\n).*?(<!-- results:end -->)", re.S)
        if pattern.search(text):
            README.write_text(pattern.sub(lambda m: m.group(1) + body + m.group(2), text))
