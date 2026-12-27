"""Command line: one command per pipeline stage, each safe to re-run."""

from __future__ import annotations

import logging
import sys

import typer

from rlhf_scratch import experiments as ex
from rlhf_scratch.device import pick_device

app = typer.Typer(add_completion=False, no_args_is_help=True)

MAX_SECONDS = typer.Option(float("inf"), help="Stop and checkpoint after this many seconds.")
DEVICE = typer.Option("auto", help="cpu, mps or auto.")


def _setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ex.RESULTS.mkdir(exist_ok=True)


def _exit(done: bool) -> None:
    # Exit code 3 means "checkpointed, run me again"; the Makefile loops on it.
    if not done:
        sys.exit(3)


@app.command()
def pretrain(max_seconds: float = MAX_SECONDS, device: str = DEVICE) -> None:
    """Pretrain the GPT on noisy stories."""
    _setup()
    _exit(ex.stage_pretrain(pick_device(device), max_seconds))


@app.command()
def sft(max_seconds: float = MAX_SECONDS, device: str = DEVICE) -> None:
    """Supervised fine-tuning on imperfect demonstrations."""
    _setup()
    _exit(ex.stage_sft(pick_device(device), max_seconds))


@app.command()
def pairs(device: str = DEVICE) -> None:
    """Sample preference pairs from the SFT model and label them."""
    _setup()
    ex.stage_pairs(pick_device(device))


@app.command("reward-models")
def reward_models(device: str = DEVICE) -> None:
    """Train every reward model built from simulated labels."""
    _setup()
    ex.stage_reward_models(pick_device(device))


@app.command()
def judge(max_seconds: float = MAX_SECONDS) -> None:
    """Label pairs with a local Ollama model against written principles."""
    _setup()
    done = ex.stage_judge(max_seconds)
    if done is None:
        typer.echo("AI-feedback stage skipped: Ollama or the judge model is not available.")
        return
    _exit(done)


@app.command("ai-reward-models")
def ai_reward_models(device: str = DEVICE) -> None:
    """Train reward models on AI labels and on simulated labels for the same pairs."""
    _setup()
    ex.stage_ai_reward_models(pick_device(device))


@app.command()
def bon(device: str = DEVICE) -> None:
    """Best-of-n curves for every reward model and baseline."""
    _setup()
    ex.stage_bon(pick_device(device))


@app.command()
def diagnostics(device: str = DEVICE) -> None:
    """Correlate every reward model with the true reward and with length."""
    _setup()
    ex.stage_rm_diagnostics(pick_device(device))


@app.command()
def ppo(
    name: str = typer.Argument(..., help="One of the PPO runs in experiments.PPO_RUNS."),
    max_seconds: float = MAX_SECONDS,
    device: str = DEVICE,
) -> None:
    """Run (or resume) one PPO configuration."""
    _setup()
    _exit(ex.stage_ppo(name, pick_device(device), max_seconds))


@app.command("ppo-runs")
def ppo_runs() -> None:
    """List the PPO run names."""
    for r in ex.PPO_RUNS:
        typer.echo(r.name)


@app.command()
def dpo(name: str = typer.Argument(..., help="One of the DPO runs."), device: str = DEVICE) -> None:
    """Run one DPO configuration."""
    _setup()
    ex.stage_dpo(name, pick_device(device))


@app.command("dpo-runs")
def dpo_runs() -> None:
    """List the DPO run names."""
    for r in ex.DPO_RUNS:
        typer.echo(r[0])


@app.command()
def report() -> None:
    """Write results/RESULTS.md, the figures and the README results section."""
    _setup()
    from rlhf_scratch.report import write_report

    write_report()


@app.command()
def demo() -> None:
    """A two-minute offline walk through every stage at toy size."""
    from rlhf_scratch.demo import run_demo

    run_demo()


def main() -> None:
    app()
