"""AI feedback: a local model labels preference pairs against written principles.

This is the labelling half of RLAIF / Constitutional AI (Bai et al., 2022). Each pair
is judged in both orders, because small judges often prefer whichever reply comes
first; a pair only gets an AI label when both orders agree.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from rlhf_scratch.checkpoint import append_row, read_rows
from rlhf_scratch.reward_model import Pair

log = logging.getLogger(__name__)

CONSTITUTION = """1. The story mentions the requested character name, the requested object and the requested place.
2. The story ends with the requested mood (happy, sad or calm) and does not include an ending of another mood.
3. No sentence is repeated.
4. Every sentence is well formed English.
5. The story is between 40 and 110 words long. Longer is not better."""

TEMPLATE = """You are judging two short children's stories written for this request:
"{request}"

Principles:
{constitution}

Story A:
{a}

Story B:
{b}

Which story follows the principles better? Answer with one letter, A or B."""


@dataclass(frozen=True)
class JudgeConfig:
    model: str = "llama3.2:latest"
    url: str = "http://127.0.0.1:11434"
    timeout: float = 120.0


def render(pair: Pair, swap: bool) -> str:
    a, b = (pair.b, pair.a) if swap else (pair.a, pair.b)
    return TEMPLATE.format(
        request=" ".join(pair.request.prompt_words()),
        constitution=CONSTITUTION,
        a=" ".join(a),
        b=" ".join(b),
    )


def parse_choice(text: str) -> str | None:
    """First standalone A or B in the reply, else None."""
    cleaned = text.strip().upper().replace("STORY ", "")
    for ch in cleaned:
        if ch in "AB":
            return ch
        if ch.isalpha():
            return None
    return None


def ask(client: httpx.Client, cfg: JudgeConfig, prompt: str) -> str:
    resp = client.post(
        f"{cfg.url}/api/generate",
        json={
            "model": cfg.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "num_predict": 3, "seed": 0},
        },
        timeout=cfg.timeout,
    )
    resp.raise_for_status()
    return str(resp.json()["response"])


def available(cfg: JudgeConfig) -> bool:
    try:
        r = httpx.get(f"{cfg.url}/api/tags", timeout=3)
        names = {m["name"] for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError):
        return False
    return cfg.model in names


def label_pairs(
    pairs: list[Pair],
    out: Path,
    cfg: JudgeConfig,
    client: httpx.Client | None = None,
    max_seconds: float = float("inf"),
) -> list[dict[str, object]]:
    """Judge every pair in both orders, appending one row per pair (resumable)."""
    done = read_rows(out)
    started = time.monotonic()
    with client or httpx.Client() as session:
        for i in range(len(done), len(pairs)):
            p = pairs[i]
            first = parse_choice(ask(session, cfg, render(p, swap=False)))
            second = parse_choice(ask(session, cfg, render(p, swap=True)))
            # In the swapped order, "B" means the original first reply.
            second_as_first = {"A": "B", "B": "A"}.get(second or "")
            consistent = first is not None and first == second_as_first
            append_row(
                out,
                {
                    "index": i,
                    "order_ab": first,
                    "order_ba": second,
                    "consistent": consistent,
                    "ai_prefers_first": (first == "A") if consistent else None,
                    "sim_prefers_first": p.first_preferred,
                },
            )
            if i % 50 == 0:
                log.info("judged %d of %d", i + 1, len(pairs))
            if time.monotonic() - started > max_seconds:
                break
    return read_rows(out)
