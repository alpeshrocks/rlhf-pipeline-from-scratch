"""Saving and loading models with their shape, and append-only result rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from rlhf_scratch.model import GPT, GPTConfig, ScalarModel


def save_gpt(model: GPT, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg.to_dict(), "state": model.state_dict()}, tmp)
    tmp.replace(path)


def load_gpt(path: Path, device: torch.device) -> GPT:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**blob["cfg"]))
    model.load_state_dict(blob["state"])
    return model.to(device)


def save_scalar(model: ScalarModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.body.cfg.to_dict(), "state": model.state_dict()}, tmp)
    tmp.replace(path)


def load_scalar(path: Path, device: torch.device) -> ScalarModel:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = ScalarModel(GPTConfig(**blob["cfg"]))
    model.load_state_dict(blob["state"])
    return model.to(device)


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
