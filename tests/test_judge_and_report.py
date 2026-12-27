from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rlhf_scratch import report
from rlhf_scratch.judge import JudgeConfig, label_pairs, parse_choice, render
from rlhf_scratch.reward_model import Pair
from rlhf_scratch.world import Request

REQ = Request("mia", "kite", "beach", "happy")
PAIR = Pair(REQ, ["first", "story"], ["second", "story"], True, True, True)


@pytest.mark.parametrize(
    ("text", "want"),
    [("A", "A"), (" b.", "B"), ("Story B", "B"), ("Neither", None), ("", None), ("**A**", "A")],
)
def test_parse_choice(text: str, want: str | None) -> None:
    assert parse_choice(text) == want


def test_render_swaps_order() -> None:
    plain, swapped = render(PAIR, False), render(PAIR, True)
    assert plain.index("first story") < plain.index("second story")
    assert swapped.index("second story") < swapped.index("first story")


def _client(answers: list[str]) -> httpx.Client:
    queue = list(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": queue.pop(0)})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_label_pairs_requires_agreement_across_orders(tmp_path: Path) -> None:
    out = tmp_path / "labels.jsonl"
    # Pair 0: A then B (consistent: first preferred). Pair 1: A then A (position bias).
    rows = label_pairs([PAIR, PAIR], out, JudgeConfig(), _client(["A", "B", "A", "A"]))
    assert rows[0]["consistent"] is True and rows[0]["ai_prefers_first"] is True
    assert rows[1]["consistent"] is False and rows[1]["ai_prefers_first"] is None
    again = label_pairs([PAIR, PAIR], out, JudgeConfig(), _client([]))
    assert len(again) == 2


def test_report_handles_empty_partial_and_complete_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(report, "FIG", tmp_path / "figures")
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\nend\n")
    monkeypatch.setattr(report, "README", readme)
    empty = report.build_markdown()
    assert "not yet run" in empty
    run = tmp_path / "ppo" / "ppo_kl0.02"
    run.mkdir(parents=True)
    rows = [
        {
            "step": s,
            "gold": 0.7 + s / 1000,
            "proxy": 0.1,
            "kl": 1.0,
            "length": 80.0,
            "finished": 1.0,
        }
        for s in (0, 25)
    ]
    (run / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    partial = report.build_markdown()
    assert "partial, step 25 of 300" in partial
    rows.append(
        {"step": 300, "gold": 0.6, "proxy": 2.0, "kl": 9.0, "length": 120.0, "finished": 1.0}
    )
    (run / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report.write_report()
    text = readme.read_text()
    assert "old" not in text and text.startswith("intro") and text.endswith("end\n")
    assert "| `ppo_kl0.02` | 300 |" in text
    assert (tmp_path / "figures" / "ppo.png").exists()
