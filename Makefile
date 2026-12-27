.PHONY: setup lint typecheck test check results demo report

export TORCH_THREADS ?= 4

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

# Regenerates every number in the README. Heavy steps run in resumable chunks of at
# most eight minutes; the judge step needs a local Ollama server with llama3.2 and is
# skipped (and reported as not run) without one.
results:
	scripts/until_done.sh uv run rlhf pretrain --max-seconds 480
	scripts/until_done.sh uv run rlhf sft --max-seconds 480
	scripts/queue.sh uv run rlhf pairs
	scripts/queue.sh uv run rlhf reward-models
	scripts/until_done.sh uv run rlhf judge --max-seconds 480
	scripts/queue.sh uv run rlhf ai-reward-models
	scripts/queue.sh uv run rlhf diagnostics
	scripts/queue.sh uv run rlhf bon
	for run in $$(uv run rlhf ppo-runs); do scripts/until_done.sh uv run rlhf ppo $$run --max-seconds 480 || exit 1; done
	for run in $$(uv run rlhf dpo-runs); do scripts/queue.sh uv run rlhf dpo $$run || exit 1; done
	uv run rlhf report

report:
	uv run rlhf report

demo:
	uv run rlhf demo | tee docs/demo.txt
