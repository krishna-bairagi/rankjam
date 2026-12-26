# Contributing to RankJam

## Setup

```bash
uv sync --extra dev          # Core zero-torch dev setup
uv sync --extra dev --extra torch  # Optional live PyTorch + CPU Gloo oracle tests
```

## Mandatory Quality Gates

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run rankjam bench
```

## Core Invariants

1. **Zero mandatory GPU or PyTorch dependency in core runtime:** Core verification engines must run purely on CPU with `pydantic`, `rich`, and `typer`.
2. **Honest epistemic verdicts:** Never claim unbounded correctness or semantic swap freedom on untagged channels.
3. **Zero false pruning in wildcard DFS:** Canonical state signatures must cover all future-relevant state using stable operation identifiers.
4. **Zero `pytest` imports in `src/rankjam/`.**
