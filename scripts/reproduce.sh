#!/usr/bin/env bash
# From a clean clone, inside WSL2 Ubuntu:   uv sync --frozen && bash scripts/reproduce.sh
# Downloads CIFAR-10 (about 163 MB) on first use.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
uv run --frozen python -m src.main --stage tune
uv run --frozen python -m src.main --stage final
uv run --frozen python scripts/analyze.py
# Optional: the lab repository sums the run times with tools/sum_runtime.py; here the runs are in logs/runs.jsonl.
if [ -f ../../tools/sum_runtime.py ]; then python3 ../../tools/sum_runtime.py "$(basename "$PWD")"; fi