#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT_PATH="${INPUT_PATH:?请设置 INPUT_PATH 为源 CSV/XLSX 目录}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/runs}"
CONFIG="${CONFIG:-$ROOT/configs/llm_endpoint.yaml}"
python "$ROOT/run_pipeline.py" --input "$INPUT_PATH" --output-root "$OUTPUT_ROOT" --config "$CONFIG" "$@"
