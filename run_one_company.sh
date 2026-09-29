#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPANY="${1:?用法: run_one_company.sh 公司名 [唯一文章试跑数]}"
INPUT_PATH="${INPUT_PATH:?请设置 INPUT_PATH 为源 CSV/XLSX 或其目录}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/runs}"
CONFIG="${CONFIG:-$ROOT/configs/llm_endpoint.yaml}"
ARGS=(--input "$INPUT_PATH" --company "$COMPANY" --output-root "$OUTPUT_ROOT" --config "$CONFIG")
if [[ -n "${2:-}" ]]; then ARGS+=(--limit-articles "$2"); fi
python "$ROOT/run_pipeline.py" "${ARGS[@]}"
