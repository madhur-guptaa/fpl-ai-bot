#!/bin/bash
# Gate 3 runs with local MLX models, one model at a time. Sample sizes were fixed before any result was seen.
# Finished answers are skipped, so an interrupted run can simply be started again.
#   research/llm/run_local.sh mlx-community/Qwen3.5-4B-MLX-4bit mlx-community/Qwen3.5-9B-4bit
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=8091
SERVER=
INCOMPLETE=
trap '[ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null || true' EXIT

for MODEL in "$@"; do
  .venv/bin/mlx_lm.server --model "$MODEL" --port $PORT --chat-template-args '{"enable_thinking": false}' \
    --log-level ERROR > /dev/null 2>&1 &
  SERVER=$!
  for _ in $(seq 60); do curl -s -m 2 "http://127.0.0.1:$PORT/v1/models" > /dev/null && break; sleep 1; done
  export LLM_BASE_URL="http://127.0.0.1:$PORT/v1" LLM_MODEL="$MODEL"
  RUN=".venv/bin/python -m research.experiments.chooser run --workers 1"
  $RUN news no_news shuffled_news --seasons 2023-24 --per-kind 10 || INCOMPLETE=1
  $RUN number_only real_names reasoning --seasons 2023-24 --per-kind 5 || INCOMPLETE=1
  $RUN news no_news --seasons 2020-21 2021-22 2022-23 --per-kind 4 || INCOMPLETE=1
  kill "$SERVER"; wait "$SERVER" 2>/dev/null || true
  SERVER=
done
[ -z "$INCOMPLETE" ] || { echo "Some questions failed; run this again to ask only those."; exit 1; }
