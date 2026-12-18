#!/usr/bin/env bash
# Run DOMES-UI on AndroidWorld (BENCH=aw) or the long-horizon benchmark (BENCH=lh).
# Credentials come from the environment. Do not write keys into this file.
#
#   Set API_KEY and EXECUTOR_API_KEY in the environment only when required.
#   export MODEL_NAME=your-planner-model
#   export LLM_BASE_URL=https://your-openai-compatible-host/v1
#   export EXECUTOR_LLM_BASE_URL=http://127.0.0.1:8000/v1
#   export EXECUTOR_MODEL_NAME=your-grounding-model
#   BENCH=aw  bash scripts/run_eval.sh
#   BENCH=lh LH_ROOT=task_imitation/LH_v1 bash scripts/run_eval.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BENCH="${BENCH:-aw}"
AW_HOST="${AW_HOST:-http://127.0.0.1:6000}"
LLM_BASE_URL="${LLM_BASE_URL:-}"
MODEL_NAME="${MODEL_NAME:-}"
EXECUTOR_LLM_BASE_URL="${EXECUTOR_LLM_BASE_URL:-}"
EXECUTOR_MODEL_NAME="${EXECUTOR_MODEL_NAME:-}"
EXECUTOR_AGENT_CLASS="${EXECUTOR_AGENT_CLASS:-grounding}"
MAX_ROUND="${MAX_ROUND:-100}"
LOG_ROOT="${LOG_ROOT:-$ROOT/logs/domes_${BENCH}}"
LH_ROOT="${LH_ROOT:-$ROOT/task_imitation/LH_v1}"
VARIANT_IDS="${VARIANT_IDS:-1}"
TASKS="${TASKS:-}"

if [[ -z "$LLM_BASE_URL" || -z "$MODEL_NAME" ]]; then
  echo "Set LLM_BASE_URL and MODEL_NAME." >&2
  exit 1
fi
if [[ -z "$EXECUTOR_LLM_BASE_URL" || -z "$EXECUTOR_MODEL_NAME" ]]; then
  echo "Set EXECUTOR_LLM_BASE_URL and EXECUTOR_MODEL_NAME for the grounding model." >&2
  exit 1
fi

mkdir -p "$LOG_ROOT"
common=(
  --aw_host "$AW_HOST"
  --agent_type structured_memory_agent
  --model_name "$MODEL_NAME"
  --llm_base_url "$LLM_BASE_URL"
  --log_file_root "$LOG_ROOT"
  --max_round "$MAX_ROUND"
  --executor_llm_base_url "$EXECUTOR_LLM_BASE_URL"
  --executor_model_name "$EXECUTOR_MODEL_NAME"
  --executor_agent_class "$EXECUTOR_AGENT_CLASS"
  --planner_temperature 0.0
  --planner_max_tokens 2048
  --planner_history_n_images 3
)

if [[ -n "$TASKS" ]]; then
  read -r -a selected_tasks <<< "${TASKS//,/ }"
  common+=(--tasks "${selected_tasks[@]}")
fi

if [[ "$BENCH" == "aw" ]]; then
  python3 run_android_world.py "${common[@]}"
elif [[ "$BENCH" == "lh" ]]; then
  read -r -a variants <<< "${VARIANT_IDS//,/ }"
  python3 run_long_horizon.py "${common[@]}" \
    --rollout_mode \
    --task_folder_root "$LH_ROOT" \
    --variant_ids "${variants[@]}"
else
  echo "BENCH must be aw or lh (got $BENCH)." >&2
  exit 1
fi
