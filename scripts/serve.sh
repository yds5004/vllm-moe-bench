#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server from a config file.
set -euo pipefail
source "$1"
ARGS=(serve "$MODEL" --served-model-name "$SERVED_NAME"
      --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL"
      --max-num-seqs "$MAX_NUM_SEQS" --port "${PORT:-8000}")
if [[ -n "${SPEC_CONFIG:-}" ]]; then ARGS+=(--speculative-config "$SPEC_CONFIG"); fi
# shellcheck disable=SC2086
exec vllm "${ARGS[@]}" $EXTRA_ARGS
