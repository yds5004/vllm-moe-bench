#!/usr/bin/env bash
# Sweep scenarios x concurrency against a running vLLM server.
set -euo pipefail
source "$1"
RUN_ID="${SERVED_NAME}-$(date -u +%Y%m%dT%H%M%SZ)"
OUT="results/${RUN_ID}"
bash "$(dirname "$0")/collect_env.sh" "$OUT"

# id:input_len:output_len
SCENARIOS=("chat:512:256" "rag:4096:512" "summarize:16384:512" "codegen:1024:1024")
CONCURRENCY=(${CONCURRENCY:-1 4 16 64})
REPEATS=${REPEATS:-3}

for s in "${SCENARIOS[@]}"; do
  IFS=: read -r SID IN_LEN OUT_LEN <<< "$s"
  for c in "${CONCURRENCY[@]}"; do
    for r in $(seq 1 "$REPEATS"); do
      NUM_PROMPTS=$(( c * 8 > 32 ? c * 8 : 32 ))
      vllm bench serve \
        --backend vllm --model "$SERVED_NAME" --port "${PORT:-8000}" \
        --dataset-name random \
        --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$c" \
        --seed "$r" --percentile-metrics ttft,tpot,itl,e2el \
        --save-result --result-dir "$OUT" \
        --result-filename "${SID}_c${c}_r${r}.json"
    done
  done
done
echo "Results written to $OUT"
