#!/usr/bin/env bash
# Write environment metadata for a run directory.
set -euo pipefail
OUT="$1"; mkdir -p "$OUT"
python - "$OUT" <<'PY'
import json, platform, subprocess, sys
def sh(cmd):
    try: return subprocess.check_output(cmd, shell=True, text=True).strip()
    except Exception as e: return f"unavailable: {e}"
env = {
    "vllm_version": sh("vllm --version"),
    "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
    "cuda": sh("nvcc --version | tail -n 1"),
    "python": platform.python_version(),
    "host": platform.node(),
}
json.dump(env, open(f"{sys.argv[1]}/env.json", "w"), indent=2)
print(json.dumps(env, indent=2))
PY
