# vllm-moe-bench

Reproducible vLLM serving benchmarks for small-active-parameter MoE models (Qwen4-35B-A3B, MiniCPM5-15B-A2.5B) on a single GPU — throughput, latency, and cost per 1M tokens.

> **Status: methodology published, measurements pending.**
> This repository contains the benchmark design, scripts, and cost model. No measured numbers are included yet. Results will be added under `results/` with full environment metadata.

## Why this exists

Small-active-parameter Mixture-of-Experts (MoE) models activate only 2.5B–4B parameters per token, but **all expert weights must still fit in GPU memory**. That makes "can it run on one GPU, and what does it cost?" a different question from dense models. Vendor benchmarks rarely answer it with reproducible serving numbers.

## Models

| Model | Total / active params | License | Context | Weights to test |
|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | ~35B / ~3–4B | Apache-2.0 | 1,048,576 | official FP8 (`Qwen/Qwen4-35B-A3B-FP8`), 4-bit if available |
| `OpenBMB/MiniCPM5-15B-A2.5B` | 15B / ~2.5B | Apache-2.0 | 524,288 | BF16 (~30 GB), GPTQ 4-bit |

Model IDs and quantized variants must be verified on Hugging Face before each run; record the exact revision hash.

## Hardware matrix

| Tier | GPU | VRAM | Purpose |
|---|---|---|---|
| A | H100 80GB (SXM or PCIe) | 80 GB | Reference: both models at FP8/BF16 with long context |
| B | RTX 5090 | 32 GB | Prosumer: 4-bit weights only |
| C | A100 80GB | 80 GB | Previous-gen datacenter, no native FP8 compute |

## Scenarios

| ID | Input tokens | Output tokens | Represents |
|---|---|---|---|
| `chat` | 512 | 256 | Interactive chat |
| `rag` | 4,096 | 512 | Retrieval-augmented QA |
| `summarize` | 16,384 | 512 | Long-document summarization |
| `codegen` | 1,024 | 1,024 | Generation-heavy agent / code tasks |

Each scenario is swept over `--max-concurrency` = 1, 4, 16, 64 (plus 128 where memory allows).

## Metrics

From `vllm bench serve`: request throughput, output and total token throughput, TTFT, TPOT, ITL (mean / median / p99).
Derived: **cost per 1M output tokens** and **cost per 1M total tokens** (see `scripts/cost.py`).

```
cost_per_1M_tokens = gpu_price_per_hour / (tokens_per_second * 3600) * 1_000_000
```

## Quick start

```bash
# 1. Start the server (example: Qwen4 FP8 on a single 80 GB GPU)
bash scripts/serve.sh configs/qwen4-35b-a3b-fp8.env

# 2. Run the sweep against it
bash scripts/run_bench.sh configs/qwen4-35b-a3b-fp8.env

# 3. Compute cost per 1M tokens
python scripts/cost.py results/ --gpu-price 2.89
```

## Reproducibility rules

1. Pin the vLLM version (`vllm --version`), CUDA driver, and model revision in `results/<run>/env.json`.
2. Restart the server (or change `--seed`) between runs so prefix caching does not inflate throughput.
3. Run each configuration 3 times; report the median and keep raw JSON.
4. Disable multimodal encoders for text-only runs (`--limit-mm-per-prompt`) and record it.
5. Report speculative decoding (MTP) on and off separately; it can help single-stream latency and hurt multi-stream throughput.
6. Record the GPU hourly price and its source and date; cloud prices change weekly.

## Repository layout

```
configs/   model + server settings per run (.env)
scripts/   serve.sh, run_bench.sh, collect_env.sh, cost.py
results/   raw JSON per run (env.json + bench outputs)
docs/      methodology notes
```

## License

Apache-2.0 for code. Model weights follow their own licenses.

Korean write-up (한국어 해설): https://ncue.net
