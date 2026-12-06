# Methodology

## Questions
1. Which single GPU is the smallest that can serve each model at a useful context length?
2. How do throughput and latency scale with concurrency for chat, RAG, summarization, and code workloads?
3. What is the cost per 1M tokens at each operating point, and how does it compare with hosted API pricing?
4. When does speculative decoding (MTP) help, and when does it hurt?

## Memory pre-check (before renting a GPU)
- Weights must fit entirely: MoE saves compute, not weight memory.
- Reported data points: Qwen4-35B-A3B FP8 used 18.62 GiB per GPU at tensor-parallel 2 (~37 GiB total); MiniCPM5-15B-A2.5B BF16 weights are ~30 GB.
- Leave at least 20–30% of VRAM for KV cache; otherwise concurrency collapses.

## Fairness rules
- Same vLLM version for all runs in a comparison table.
- Random dataset with fixed seeds per repeat; restart server between configurations.
- Thinking/reasoning mode disabled for throughput runs; reasoning runs reported separately.
