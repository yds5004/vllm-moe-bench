#!/usr/bin/env python3
"""Compute cost per 1M tokens from vllm bench serve result JSON files.

cost_per_1M = gpu_price_per_hour / (tokens_per_second * 3600) * 1e6
"""
import argparse
import json
import pathlib
import statistics
from collections import defaultdict


def cost_per_million(price_per_hour: float, tokens_per_second: float) -> float:
    if tokens_per_second <= 0:
        return float("nan")
    return price_per_hour / (tokens_per_second * 3600) * 1_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=pathlib.Path)
    ap.add_argument("--gpu-price", type=float, required=True, help="USD per GPU-hour")
    args = ap.parse_args()

    groups = defaultdict(list)
    for f in sorted(args.results.rglob("*_c*_r*.json")):
        data = json.loads(f.read_text())
        key = f.stem.rsplit("_r", 1)[0]  # e.g. chat_c16
        groups[key].append(data)

    print("| run | output tok/s (median) | total tok/s (median) | p99 TTFT ms | $/1M output | $/1M total |")
    print("|---|---|---|---|---|---|")
    for key, runs in sorted(groups.items()):
        out_tps = statistics.median(r.get("output_throughput", 0) for r in runs)
        tot_tps = statistics.median(r.get("total_token_throughput", 0) for r in runs)
        p99_ttft = statistics.median(r.get("p99_ttft_ms", float("nan")) for r in runs)
        print(f"| {key} | {out_tps:.1f} | {tot_tps:.1f} | {p99_ttft:.0f} | "
              f"{cost_per_million(args.gpu_price, out_tps):.3f} | "
              f"{cost_per_million(args.gpu_price, tot_tps):.3f} |")


if __name__ == "__main__":
    main()
