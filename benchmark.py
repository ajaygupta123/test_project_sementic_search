#!/usr/bin/env python3
"""Benchmark script: compare all semantic similarity approaches.

Usage:
    python benchmark.py                  # Run all approaches
    python benchmark.py --skip-openai    # Skip OpenAI (avoids API costs)
    python benchmark.py --approach 1     # Run only approach 1 (FastText)
    python benchmark.py --approach 2     # Run only approach 2 (BERT/OpenAI)
    python benchmark.py --approach 3     # Run only approach 3 (Hybrid)
    python benchmark.py --approach 4     # Run only approach 4 (TF-IDF)
    python benchmark.py --approach 5     # Run only approach 5 (Ensemble)
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from similarity import APPROACHES

# Test cases
TEST_CASES = [
    {
        "name": "HIGH (same meaning)",
        "text_a": "How many customers do I have",
        "text_b": "My customer count",
        "target": ">0.50",
    },
    {
        "name": "LOW (different entity)",
        "text_a": "How many customers do I have",
        "text_b": "How many products do I have",
        "target": "<0.50",
    },
    {
        "name": "MISSPELLING",
        "text_a": "How many customers do I have",
        "text_b": "How many custmers do I hav",
        "target": "high",
    },
]


def run_benchmark(skip_openai: bool = False, approach_filter: str | None = None):
    print("=" * 90)
    print("SEMANTIC SIMILARITY BENCHMARK")
    print("=" * 90)
    print()

    # Filter approaches
    approaches = {}
    for name, func in APPROACHES.items():
        if approach_filter and not name.startswith(approach_filter):
            continue
        if skip_openai and name.startswith("2e") or skip_openai and name.startswith("2f"):
            continue
        approaches[name] = func

    if not approaches:
        print("No approaches matched the filter.")
        return

    # Latency measurement settings
    n_warmup = 3
    n_timed = 5

    # Print header
    col_width = 42
    score_width = 22
    latency_width = 10
    header = f"{'Approach':<{col_width}}"
    for tc in TEST_CASES:
        header += f" | {tc['name']:>{score_width}}"
    header += f" | {'Latency':>{latency_width}}"
    header += " | HIGH > LOW"
    print(header)
    print("-" * len(header))

    current_group = None
    results = {}
    latencies = {}

    for name, func in approaches.items():
        # Group separator
        group = name[0]
        if group != current_group:
            if current_group is not None:
                print("-" * len(header))
            current_group = group

        row = f"{name:<{col_width}}"
        scores = []

        for tc in TEST_CASES:
            try:
                start = time.time()
                score = func(tc["text_a"], tc["text_b"])
                elapsed = time.time() - start
                scores.append(score)
                row += f" | {score:>{score_width}.4f}"
            except Exception as e:
                scores.append(None)
                err = str(e)[:score_width]
                row += f" | {err:>{score_width}}"

        # Measure latency: warmup + timed runs on HIGH pair
        try:
            for _ in range(n_warmup):
                func(TEST_CASES[0]["text_a"], TEST_CASES[0]["text_b"])
            timings = []
            for _ in range(n_timed):
                t0 = time.time()
                func(TEST_CASES[0]["text_a"], TEST_CASES[0]["text_b"])
                timings.append((time.time() - t0) * 1000)
            avg_ms = sum(timings) / len(timings)
            latencies[name] = avg_ms
            row += f" | {avg_ms:>{latency_width - 2}.1f}ms"
        except Exception:
            latencies[name] = None
            row += f" | {'N/A':>{latency_width}}"

        # HIGH > LOW check
        if scores[0] is not None and scores[1] is not None:
            discriminates = scores[0] > scores[1]
            marker = "YES" if discriminates else "NO"
            row += f" | {marker:^11}"
        else:
            row += f" | {'N/A':^11}"

        print(row)
        results[name] = scores

    print("-" * len(header))
    print()

    # Summary
    print("DISCRIMINATION SUMMARY (HIGH score > LOW score):")
    for name, scores in results.items():
        if scores[0] is not None and scores[1] is not None:
            diff = scores[0] - scores[1]
            discriminates = "PASS" if diff > 0 else "FAIL"
            print(f"  {name}: {discriminates} (diff = {diff:+.4f})")
    print()
    print(f"Target: HIGH pair should score higher than LOW pair.")
    print(f"The absolute scores vary by approach - see table above.")

    # Latency summary
    valid_latencies = {k: v for k, v in latencies.items() if v is not None}
    if valid_latencies:
        print()
        print("=" * 70)
        print("LATENCY SUMMARY")
        print("=" * 70)
        fastest = min(valid_latencies.values())
        print(f"  {'Approach':<42} {'Avg (ms)':>10} {'QPS':>8} {'Relative':>10}")
        print(f"  {'-' * 42} {'-' * 10} {'-' * 8} {'-' * 10}")
        for name, avg_ms in valid_latencies.items():
            qps = 1000.0 / avg_ms if avg_ms > 0 else float("inf")
            relative = avg_ms / fastest if fastest > 0 else float("inf")
            print(f"  {name:<42} {avg_ms:>9.1f}ms {qps:>7.1f} {relative:>9.1f}x")
        print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark semantic similarity approaches")
    parser.add_argument("--skip-openai", action="store_true",
                        help="Skip OpenAI approaches (avoids API costs)")
    parser.add_argument("--approach", type=str, default=None,
                        help="Run only approach N (1-5)")
    args = parser.parse_args()

    run_benchmark(
        skip_openai=args.skip_openai,
        approach_filter=args.approach,
    )


if __name__ == "__main__":
    main()
