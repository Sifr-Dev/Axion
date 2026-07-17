#!/usr/bin/env python3
"""Merge per-backend benchmark JSON into the committed bench/results.json.

Usage:
  python bench/merge.py \
      --cpu bench/results_cpu.json \
      --cuda bench/results_cuda.json \
      --parity bench/parity.json \
      --toolkit "CUDA 13.5.37" \
      --out bench/results.json
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="bench/results_cpu.json")
    ap.add_argument("--cuda", default="bench/results_cuda.json")
    ap.add_argument("--parity", default="bench/parity.json")
    ap.add_argument("--toolkit", default="")
    ap.add_argument("--out", default="bench/results.json")
    a = ap.parse_args()

    cpu = json.load(open(a.cpu))
    cuda = json.load(open(a.cuda))
    parity = json.load(open(a.parity))

    results = list(cpu["results"])
    if parity.get("status") == "verified":
        results += cuda["results"]

    merged = {
        "schema": 1,
        "generated_at": cpu["generated_at"],
        "hardware": {
            "cpu": cpu["hardware"]["cpu"],
            "gpu": cuda["hardware"]["gpu"] if parity.get("status") == "verified" else "",
            "cuda_toolkit": a.toolkit if parity.get("status") == "verified" else "",
            "cuda_build": cuda["hardware"]["cuda_build"],
            "gpu_verified": parity.get("status") == "verified",
        },
        "model": cpu["model"],
        "model_params": cpu["model_params"],
        "workload": cpu["workload"],
        "method": cpu["method"],
        "parity": parity,
        "results": results,
        "limitations": sorted(set(cpu["limitations"] + [
            "GPU decode is launch-bound: each token issues 42 kernels in fp32 "
            "and 57 in int8, and this model is far too small to amortize them",
            "no fused kernels, CUDA graphs, streams or batching",
            "benchmarks measure this machine at this commit; they are not a "
            "comparison against other engines",
        ])),
    }
    with open(a.out, "w") as f:
        json.dump(merged, f, indent=2)
        f.write("\n")
    print(f"wrote {a.out}: {len(results)} rows, gpu_verified={merged['hardware']['gpu_verified']}")


if __name__ == "__main__":
    main()
