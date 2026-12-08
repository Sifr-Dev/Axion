# Benchmarks

The latency tables come from `tools/axion_bench.cpp`; the quality and
parity tables come from `tools/axion_quality.cpp` and
`tools/axion_parity.cpp`. Every value is written to JSON under `bench/` by
those tools. Nothing here is estimated, projected or copied from another
project.

## Environment

| | |
|---|---|
| CPU | AMD Ryzen 7 7435HS, 8 cores / 16 threads |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, sm_89 |
| Driver | 620.73.04 |
| CUDA toolkit | 13.5.37 (nvcc and cudart) |
| OS / kernel | Arch Linux, 7.3.6-zen1-1-zen |
| Compiler | g++ 16.2.1, `-O3 -DNDEBUG`, C++20 |
| CMake / Ninja | 4.5.1 / 1.13.2 |
| PyTorch (training only) | 2.15.0+cu132 |
| Date | 2025-08-26 |

CPU frequency scaling was **not** pinned. `lscpu` reported 81% scaling at the
time of the run. GPU clocks were not locked. The machine also runs other work,
so p90 is reported alongside p50 and absolute numbers move a few percent
between runs.

## Workload

- Model: `models/tiny_copy.axn`, 342,048 parameters, 3 layers, d_model 96,
  4 heads, d_ff 256, vocab 34, context 32.
- Batch size 1, single sequence.
- Prefill: 16 tokens in one `Engine::forward` call.
- Decode: 16 single-token `Engine::forward` calls with a live KV cache.
- Greedy argmax sampling between decode steps.
- 5 warmup iterations, 50 measured iterations.
- Report median (`p50`) and p90 wall-clock latency.

## Method

`std::chrono::steady_clock` brackets each `Engine::forward`. The measured
region includes activation uploads, every layer's kernels, the final logits
download (`cudaMemcpy` D2H or host copy), and `cudaDeviceSynchronize` for the
GPU backend. It excludes process startup, model load, tokenization and argmax
outside the forward call.

`tokens/s` for prefill is `prefill_tokens / p50`; for decode it is
`1 / decode_p50`. `weight_read_gb_s` is `weight_bytes / decode_p50`, a coarse
lower bound on traffic, **not** a bandwidth measurement: the model fits in
cache, so weights are not necessarily re-read from DRAM every step.
`weight_bytes` counts the five linear matrices per layer plus the head, which
is 335,040 parameters. Embedding and norm weights are not included.

A decode step issues 42 kernel launches in fp32 and 57 in int8. The count is
fixed by the graph, not by the token count: 13 launches per layer (norm, QKV,
append K/V, attention, projection, residual add, norm, gate, up, SiLU,
multiply, down, residual add), plus embedding, final norm and head. Each int8
linear adds one activation-quantization launch.

Commands, run from the repository root:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXION_CUDA=OFF
cmake --build build -j
./build/axion_bench --model models/tiny_copy.axn --backend cpu \
    --iters 50 --warmup 5 --out bench/results_cpu.json

cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DAXION_CUDA=ON -DAXION_CUDA_ARCH=89
cmake --build build-cuda -j
./build-cuda/axion_bench --model models/tiny_copy.axn --backend cuda \
    --iters 50 --warmup 5 --out bench/results_cuda.json

python3 bench/merge.py --cpu bench/results_cpu.json \
    --cuda bench/results_cuda.json --parity bench/parity.json \
    --toolkit "CUDA 13.5.37" --out bench/results.json
```

`bench/results_cpu.json` and `bench/results_cuda.json` are working files and
are ignored by git. `bench/results.json` is the committed merge.

## Latency

### CPU (single thread, scalar reference kernels)

| precision | prefill p50 (ms) | prefill p90 | prefill tok/s | decode p50 (ms) | decode p90 | decode tok/s | weight bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 2.537 | 2.623 | 6,306 | 0.166 | 0.180 | 6,032 | 1,340,160 |
| fp16 | 14.145 | 14.653 | 1,131 | 0.894 | 0.925 | 1,119 | 670,080 |
| int8 | 0.536 | 0.578 | 29,837 | 0.039 | 0.046 | 25,465 | 359,120 |

### GPU (hand-written kernels, RTX 4060 Laptop)

| precision | prefill p50 (ms) | prefill p90 | prefill tok/s | decode p50 (ms) | decode p90 | decode tok/s | weight bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 0.136 | 0.141 | 118,018 | 0.111 | 0.142 | 8,969 | 1,340,160 |
| fp16 | 0.133 | 0.137 | 120,731 | 0.109 | 0.119 | 9,192 | 670,080 |
| int8 | 0.158 | 0.170 | 101,129 | 0.136 | 0.169 | 7,335 | 359,120 |

Derived ratios:

- CPU int8 is **4.73x** faster than CPU fp32 at prefill and **4.22x** at
  decode.
- GPU fp32 prefill is **18.7x** the CPU fp32 rate. GPU fp32 decode is **1.49x**
  the CPU rate because each decode step is launch-bound.
- GPU int8 is slower than GPU fp32: 0.86x the prefill throughput and 0.82x the
  decode throughput. The int8 path adds 15 quantization launches per token,
  and at 342k parameters the per-launch cost is larger than the arithmetic it
  saves.
- CPU int8 decode (0.039 ms/token) is faster than GPU int8 decode
  (0.136 ms/token) for the same reason: the GPU is idle-bound on launches.
- CPU fp16 decode is 5.39x slower than CPU fp32 because `half_to_float` runs
  inside the inner loop. This is a property of the reference kernel, not of
  the hardware.

## CPU / GPU parity

`axion_parity` runs the same prompt through both backends and compares every
logit. The prompt is `31 4 7 1 9 2 30 4 7 1 9 2`, greedy generation is 8
tokens, and the comparison covers 12 positions times 34 logits.

| precision | max abs | rel L2 | cosine | tokens | tolerance | result |
|---|---:|---:|---:|---|---:|---|
| fp32 | 1.62e-5 | 4.74e-7 | 1.0000000 | match | 1e-3 | PASS |
| fp16 | 2.38e-5 | 4.20e-7 | 1.0000000 | match | 5e-2 | PASS |
| int8 | 3.81e-6 | 8.91e-8 | 1.0000000 | match | 5e-2 | PASS |

int8 parity is tighter than fp32 because integer accumulation is exact and
only the final float scaling differs. fp32 summation order genuinely differs
between a scalar loop and a warp reduction. Stored in
[`bench/parity.json`](bench/parity.json).

## Numerical quality

1,024 held-out sequences, 32 positions each, 8,196 supervised tokens:

| precision | exact-copy | top-1 | ppl |
|---|---:|---:|---:|
| fp32 | 1.0000 | 1.0000 | 1.0000 |
| fp16 | 1.0000 | 1.0000 | 1.0000 |
| int8 | 1.0000 | 1.0000 | 1.0000 |

- int8-vs-fp32 top-1 agreement is 0.991943 over all 32,768 positions (264
  positions differ) and 1.000000 over the 8,196 supervised positions.
- f16-vs-fp32 top-1 agreement is 0.999878.
- On the first eval sequence (32 positions, 1,088 logits), int8 final-logit
  cosine is 0.999789, relative L2 is 0.02054, and max absolute drift is 1.2517.
  Absolute drift is reported, not gated: the residual stream scale grows with
  depth, so cosine and token agreement are the stable measures.
- The worst per-layer activation cosine is 0.999509 (`blk.2.ffn_act`); the
  worst relative L2 is 0.03137 at the same stage. All 35 traced stages are in
  `bench/quality.json`.
- The largest max-absolute weight error is `head.weight` at 0.00565. The
  largest relative L2 weight error is `blk.0.down.weight` at 0.00698. All 16
  matrices are listed.

The CUDA run in `bench/quality_gpu.json` matches the CPU run on exact-copy,
top-1, perplexity and top-1 agreement. Per-layer max-absolute values differ by
at most 3.4e-5 and per-layer cosines by at most 1.3e-8, consistent with the
parity table.

## Reproducing the quality tables

```bash
./build/axion_quality --model models/tiny_copy.axn \
    --eval models/eval_set.json --out bench/quality.json
./build-cuda/axion_quality --model models/tiny_copy.axn \
    --eval models/eval_set.json --backend cuda --out bench/quality_gpu.json
./build-cuda/axion_parity --model models/tiny_copy.axn --out bench/parity.json
```

`axion_quality` exits 0 when the quality gates pass and 3 when they do not.
`axion_parity` exits 0 when parity passes or no GPU is present, and 3 on a
parity failure.

## Limitations

- Batch 1, one sequence. No continuous batching, paged KV cache, speculative
  decoding or multi-stream overlap.
- The model is tiny. Prefill throughput is launch-bound on GPU; these numbers
  do not predict throughput for a 7B model.
- CPU kernels are deliberately scalar and single-threaded reference code, not
  an optimized BLAS/MKL baseline.
- `weight_read_gb_s` is a lower bound, not a DRAM bandwidth measurement.
- No power, energy, thermal-throttling or clock-lock measurement.
- One machine, one run per backend. p90 is reported so the spread is visible.

