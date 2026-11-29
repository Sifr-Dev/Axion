# Benchmarks

Every number here was produced by `tools/axion_bench.cpp` on the machine below
and is stored verbatim (including p90) in [`bench/results.json`](bench/results.json).
Nothing is estimated, projected or copied from another project.

## Environment

| | |
|---|---|
| CPU | AMD Ryzen 7 7435HS, 8 cores / 16 threads |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, sm_89 |
| Driver | 620.70.06 |
| CUDA toolkit | 13.5.37 (nvcc + cudart) |
| OS / kernel | Arch Linux, 7.3.4-zen2-2-zen |
| Compiler | g++ 16.2.1, `-O3 -DNDEBUG`, C++20 |
| CMake / Ninja | 4.5.0 / build system used |
| Date | 2026-11-29 |

CPU frequency scaling was **not** pinned. `lscpu` reported 65% scaling at the
time of the run; absolute CPU numbers will move a few percent between runs.
GPU clocks were not locked.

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
download (`cudaMemcpy` D2H / host copy), and `cudaDeviceSynchronize` for the GPU
backend. It excludes process startup, model load, tokenization and argmax
outside the forward call.

`tokens/s` for prefill is `prefill_tokens / p50`; for decode it is
`1 / decode_p50`. `weight_read_gb_s` is `weight_bytes / decode_p50`, a coarse
lower bound on traffic, **not** a bandwidth measurement: the model fits in
cache, so weights are not necessarily re-read from DRAM every step.

Commands:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXION_CUDA=OFF
cmake --build build -j
./build/axion_bench --model models/tiny_copy.axn --backend cpu \
    --iters 50 --warmup 5 --out bench/results_cpu.json

cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DAXION_CUDA=ON -DAXION_CUDA_ARCH=89 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build-cuda -j
./build-cuda/axion_bench --model models/tiny_copy.axn --backend cuda \
    --iters 50 --warmup 5 --out bench/results_cuda.json

python bench/merge.py --toolkit "CUDA 13.5.37" --out bench/results.json
```

## Latency

### CPU (single thread, scalar reference kernels)

| precision | prefill p50 (ms) | prefill p90 | prefill tok/s | decode p50 (ms) | decode p90 | decode tok/s | weights (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 2.396 | 2.426 | 6,679 | 0.155 | 0.160 | 6,470 | 1,340,160 |
| fp16 | 13.814 | 14.184 | 1,158 | 0.869 | 0.886 | 1,151 | 670,080 |
| int8 | 0.508 | 0.546 | 31,488 | 0.035 | 0.040 | 28,209 | 359,120 |

### GPU (hand-written kernels, RTX 4060 Laptop)

| precision | prefill p50 (ms) | prefill p90 | prefill tok/s | decode p50 (ms) | decode p90 | decode tok/s | weights (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 0.133 | 0.137 | 120,718 | 0.109 | 0.116 | 9,175 | 1,340,160 |
| fp16 | 0.130 | 0.136 | 122,662 | 0.106 | 0.116 | 9,465 | 670,080 |
| int8 | 0.156 | 0.160 | 102,562 | 0.133 | 0.140 | 7,518 | 359,120 |

Derived ratios (from the p50s above):

- CPU int8 is **4.71x** faster than CPU fp32 at prefill and **4.36x** at decode.
- GPU fp32 prefill is **18.1x** faster than CPU fp32; GPU decode is **1.42x**
  faster because each decode step is launch-bound.
- GPU int8 is **slower** than GPU fp32 (0.85x prefill, 0.82x decode): the int8
  path adds an activation-quantization kernel, and at 342k parameters the
  per-launch overhead dominates the arithmetic saved.
- CPU int8 decode (0.035 ms/token) is **faster** than GPU int8 decode
  (0.133 ms/token) for the same reason. This is a real result, not a unit bug:
  the GPU is idle-bound on ~15 launches per token.

## CPU / GPU parity

`axion_parity` runs the same prompt through both backends and compares every
logit:

| precision | max abs | rel L2 | cosine | tokens | tolerance | result |
|---|---:|---:|---:|---|---:|---|
| fp32 | 1.62e-5 | 4.74e-7 | 1.0000000 | match | 1e-3 | PASS |
| fp16 | 2.38e-5 | 4.20e-7 | 1.0000000 | match | 5e-2 | PASS |
| int8 | 3.81e-6 | 8.91e-8 | 1.0000000 | match | 5e-2 | PASS |

int8 parity is tighter than fp32 because integer accumulation is exact and
only the final float scaling differs; fp32 summation order genuinely differs
between a scalar loop and a warp reduction. Stored in
[`bench/parity.json`](bench/parity.json).

## Numerical quality (CPU and GPU agree)

1,024 held-out sequences, 8,196 supervised tokens:

| precision | exact-copy | top-1 | ppl |
|---|---:|---:|---:|
| fp32 | 1.0000 | 1.0000 | 1.0000 |
| fp16 | 1.0000 | 1.0000 | 1.0000 |
| int8 | 1.0000 | 1.0000 | 1.0000 |

- int8-vs-fp32 top-1 agreement: 0.991943 over all 32,768 positions;
  1.000000 over supervised positions.
- int8-vs-fp32 final-logit cosine: 0.999789; max abs drift 1.2517
  (activation scale grows with depth; absolute drift is not a good gate).
- Worst per-layer activation cosine: 0.999509 (`blk.2.ffn_act`); worst
  relative L2: 0.03137.
- Largest per-matrix int8 weight error: `head.weight` max abs 0.00565,
  rel L2 0.00476. All 16 matrices are listed in `bench/quality.json`.

The GPU run (`bench/quality_gpu.json`) produced identical accuracy and
agreement to ten significant digits, as expected from the parity table.

## Limitations

- Batch 1, one sequence. No continuous batching, paged KV cache, speculative
  decoding or multi-stream overlap.
- Model is tiny. Prefill throughput is launch-bound on GPU; these numbers do
  not predict throughput for a 7B model.
- CPU kernels are deliberately scalar and single-threaded reference code, not
  an optimized BLAS/MKL baseline. The int8/CPU comparison is internal.
- `weight_read_gb_s` is a lower bound, not a DRAM bandwidth measurement.
- No power, energy, thermal-throttling or clock-lock measurement.
- fp16 CPU is slower than fp32 because `half_to_float` runs inside the inner
  loop; this is a transparency choice, not a hardware property.
- One machine, one run. Laptop CPU scaling and GPU boost clocks add noise;
  p90 is reported so the spread is visible.
