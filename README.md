# Axion

A small, self-contained systems ML inference engine: a C++20 transformer
runtime with a dependency-free checkpoint loader, scalar CPU reference kernels,
hand-written CUDA kernels, int8/fp16 quantization, per-layer numerical error
accounting, and benchmarks that state exactly what was and was not measured.

Axion ships a real 342,048-parameter transformer trained from scratch on a
deterministic copy/induction task. The committed checkpoint reaches **100%
exact-copy accuracy on 1,024 held-out sequences** in fp32, fp16 and int8, and
runs end-to-end through the same C++ engine on CPU (and on GPU when the CUDA
backend is available).

No BLAS, no cuBLAS, no PyTorch at run time. PyTorch is used only to train and
export the checkpoint.

## Status (honest)

| Path | Built | Executed | Evidence |
|---|---|---|---|
| CPU fp32 reference | yes | yes | CTest `e2e`; `axion_quality` |
| CPU fp16 weights | yes | yes | CTest `e2e`; `axion_quality` |
| CPU int8 weights + activations | yes | yes | CTest `e2e`; `axion_quality` |
| CUDA kernels + backend | yes, `-DAXION_CUDA=ON` | yes, RTX 4060 Laptop | `axion_parity`, CTest `cuda` |
| GPU benchmark | yes | yes | `axion_bench --backend cuda` |

GPU parity passed for fp32, fp16 and int8 (max abs logit difference 1.6e-5,
2.4e-5 and 3.8e-6; all generated tokens identical). `bench/results.json` and
`bench/parity.json` record the machine, toolkit and exact outcome. On a machine
without a GPU, `parity.status` is `not_verified` with the exact reason and no
GPU number is invented.

## Build

```bash
# CPU only (this is what CI uses)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXION_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

```bash
# Hand-written CUDA backend (requires nvcc on PATH; on Arch: source /etc/profile.d/cuda.sh)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DAXION_CUDA=ON -DAXION_CUDA_ARCH=89
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

`AXION_CUDA=OFF` compiles a stub backend: `cuda_available()` returns false and
`cuda_unavailable_reason()` explains that the binary was built without CUDA.

## Run

```bash
# Copy/induction: BOS prefix SEP -> reproduce prefix -> EOS
./build/axion_run --model models/tiny_copy.axn --precision int8 \
  --prompt "31 23 3 19 12 3 5 22 30" --max-new 10
# generated: 23 3 19 12 3 5 22
```

Other tools:

```bash
# held-out accuracy, top-1 agreement, per-layer int8-vs-fp32 error
./build/axion_quality --model models/tiny_copy.axn \
  --eval models/eval_set.json --out bench/quality.json

# latency (single sequence, batch 1, prefill 16, decode 16)
./build/axion_bench --model models/tiny_copy.axn --backend cpu \
  --out bench/results_cpu.json

# CPU-vs-GPU logits/token parity; safe on GPU-less machines
./build/axion_parity --model models/tiny_copy.axn --out bench/parity.json
```

## The model and the task

Task: every sequence is `[BOS] p1..pn [SEP] p1..pn [EOS]` with a random prefix
of length 4-10 drawn from 30 tokens. The loss is next-token cross-entropy on the
copy span only. Solvable only with an induction/copy circuit over attention;
held-out prefixes are generated from a disjoint RNG stream.

| | |
|---|---|
| parameters | 342,048 |
| layers / heads / d_model / d_ff | 3 / 4 / 96 / 256 |
| context | 32 |
| vocab | 34 (30 data + SEP, BOS, EOS, PAD) |
| checkpoint | `models/tiny_copy.axn`, 1.73 MB, 41 tensors |
| training | `models/train_copy.py`, 4,000 steps, batch 128, seed 1234 |
| training time | 24 s on the RTX 4060 Laptop (PyTorch, fp32) |

The checkpoint stores each linear weight twice: fp32 (reference) and int8
(asymmetric per-output-channel). That makes the int8-vs-fp32 comparison a real
weight-quantization comparison, not a dequantization of the int8 copy.

Reproduce from scratch:

```bash
uv venv .venv --python 3.12