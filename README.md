# Axion

<p>
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599c?style=flat-square">
  <img alt="CUDA kernels" src="https://img.shields.io/badge/CUDA-hand--written-76b900?style=flat-square">
  <img alt="Runtime deps: none" src="https://img.shields.io/badge/RUNTIME_DEPS-0-4c1?style=flat-square">
  <img alt="License MIT" src="https://img.shields.io/badge/LICENSE-MIT-green?style=flat-square">
  <a href="https://github.com/Sifr-Dev/Axion/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Sifr-Dev/Axion/actions/workflows/ci.yml/badge.svg"></a>
</p>

**English** | [العربية](README.ar.md)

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

The model is deliberately tiny: it is a correctness harness, not an LLM runtime,
with batch size 1 and scalar single-thread CPU kernels.

## Status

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
uv pip install torch numpy pytest
.venv/bin/python models/train_copy.py --steps 4000 --batch 128
```

## Quality

| precision | exact-copy | top-1 | ppl |
|---|---|---|---|
| fp32 | 1.0000 | 1.0000 | 1.0000 |
| fp16 | 1.0000 | 1.0000 | 1.0000 |
| int8 | 1.0000 | 1.0000 | 1.0000 |

- int8-vs-fp32 top-1 agreement: **0.991943** over all positions, **1.000000**
  over supervised positions.
- final-logit cosine int8 vs fp32: **0.999789**, max absolute drift 1.2517.
- worst per-layer activation cosine int8 vs fp32: **0.999509**
  (`blk.2.ffn_act`); worst relative L2: 0.0314.
- gates: int8 exact-copy within 0.01 of fp32, top-1 agreement >= 0.99,
  per-layer cosine >= 0.999, logit cosine >= 0.999. All pass.

The full per-layer table and per-matrix weight error are in
[`bench/quality.json`](bench/quality.json) and summed up in
[BENCHMARKS.md](BENCHMARKS.md).

## CPU latency

Prefill 16 tokens / decode 16 tokens, median of 50 runs after 5 warmups:

| precision | prefill tok/s | decode tok/s | weight bytes |
|---|---:|---:|---:|
| fp32 | 6,679 | 6,470 | 1,340,160 |
| fp16 | 1,158 | 1,151 | 670,080 |
| int8 | 31,488 | 28,209 | 359,120 |

## GPU latency

Same workload, `-DAXION_CUDA=ON`, CUDA 13.5.37, on one machine (RTX 4060
Laptop, hand-written kernels):

| precision | prefill tok/s | decode tok/s | weight bytes |
|---|---:|---:|---:|
| fp32 | 120,718 | 9,175 | 1,340,160 |
| fp16 | 122,662 | 9,465 | 670,080 |
| int8 | 102,562 | 7,518 | 359,120 |

GPU prefill is ~18x the CPU fp32 rate; GPU decode is only ~1.4x because a
342k-parameter model is launch-bound (~15 kernels per token). GPU int8 is
*slower* than GPU fp32: the extra activation-quantization kernel costs more
than the arithmetic it saves. CPU int8 decode (0.035 ms/token) is actually
faster than GPU int8 decode (0.133 ms/token). These are reported as measured,
not smoothed over.

fp16 is slower on CPU on purpose: the reference kernel converts each half in
the inner loop instead of using a lookup table. int8 is ~4.4x faster than fp32
at decode. These are reference-code numbers, not an optimized BLAS baseline.
Details, method and limitations: [BENCHMARKS.md](BENCHMARKS.md).

## Tests

```bash
ctest --test-dir build --output-on-failure   # kernels, quant, model, e2e
python -m pytest -q tests/test_checkpoint.py # container + shifted-label checks
```

`axion_tests kernels` validates every CPU kernel against independent naive
implementations (including incremental causal attention). `e2e` runs the real
checkpoint over 256 held-out sequences, checks exact-copy + int8 agreement,
greedy generation including the EOS transition, and per-layer trace agreement.
`cuda` (only when built with CUDA) compares CPU and GPU logits and tokens.

## Layout

```
assets/          Negative mark referenced by both READMEs
include/axion/   tensor, quant, model, CPU kernels, backend, engine APIs
src/             CPU kernels, AXN1 loader, engine, CPU backend
src/cuda/        hand-written kernels + CUDA backend (AXION_CUDA)
tools/           axion_run, axion_quality, axion_bench, axion_parity
models/          train_copy.py, tiny_copy.axn, eval_set.json
tests/           C++ CTest suite + pytest checkpoint/training tests
bench/           results.json, quality.json, parity.json
docs/            DESIGN.md, MODEL_FORMAT.md
docs/ar/         Arabic editions of DESIGN.md and MODEL_FORMAT.md
```

## Limitations

- Single sequence, batch 1. No continuous batching, paged KV cache, CUDA
  graphs, streams or multi-GPU.
- CPU kernels are scalar and single-threaded reference code.
- GPU support is Ada (sm_89) first; other architectures need
  `-DAXION_CUDA_ARCH` and are not tested.
- The model is deliberately tiny. It is a correctness harness, not an LLM
  runtime.
- int8 activation quantization is per-row symmetric; per-group scales and
  outlier handling are not implemented.
- Absolute logit drift under int8 reaches 1.25 even though token agreement is
  99.19%; downstream sampling would need its own calibration.

## License

MIT. Author: Mohamed Salahy
<264395179+mohamedsalahi@users.noreply.github.com>.
