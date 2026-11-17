# Axion


> **Provenance:** historical commit timestamps in this repository are reconstructed. See [`PROVENANCE.md`](PROVENANCE.md); they are not proof of original development dates.

<p align="center"><img src="assets/brand/product.svg" alt="Axion" width="64" height="64"></p>

<p>
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599c?style=flat-square">
  <img alt="CUDA kernels" src="https://img.shields.io/badge/CUDA-hand--written-76b900?style=flat-square">
  <img alt="Runtime deps: none" src="https://img.shields.io/badge/RUNTIME_DEPS-0-4c1?style=flat-square">
  <img alt="License MIT" src="https://img.shields.io/badge/LICENSE-MIT-green?style=flat-square">
  <a href="https://github.com/Sifr-Dev/Axion/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Sifr-Dev/Axion/actions/workflows/ci.yml/badge.svg"></a>
</p>

**English** | [العربية](README.ar.md)

Axion is a C++20 transformer inference engine built to be read, run and
checked. It loads a self-describing checkpoint with no external dependencies,
executes a decoder-only transformer through one orchestration path, and
supplies two independent implementations of the arithmetic: scalar CPU
reference kernels and hand-written CUDA kernels. The same engine carries fp32,
fp16 and int8 weight paths, records every activation stage, and reports what
quantization did to the output.

The repository ships a 342,048-parameter model trained from scratch on a
copy/induction task. On 1,024 held-out sequences the committed checkpoint
reaches 100% exact-copy accuracy in fp32, fp16 and int8 on CPU and CUDA. The
measured numbers in this README come from the machine named below, and the
commands that produced them are in the text.

## What it is

- A complete, auditable forward pass: embedding, RMSNorm, a fused QKV
  projection, causal attention, projection, SwiGLU, residual adds and an output
  head.
- A checkpoint loader for AXN1, a single-file format with a JSON header and a
  binary blob. The committed checkpoint stores each linear weight twice, as
  fp32 and as asymmetric per-output-channel int8, so int8 and fp32 are a real
  comparison rather than a dequantization of one copy.
- A CPU reference path: scalar, single-threaded, deterministic, no BLAS and no
  OpenMP.
- A CUDA path: plain CUDA C++, one warp per output element for linear layers,
  block reductions for norms and quantization, and separate append and
  attention kernels for the KV cache.
- A measurement harness: per-layer int8-vs-fp32 error accounting, held-out
  exact-copy accuracy, top-1 agreement, perplexity, CPU/GPU logit parity, and
  latency with p50 and p90.

It is for systems engineers who want to inspect a transformer inference path
end to end, compare a scalar reference against hand-written GPU code, and see
the numerical cost of int8 and fp16 without a framework in the way.

## What it is not

- Not a language-model runtime. The model is a correctness harness with 342k
  parameters, a 32-token context and a 34-token vocabulary.
- Not a serving system. Batch size is 1, there is no continuous batching, no
  paged KV cache, no speculative decoding, no CUDA graphs, no streams and no
  multi-GPU path.
- Not a performance-optimized kernel library. The CPU path is scalar reference
  code, not BLAS, and the GPU path is written for clarity and parity, not for a
  large-model roofline.
- Not a training framework. `models/train_copy.py` trains one small model for
  one task and exports it.
- Not a checkpoint converter. AXN1 is the only input format; there is no
  HuggingFace or GGUF loader.
- Not published as a package. It is a public reference repository.

## Quick start

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXION_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/axion_run --model models/tiny_copy.axn --precision int8 \
  --prompt "31 23 3 19 12 3 5 22 30" --max-new 10
```

The last command prints:

```text
backend:    cpu
precision:  int8
prompt:     31 23 3 19 12 3 5 22 30
generated:  23 3 19 12 3 5 22
latency:    0.61 ms (11405.9 tok/s)
```

Token 31 is BOS, token 30 is SEP and token 32 is EOS. The prompt is a BOS, a
seven-token prefix and SEP. The model reproduces the seven prefix tokens and
stops before EOS. Latency varies with the host; the functional output does not.

## Build

CPU only, the path CI uses:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXION_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CUDA, needs `nvcc` on `PATH`:

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DAXION_CUDA=ON -DAXION_CUDA_ARCH=89
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

`AXION_CUDA=OFF` compiles a stub backend. `cuda_available()` returns false and
`cuda_unavailable_reason()` reports that the binary was built without CUDA.
The CMake build uses C++20, Ninja and the default Release flags (`-O3
-DNDEBUG`). The measurements below used CMake 4.5.1, Ninja 1.13.2, g++ 16.2.1
and CUDA 13.5.37.

## Run a checkpoint

```bash
./build/axion_run --model models/tiny_copy.axn --precision fp32 \
  --prompt "31 23 3 19 12 3 5 22 30" --max-new 10
```

`--precision` accepts `fp32`, `f16` and `int8`. `--backend cuda` uses the
hand-written CUDA path when the binary was built with `AXION_CUDA=ON` and a
device is visible:

```bash
./build-cuda/axion_run --model models/tiny_copy.axn --backend cuda \
  --precision int8 --prompt "31 23 3 19 12 3 5 22 30" --max-new 10
```

`--json` prints one JSON object instead of the human-readable block. The
checkpoint path is explicit; there is no global model registry.

## The model and the task

Every sequence is `[BOS] p1..pn [SEP] p1..pn [EOS]` with a random prefix of
length 4 to 10 drawn from 30 tokens. The loss is next-token cross-entropy on
the copy span only. A model that memorizes prefixes cannot pass the held-out
set; the held-out prefixes come from a separate RNG stream (`seed 999001`)
after training.

| | |
|---|---|
| parameters | 342,048 |
| layers / heads / d_model / d_ff | 3 / 4 / 96 / 256 |
| context | 32 |
| vocabulary | 34 (30 data tokens, SEP, BOS, EOS, PAD) |
| checkpoint | `models/tiny_copy.axn`, 1,733,120 bytes, 41 tensors |
| linear weight bytes | 1,340,160 fp32, 670,080 fp16, 359,120 int8 |
| training | `models/train_copy.py`, 4,000 steps, batch 128, seed 1234 |
| training time | 26 s to step 4,000 on an idle machine, 40 s under concurrent load; RTX 4060 Laptop, PyTorch 2.15.0+cu132 |

The checkpoint stores each linear matrix twice: fp32 and asymmetric int8 with
one scale and zero point per output channel. The fp32 path uses the trained
weights; the int8 path uses quantized weights plus per-row symmetric
activation quantization. Storing both is what makes the reported difference a
weight-and-activation quantization result.

Reproduce training from scratch:

```bash
uv venv .venv --python 3.12
uv pip install torch numpy pytest
mkdir -p /tmp/axion-train
.venv/bin/python models/train_copy.py --steps 4000 --batch 128 \
  --out /tmp/axion-train/tiny_copy.axn
```

The script writes the checkpoint and its own `eval_set.json` next to `--out`,
runs a held-out fp32 and int8 check, and prints both. Re-running training on
this machine reproduced 1.0000 exact-copy accuracy in fp32 and int8. The
resulting file is not byte-identical to the committed checkpoint; the accuracy
and the exported format match.

## Measured results

### Machine

| | |
|---|---|
| CPU | AMD Ryzen 7 7435HS, 8 cores / 16 threads |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, sm_89 |
| Driver / toolkit | 620.73.04 / CUDA 13.5.37 |
| OS / kernel | Arch Linux, 7.3.6-zen1-1-zen |
| Compiler | g++ 16.2.1, `-O3 -DNDEBUG`, C++20 |

CPU frequency scaling was not pinned (81% reported during the run) and GPU
clocks were not locked. The machine runs other work; p90 and the full method
are in [BENCHMARKS.md](BENCHMARKS.md).

### Quality, 1,024 held-out sequences

| precision | exact-copy | top-1 | ppl |
|---|---:|---:|---:|
| fp32 | 1.0000 | 1.0000 | 1.0000 |
| fp16 | 1.0000 | 1.0000 | 1.0000 |
| int8 | 1.0000 | 1.0000 | 1.0000 |

- int8-vs-fp32 top-1 agreement: **0.991943** over all 32,768 positions, with
  264 positions differing; **1.000000** over the 8,196 supervised positions.
- f16-vs-fp32 top-1 agreement: **0.999878**.
- On the first eval sequence (32 positions, 1,088 logits), int8 final-logit
  cosine is **0.999789**, relative L2 is 0.02054, and max absolute drift is
  **1.2517**. Absolute drift is reported but not gated.
- Worst per-layer activation cosine: **0.999509** (`blk.2.ffn_act`); worst
  relative L2: 0.03137 at the same stage.
- Largest max-absolute weight error: `head.weight`, 0.00565. Largest relative
  L2 weight error: `blk.0.down.weight`, 0.00698.
- Gates: int8 exact-copy within 0.01 of fp32, top-1 agreement at least 0.99,
  per-layer cosine at least 0.999, final-logit cosine at least 0.999. All pass.

The full 35-stage table and all 16 weight matrices are in
[`bench/quality.json`](bench/quality.json). The CUDA run in
[`bench/quality_gpu.json`](bench/quality_gpu.json) matches exact-copy, top-1,
perplexity and agreement; per-layer max-absolute values differ by at most
3.4e-5 and cosines by at most 1.3e-8.

### CPU latency

Prefill 16 tokens and decode 16 tokens, batch 1, median of 50 runs after 5
warmups:

| precision | prefill tok/s | decode tok/s | linear weight bytes |
|---|---:|---:|---:|
| fp32 | 6,306 | 6,032 | 1,340,160 |
| fp16 | 1,131 | 1,119 | 670,080 |
| int8 | 29,837 | 25,465 | 359,120 |

### GPU latency

Same workload, hand-written kernels on the RTX 4060 Laptop:

| precision | prefill tok/s | decode tok/s | linear weight bytes |
|---|---:|---:|---:|
| fp32 | 118,018 | 8,969 | 1,340,160 |
| fp16 | 120,731 | 9,192 | 670,080 |
| int8 | 101,129 | 7,335 | 359,120 |

GPU fp32 prefill is 18.7x the CPU fp32 rate. GPU fp32 decode is only 1.49x
because each token issues 42 kernel launches in fp32 and 57 in int8, and a
342k-parameter model cannot amortize them. GPU int8 is slower than GPU fp32
(0.86x prefill throughput, 0.82x decode throughput): the extra activation
quantization launches cost more than the arithmetic they save. CPU int8 decode
(0.039 ms/token) is faster than GPU int8 decode (0.136 ms/token) for the same
reason.

CPU fp16 is slower than CPU fp32 on purpose: the reference kernel converts each
half inside the inner loop instead of using a lookup table. These are
reference-code numbers, not an optimized BLAS baseline.

### CPU/GPU parity

`axion_parity` runs the same 12-token prompt through both backends and compares
every logit, then compares greedy generation:

| precision | max abs | rel L2 | cosine | tokens | tolerance | result |
|---|---:|---:|---:|---|---:|---|
| fp32 | 1.62e-5 | 4.74e-7 | 1.0000000 | match | 1e-3 | PASS |
| fp16 | 2.38e-5 | 4.20e-7 | 1.0000000 | match | 5e-2 | PASS |
| int8 | 3.81e-6 | 8.91e-8 | 1.0000000 | match | 5e-2 | PASS |

int8 parity is tighter than fp32 because integer accumulation is exact and
only the final float scaling differs. On a machine without a GPU, the tool
writes `status: not_verified` with the exact reason and exits 0. It never
invents a GPU number.

## Error accounting

`Engine::set_trace(true)` downloads every activation stage: `embed`, then per
layer `n1`, `qkv`, `attn`, `proj`, `resid1`, `n2`, `gate`, `up`, `ffn_act`,
`down`, `resid2`, and finally `final_norm`. `axion_quality` runs the same
sequence through an fp32 engine and an int8 engine and reports, per stage:

- `max_abs`: max `|ref - test|`
- `mean_abs`
- `rel_l2`: `||ref - test||2 / ||ref||2`
- `cosine`

It also reports top-1 agreement over every position and over supervised
positions, exact-copy accuracy, perplexity, final-logit drift, and per-matrix
weight quantization error with byte counts. The absolute error grows with depth
because the residual stream scale grows, so the gates use cosine and token
agreement; the absolute values stay in the report so a reader can judge them.

The int8 path quantizes weights asymmetrically per output channel and
activations symmetrically per row. The integer dot product is exact, so CPU and
GPU see the same accumulator bits; only the float scale differs. That is the
design reason int8 parity is tighter than fp32 parity.

## Tests

```bash
ctest --test-dir build --output-on-failure
ctest --test-dir build-cuda --output-on-failure
.venv/bin/python -m pytest -q tests/test_checkpoint.py
```

Real counts from this machine:

| target | checks | what it covers |
|---|---:|---|
| `kernels` | 258 | fp32/int8/fp16 linear, RMSNorm, activation quantization, softmax, SiLU/GELU, causal and incremental attention |
| `quant` | 31 | asymmetric int8 round trip, fp16 conversion, tensor helpers |
| `model` | 23 | AXN1 config, shapes, weights, matrix lookup |
| `e2e` | 52 | 256 held-out sequences in fp32/fp16/int8, greedy copy, EOS, traced per-layer agreement |
| `cuda` | 15 | CPU-vs-GPU logits and tokens for fp32/fp16/int8, skipped when no device is visible |

That is 379 C++ checks with CUDA and 364 without the `cuda` target. `pytest`
runs 3 tests: AXN1 container and tensor ranges, next-token label shifting, and a
5-step training smoke test that writes and reloads a checkpoint.

An AddressSanitizer + UndefinedBehaviorSanitizer build is configured with:

```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DAXION_CUDA=OFF \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

That build passed all four CPU targets under AddressSanitizer and
UndefinedBehaviorSanitizer with leak detection enabled. The `cuda` target is
not part of the sanitizer build.

## Layout

```text
assets/          Sifr v6 avatar mark, referenced by both READMEs
include/axion/   tensor, quant, model, CPU kernels, backend, engine APIs
src/             CPU kernels, AXN1 loader, engine, CPU backend
src/cuda/        hand-written kernels and CUDA backend (AXION_CUDA)
tools/           axion_run, axion_quality, axion_bench, axion_parity
models/          train_copy.py, tiny_copy.axn, eval_set.json
tests/           C++ CTest suite and pytest checkpoint/training tests
bench/           results.json, quality.json, quality_gpu.json, parity.json
docs/            DESIGN.md, MODEL_FORMAT.md
docs/ar/         Arabic editions of DESIGN.md and MODEL_FORMAT.md
```

## Limitations

- Single sequence, batch 1. No continuous batching, paged KV cache, CUDA
  graphs, streams or multi-GPU.
- CPU kernels are scalar and single-threaded reference code.
- GPU support is Ada (sm_89) first. Other architectures need
  `-DAXION_CUDA_ARCH` and are not tested here.
- The model is deliberately tiny. It checks the engine; it does not predict
  large-model throughput.
- int8 activation quantization is per-row symmetric. Per-group scales and
  outlier handling are not implemented.
- Absolute logit drift under int8 reaches 1.25 even though token agreement is
  99.19%. Downstream sampling would need its own calibration.
- The checkpoint format has no compression and no memory mapping. The loader
  reads the file into a byte buffer and copies tensors into owned vectors.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="assets/brand/lockup-horizontal-light.svg"><img src="assets/brand/lockup-horizontal-dark.svg" alt="Sifr" width="240"></picture><br><sub><a href="https://sifr.is-a.dev/p/axion/">Axion</a> · part of <a href="https://sifr.is-a.dev">Sifr</a></sub></p>

## License

MIT, Copyright (c) 2026 Mohamed Salahy
<salahy@tutanota.com>.
