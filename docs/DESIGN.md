# Design

[العربية](ar/DESIGN.md) | **English**

Axion is a correctness-first inference engine. The rule is: one shared
orchestration path, two independent arithmetic implementations, and every
number in the docs traceable to a command.

```
             Model (AXN1: fp32 + int8 stored, fp16 derived)
                            |
                     Engine::forward
        embed -> [RMSNorm -> QKV -> attention -> proj
                  -> RMSNorm -> gate/up -> SiLU*up -> down] x L
                  -> RMSNorm -> head -> logits
                            |
             +--------------+--------------+
             |                             |
        CpuBackend                    CudaBackend
   scalar reference kernels      hand-written kernels
```

`Engine` owns no arithmetic. It only sequences calls to
`Backend::norm/linear/attention/silu/mul/add/embed` and records activations when
tracing is enabled. The `softmax` and `gelu` backend methods exist because the
kernel layer exposes them and the tests exercise them, but the decoder graph
uses SiLU and the attention kernel owns its own softmax. This division is what
makes CPU/GPU parity a meaningful test: both backends execute the same graph in
the same order.

The engine is decoder-only. `Engine::forward` appends `n` tokens to a per-layer
KV cache and returns logits for those `n` positions. `Engine::generate` calls it
once for the prompt and once per generated token, with greedy argmax selection
and an optional stop token.

## Tensor and weight layout

- Activations are row-major `[tokens, features]` float32.
- All linear weights are `[out_features, in_features]` (PyTorch convention),
  so `y[m,n] = sum_k x[m,k] * W[n,k]`.
- RMSNorm weights and the final norm weight are 1-D vectors of length
  `d_model`. AXN1 stores them as `[d_model]`; the loader also accepts `[1,
  d_model]`.
- Masked attention is causal: query at absolute position `p` attends to keys
  `0..p`. The KV cache stores `[max_seq, d_model]` per layer; prefill and
  incremental decode use the same kernel with `Tq` and `Tk`.

## Quantization

### Weights: int8, asymmetric, one scale per output channel

For each row `n` of `W`:

```
mn = min_k W[n,k]      mx = max_k W[n,k]
scale[n] = (mx - mn) / 255
zero[n]  = round(-mn / scale[n])        clamped to [0,255]
q[n,k]   = round(W[n,k] / scale[n] + zero[n])   in [0,255]
W[n,k]  ~= (q[n,k] - zero[n]) * scale[n]
```

`q` is stored as the bit pattern of an `int8_t` (i.e. values 128..255 appear
negative when read as signed), so the kernel reads it through `uint8_t`. This
is documented in `include/axion/quant.h` because it is a classic source of
silent bugs, and it is covered by the quantization test.

### Activations: int8, symmetric, one scale per row

```
amax = max_k |x[m,k]|
sx[m] = max(amax, 1e-8) / 127
xq[m,k] = round(x[m,k] / sx[m])         clamped to [-127,127]
rowsum[m] = sum_k xq[m,k]
```

### Integer linear

```
acc[m,n] = sum_k xq[m,k] * q[n,k]                 (int32)
y[m,n]   = (acc[m,n] - zero[n] * rowsum[m]) * scale[n] * sx[m]
```

The accumulation is integer, so CPU (scalar loop) and GPU (warp reduction)
produce bit-identical `acc`; only the final float scaling differs, and that is
a single multiply. This is why int8 CPU/GPU parity is expected to be far
tighter than fp32 parity, whose sum order genuinely differs.

### fp16

At load, weights are converted to IEEE binary16 bit patterns with
round-to-nearest-even conversion; accumulation is fp32. Activations stay fp32.
AXN1 does not store fp16; the fp16 matrix is derived from the fp32 weights.

## Error accounting

`Engine::set_trace(true)` downloads every activation stage:
`embed`, then for each layer `n1`, `qkv`, `attn`, `proj`, `resid1`, `n2`,
`gate`, `up`, `ffn_act`, `down`, `resid2`, then `final_norm`. The logits are
always returned by `forward` and are compared separately, not stored in the
trace. The trace is cleared at the start of every `forward` call, so a trace
describes exactly one sequence.

`axion_quality` runs the same sequence through an fp32 engine and an int8
engine and reports, per stage:

- `max_abs`: max |ref - test|
- `mean_abs`
- `rel_l2`: ||ref - test||2 / ||ref||2
- `cosine`

It also reports top-1 agreement over every position and over supervised
positions, exact-copy accuracy, perplexity, final-logit drift, and per-matrix
weight quantization error (`max_abs`, `rel_l2`, byte counts).

Absolute activation error grows with depth because the residual stream scale
grows; cosine and token agreement are the stable gates. `bench/quality.json`
keeps both so readers can judge for themselves.

## CPU kernels (ground truth)

Single-threaded, deterministic loop order, no OpenMP, no BLAS:

- `linear_f32/f16/int8`
- `rmsnorm`
- `quantize_rows_i8`
- `silu`, `gelu`
- `softmax_rows`
- `attention_causal` and `attention_causal_range` (KV-cache form)
- `residual_add`, `mul_inplace`

The tests compare each against independent naive code, not against itself.

## CUDA kernels

Plain CUDA C++, no libraries, in `src/cuda/kernels.cu`:

| op | mapping |
|---|---|
| int8/fp32/fp16 linear | one warp per output element; lane-strided K loop; warp shuffle reduction; int32 acc for int8 |
| RMSNorm | one block per row, two-pass block reduction, fp32 |
| SiLU/GELU/mul/add | grid-stride elementwise |
| softmax | one block per row, max then sum block reductions |
| activation quantize | one block per row, max-abs reduce then quantize + rowsum reduce |
| attention | separate K/V append kernel; one warp per (query, head); lane-parallel dot products, thread-0 softmax, lane-parallel V accumulation |
| embedding | one block per token, threads over d_model |

The append and attention kernels are separate launches so the K/V writes are
ordered before any query reads them. The attention kernel uses dynamic shared
memory sized to the key length for the score vector.

A single decode step issues 42 kernel launches per token in fp32: 13 per layer
(norm, QKV, append K/V, attention, projection, residual add, norm, gate, up,
SiLU, multiply, down, residual add), plus embedding, final norm and the head.
The int8 path adds one activation-quantization launch before each of the five
linear layers, for 57 launches per token. At 342k parameters this launch count,
not arithmetic, is what sets GPU decode latency.

`AXION_CUDA=OFF` compiles `backend_stub.cpp` instead and the factory throws a
descriptive error if a GPU is requested.

## What is deliberately not here

No tensor abstraction with strides, no autograd, no graph compiler, no fused
attention, no FlashAttention, no speculative decoding, no multi-stream overlap.
Each would make the CPU/GPU comparison harder to reason about. The engine is
small enough that the entire forward pass can be audited in one sitting.
