# AXN1 checkpoint format

[العربية](ar/MODEL_FORMAT.md) | **English**

Axion checkpoints are a single file: a UTF-8 JSON header followed by a
256-byte-aligned binary blob. No protobuf, no flatbuffers, no external reader.

## File layout

```
offset 0        char[4]   "AXN1"
offset 4        u32 LE    version (1)
offset 8        u32 LE    header_json_bytes (H)
offset 12       char[H]   UTF-8 JSON header
offset 12+H     u64 LE    data_offset
offset data_offset ...    tensor blob
```

All tensor `offset` fields in the header are relative to `data_offset`.
`models/train_copy.py::export` pads the blob with zeros so every tensor and
every scale/zero-point array starts on a 64-byte boundary; the final blob is
padded to 256 bytes. Readers do not rely on alignment, only on the recorded
offsets.

## Header

```json
{
  "format": "AXN1",
  "name": "tiny_copy",
  "description": "...",
  "config": {
    "vocab": 34, "d_model": 96, "n_layers": 3, "n_heads": 4,
    "d_ff": 256, "max_seq": 32, "rms_eps": 1e-05
  },
  "tokens": {"n_tokens": 30, "sep": 30, "bos": 31, "eos": 32, "pad": 33,
             "vocab": 34},
  "meta": {"task": "copy/induction", "params": 342048, "steps": 4000,
           "batch": 128, "lr": 0.01, "seed": 1234,
           "acc_fp32": 1.0, "ppl_fp32": 1.0,
           "acc_int8_sim": 1.0, "ppl_int8_sim": 1.0,
           "eval_sequences": 1024, "eval_seed": 999001},
  "tensors": [ ... ]
}
```

Unknown keys are ignored by the loader. `rms_eps` is a float; the rest of the
config values are integers.

## Tensor records

```json
{"name": "blk.0.qkv.weight", "dtype": "f32", "shape": [288, 96],
 "offset": 123456, "nbytes": 110592}

{"name": "blk.0.qkv.weight.i8", "dtype": "i8", "shape": [288, 96],
 "offset": 234567, "nbytes": 27648,
 "scales_offset": 262144, "scales_nbytes": 1152,
 "zeros_offset": 263296, "zeros_nbytes": 1152}
```

- `shape` is `[rows, cols]`; 1-D vectors (RMSNorm weights) are stored as
  `[D]`. The C++ loader accepts either `[D]` or `[1, D]` for those tensors.
- `dtype` is `f32` or `i8`.
- `f32` data is little-endian IEEE binary32, row-major.
- `i8` data is one byte per weight in `[0,255]`, stored in an `int8_t`
  container. Readers must cast through `uint8_t`; values 128..255 look negative
  if read signed.
- `scales` are `rows` float32 values; `zeros` are `rows` int32 values, both
  little-endian and recorded with `scales_nbytes` / `zeros_nbytes`.
- A `.i8` tensor is optional. If absent, the loader quantizes the fp32 tensor
  with the same asymmetric per-output-channel scheme at load time.

## Tensor names

| name | shape | precision |
|---|---|---|
| `tok_emb` | `[vocab, d_model]` | f32 |
| `pos_emb` | `[max_seq, d_model]` | f32 |
| `blk.L.n1.weight` | `[d_model]` | f32 |
| `blk.L.qkv.weight` | `[3*d_model, d_model]` | f32 + `.i8` |
| `blk.L.proj.weight` | `[d_model, d_model]` | f32 + `.i8` |
| `blk.L.n2.weight` | `[d_model]` | f32 |
| `blk.L.gate.weight` | `[d_ff, d_model]` | f32 + `.i8` |
| `blk.L.up.weight` | `[d_ff, d_model]` | f32 + `.i8` |
| `blk.L.down.weight` | `[d_model, d_ff]` | f32 + `.i8` |
| `norm.weight` | `[d_model]` | f32 |
| `head.weight` | `[vocab, d_model]` | f32 + `.i8` |

All linear weights are `[out_features, in_features]`, matching PyTorch.

## Why both fp32 and int8 are stored

If only int8 were stored, running "fp32" would mean dequantizing the int8
weights, and any reported int8-vs-fp32 difference would only cover activation
quantization. Storing both makes the comparison exact: the fp32 path uses the
original trained weights, the int8 path uses quantized weights plus quantized
activations.

Cost: the file is 1.73 MB. The int8 copy adds 0.36 MB to the fp32 tensors,
which is acceptable for a test artifact.

## Validation

`tests/test_checkpoint.py` verifies the magic, version, header bound, every
tensor's in-file range, f32/i8 byte counts, scale/zero-point sizes, and the
shifted next-token labels in `eval_set.json`. The C++ loader additionally
validates config consistency and every layer's matrix dimensions.
