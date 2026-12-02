# صيغة نقطة الحفظ AXN1

[English](../MODEL_FORMAT.md) | **العربية**

نقاط حفظ Axion ملف واحد: ترويسة JSON بترميز UTF-8 تتبعها كتلة ثنائية محاذاة
إلى 256 بايت. لا protobuf ولا flatbuffers ولا قارئ خارجي.

## تخطيط الملف

```text
offset 0        char[4]   "AXN1"
offset 4        u32 LE    version (1)
offset 8        u32 LE    header_json_bytes (H)
offset 12       char[H]   UTF-8 JSON header
offset 12+H     u64 LE    data_offset
offset data_offset ...    tensor blob
```

كل حقول `offset` للموترات في الترويسة نسبية إلى `data_offset`. ويملأ
`models/train_copy.py::export` الكتلة بأصفار كي يبدأ كل موتر وكل مصفوفة
مقاييس/نقاط صفر على حدود 64 بايت؛ وتُحشى الكتلة النهائية إلى 256 بايت. ولا يعتمد
القراء على المحاذاة، بل على الإزاحات المسجّلة فقط.

## الترويسة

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

يتجاهل المحمّل المفاتيح غير المعروفة. `rms_eps` عدد عائم، وبقية قيم `config`
أعداد صحيحة.

## سجلات الموترات

```json
{"name": "blk.0.qkv.weight", "dtype": "f32", "shape": [288, 96],
 "offset": 123456, "nbytes": 110592}

{"name": "blk.0.qkv.weight.i8", "dtype": "i8", "shape": [288, 96],
 "offset": 234567, "nbytes": 27648,
 "scales_offset": 262144, "scales_nbytes": 1152,
 "zeros_offset": 263296, "zeros_nbytes": 1152}
```

- `shape` بالشكل `[rows, cols]`؛ وتُخزَّن المتجهات أحادية البعد (أوزان
  RMSNorm) بالشكل `[D]`. ويقبل محمّل C++ الشكلين `[D]` و`[1, D]` لهذه
  الموترات.
- `dtype` إما `f32` أو `i8`.
- بيانات `f32` هي IEEE binary32 قليلة النهاية (little-endian) وبترتيب الصفوف.
- بيانات `i8` بايت واحد لكل وزن في المدى `[0,255]`، مخزّنة في حاوية `int8_t`.
  يجب على القراء التحويل عبر `uint8_t`؛ فالقيم 128..255 تبدو سالبة إذا قُرئت
  كإشارة.
- `scales` عبارة عن `rows` قيمة float32؛ و`zeros` عبارة عن `rows` قيمة int32،
  وكلتاهما قليلة النهاية ومسجّلتان بـ `scales_nbytes` و`zeros_nbytes`.
- موتر `.i8` اختياري. وإذا غاب، كمّم المحمّل موتر fp32 بالطريقة غير المتماثلة
  نفسها لكل قناة إخراج عند التحميل.

## أسماء الموترات

| الاسم | الشكل | الدقة |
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

كل أوزان التحويل الخطي بالشكل `[out_features, in_features]`، مطابقة لـ
PyTorch.

## لماذا يُخزَّن كل من fp32 وint8

لو خُزّن int8 وحده، لكان تشغيل "fp32" يعني فك تكميم أوزان int8، ولغطّى أي فرق
مبلّغ عنه بين int8 وfp32 تكميم التنشيطات فقط. أما تخزين الاثنين فيجعل المقارنة
صادقة: مسار fp32 يستخدم الأوزان المدرّبة الأصلية، ومسار int8 يستخدم أوزانًا
مكمّمة مع تنشيطات مكمّمة.

الكلفة: الملف 1.73 MB. وتضيف نسخة int8 نحو 0.36 MB إلى موترات fp32، وهذا
مقبول لأثر اختباري.

## التحقق

يتحقق `tests/test_checkpoint.py` من السحر (magic) والإصدار وحد الترويسة ونطاق
كل موتر داخل الملف وعدد بايتات f32/i8 وأحجام المقاييس ونقاط الصفر، ومن
التسميات المُزاحة للرمز التالي في `eval_set.json`. ويضيف محمّل C++ التحقق من
اتساق الإعدادات وأبعاد مصفوفة كل طبقة.
