<div dir="rtl" align="right">

# Axion

[**English**](README.md) | **العربية**

<p align="center">
  <img src="assets/negative-mark.svg" width="64" height="64" alt="شعار Negative">
</p>

محرك استنتاج صغير ومكتفٍ بذاته لتعلّم الآلة على الأنظمة (systems ML): وقت
تشغيل لمحوّل (transformer) مكتوب بـ C++20، مع محمّل نقاط حفظ (checkpoint) بلا
تبعيات خارجية، وأنوية CPU مرجعية عددية، وأنوية CUDA مكتوبة يدويًا، وتكميم
int8/fp16، ومحاسبة الخطأ العددي لكل طبقة، وقياسات أداء تصرّح بدقة بما قيس وما
لم يُقس.

يوفّر Axion محوّلًا حقيقيًا بـ 342,048 معاملًا دُرّب من الصفر على مهمة
نسخ/استقراء حتمية. تبلغ نقطة الحفظ المضمّنة **دقة نسخ تام 100% على 1,024
تسلسلًا محتجزًا** بدقات fp32 وfp16 وint8، وتعمل من طرف إلى طرف عبر محرك C++
نفسه على CPU (وعلى GPU عند توفر خلفية CUDA).

لا BLAS ولا cuBLAS ولا PyTorch وقت التشغيل. يُستخدم PyTorch فقط لتدريب نقطة
الحفظ وتصديرها.

## الحالة (بصراحة)

| المسار | بُني | نُفّذ | الدليل |
|---|---|---|---|
| مرجع CPU بدقة fp32 | نعم | نعم | CTest `e2e`؛ `axion_quality` |
| أوزان CPU بدقة fp16 | نعم | نعم | CTest `e2e`؛ `axion_quality` |
| أوزان وتنشيطات CPU بدقة int8 | نعم | نعم | CTest `e2e`؛ `axion_quality` |
| أنوية وخلفية CUDA | نعم، `-DAXION_CUDA=ON` | نعم، RTX 4060 Laptop | `axion_parity`، CTest `cuda` |
| قياس أداء GPU | نعم | نعم | `axion_bench --backend cuda` |

نجح تكافؤ GPU في fp32 وfp16 وint8 (أقصى فرق مطلق في logits: 1.6e-5 و2.4e-5
و3.8e-6؛ وكل الرموز المولّدة متطابقة). ويسجّل `bench/results.json` و
`bench/parity.json` الجهاز ومجموعة الأدوات والنتيجة الدقيقة. على جهاز بلا GPU
تكون قيمة `parity.status` هي `not_verified` مع السبب الدقيق، ولا يُختلق أي رقم
لـ GPU.

## البناء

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

عند `AXION_CUDA=OFF` تُترجم خلفية بديلة (stub): تُرجع `cuda_available()` القيمة
false، وتوضّح `cuda_unavailable_reason()` أن الملف التنفيذي بُني دون CUDA.

## التشغيل

```bash
# Copy/induction: BOS prefix SEP -> reproduce prefix -> EOS
./build/axion_run --model models/tiny_copy.axn --precision int8 \
  --prompt "31 23 3 19 12 3 5 22 30" --max-new 10
# generated: 23 3 19 12 3 5 22
```

أدوات أخرى:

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

## النموذج والمهمة

المهمة: كل تسلسل بالشكل `[BOS] p1..pn [SEP] p1..pn [EOS]` مع بادئة عشوائية
طولها من 4 إلى 10 مأخوذة من 30 رمزًا. الخسارة هي الانتروبيا المتقاطعة للرمز
التالي على نطاق النسخ فقط. لا يمكن حل المهمة إلا بدائرة استقراء/نسخ
(induction/copy) عبر الانتباه؛ وتُولَّد البادئات المحتجزة من مسار RNG منفصل.

| | |
|---|---|
| المعاملات | 342,048 |
| الطبقات / الرؤوس / d_model / d_ff | 3 / 4 / 96 / 256 |
| السياق | 32 |
| المفردات | 34 (30 بيانات + SEP وBOS وEOS وPAD) |
| نقطة الحفظ | `models/tiny_copy.axn`، 1.73 MB، 41 موترًا |
| التدريب | `models/train_copy.py`، 4,000 خطوة، دفعة 128، البذرة 1234 |
| زمن التدريب | 24 ثانية على RTX 4060 Laptop (PyTorch، fp32) |

تخزّن نقطة الحفظ كل وزن خطي مرتين: fp32 (المرجع) وint8 (غير متماثل لكل قناة
إخراج). وهذا يجعل مقارنة int8 بـ fp32 مقارنة تكميم أوزان حقيقية، لا مجرد فك
تكميم لنسخة int8.

إعادة الإنتاج من الصفر:
