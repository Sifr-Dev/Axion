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
تكون قيمة `parity.status` هي `not_verified` مع السبب الدقيق، ولا تُلفَّق أي أرقام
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
طولها من 4 إلى 10 مأخوذة من 30 رمز. الخسارة هي الانتروبيا المتقاطعة للرمز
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

```bash
uv venv .venv --python 3.12
uv pip install torch numpy pytest
.venv/bin/python models/train_copy.py --steps 4000 --batch 128
```

## الجودة (CPU، 1,024 تسلسلًا محتجزًا، 8,196 رمزًا موسومًا)

| الدقة | النسخ التام | top-1 | ppl |
|---|---|---|---|
| fp32 | 1.0000 | 1.0000 | 1.0000 |
| fp16 | 1.0000 | 1.0000 | 1.0000 |
| int8 | 1.0000 | 1.0000 | 1.0000 |

- توافق top-1 بين int8 وfp32: **0.991943** على كل المواضع، و**1.000000** على
  المواضع الخاضعة للإشراف.
- جيب تمام الزاوية بين logits النهائية لـ int8 وfp32: **0.999789**، وأقصى
  انحراف مطلق 1.2517.
- أسوأ جيب تمام لتنشيطات طبقة بين int8 وfp32: **0.999509** (`blk.2.ffn_act`)؛
  وأسوأ L2 نسبي: 0.0314.
- بوابات القبول: النسخ التام في int8 ضمن 0.01 من fp32، وتوافق top-1 أكبر من أو
  يساوي 0.99، وجيب تمام كل طبقة أكبر من أو يساوي 0.999، وجيب تمام logits أكبر
  من أو يساوي 0.999. وكلها تنجح.

الجدول الكامل لكل طبقة وخطأ تكميم كل مصفوفة أوزان موجودان في
[`bench/quality.json`](bench/quality.json) وملخّصان في [BENCHMARKS.md](BENCHMARKS.md).

## زمن استجابة CPU (خيط واحد، دفعة 1)

تعبئة مسبقة (prefill) 16 رمزًا / فك ترميز (decode) 16 رمزًا، وسيط 50 تشغيلًا
بعد 5 عمليات إحماء:

| الدقة | prefill (رمز/ث) | decode (رمز/ث) | بايتات الأوزان |
|---|---:|---:|---:|
| fp32 | 6,679 | 6,470 | 1,340,160 |
| fp16 | 1,158 | 1,151 | 670,080 |
| int8 | 31,488 | 28,209 | 359,120 |

## زمن استجابة GPU (RTX 4060 Laptop، أنوية مكتوبة يدويًا)

العمل نفسه، مع `-DAXION_CUDA=ON` وCUDA 13.5.37:

| الدقة | prefill (رمز/ث) | decode (رمز/ث) | بايتات الأوزان |
|---|---:|---:|---:|
| fp32 | 120,718 | 9,175 | 1,340,160 |
| fp16 | 122,662 | 9,465 | 670,080 |
| int8 | 102,562 | 7,518 | 359,120 |

تبلغ سرعة prefill على GPU نحو 18 ضعف سرعة fp32 على CPU؛ أما decode على GPU
فيساوي نحو 1.4 ضعف فقط لأن نموذجًا بـ 342 ألف معامل محدود بإطلاق النوى (نحو 15
نواة لكل رمز). كما أن int8 على GPU **أبطأ** من fp32 على GPU: فتكلفة نواة تكميم
التنشيطات الإضافية تتجاوز ما توفّره من حساب. بل إن decode بـ int8 على CPU
(0.035 ms/رمز) أسرع فعليًا من decode بـ int8 على GPU (0.133 ms/رمز). وهذه
أرقام كما قيست، دون تحسين أو تلطيف.

fp16 أبطأ على CPU عمدًا: فالنواة المرجعية تحوّل كل قيمة half داخل الحلقة
الداخلية بدلًا من استخدام جدول بحث. وint8 أسرع بنحو 4.4 ضعف من fp32 عند
decode. وهذه أرقام كود مرجعي لا خط أساس BLAS محسّن. التفاصيل والطريقة والقيود
في [BENCHMARKS.md](BENCHMARKS.md).

## الاختبارات

```bash
ctest --test-dir build --output-on-failure   # kernels, quant, model, e2e
python -m pytest -q tests/test_checkpoint.py # container + shifted-label checks
```

يتحقق `axion_tests kernels` من كل نواة CPU مقابل تنفيذات ساذجة مستقلة (بما في
ذلك الانتباه السببي التزايدي). ويشغّل `e2e` نقطة الحفظ الحقيقية على 256 تسلسلًا
محتجزًا، ويتحقق من النسخ التام وتوافق int8 والتوليد الجشع بما في ذلك انتقال
EOS وتوافق التتبع لكل طبقة. ويقارن `cuda` (عند البناء بـ CUDA فقط) logits
والرموز بين CPU وGPU.

## البنية

```text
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

## القيود

- تسلسل واحد ودفعة 1. لا توجد دفعات مستمرة ولا ذاكرة KV مُصفّحة ولا CUDA
  graphs ولا streams ولا تعدد GPUs.
- أنوية CPU عددية وأحادية الخيط، وهي كود مرجعي.
- دعم GPU يستهدف معمارية Ada (sm_89) أولًا؛ وتحتاج المعماريات الأخرى إلى
  `-DAXION_CUDA_ARCH`، والبناء لها غير مُختبر.
- النموذج صغير عمدًا. هو أداة تحقق من الصحة لا وقت تشغيل لنماذج لغوية كبيرة.
- تكميم تنشيطات int8 متماثل لكل صف؛ ولا تُنفّذ مقاييس لكل مجموعة ولا معالجة
  للقيم الشاذة.
- يبلغ الانحراف المطلق في logits تحت int8 نحو 1.25 رغم أن توافق الرموز 99.19%؛
  ويحتاج أي أخذ عينات لاحق إلى معايرة خاصة به.

## الترخيص

MIT. المؤلف: Mohamed Salahi
<264395179+mohamedsalahi@users.noreply.github.com>.

</div>
