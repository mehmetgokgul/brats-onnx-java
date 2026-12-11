# 🧠 BraTS U-Net (EfficientNet-B0) — ONNX + Java

**A brain-tumour segmentation model trained in PyTorch, exported to ONNX, and proven to produce the same output from Java — measured against the PyTorch reference before anything is built on top of it.**

[![Java](https://img.shields.io/badge/Java-25-ED8B00?logo=openjdk&logoColor=white)](https://openjdk.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32.0-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![JUnit](https://img.shields.io/badge/JUnit-6.1.3-25A162?logo=junit5&logoColor=white)](https://junit.org)
[![Maven](https://img.shields.io/badge/Maven-wrapper-C71A36?logo=apachemaven&logoColor=white)](https://maven.apache.org)
[![CI](https://github.com/mehmetgokgul/brats-onnx-java/actions/workflows/ci.yml/badge.svg)](https://github.com/mehmetgokgul/brats-onnx-java/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

---

## What this is

A U-Net with an EfficientNet-B0 encoder, trained on BraTS 2021, then taken out of the notebook and
run from Java with ONNX Runtime. The point of the project is the hand-off, not the model: a model
that scores well in a notebook has not been delivered until the runtime that will actually serve it
produces the same numbers.

So the Java path is held to a measured criterion against the PyTorch output on one fixed reference
slice, and nothing is built on top of it until that criterion is met from Java.

```mermaid
flowchart LR
    A[PyTorch U-Net<br/><i>EfficientNet-B0 encoder</i>] -->|torch.onnx.export · opset 17| B[export/unet.onnx]
    B --> C[Java · ONNX Runtime 1.32.0<br/><i>SegmentationModel.infer</i>]
    C --> D[/out/mask.png<br/>WT · TC · ET/]

    A -.-> T[(export/logits_torch.bin)]
    B -.-> O[(export/logits_onnx.bin)]
    T -.->|max abs diff 6.904602e-4<br/>0 of 57600 mask px differ| C
    O -.->|max abs diff 0.0| C

    style A fill:#2b2b2b,stroke:#888,color:#fff
    style D fill:#EE4C2C,stroke:#EE4C2C,color:#fff
```

The phase 1 inference path is done and under test; one extra Dice measurement is still outstanding
(see [Still open](#still-open)). Phase 2 wraps the verified path in a Spring Boot service.
Step-by-step status, measurements and reasoning: [`docs/progress.md`](docs/progress.md).

## See it work

| Comparison | Measured | Criterion |
|---|---|---|
| Java vs PyTorch, max abs logit difference | **6.904602e-4** | < 1e-3 |
| Java vs PyTorch, differing mask pixels | **0 of 57600** in each of WT, TC, ET | 0 |
| Java vs Python onnxruntime, max abs logit difference | **0.0** on this machine | < 1e-5 |
| Predicted pixels (WT / TC / ET) | **2117 / 401 / 397** | matches the Python measurement |

<img src="docs/mask.png" width="240" alt="Predicted mask on the reference slice">

240x240, WT red, TC green, ET blue, painted outer region first so the inner region wins where they
overlap. **Green is almost invisible, and that is correct** — TC is 401 px and ET is 397 px, so ET
covers nearly all of TC and is drawn on top of it.

The Java–Python figure is 0.0 here but is not asserted as equality: ONNX Runtime's CPU kernels pick
the summation order by instruction set and thread count, and float addition is not associative, so a
difference around 1e-6 is legitimate on other hardware.

```
Output shape: [1, 3, 240, 240]
Logits length: 172800
Max diff vs Python ONNX= 0.0
Max diff vs PyTorch= 6.904602E-4
WT differ= 0 / 57600
TC differ= 0 / 57600
ET differ= 0 / 57600
maskPng is written, the path: out/mask.png
```

## Running it

Requires JDK 25; the entry point uses the instance main launch protocol. Maven comes from the
wrapper, so there is nothing else to install. On Windows call it as `mvnw.cmd` instead of `./mvnw`.

```bash
./mvnw clean test
```

```
Tests run: 12, Failures: 0, Errors: 0, Skipped: 0
```

GitHub Actions runs that exact command on a clean Ubuntu runner with Temurin JDK 25 on every push to
`main` — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml). The reference tensors and
`unet.onnx` are committed, so CI needs no data setup and the badge above reflects a real run rather
than a hand-written count.

To run the program itself and write the PNG:

```bash
./mvnw compile dependency:copy-dependencies -DoutputDirectory=target/deps

# Run from the repository root: the paths in Main are relative to it.
# Windows: use ';' as the classpath separator instead of ':'.
java --enable-native-access=ALL-UNNAMED -cp "target/classes:target/deps/*" com.mehmetgokgul.Main
```

`--enable-native-access=ALL-UNNAMED` only silences the JDK 25 warning about ONNX Runtime's native
calls; the run works without it.

## Reference test slice

| Field | Value |
|---|---|
| Slice | `BraTS2021_00262_slice_54` (test split, `random.seed(42)`) |
| Input | `export/input.bin` — float32 little-endian, NCHW `(1, 4, 240, 240)`, channels FLAIR/T1/T1ce/T2 |
| PyTorch logits | `export/logits_torch.bin` — float32 little-endian, `(1, 3, 240, 240)`, channels WT/TC/ET |
| Python ONNX logits | `export/logits_onnx.bin` — same layout, second reference for the Java test |
| Ground-truth pixels | WT 2192, TC 398, ET 298 |
| PyTorch Dice on this slice | WT 0.968, TC 0.954, ET 0.806 |

The split was rebuilt exactly as in training — first 300 patients sorted, `random.seed(42)`, 70/15/15
— and verified by test slice count: 4053, identical to the original training run. 45 patients fall in
the test split and 16 are skipped by the loader for missing or corrupt files, so the effective test
set is 29 patients. The slice chosen is the one with the largest WT among slices where WT, TC and ET
are all non-empty. The input is cast float32 → float16 → float32, matching what the model saw during
training.

Generated by [`kaggle/01_prepare_slice.py`](kaggle/01_prepare_slice.py) with smp 0.5.0 on CPU.

## Code

| Class | Job |
|---|---|
| `SegmentationModel` | owns the ORT session; `float[] infer(float[])`; `AutoCloseable`; asserts the output shape read from the result tensor |
| `Logits` | `toMask`, `maxDiff`, `countDifferentPixels` |
| `MaskWriter` | thresholded mask to RGB PNG |
| `TumorChannel` | enum carrying each channel's output index, colour and paint order |
| `TensorLoader` | little-endian float32 `.bin` into `float[]` |
| `InferenceException` | unchecked wrapper so `OrtException` stops at the one class that owns the engine |
| `Main` | wiring and printing only |

The ONNX export left the output dims dynamic (`[?, 3, ?, ?]`), so the shape is read from the result
tensor at runtime and compared against `(1, 3, 240, 240)` rather than assumed.

## What the tests actually prove

12 tests in three classes. `SegmentationModelTest` loads the model once in `@BeforeAll`, runs
inference and compares against both references; `LogitsTest` and `MaskWriterTest` use arrays small
enough to work out by hand and never touch the model.

Each check was verified by breaking the code on purpose and watching it fail, because a test that has
only ever been green has not been shown to test anything:

| Mutation | Caught by |
|---|---|
| `logits[i] > 0` → `logits[i] < 0` | `toMaskMarksOnlyStrictlyPositiveLogits`, `predictedPixelCountsMatchThePythonMeasurement` |
| `setRGB(col, row, …)` → `setRGB(row, col, …)` | `writesEachChannelInItsOwnColourWithTheInnerRegionOnTop` |
| `TumorChannel` constants reordered, paint order read from `values()` | same test, on the overlapping pixel |
| tolerance against PyTorch set to 1e-9 | `javaLogitsMatchPyTorchWithinTheAcceptanceCriterion` |
| a reference `.bin` path pointed at a missing file | the `@BeforeAll` file check, with the absolute path |

## Project structure

```
src/main/java/com/mehmetgokgul/
├── Main.java                      wiring and printing only
├── SegmentationModel.java         ORT session · infer(float[]) · AutoCloseable
├── Logits.java                    toMask · maxDiff · countDifferentPixels
├── MaskWriter.java                thresholded mask to RGB PNG
├── TumorChannel.java              output index · colour · paint order
├── TensorLoader.java              little-endian float32 .bin into float[]
└── InferenceException.java        unchecked wrapper for OrtException
src/test/java/com/mehmetgokgul/    LogitsTest · MaskWriterTest · SegmentationModelTest
kaggle/
├── 01_prepare_slice.py            reference slice + PyTorch logits (step 1)
├── 02_export_and_verify_onnx.py   ONNX export + verification (steps 2-3)
└── 03_measure_dice.py             Dice in three columns, not run yet
export/                            unet.onnx · input.bin · logits_torch.bin · logits_onnx.bin · meta.json
docs/progress.md                   step-by-step log: measurements, decisions, dead ends
```

## Tech stack

| Layer | Choice |
|---|---|
| Architecture | U-Net with an ImageNet-pretrained EfficientNet-B0 encoder, [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0 |
| Training | PyTorch 2.8.0 |
| Export | ONNX opset 17, torch 2.11.0 on CPU, Python 3.13 |
| Inference | Java 25 + onnxruntime 1.32.0 — the same version as the Python side, so both run the same engine on the same graph |
| Build | Maven wrapper, `maven.compiler.release` 25, `-Xlint:all` passed from the build |
| Tests | JUnit 6.1.3, maven-surefire-plugin 3.6.1 |
| Output | `javax.imageio` PNG |

## Engineering notes worth reading

Five decisions that shaped the project. Full measurements and the dead ends behind each are in
[`docs/progress.md`](docs/progress.md).

- **The acceptance criterion is measured, not assumed.** The obvious `atol=1e-4` failed, and the
  failure turned out to be float32 accumulation noise rather than a conversion error: spread over 18%
  of all elements, median 3.9e-5, largest at a logit of -23 (3e-5 in relative terms), and still
  3.8e-4 with every onnxruntime graph optimisation disabled, because the two engines sum convolutions
  in a different order. The criterion was then set from the measurement — max abs difference < 1e-3
  **and** 0 differing mask pixels. The masks agree exactly because of margin, not luck: the logit
  closest to zero on this slice is 4.67e-3, about seven times the largest Java–PyTorch difference.
- **`logit > 0`, not `sigmoid(logit) > 0.5f`.** The same test mathematically, but the logit form
  avoids a rounding trap — a positive logit below about 1.2e-7 gives a sigmoid that rounds to exactly
  `0.5f` in float, so `> 0.5f` would mark it as background. Sigmoid is applied per channel rather
  than as a softmax: WT, TC and ET nest (ET ⊂ TC ⊂ WT), so this is multi-label segmentation and each
  channel gets its own yes or no.
- **Paint order is its own field, not the declaration order.** `TumorChannel` already wrote out each
  channel's output index per constant, which reads as a promise that the order of the constants does
  not matter — but `MaskWriter` iterated `values()`. Declaring ET first kept every index correct and
  painted WT over ET, turning the whole tumour red with nothing to catch it. The index is the channel
  order fixed by the export and the paint order is the nesting; they coincide only by accident, so
  ordering by `index()` would have hidden the coupling rather than removed it.
- **CI's first run was a measurement, not a formality.** The tolerance against the Python
  onnxruntime run was 1e-5, set on the one machine the project had ever run on, where the difference
  is 0.0. The GitHub runner measures 1.5258789e-5 — exactly 2^-16, reproduced on two runners — and
  the suite went red on the first push. The note explaining why that figure could not be asserted as
  equality had been written weeks earlier; it took a second machine to turn it into a number. The
  tolerance is now 1e-4: about 6.5x the measurement, 10x tighter than the acceptance criterion, and
  still far below the 4.67e-3 margin that keeps the masks identical.
- **The mask test needed an absolute number.** Comparing the Java mask to the PyTorch mask was a
  tautology: both sides ran through the same `toMask`, so inverting the threshold flipped them
  together, left 0 differing pixels and stayed green. The predicted pixel counts — measured on the
  Python side, not derived from this code — are what make that mutation fail. For the same reason the
  `MaskWriter` test uses a 4x2 mask rather than the real 240x240: on a square image a transposed
  `setRGB` produces a rotated picture without throwing, so only the eye would catch it.

## Still open

- Dice re-measured in three columns — all slices (must reproduce the training run's 0.8980 / 0.9363 /
  0.9290), tumour-only slices, and per-channel on slices where that channel's ground truth is
  non-empty. The all-slices figures are inflated by empty slices scoring 1.
  [`kaggle/03_measure_dice.py`](kaggle/03_measure_dice.py) has been run twice on Kaggle and the three
  columns are recorded in [`docs/progress.md`](docs/progress.md), but they are **not** published here:
  the all-slices column does not reproduce the training run (+0.0037 / -0.0052 / -0.0082) and the
  reason is still open. Pinning the training run's exact torch, CUDA and cuDNN moved the result by
  1e-7, which ruled out the first explanation; numpy and scipy, which resize every slice and every
  mask, differ from the training environment and are the current suspects. No Dice figure in this
  README comes from that measurement.
- Latency, measured rather than guessed: model load time on its own, then 10 warm-up runs and 100
  timed runs of `infer`, reported as median and p95 next to the CPU model, the core count and the
  ONNX Runtime thread count. A latency figure without the machine beside it says nothing, and this
  one is single-request-at-a-time on one 240x240 slice, not throughput under load.
- Phase 2: the Spring Boot REST service around the verified path.
- Two known limitations are recorded in [`docs/progress.md`](docs/progress.md): `TensorLoader`
  silently drops a trailing partial float on a file whose size is not a multiple of 4, and the
  surefire `argLine` will need `@{argLine}` once JaCoCo is added for coverage.

## Data and model

The reference tensors in `export/` (`input.bin`, `input.npy`, `mask_gt.npy`) are derived from one
slice of the RSNA-ASNR-MICCAI BraTS 2021 dataset. That data is de-identified and published for
non-commercial research use, and its terms ask that the three papers below be cited in any work that
uses it:

- B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)",
  *IEEE Transactions on Medical Imaging* 34(10):1993–2024, 2015.
- S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation
  labels and radiomic features", *Nature Scientific Data* 4:170117, 2017.
- U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and
  Radiogenomic Classification", arXiv:2107.02314, 2021.

The committed weights (`brats_unet_model_4channel.pth`, `export/unet.onnx`) and the mask image in
`docs/` were produced from that data and inherit the same non-commercial research restriction. The
architecture comes from
[segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (MIT) with
an ImageNet-pretrained EfficientNet-B0 encoder.

This is a learning and portfolio project. **It is not a medical device and must not be used for
diagnosis or any clinical decision.**

## License

The code in this repository (`src/`, `kaggle/`, `pom.xml`) is MIT licensed — see [LICENSE](LICENSE).

The license does **not** cover the BraTS-derived tensors in `export/`, the trained weights, or the
mask image in `docs/`; those stay under the BraTS terms described above.
