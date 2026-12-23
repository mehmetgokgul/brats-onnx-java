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
    C --> S[Spring Boot<br/><i>POST /api/segment</i>]
    S --> V[/overlay PNG<br/>FLAIR + mask/]

    A -.-> T[(export/logits_torch.bin)]
    B -.-> O[(export/logits_onnx.bin)]
    T -.->|max abs diff 6.904602e-4<br/>0 of 57600 mask px differ| C
    O -.->|max abs diff 0.0| C

    style A fill:#2b2b2b,stroke:#888,color:#fff
    style D fill:#EE4C2C,stroke:#EE4C2C,color:#fff
    style V fill:#EE4C2C,stroke:#EE4C2C,color:#fff
```

Phase 1 is closed: the inference path is under test, the Dice measurement is done and the latency is
measured. Phase 2 wraps the verified path in a Spring Boot service: one prepared slice in, one overlay
PNG out. See [Running the service](#running-the-service).
Step-by-step status, measurements and reasoning: [`docs/progress.md`](docs/progress.md).

## See it work

| Comparison | Measured | Criterion |
|---|---|---|
| Java vs PyTorch, max abs logit difference | **6.904602e-4** | < 1e-3 |
| Java vs PyTorch, differing mask pixels | **0 of 57600** in each of WT, TC, ET | 0 |
| Java vs Python onnxruntime, max abs logit difference | **0.0** on this machine | < 1e-4 |
| Predicted pixels (WT / TC / ET) | **2117 / 401 / 397** | matches the Python measurement |
| Inference latency, median / p95 of 100 runs | **20.113 ms / 23.902 ms** | measured, not a target |

<img src="docs/mask.png" width="240" alt="Predicted mask on the reference slice">

240x240, WT red, TC green, ET blue, painted outer region first so the inner region wins where they
overlap. **Green is almost invisible, and that is correct** — TC is 401 px and ET is 397 px, so ET
covers nearly all of TC and is drawn on top of it.

The Java–Python figure is 0.0 here but is not asserted as equality: ONNX Runtime's CPU kernels pick
the summation order by instruction set and thread count, and float addition is not associative, so a
difference around 1e-5 is legitimate on other hardware.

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
Tests run: 34, Failures: 0, Errors: 0, Skipped: 0
```

GitHub Actions runs that exact command on a clean Ubuntu runner with Temurin JDK 25 on every push to
`main` and on every pull request against it — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml). The reference tensors and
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

The latency measurement is the same classpath with a different class:

```bash
java --enable-native-access=ALL-UNNAMED -cp "target/classes:target/deps/*" com.mehmetgokgul.Benchmark
```

## Running the service

```bash
./mvnw spring-boot:run
```

The model is loaded once at startup, and a missing model file stops the startup. In a second terminal,
from the repository root (in Windows PowerShell call `curl.exe` instead of `curl`):

```bash
curl http://localhost:8080/api/health
# ok

curl -F "slice=@export/input.bin" http://localhost:8080/api/segment -o overlay.png
```

`overlay.png` for the reference slice, FLAIR as grey with the predicted mask on top:

<img src="docs/overlay.png" width="240" alt="Predicted mask drawn over the FLAIR channel of the reference slice">

### With Docker

Needs only Docker, no JDK. From the repository root:

```bash
docker build -t brats-onnx-api .
docker run --rm -p 127.0.0.1:8080:8080 brats-onnx-api
```

The `curl` commands above work unchanged. The image build skips the tests; CI runs them.

### ONNX Runtime telemetry

The official ONNX Runtime packages have usage telemetry on by default
([Privacy.md](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/Privacy.md)).

- **Docker image:** turned off with `ORT_DISABLE_TELEMETRY=1`.
- **Linux and macOS (Apple Silicon) without Docker:** on, unless the same variable is set before the
  service starts: `ORT_DISABLE_TELEMETRY=1 ./mvnw spring-boot:run`.
- **Windows without Docker:** the variable has no effect on the DLL in the Maven package. That DLL hands
  its events to Windows (ETW), and the service does not turn this off.

### Input format

The `slice` part is a raw file with no header:

| Property | Value |
|---|---|
| Size | exactly 921600 bytes (230400 values of 4 bytes) |
| Type | float32, little-endian |
| Layout | NCHW `(1, 4, 240, 240)`, row by row |
| Channel order | FLAIR, T1, T1ce, T2 |
| Values | already cropped, zoomed and z-scored in Python |

The service does no preprocessing. `preprocess_slice` in
[`kaggle/01_prepare_slice.py`](kaggle/01_prepare_slice.py) crops all four channels to the FLAIR bounding
box plus 5 pixels, zooms them to 240x240 and then z-scores each channel. The overlay is therefore in the
cropped and zoomed frame, not in the coordinates of the original scan.

Only the size and the finiteness of the values are checked. A big-endian file or unnormalised values can
still get a 200 with a meaningless mask.

### Responses

| Status | When |
|---|---|
| 200 | `image/png`, 240x240 overlay |
| 400 | wrong file size, a NaN or infinite value, no part named `slice`, or a broken multipart body |
| 413 | file larger than 1 MB |
| 415 | the request is not `multipart/form-data` |
| 500 | inference failed; the reason goes to the server log, not to the client |

Errors are `application/problem+json`:

```json
{"detail":"Expected 921600 bytes but got 691200","status":400,"title":"Bad Request"}
```

The service is for local use: it has no authentication, HTTPS or rate limit. Started with Maven, it
listens on 127.0.0.1 only. Inside the container it listens on 0.0.0.0, and `-p 127.0.0.1:8080:8080` is
what keeps it local; `-p 8080:8080` would open it to the network.

### Out of scope, and why

- **Reading NIfTI.** The service takes one prepared slice, not a scan. Volumes would need a NIfTI reader
  and a way to choose the slice, and neither adds to what is verified here: that Java and PyTorch agree
  on the same tensor.
- **Preprocessing in Java.** Training used `scipy.ndimage.zoom` and NumPy. A Java version would be a
  second implementation that has to be proven equal to the first, or the model would see input it was
  not trained on.
- **Resizing the input.** A file of the wrong size gets a 400. The raw file carries no dimensions, and
  resizing belongs before the z-score, so doing it here would hide a mistake made earlier.
- **OpenCV.** The Java side only thresholds and draws a PNG, and `BufferedImage` and `ImageIO` from the
  JDK do that. OpenCV would be a second native library for no gain.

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

## What the model scores on the test set

Measured on all 4053 test slices with [`kaggle/03_measure_dice.py`](kaggle/03_measure_dice.py), from
the committed weights.

| Channel | all slices (n=4053) | tumour slices (n=1829) | that channel's own slices |
|---|---|---|---|
| WT | 0.9017 | **0.8374** | 0.8374 (n=1829) |
| TC | 0.9311 | 0.8507 | **0.8346** (n=1222) |
| ET | 0.9208 | 0.8273 | **0.8065** (n=1188) |

**The honest figures are WT 0.8374, TC 0.8346 and ET 0.8065** — each channel on the slices where that
channel's ground truth is non-empty. The all-slices column is inflated and the amount is countable
rather than arguable: 2224 of the 4053 slices contain no tumour at all, and on a tumour-free slice
this Dice is exactly 1.0 or exactly 0.0, so roughly 2123 slices hand out a free 1.0 each and about
101 cost a full point to a false-positive WT. Three columns are published instead of one because the
first is the one most papers and notebooks quote.

Every Dice figure on this page was measured in Python, not in Java; what the Java path is held to is
agreement with the PyTorch logits on the reference slice, and the test suite checks that separately.

**The training notebook reported 0.8980 / 0.9363 / 0.9290 for the first column and those numbers are
not reproducible with the committed `.pth`, because that file is not the checkpoint that produced
them.** That is a measured conclusion, not a guess. The ground-truth pixel totals, which no model
touches, reproduce the notebook's within sampling error (TC lands on the point estimate). The pooled
pixel-level Dice, which is blind to the per-slice averaging, also agrees within noise. But precision
is lower and recall higher in all three channels — six signs out of six — which makes the predicted
tumour area 1.8-3.2% larger than the notebook's in every channel. Identical input, identical
threshold and a different output leave only the weights. Two independent traces agree: the notebook
carries the same `execution_count` on two cells, which is impossible inside one kernel session, and
the weights file is nine months older than the export it feeds. `torch`/cuDNN and `numpy`/`scipy`
were eliminated first, each by measurement — pinning the training run's exact CUDA stack moved the
result by 6.9e-8, and pinning numpy 2.0.2 / scipy 1.15.3 reproduced the reference slice bit for bit.
Full working: [`docs/progress.md`](docs/progress.md).

## Latency

```
Model load: 396.163 ms (one cold measurement)
median 20.113 ms · p95 23.902 ms · min 13.522 ms · max 28.706 ms
```

AMD Ryzen 5 5600H, 6 cores / 12 logical processors, Windows 11, OpenJDK 25.0.5.1, onnxruntime 1.32.0
with its default thread counts left in place. 10 warm-up runs discarded, then 100 timed runs of
`infer` on one 240x240 slice, `System.nanoTime()`, p95 nearest-rank. One request at a time — this is
not throughput under load, and the figure means nothing without the machine next to it. JMH was not
used: the measurement is one call of tens of milliseconds, so warm-up plus a consumed result is
proportionate. `max` is 2.1x `min`, which is a laptop CPU with background work, and why the headline
is the median rather than the mean. The median itself moves by about 2 ms between runs on this same
machine — a second run put it at 17.8 ms — while the output does not move at all, both runs consuming
320650 positive logits.

Written in [`Benchmark.java`](src/main/java/com/mehmetgokgul/Benchmark.java) as a `main` rather than a
test: Surefire would run it on every build and in CI, where a shared runner's timings are noise, and a
benchmark has no pass or fail to report.

## Code

| Class | Job |
|---|---|
| `SegmentationModel` | owns the ORT session; `float[] infer(float[])`; `AutoCloseable`; asserts the output shape read from the result tensor |
| `Logits` | `toMask`, `maxDiff`, `countDifferentPixels` |
| `MaskWriter` | thresholded mask to RGB PNG; `paint` draws the mask onto a given image |
| `OverlayRenderer` | FLAIR plane as grey with the mask painted on top |
| `TumorChannel` | enum carrying each channel's output index, colour and paint order |
| `TensorLoader` | little-endian float32, from a `.bin` file or raw bytes, into `float[]`; rejects a partial float |
| `InferenceException` | unchecked wrapper so `OrtException` stops at the one class that owns the engine |
| `Main` | wiring and printing only |
| `Benchmark` | latency: model load on its own, then 10 warm-up + 100 timed `infer` runs |
| `api.BratsApiApplication` | Spring Boot entry point |
| `api.ModelConfig` | loads the model once as a singleton bean, closed on shutdown |
| `api.SegmentationController` | `POST /api/segment` and `GET /api/health`; rejects uploads of the wrong size or with NaN or infinite values |
| `api.SegmentationService` | input tensor to overlay PNG bytes: inference, threshold, render, encode; rejects logits that are not finite |
| `api.ApiExceptionHandler` | turns broken multipart bodies into a 400 and unexpected errors into a 500 without engine detail |

The ONNX export left the output dims dynamic (`[?, 3, ?, ?]`), so the shape is read from the result
tensor at runtime and compared against `(1, 3, 240, 240)` rather than assumed.

## What the tests actually prove

34 tests in seven classes. `SegmentationModelTest` loads the model once in `@BeforeAll`, runs
inference and compares against both references; `LogitsTest`, `MaskWriterTest`,
`OverlayRendererTest` and `TensorLoaderTest` use arrays small enough to work out by hand and never
touch the model. `SegmentationControllerTest` checks status codes and error bodies with a mocked
service. `SegmentationApiTest` sends the reference slice through the whole application and compares the
returned overlay, pixel by pixel, with the one drawn from the PyTorch logits.

The checks below were verified by breaking the code on purpose and watching it fail, because a test that has
only ever been green has not been shown to test anything:

| Mutation | Caught by |
|---|---|
| `logits[i] > 0` → `logits[i] < 0` | `toMaskMarksOnlyStrictlyPositiveLogits`, `predictedPixelCountsMatchThePythonMeasurement` |
| `setRGB(col, row, …)` → `setRGB(row, col, …)` | `writesEachChannelInItsOwnColourWithTheInnerRegionOnTop` |
| `TumorChannel` constants reordered, paint order read from `values()` | same test, on the overlapping pixel |
| tolerance against PyTorch set to 1e-9 | `javaLogitsMatchPyTorchWithinTheAcceptanceCriterion` |
| a reference `.bin` path pointed at a missing file | the `@BeforeAll` file check, with the absolute path |
| `OverlayRenderer`: `row*width+col` → `col*height+row` in the grey loop | `greyScaleIsExactOnA4x2Image` |
| `OverlayRenderer`: the `MaskWriter.paint` call removed | `maskedPixelGetsTheChannelColourAndOthersKeepTheirGrey`, `innerRegionWinsWhereChannelsOverlap` |
| `OverlayRenderer`: one channel dropped when packing the grey | `greyScaleIsExactOnA4x2Image` |
| the check for NaN and infinite input removed | `nanIsRejectedWithItsIndex`, `infinityIsRejectedWithItsIndex` |
| the check for non-finite logits removed | `finiteInputThatOverflowsInsideTheModelIsAServerError` |
| the exception message put into the 500 body | `engineDetailsStayOutOfTheErrorBody` |

The breaks for the other API tests are listed in [docs/progress.md](docs/progress.md).

Instruction coverage is 67.5% over all classes, and 92.3% without `Main` and `Benchmark`, which have no
tests. The build fails below 80%. That check leaves the two classes out; the JaCoCo report still shows
them. A run of a single test class covers too little to pass, so add `-Djacoco.haltOnFailure=false`:

```bash
./mvnw clean test -Dtest=LogitsTest -Djacoco.haltOnFailure=false
```

## Project structure

```
src/main/java/com/mehmetgokgul/
├── Main.java                      wiring and printing only
├── Benchmark.java                 latency: model load · 10 warm-up + 100 timed runs
├── SegmentationModel.java         ORT session · infer(float[]) · AutoCloseable
├── Logits.java                    toMask · maxDiff · countDifferentPixels
├── MaskWriter.java                thresholded mask to RGB PNG
├── OverlayRenderer.java           FLAIR as grey, mask painted on top
├── TumorChannel.java              output index · colour · paint order
├── TensorLoader.java              little-endian float32 file or bytes into float[]
├── InferenceException.java        unchecked wrapper for OrtException
└── api/                           BratsApiApplication · ModelConfig · SegmentationController · SegmentationService · ApiExceptionHandler
src/test/java/com/mehmetgokgul/    LogitsTest · MaskWriterTest · OverlayRendererTest · SegmentationModelTest · TensorLoaderTest
└── api/                           SegmentationControllerTest · SegmentationApiTest
kaggle/
├── 01_prepare_slice.py            reference slice + PyTorch logits (step 1)
├── 02_export_and_verify_onnx.py   ONNX export + verification (steps 2-3)
└── 03_measure_dice.py             Dice in three columns + three provenance diagnostics
export/                            unet.onnx · input.bin · logits_torch.bin · logits_onnx.bin · meta.json · dice.json
docs/progress.md                   step-by-step log: measurements, decisions, dead ends
Dockerfile · .dockerignore         two-stage image of the service: JDK 25 build, JRE 25 runtime
```

## Tech stack

| Layer | Choice |
|---|---|
| Architecture | U-Net with an ImageNet-pretrained EfficientNet-B0 encoder, [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0 |
| Training | PyTorch 2.8.0 |
| Export | ONNX opset 17, torch 2.11.0 on CPU, Python 3.13 |
| Inference | Java 25 + onnxruntime 1.32.0 — the same version as the Python side, so both run the same engine on the same graph |
| Build | Maven wrapper, `maven.compiler.release` 25, `-Xlint:all` passed from the build |
| Service | Spring Boot 4.2.1, Spring MVC |
| Container | Docker, two stages: `eclipse-temurin:25-jdk` to build, `eclipse-temurin:25-jre` to run |
| Tests | JUnit 6.1.3, maven-surefire-plugin 3.6.1, JaCoCo 0.8.14 |
| Output | `javax.imageio` PNG |

## Engineering notes worth reading

Six decisions and findings that shaped the project. Full measurements and the dead ends behind each
are in [`docs/progress.md`](docs/progress.md).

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
  equality had been written days earlier; it took a second machine to turn it into a number. The
  tolerance is now 1e-4: about 6.5x the measurement, 10x tighter than the acceptance criterion, and
  still far below the 4.67e-3 margin that keeps the masks identical.
- **The mask test needed an absolute number.** Comparing the Java mask to the PyTorch mask was a
  tautology: both sides ran through the same `toMask`, so inverting the threshold flipped them
  together, left 0 differing pixels and stayed green. The predicted pixel counts — measured on the
  Python side, not derived from this code — are what make that mutation fail. For the same reason the
  `MaskWriter` test uses a 4x2 mask rather than the real 240x240: on a square image a transposed
  `setRGB` produces a rotated picture without throwing, so only the eye would catch it.
- **A shallow copy quietly disabled early stopping in the training notebook.** `EarlyStopping` keeps
  its best weights as `model.state_dict().copy()`. `dict.copy()` is shallow: the dictionary is new,
  but the values are the same tensor objects, and the optimizer goes on updating them in place. So
  `best_weights` always equals the current weights and `restore_model` can only ever restore the last
  epoch — the class advertises "restore the best validation loss" and does nothing of the kind. It
  happened to cost nothing here, because the run finished all 20 epochs without triggering, so the
  last epoch is what was wanted anyway. It is in this list because the failure mode is invisible: no
  exception, no warning, and a plausible number at the end. `copy.deepcopy` or an explicit
  `{k: v.detach().clone() for ...}` is the fix. Found while reading the notebook to work out which
  checkpoint produced the reported Dice.

## Still open

- The checkpoint that produced the training notebook's reported Dice is gone, so those figures can
  never be tied back to a file. Retraining would produce a *third* checkpoint and fix nothing unless
  the notebook is hardened first — evaluate the checkpoint reloaded from disk rather than the model
  still in memory, and store the file's hash next to the metrics. Deliberately not done: nothing in
  the Java path depends on which checkpoint it is, and the figures published above are tied to the
  file that is committed.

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

The committed weights (`brats_unet_model_4channel.pth`, `export/unet.onnx`) and the images in
`docs/` (`mask.png`, `overlay.png`) were produced from that data and inherit the same non-commercial research restriction. The
architecture comes from
[segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (MIT) with
an ImageNet-pretrained EfficientNet-B0 encoder.

This is a learning and portfolio project. **It is not a medical device and must not be used for
diagnosis or any clinical decision.**

## License

The code in this repository (`src/`, `kaggle/`, `pom.xml`, `Dockerfile`) is MIT licensed — see [LICENSE](LICENSE).

The license does **not** cover the BraTS-derived tensors in `export/`, the trained weights, or the
images in `docs/` (`mask.png`, `overlay.png`); those stay under the BraTS terms described above.
