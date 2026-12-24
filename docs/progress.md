# Progress log

Back to the [README](../README.md). The project is finished at version 1.0.0. This log keeps the decisions, the
investigations and the mistakes that shaped it. Figures are in [measurements.md](measurements.md), the stack and
the scope in [engineering-notes.md](engineering-notes.md), and the test overview in [testing.md](testing.md).

It was built in two phases. Phase 1 exported the PyTorch model to ONNX and ran it from plain Java until it met
the acceptance criterion below. Phase 2 put a Spring Boot service around that verified code.

## Known limitations

Work deliberately left out. None of it blocks using the service locally.

- **The service does not check that input values are meaningful, only that they are finite.** A single 1e6 in
  the T1 channel or a file saved as big-endian still gets a 200 (the first with 31389 coloured pixels instead of
  2117, the second with an empty mask).
- **The service is for local use only.** It has no authentication, HTTPS or rate limit.
- **ONNX Runtime telemetry is not turned off on Windows.** `ORT_DISABLE_TELEMETRY` has no effect on the Windows
  DLL. The way there is `OrtEnvironment.setTelemetry(false)`, and the code does not call it. The DLL hands its
  events to Windows (ETW); whether Windows sends them on was not looked at.
- **Mockito prints a self-attach warning on JDK 25.** It is accepted for now.

## Decisions

- **Same ONNX Runtime version on both sides (1.32.0).** A difference between Java and Python then cannot come
  from the engine version.
- **The output shape is read from the result tensor and checked.** The exported graph has no fixed output
  dimensions, so `(1, 3, 240, 240)` is only known at runtime.
- **`logit > 0` instead of `sigmoid(logit) > 0.5f`.** They are the same test, but a positive logit below about
  1.2e-7 gives a sigmoid that rounds to exactly `0.5f` and would be marked as background.
- **A threshold per channel, not softmax.** The regions nest (ET ⊂ TC ⊂ WT), so a pixel can belong to all three.
  They are painted WT, TC, ET, so the inner region wins.
- **The session is a field, the tensors are local.** `OrtSession` holds native memory and serves many calls, so
  `SegmentationModel.close()` closes it. The tensors live for one call and are closed in `infer`. An early
  version opened the session in a try-with-resources in the constructor, which closed it before the first call.
- **`OrtException` stays inside `SegmentationModel`.** It is wrapped in the unchecked `InferenceException`, with
  the cause kept. The trade-off is that the compiler no longer warns a caller that inference can fail.
- **One model for all requests, no lock.** Spring creates it once at startup and closes it on shutdown. ONNX
  Runtime's [design page](https://onnxruntime.ai/docs/reference/high-level-design.html) allows several threads to
  call `Run()` on the same session.
- **The core classes do not know Spring.** The service code is in `com.mehmetgokgul.api`, and
  `SegmentationService` knows nothing about HTTP.
- **Missing test files fail the build, they do not skip the test.** A skipped test leaves the build green
  although nothing was verified.
- **Spring Boot went from 4.2.0 to 4.2.1** because 4.2.0 brings Tomcat 11.0.27, which is affected by
  CVE-2026-118028 (RewriteValve). The project does not use RewriteValve; this was a dependency update.

## Model and export

### Reference slice

- The test split was rebuilt as in training: first 300 patients (sorted), `random.seed(42)`, 70/15/15. Of the 45
  test patients the loader skips 16 because of missing or corrupt files, which leaves **29 patients**.
- The rebuilt split has **4053** slices, the same number as the training run.
- The reference slice is `BraTS2021_00262_slice_54`, the one with the largest WT among the slices where WT, TC
  and ET are all non-empty.
- Predicted pixels, counted from the PyTorch logits: WT 2117, TC 401, ET 397. Ground truth: WT 2192, TC 398,
  ET 298. ET is over-predicted, which fits its Dice of 0.806 on this slice.

### The acceptance criterion

**Max abs logit difference below 1e-3, and 0 differing mask pixels.**

- The first attempt, `atol=1e-4`, failed: the largest difference between ONNX and PyTorch was **6.9e-4**.
- The difference was spread over 18% of the elements (median 3.9e-5), was largest at a logit of -23, and was
  still 3.8e-4 with all graph optimisations off. That is float32 rounding, not a conversion error. The
  [30-slice check](#java-and-pytorch-on-30-slices) later found where most of it comes from.
- Java gives the same 6.9e-4 against PyTorch, and 0 differing pixels in each channel.
- The masks agree because of margin: the logit closest to zero is **4.67e-3**, about 7x the largest difference.

## Tests

### Weak tests found in review

A review after the first tests found no wrong results, but it found errors that the tests could not have caught:

- **The mask comparison could not fail.** Both masks went through `toMask`, so inverting the threshold flipped
  both and left 0 differing pixels. `LogitsTest` with hand-written values and a check on the absolute pixel
  counts (2117 / 401 / 397) now catch it.
- **Paint order depended on the order of the enum constants.** Declaring ET first kept every channel index
  correct and still painted WT over ET. `paintOrder` is now its own field.
- **A square image hides swapped rows and columns.** `MaskWriterTest` uses a 4x2 mask, where swapping them in
  `setRGB` throws an exception.

### Error responses

- **A single NaN used to get a 200.** `NaN > 0` is false, so the mask came out empty. With the NaN in T1 the
  picture was a normal-looking brain with no tumour. The controller now answers 400 and names the index.
- **Checking the input is not enough.** One value of 3e38 is finite but overflows inside the model, with the same
  result. The service therefore checks the logits too. That is a 500, because at that point the server cannot
  tell whether the input or the model is at fault.
- **Engine errors stay in the log.** The client gets a fixed sentence. Checked with an exception that carried the
  text `SECRET`: it appeared only in the log.

### Tests for the API

`SegmentationControllerTest` starts only the web layer with a mocked service. `SegmentationApiTest` starts the
whole application with the real model. Each break was made on its own in a throwaway copy:

| Break | Caught by |
|---|---|
| `health()` returns another text | `healthAnswersOk` |
| `IMAGE_PNG` → `IMAGE_JPEG` | `validSliceReturnsThePngFromTheService` |
| size check disabled | `sliceOfTheWrongSizeIsRejected`, `emptyFileIsRejected` |
| size check skips empty files | `emptyFileIsRejected` |
| `requireFinite(input)` removed | `nanIsRejectedWithItsIndex`, `infinityIsRejectedWithItsIndex` |
| `!Float.isFinite` → `Float.isNaN` | `infinityIsRejectedWithItsIndex` |
| only FLAIR checked for finite values | `nanIsRejectedWithItsIndex`, `infinityIsRejectedWithItsIndex` |
| `slice` made optional | `missingSlicePartIsRejected` |
| `consumes` removed | `requestThatIsNotMultipartIsUnsupported` |
| `spring.mvc.problemdetails.enabled=false` | all six 4xx tests |
| exception message put into the 500 body | `engineDetailsStayOutOfTheErrorBody`, `finiteInputThatOverflowsInsideTheModelIsAServerError` |
| service draws T1 instead of FLAIR | `overlayMatchesTheOneDrawnFromThePyTorchLogits` |
| `requireFinite(logits)` removed | `finiteInputThatOverflowsInsideTheModelIsAServerError` |

**What the overlay test does not prove:** the expected picture goes through the same `Logits.toMask` and
`OverlayRenderer.render` as the actual one, so a bug in either appears on both sides. Their own tests cover them
with hand-written values.

MockMvc calls Spring without Tomcat, so a 413 and a broken multipart body are not in these tests. Both were
checked with `curl` against the running service.

### Concurrent requests

- `ConcurrentRequestsTest` sends 40 requests from 8 threads that start together. Each picture must equal the one
  a single request gets.
- It uses a real port, because MockMvc runs the controller on the calling thread and leaves Tomcat's worker
  threads out.
- It uses four different slices: the reference slice and its three mirror images. With one slice, a request that
  got another request's data would still return the right picture.

The service was broken on purpose in copies. "Red" counts failed runs:

| Break | Red |
|---|---|
| input kept in a field of the service | 3 of 3 |
| PNG buffer shared between requests | 3 of 3 |
| logits kept in a field of the service | 5 of 10 |
| input kept in a field, test sends one slice only | 0 of 3 |
| service blocks after ten calls | 1 of 1 |

**A green run is not a proof.** The logits break leaves a short window and is missed about half the time. The
unbroken service was green in 5 of 5 runs. This is not a load test: it measures no speed and no capacity.

### Continuous integration

- **The first CI run failed.** The test against the Python ONNX logits allowed 1e-5, a limit set on the one
  laptop where the difference is 0.0. The GitHub runner measured **1.5258789e-5**.
- ONNX Runtime picks the summation order by CPU instruction set and thread count, so other hardware can give
  slightly different floats. The limit is now **1e-4**, about 6.5x above the runner's figure.
- The acceptance criterion did not change, and it passed on the runner. The 1e-4 check is there to catch Java
  mistakes such as a wrong channel or byte order, which move the logits far more.
- A second job builds the Docker image, starts it and sends it the reference slice.

## Docker

- Two stages: a JDK image builds the jar, a JRE image runs it. Not Alpine, because ONNX Runtime's Linux library
  needs glibc. The process does not run as root.
- The container listens on 0.0.0.0, because a published port cannot reach the container's own loopback.
  `-p 127.0.0.1:8080:8080` keeps it local on the host.
- Measured once on the development laptop: startup 1.7 s, 286 MiB of memory after one segmentation, 213 MB image
  content size (670 MB on disk).
- **Telemetry.** The first container logged `Failed to persist telemetry device ID`. ONNX Runtime's official
  builds have telemetry on by default, so the image sets `ORT_DISABLE_TELEMETRY=1`. Two containers were watched
  for about 12 seconds: the one without the variable opened connections to port 443, the one with it did not.
  What those connections carried was not checked.

## Measurements

### Java and PyTorch on 30 slices

**17 of 30 slices pass, 13 fail.** All 13 fail on the logit difference; no mask pixel differs on any slice. The
criterion and the slice list were not changed after seeing this.

- **Method.** 20 tumour and 10 tumour-free test slices, picked with seed 42 from the ground truth only, at most
  two per patient. PyTorch ran on Kaggle's CPU, Java on the laptop, and the files were checked with SHA-256.
- **Result.** The largest difference per slice is between 2.14e-4 and 7.58e-3. On three slices it is bigger than
  the logit closest to zero, so margin alone does not explain the equal masks there.

**Cause: rounding in ONNX Runtime's `GlobalAveragePool`.** Found with one-off Python scripts, not committed:

- Python onnxruntime gives the same maximum as Java on all 30 slices, so it is not the Java code.
- Against PyTorch in float64, PyTorch's float32 error is at most 9.9e-5 and ONNX Runtime's is up to 7.5e-3.
- The model has 16 of these layers, and each averages whole feature maps. With only those computed in float64,
  all 30 slices pass and the largest difference is 2.61e-4.
- Most of the error appears at the default optimisation level: up to 7.5e-3 on the 13 failing slices, against
  1.9e-3 at the levels below. Two slices would fail at any level.

**Limits.** 30 slices, one seed, one laptop CPU against one Kaggle CPU. The slices are not in the repository, so
CI does not repeat this. The model was not changed: pooling in float64 would mean a new model file, and every
reference and latency figure would have to be measured again.

### Dice in three columns

Measured with `kaggle/03_measure_dice.py` on a Tesla T4. The table is in
[measurements.md](measurements.md#dice-on-the-test-set). The figures to quote are **WT 0.8374, TC 0.8346, ET
0.8065**, each on the slices where that region exists. The training notebook reported 0.8980 / 0.9363 / 0.9290.
There are two separate questions here.

**Why the notebook's average is so much higher.** It covers all 4053 slices, and 2224 of them have no tumour.
On those a slice scores 1.0 if the prediction is empty and 0.0 if it is not, so about 2123 slices give WT a free
1.0. The committed weights give 0.9017 / 0.9311 / 0.9208 on the same average.

**Why those two sets still differ by 0.004 to 0.008.** The committed `.pth` is not the checkpoint that produced
the notebook's figures. Everything else was ruled out by measurement:

- **The data.** The ground-truth pixel totals fit the ones implied by the notebook's own report, inside its 95%
  confidence interval in all three channels. The slice count and the skipped patients are the same.
- **numpy and scipy.** With the training versions pinned, the reference slice came out bit-identical. This was
  checked on one slice.
- **torch and cuDNN.** A run on the training run's exact versions moved WT by 6.9e-8 and TC and ET not at all.
- **The metric and the threshold.** The Dice function was copied line by line, and the threshold is the same.

The pixel-level F1 is close to the notebook's, but the predicted area is larger in every channel:

| Channel | predicted / true area, committed weights | notebook | larger by |
|---|---|---|---|
| WT | 0.9847 | 0.9597 | 2.61% |
| TC | 0.9593 | 0.9297 | 3.19% |
| ET | 1.0650 | 1.0466 | 1.76% |

Same input and same threshold with a different output leaves the weights. The saved notebook also mixes output
from more than one session: two different cells carry `execution_count` 3. This is an inference, not a file
comparison, because the original checkpoint no longer exists.

### A bug in the training notebook

`EarlyStopping` keeps its best weights with `model.state_dict().copy()`. That is a shallow copy: the dictionary is
new, but the tensors are the same objects and training keeps changing them. `restore_model` can therefore only
restore the last epoch. It changed nothing here, because the run finished all 20 epochs without stopping early.

### Inference latency

Median **20.113 ms**, p95 **23.902 ms**, on one 240x240 slice, one request at a time. The machine and the other
figures are in [measurements.md](measurements.md#latency). How it was measured, in `Benchmark.java`:

- **A `main`, not a JUnit test.** A shared CI runner's timings are noise, and a benchmark has no pass or fail.
- **Model load is measured once and on its own** (396.163 ms). A second load in the same JVM is no longer cold.
- **10 warm-up runs, then 100 timed runs** with `System.nanoTime()`. The warm-up covers the JIT compiler and ONNX
  Runtime's first memory allocations. No file reading or PNG writing is timed.
- **Median and p95 instead of the mean**, because a few slow runs would pull the mean up. p95 is nearest-rank: the
  95th of the 100 sorted values.
- **The result of every run is used**, so the JVM cannot remove the call. JMH is the proper tool for this and was
  not used.
- **ONNX Runtime's default thread count was kept.**
