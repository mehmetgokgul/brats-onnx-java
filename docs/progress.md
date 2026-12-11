# Progress Log

## Where we are

- **Progress:** 11 of 12 phase-1 items (92%), 11 of 19 overall (58%). These count items, not effort:
  phase 2 is a whole Spring Boot service, and step 18 (Docker) is optional. Update the two counts
  whenever a row in the plan table flips to ✅.
- **Done:** steps 1–11 (reference slice, ONNX export, ONNX verification, Maven project with onnxruntime 1.32.0, Java `.bin` loader, model running from Java, sigmoid + threshold check against PyTorch, mask written as PNG, split into classes, JUnit 5 test, README).
- **Next:** the Dice measurement has been run twice and does not reproduce the training run's figures;
  the numbers, what has been ruled out and the two experiments left are under "Extra measurement"
  below. Nothing is published from it until that is settled. The latency measurement has not been
  written yet; its shape is fixed under "Decisions for later steps". The suite is 12 tests across
  `LogitsTest`, `MaskWriterTest` and `SegmentationModelTest`, green locally and in CI on JDK 25.

## Plan

Phase 1 — core (Java + ONNX Runtime, no Spring)

| #   | Step                                                                   | Status |
| --- | ---------------------------------------------------------------------- | ------ |
| 1   | Generate reference slice and PyTorch logits (Kaggle)                   | ✅      |
| 2   | Export `unet.onnx` (opset 17, `image` → `logits`)                      | ✅      |
| 3   | Verify onnxruntime vs PyTorch                                          | ✅      |
| 4   | Maven project + onnxruntime dependency                                 | ✅      |
| 5   | Read `.bin` into `float[]`                                             | ✅      |
| 6   | Run the model with `OrtSession`, check output shape from the tensor    | ✅      |
| 7   | Sigmoid + 0.5 threshold, max abs diff vs Python                        | ✅      |
| 8   | Write the 3-channel mask as PNG (WT red, TC green, ET blue)            | ✅      |
| 9   | Split into classes (`TensorLoader`, `SegmentationModel`, `MaskWriter`) | ✅      |
| 10  | JUnit 5 test (three checks, see below)                                 | ✅      |
| —   | Extra measurement: Dice on tumor-only slices vs all slices             |        |
| 11  | README                                                                 | ✅      |

Phase 2 — Spring Boot REST service (the core test is green, so this is next after the README): steps 12–17, Docker optional (18).

## Results so far

### Step 1 — reference slice
- Test split rebuilt exactly as in training: first 300 patients (sorted), `random.seed(42)`, 70/15/15.
- 45 test patients, **16 skipped** by the loader (missing/corrupt files) → effective test set **29 patients**.
- Test slice count **4053**, identical to the original training run → split verified.
- Selected slice: `BraTS2021_00262_slice_54` (largest WT among slices where WT, TC and ET are all non-empty).
  GT pixels: WT 2192, TC 398, ET 298. PyTorch Dice on this slice: WT 0.968, TC 0.954, ET 0.806.
- Input is cast float32 → float16 → float32, matching what the model saw in training.

### Steps 2–3 — ONNX
- smp 0.5.0 has no `set_swish`; export worked without the expected Swish workaround.
- The ONNX graph has no fixed output dims (`[?, 3, ?, ?]`); the real shape `(1, 3, 240, 240)` is only known at runtime.
- ONNX vs PyTorch: max abs logit diff **6.9e-4**, **0** mask pixels differ.
- `atol=1e-4` failed. Diagnosis: diff spread over 18% of elements (median 3.9e-5), largest at a logit of -23
  (relative 3e-5), still 3.8e-4 with all ORT graph optimizations off → float32 summation-order noise, not a bug.
- **Acceptance criterion:** max abs logit diff < 1e-3 **and** 0 mask pixels differ.

### Step 6 — running the model from Java
- `session.getInputNames()` / `getOutputNames()` return `[image]` / `[logits]`, matching the export.
- `OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), new long[]{1,4,240,240})` succeeds, so the
  element count (230400) agrees with the declared shape. `FloatBuffer.wrap` avoids copying the 900 KB input.
- `session.run(Map.of("image", tensor))` returns 1 output.
- `createTensor` enforces the element count exactly, so there is no silent truncation and no length
  check of its own is needed: 460800 elements give `OrtException: Shape [1,4,240,240], requires 230400
  elements but the buffer has 460800`, and 230399 fails the same way. Measured on onnxruntime 1.32.0.
- `OrtSession`, `OnnxTensor` and `OrtSession.Result` all hold native memory and must be closed;
  tensors inside a `Result` are closed with it, so the output tensor needs no separate `close()`.
- Java 25 prints a `java.lang.System::load has been called` restricted-method warning for the ORT
  native library. It is harmless; `--enable-native-access=ALL-UNNAMED` silences it.
- Runtime output shape is `[1, 3, 240, 240]`, asserted against `OUTPUT_SHAPE` with `Arrays.equals`;
  logits length 172800.
- **Java vs Python onnxruntime: max abs diff 0.0** on this machine. Same engine, version and graph,
  but that does not guarantee bit-exact results: ORT's CPU kernels pick the summation order by
  instruction set (AVX2 / AVX-512) and thread count, and float addition is not associative. The
  Python run was on Kaggle's CPU, so float noise around 1e-6 would also have been acceptable.
  The JUnit check must use a tight tolerance, not equality.
- `logitValues` is declared before the `try` and assigned inside it. No `= null` is needed: the
  `try` has no `catch`, so code after it is only reached when the body completed and assigned.
- `Arrays.equals` is right for comparing two shapes but wrong for a length guard — on `float[]` it
  compares contents, so a tiny real difference would have been reported as a length mismatch.
  `maxDiff` guards with `reference.length != actual.length` instead.

### Step 7 — sigmoid + threshold vs PyTorch
- Java vs PyTorch logits: max abs diff **6.904602e-4** (< 1e-3), the same figure as Python ONNX vs PyTorch.
- Masks: **0 differing pixels in each of WT, TC and ET** (counted per channel, out of 57600 each).
  Both acceptance criteria pass from Java.
- The mask uses `logit > 0` instead of `sigmoid(logit) > 0.5f`. They are the same test, and the logit
  form avoids a rounding trap: a positive logit below ~1.2e-7 gives a sigmoid that rounds to exactly
  `0.5f` in float, so `> 0.5f` would wrongly mark it as background. Checked on this slice: no logit
  falls in that range.
- Margin: the logit closest to 0 is **4.67e-3**, about 7x the largest Java–PyTorch diff (6.9e-4).
  That margin is why the masks agree exactly.
- Sigmoid is applied element-wise, per channel, not softmax: WT/TC/ET overlap (ET ⊂ TC ⊂ WT), so this is
  multi-label segmentation and each channel gets its own yes/no.
- Strict `>` matches the Python `to_mask`.
- All inputs (`input.bin`, both reference logit files) are loaded before the session opens, so a
  missing file fails before inference (a typo in the torch path was caught this way).

### Step 8 — mask as PNG
- `writeMaskPng` paints a 240x240 `TYPE_INT_RGB` image: channel loop outermost, so WT (red) is drawn
  first, then TC (green), then ET (blue). Later channels overwrite earlier ones, which is what the
  nesting ET ⊂ TC ⊂ WT calls for.
- `setRGB(x, y, rgb)` takes the column first, the NCHW index takes the row first. Orientation was
  verified against the data, not just by eye: WT spans columns 74–136 and rows 177–227, centroid
  (107, 203), and the red region in `out/mask.png` sits exactly there.
- `ImageIO.write` returns `false` instead of throwing when no encoder matches, and it fails silently
  if the parent directory is missing. The method creates the directory first and turns a `false`
  return into an `IOException`.
- Predicted pixels on this slice (PyTorch logits): WT 2117, TC 401, ET 397, against GT WT 2192,
  TC 398, ET 298. ET is over-predicted, consistent with its 0.806 Dice.
- **Green is nearly invisible in the PNG, and that is correct.** TC is 401 px and ET is 397 px, so ET
  covers almost all of TC and is drawn on top. Worth a note in the README so the image is not read
  as a missing channel.
- `out/` is gitignored. For the README a copy of the PNG goes under `docs/`.

### Step 9 — split into classes
- `Main` went from 146 lines doing four jobs to 46 lines that only wire the parts together.

  | Class | Job |
  |---|---|
  | `SegmentationModel` | owns the ORT session, `float[] infer(float[])`, `AutoCloseable`; asserts the output shape (the input element count is enforced by `OnnxTensor.createTensor`, not by this class) |
  | `Logits` | `toMask`, `maxDiff`, `countDifferentPixels`, public so the step 10 test can call them |
  | `MaskWriter` | mask to RGB PNG |
  | `TumorChannel` | enum WT/TC/ET carrying its output index and colour |
  | `TensorLoader` | unchanged |

- **Done one class at a time, running the program after each extraction.** Behaviour is unchanged:
  the eight console lines are identical and `out/mask.png` is byte-identical to the pre-refactor file
  (checked with `cmp` after every step). `javac -Xlint:all` is warning-free.
- **The channel index is written out per enum constant** (`WT(0, 0xFF0000)`) instead of being read from
  `ordinal()`. Reordering the declarations then cannot silently shift every index, which would have
  painted the PNG in the wrong colours and compared the wrong channels without any error.
- **240 now appears once**, as `SegmentationModel.IMAGE_SIZE`; `INPUT_SHAPE`, `OUTPUT_SHAPE` and the
  `imageWidth()` / `imageHeight()` / `pixelsPerChannel()` accessors all derive from it. The channel
  count in `OUTPUT_SHAPE` comes from `TumorChannel.values().length`, not a literal 3.
- **`outputShape()` returns `OUTPUT_SHAPE.clone()`.** `final` locks the reference, not the contents, so
  handing out the array itself would let a caller modify the constant.
- **Resource lifetime decides where a resource lives.** The session outlives a single call, so it is a
  field closed by `close()`; the input tensor and the result live for one call, so they stay in
  `infer`'s try-with-resources. Putting the session in that try would close it after the first
  `infer` — harmless in this one-shot program, a bug on the second request in phase 2.
- **`close()` narrows the throws clause** to `OrtException` instead of `AutoCloseable`'s `Exception`,
  so callers do not have to handle exceptions that cannot happen.
- **`close()` closes the session, not the environment.** `OrtEnvironment.getEnvironment()` returns one
  shared instance per JVM; closing it would break any other session.
- **Printing stayed in `Main`.** `SegmentationModel` will run inside a Spring service in phase 2, where
  writing to the server console on every request would be an unwanted side effect.
- **`OrtException` no longer leaves this class.** It is checked, so it was part of every signature
  above it: `Main` carried `throws OrtException` without using ONNX Runtime at all. A domain
  exception extending `RuntimeException` wraps it at the one boundary that owns the engine.
  `grep -rn OrtException src/` now hits only `SegmentationModel.java`. In phase 2 the Spring
  controller stays free of it too, and swapping the engine would not change a single caller.
- **The cause is always passed through.** Dropping it would leave "inference failed" with no ORT
  error code. Verified with a missing model path: `InferenceException: Could not load the ONNX
  model from ...` with `Caused by: ai.onnxruntime.OrtException: Error code - ORT_NO_SUCHFILE`.
- **Wrapping in the constructor must not use try-with-resources.** The first attempt did, and the
  empty block closed the session on exit, so `infer()` would have failed on a closed session —
  code that compiles and passes no check. The session outlives the call, so it is a field closed
  by `close()`; only `infer`'s tensors belong in try-with-resources.
- **`close()` wraps too**, so it declares no checked exception and the caller's try-with-resources
  has nothing to handle. In `infer`, the single `catch (OrtException)` covers both the body and the
  automatic `close()` of the two resources.
- **`InferenceException` carries a `serialVersionUID`.** `Throwable` is `Serializable`, so every
  exception class inherits that contract and javac's `[serial]` check. The class is never
  serialized; the field pins the id so `-Xlint:all` stays clean rather than being suppressed.
- **`-Xlint:all` moved into `pom.xml`.** It was a habit, run by hand, so the warning-free claim held
  only as long as the habit did; `maven-compiler-plugin` now passes it on every `./mvnw compile`.
  No `failOnWarning`: in phase 2 a warning in generated code must not be able to break the build.
- **The trade-off of unchecked:** the compiler no longer tells a caller this can fail. The class
  name and a javadoc line are the only warning. In phase 2 an `@ExceptionHandler` maps it to 500,
  logging the cause and returning a generic message so no engine detail reaches the client.
- **The build no longer assumes a Maven install.** `mvnw` / `mvnw.cmd` plus
  `.mvn/wrapper/maven-wrapper.properties` are committed; `distributionType=only-script` means no
  jar enters the repo. A clone needs a JDK and nothing else. `.gitattributes` normalises text files
  to LF (`.cmd` and `.bat` stay CRLF, which cmd.exe needs), so mixed endings stop showing up in diffs.

### Step 10 — the JUnit 5 test
- `junit-bom` 6.1.3 imported in `dependencyManagement`, then `junit-jupiter` in test scope with no
  version of its own. `junit-jupiter` is an aggregator: it pulls `-api`, `-engine`, `-params` and the
  `junit-platform-*` artifacts, whose versions have to agree, and the BOM pins one set.
- `maven-surefire-plugin` 3.6.1 pinned. Surefire was not in the pom at all before this, so
  `./mvnw test` ran nothing and said so only in passing.
- Surefire's default include patterns are `*Test`, `Test*`, `*Tests`, `*TestCase`. A class named
  outside them never runs and the build still goes green — the exact failure this step exists to
  rule out, so the summary line (`Tests run: 3`) is part of the check, not decoration.
- **The model is opened, used and closed inside `@BeforeAll`.** `infer` returns a plain `float[]`
  that outlives the session, so all three tests compare one precomputed array. Nothing stays open
  between tests, which is why there is no `@AfterAll` and no null guard for a half-built field.
- `@BeforeAll` has to be `static`: JUnit's default `PER_METHOD` lifecycle builds a new test instance
  for every `@Test`, after `@BeforeAll` has already run, so there is no instance to write to.
  `@TestInstance(PER_CLASS)` lifts that restriction; not used here.
- All four paths are checked with `Files.isRegularFile` before the session opens. `exists` would
  pass for a directory of the same name and then fail inside `readAllBytes`.
- A missing file calls `fail(...)`, not `Assumptions.assumeTrue`. A skipped test leaves the build
  green, which would report success when nothing had been verified.
- The message carries `toAbsolutePath()`, because the four constants are relative to the working
  directory and a relative path does not say where the test actually looked. Verified by pointing one
  constant at `logits_torch_typo.bin`:
  `Reference file is missing: ...\export\logits_torch_typo.bin`, located as
  `runInferenceOnce:47->requireFile:67`, with `Tests run: 1, Errors: 1` — the three tests never ran.
  That single class-level error is why the check belongs in `@BeforeAll` and not in a test of its own.
- Tolerances: **1e-5** against `export/logits_onnx.bin`, **1e-3** against `export/logits_torch.bin`.
  Not equality against the Python ONNX run even though the measured difference is 0.0 on this
  machine: ORT's CPU kernels choose the summation order by instruction set and thread count, so
  about 1e-6 is legitimate on other hardware.
- The mask check loops over `TumorChannel.values()` rather than naming WT/TC/ET, so a fourth channel
  could not be added without being checked, and wraps the three assertions in `assertAll`. A plain
  chain would stop at WT and never say whether the problem was one channel or all three.
- `assertTrue` is given the `Supplier<String>` message form: the string is built only on failure, and
  a bare `assertTrue` reports `expected: <true> but was: <false>` with no measured value.
- **Verified red as well as green.** `TORCH_TOLERANCE = 1e-9f` produced
  `max |Java - PyTorch| = 6.904602E-4, tolerance 1.0E-9`; reverted afterwards. A test never seen
  failing has not been shown to test anything.
- Result: `Tests run: 3, Failures: 0, Errors: 0, Skipped: 0` at this point, 12 after the review
  pass below. `-Xlint:all` stays clean for
  `src/test/java` too, since the compiler plugin's `compilerArgs` apply to `testCompile` as well.

### Step 11 — README
- Every figure in it is traceable: the four comparison numbers come from the test run and from
  `Main`'s console output, the slice facts and Dice figures from step 1 above, the noise diagnosis
  from steps 2–3, and the version list from the environment notes.
- The training run's overall Dice (0.8980 / 0.9363 / 0.9290) is listed under "Still open", not as a
  result, because it has not been re-measured here.
- The mutation table is the part worth keeping: it lists each deliberate break and the test that
  caught it, so the claim is "these tests fail when the code is wrong", not "these tests pass".
- `docs/mask.png` is a copy of `out/mask.png` so the README can show it (`out/` is gitignored). It is
  derived from BraTS data, so the licence section covers it alongside the tensors and the weights.
- The green channel being nearly invisible is called out in the README itself: without that note the
  image reads as a missing channel rather than as ET covering TC.

### Review pass after step 10
A scan of the whole project turned up no wrong results, no off-by-one and no resource leak. What it
did find was a class of defect the suite could not have caught, plus four smaller items. All fixed
and recorded here; each fix was checked by breaking it on purpose first.

- **The mask comparison was a tautology.** Both sides ran through `toMask`, so inverting the
  threshold flipped the Java and the PyTorch mask together, left 0 differing pixels and stayed
  green. A constant `0` from `countDifferentPixels`, or a slice of the wrong channel, passed too.
  The test proved Java and PyTorch agree, not that either mask is right. Fixed with `LogitsTest`
  (hand-sized arrays, no model) and an absolute assertion on the predicted pixel counts
  (WT 2117, TC 401, ET 397). Measured: `logits[i] < 0` now fails two tests; before it failed none.
- **Paint order depended on the declaration order while the index did not.** `index` was written out
  per constant so reordering could not shift it, which reads as a promise that the order does not
  matter — but `MaskWriter` iterated `values()`. Declaring ET first kept every index correct and
  painted WT over ET, turning the tumour entirely red. Measured: that reorder produced
  `overlapping pixel expected: <255> but was: <16711680>` once a test existed to see it.
  `paintOrder` is now its own field and `MaskWriter` iterates `TumorChannel.inPaintOrder()`.
  Ordering by `index()` would not have fixed it: `index` is the ONNX channel order and `paintOrder`
  is the nesting ET ⊂ TC ⊂ WT, and the two coincide only by accident.
- **`MaskWriter` had no test, and 240x240 hides a transpose.** Swapping `setRGB`'s column and row on
  a square image does not throw. `MaskWriterTest` writes a 4x2 mask and reads the PNG back:
  `setRGB(row, col, ...)` now fails with `ArrayIndexOutOfBounds Coordinate out of bounds!`.
- **`maven.compiler.release` replaces `source`/`target`.** Those two set the language level and the
  bytecode version but still compile against the running JDK's API, so building on a newer JDK can
  link to a method missing on 25 and fail at runtime rather than at compile time.
- **Length guards in `MaskWriter.write` and `Logits.countDifferentPixels`.** `SegmentationModel`
  validates its output shape exactly; these two public methods took whatever they were given. They
  are the entry points a phase 2 controller would call with data this code did not produce.
- Smaller: a missing space in the length mismatch message; `TensorLoader` made `final` with a private
  constructor, like `Logits` and `MaskWriter`; the step 9 table no longer credits `SegmentationModel`
  with checking the input length, which `OnnxTensor.createTensor` does.

Two items deliberately left for later:

- **`TensorLoader` drops a trailing partial float.** `asFloatBuffer()` takes whole floats only, so a
  file whose size is not a multiple of 4 loses its last 1-3 bytes without complaint. A truncated file
  still fails loudly downstream — `requireSameLength` for the references, `createTensor` for the
  input — but the message points at the shape rather than at the file. A
  `bytes.length % Float.BYTES != 0` check would name the real cause. Not needed while every file is
  generated by `kaggle/01_prepare_slice.py`.
- **The surefire `argLine` will fight JaCoCo.** JaCoCo passes its agent through the `argLine`
  property, and the static value in `pom.xml` would override it, leaving coverage silently at 0. When
  coverage is added for the 80% target, it has to read
  `<argLine>@{argLine} --enable-native-access=ALL-UNNAMED</argLine>`.

### Continuous integration
- `.github/workflows/ci.yml`: `ubuntu-latest`, Temurin JDK 25, `./mvnw -B --no-transfer-progress
  clean test` on every push to `main`, on pull requests and on demand. `permissions: contents: read`,
  because the job only reads the repository. `cache: maven` keys `~/.m2/repository` on `pom.xml`, so
  onnxruntime is downloaded once instead of on every run.
- No data setup step is needed: `export/` and `unet.onnx` are committed, so the runner already has
  everything the suite reads. `mvnw` is mode `100755` in the index, so `./mvnw` runs without a
  `chmod`.
- The README's `tests 12 passing` badge was hand-written: true on the day it was written and silently
  wrong afterwards. It now points at the workflow's own badge, which shows the last real run.
- **The first run failed, and it failed on the one claim that was never machine-independent.**
  `javaLogitsMatchThePythonOnnxReference` measured `max |Java - Python ONNX| = 1.5258789E-5` against
  the 1e-5 tolerance. That tolerance was set on this machine, where the difference is 0.0. Step 6
  already wrote down why 0.0 could not be asserted — ORT's CPU kernels pick the summation order by
  instruction set and thread count, and float addition is not associative — and the GitHub runner is
  simply the first other machine the project has ever run on. One run of CI turned that written-down
  risk into a number.
- **Both acceptance criteria passed on the runner**: max abs difference against PyTorch < 1e-3, and 0
  differing mask pixels in each of WT, TC and ET. The failing check is the tighter secondary one
  against the Python onnxruntime run, not the project's criterion.
- **`ONNX_TOLERANCE` is now 1e-4, set from the CI measurement.** The old 1e-5 was set on one machine
  that measures 0.0, so it asserted a property of this laptop rather than of the code. The runner's
  figure is 1.5258789e-5 — exactly 2^-16, and reproduced on two separate runners — so 1e-4 leaves
  about 6.5x headroom over the only cross-machine measurement the project has, while staying 10x
  tighter than the 1e-3 acceptance criterion. Nothing about the criterion changed: the PyTorch
  comparison is still < 1e-3 and the mask comparison still demands 0 differing pixels, and the mask
  equality has its own margin, since the smallest absolute logit on this slice is 4.67e-3, about 300x
  the noise now allowed here.
- What this check is for after the change: it catches a Java-side mistake — the wrong input, the
  wrong channel order, a byte-order slip — all of which move logits by far more than 1e-4. It was
  never able to catch float accumulation noise, because that noise is what it is measuring.
- The runner also logs an ONNX Runtime warning from `device_discovery.cc` about a `pci_bus_id` path
  that does not match the expected pattern. It is the virtualised PCI layout of the runner, not
  something this project controls, and inference proceeds normally.

### Extra measurement — Dice in three columns (measured, not yet reconciled)
Run twice on Kaggle with `kaggle/03_measure_dice.py`, on a Tesla T4. **The figures below are not
written into the README and the plan row is not ticked**, because the first column does not reproduce
the training run and the reason is not yet known. They are recorded here as data, not as a result.

| Channel | all slices | tumour slices | that channel's slices | training run | difference |
|---|---|---|---|---|---|
| WT | 0.9017 (n=4053) | 0.8374 (n=1829) | 0.8374 (n=1829) | 0.8980 | +0.00372 |
| TC | 0.9311 (n=4053) | 0.8507 (n=1829) | 0.8346 (n=1222) | 0.9363 | -0.00516 |
| ET | 0.9208 (n=4053) | 0.8273 (n=1829) | 0.8065 (n=1188) | 0.9290 | -0.00818 |

What is verified identical to the training run, so none of it is the cause:

- Test slice count **4053**, the number `brats-v2.ipynb` itself printed, and the same 16 skipped
  patients. The first test patient is `BraTS2021_00262`, the one step 1 picked its slice from, so the
  `seed(42)` shuffle produced the same order.
- The Dice definition, copied line by line, and the `sigmoid(logit) > 0.5` threshold.

**The conv-kernel hypothesis was wrong.** The first run used torch 2.11.0+cu130 and the suspicion was
that a different cuDNN picks a different convolution kernel, moves the logits slightly and flips
pixels on slices whose logits sit near zero — with the deltas being ordered inversely by structure
size (WT largest structure, smallest delta; ET smallest, largest) offered as supporting evidence. The
second run pinned `torch==2.8.0 torchvision==0.23.0` from the cu126 index and landed on exactly the
training run's execution stack: `torch 2.8.0+cu126`, CUDA 12.6, cuDNN 91002, matching the
`nvidia-cudnn-cu12==9.10.2.21` in the training notebook's own pip log. The result barely moved:

| | torch 2.11.0+cu130 | torch 2.8.0+cu126 | difference |
|---|---|---|---|
| WT, all slices | 0.9017204148362946 | 0.9017203463693266 | 6.9e-8 |
| TC, all slices | 0.9311413902096256 | 0.9311413902096256 | 0 |
| ET, all slices | 0.9208242185508727 | 0.9208242185508727 | 0 |
| WT, tumour slices | 0.8374373107334618 | 0.8374371590130565 | 1.5e-7 |

TC and ET are identical digit for digit. The execution path is deterministic across that change to
within 1e-7, and the gap to the training run is four orders of magnitude larger, so the kernel
selection is not where the difference comes from. The inverse-size ordering was a coincidence.

**What is left, and it is a measured difference rather than a guess.** With the model stack now
equal, the only remaining gap is upstream of the model:

| | training run | both Dice runs |
|---|---|---|
| torch / CUDA / cuDNN | 2.8.0+cu126 / 12.6 / 9.10.2 | same |
| smp | 0.5.0 | same |
| numpy | **2.0.2** | **2.1.3** |
| scipy | **1.15.3** | **1.16.3** |

`scipy.ndimage.zoom` resizes every MR slice **and** every ground-truth mask to 240x240, and numpy
computes the z-score, so a change in either moves both the input and the label. Those versions come
from the training notebook's own pip output, not from memory. Printing them is why the second run was
useful at all — the first run wrote only torch and smp into `dice.json`, which was not enough to see
this.

Two candidates stay open besides the versions: the committed `.pth` may not be the run that printed
0.8980 / 0.9363 / 0.9290, and the training evaluated `.pt` files written in an earlier session, which
may have been preprocessed by a different scipy again. Those files are gone, so that last one is not
testable.

Next, cheapest first:

1. Re-run step 1's `HÜCRE A` alone, preprocess `BraTS2021_00262` at `z=54` and compare the tensor
   against the committed `export/input.npy` with `np.abs(new - old).max()`. That file was written on
   5 December. A non-zero difference is direct proof that the preprocessing output depends on the
   environment's versions — which also matters for the Java test, whose reference tensors come from
   that same preprocessing.
2. Pin `numpy==2.0.2 scipy==1.15.3` on top of the torch pin and run the full measurement again. If
   the first column moves towards the training figures, the cause is settled.

**What the three columns already say, independently of the reconciliation.** These are arithmetic on
the measured output, not new measurements:

- 1829 of 4053 slices (45.1%) contain any tumour; 2224 (54.9%) are tumour-free.
- WT's "tumour slices" and "that channel's slices" columns are identical, 0.8374 at n=1829. They have
  to be: WT ⊇ TC ⊇ ET, so "any channel non-empty" and "WT non-empty" are the same set. It is a free
  check that the channel slicing does what it claims.
- On a tumour-free slice the Dice is exactly 1.0 or exactly 0.0, so the inflation can be counted
  rather than described. The mean over the 2224 tumour-free slices is 0.9546 for WT, 0.9973 for TC and
  0.9978 for ET, which means roughly 101 slices got a false-positive WT, 6 a false-positive TC and 5 a
  false-positive ET. The remaining ~2123 slices contribute a free 1.0 each. That is what the 0.9017 in
  column 1 is mostly made of.
- The honest figure for the model's performance is the tumour-only column: WT 0.8374, TC 0.8346 on its
  own 1222 slices, ET 0.8065 on its own 1188. ET being lowest matches its 0.806 on the reference slice
  in step 1.

### Step 5 — Java loader
- `TensorLoader.load(path)` reads little-endian float32 (`ByteOrder.LITTLE_ENDIAN` set before `asFloatBuffer()`).
- Verified against Python values: length 230400, first 3 = -1.1757812, min -1.2578125, max 4.1054688, `[0,2,120,120]` = 0.7319336.

## Decisions for later steps

- Java reads the output shape from the result tensor and asserts `(1, 3, 240, 240)`; no hard-coded shape.
- Java onnxruntime version = Python onnxruntime version (1.32.0).
- PNG colors follow the original project: WT red, TC green, ET blue; draw WT → TC → ET (ET ⊂ TC ⊂ WT).
- Extra Dice measurement: three columns — all slices (must reproduce 0.8980 / 0.9363 / 0.9290),
  tumor slices (WT+TC+ET > 0), and per-channel (only slices where that channel's GT is non-empty). Run on GPU.
  `kaggle/03_measure_dice.py` implements it and has been run twice on Kaggle; see "Extra measurement"
  above for the figures and for why they are not published yet. The script
  reuses step 1's `HÜCRE A` preprocessing rather than copying it, rebuilds the same split (first 300
  patients sorted, `random.seed(42)`, 70/15/15) and checks the test slice count against 4053. Its
  `slice_dice` is a line-by-line copy of `compute_clinical_metrics` from `brats-v2.ipynb`, including
  the three branches that produce the inflation: empty ground truth with an empty prediction scores
  1.0, empty ground truth with any predicted pixel scores 0.0, otherwise
  `2*intersection / (sums + 1e-8)`. Column 1 is compared against the training run's figures and the
  script says TUTMUYOR rather than printing a number it cannot justify. Results are written to
  `export/dice.json` so the figures get copied into the docs instead of retyped.

- Latency measurement, decided before it is written and not yet written:
  - A `Benchmark` class under `src/main/java` with its own `main`, **not** a JUnit test. Surefire
    would run it on every build and in CI, where a shared runner's timings are noise, and a
    benchmark has no pass or fail to report.
  - Model load time is measured on its own and reported as a single measurement. It is a cold cost —
    native library load, session creation, graph optimisation — and the second one in the same JVM is
    no longer cold, so averaging it would be meaningless.
  - Inference: 10 warm-up runs excluded from the statistics, then 100 timed runs. The warm-up is for
    the JIT (interpreted, then C1, then C2 on the hot path), for ONNX Runtime's first-call arena
    allocations, and for paging in the 23 MB of weights.
  - `System.nanoTime()`, never `currentTimeMillis()`: nanoTime is the monotonic elapsed-time clock,
    while `currentTimeMillis` can jump when the system clock is adjusted and resolves to roughly
    1-15 ms on Windows, the same order as one inference.
  - All 100 timings kept in a `long[]` of nanoseconds, because median and p95 need every value; a
    running mean cannot produce either.
  - The returned `float[]` has to be consumed, or dead-code elimination can delete the `infer` call
    and the loop measures nothing. JMH's `Blackhole` is the proper tool; this measurement is one
    README line, so a used result plus warm-up is proportionate — and the README says JMH was not
    used.
  - The input is loaded once, outside the loop, and the session is reused across all 100 runs, which
    is what phase 2 will do. No file reading and no PNG writing inside the timed region.
  - Median of 100 sorted values is the mean of indices 49 and 50; p95 is nearest-rank,
    `ceil(0.95 * 100) - 1` = index 94. The definition goes in the output, because p95 means
    nearest-rank in some tools and linear interpolation in others and the number moves by one sample.
    `min` and `max` are reported too, as the check that the machine was quiet.
  - Thread count must be stated, not implied: either leave ONNX Runtime's default and print
    `Runtime.getRuntime().availableProcessors()` alongside it, or pin it with
    `SessionOptions.setIntraOpNumThreads(n)`, which needs a constructor on `SegmentationModel` that
    takes options — something phase 2 will want anyway.
  - Java has no API for the CPU name. The JVM facts (`os.name`, `os.arch`, `java.version`,
    `java.vm.name`) are printed; the CPU model, core count and logical processor count come from
    `Get-CimInstance Win32_Processor` and are pasted in by hand.

## Environment notes

- Kaggle mounts datasets at `/kaggle/input/datasets/<owner>/<slug>/`:
  - data: `/kaggle/input/datasets/mehmetgkgl/brats2021/BraTS2021_Training_Data`
  - weights: `/kaggle/input/datasets/mehmetgkgl/brats-unet-weights/brats_unet_model_4channel.pth`
- Training used smp 0.5.0 / torch 2.8.0; the export session ran torch 2.11.0 (CPU), Python 3.13, onnxruntime 1.32.0.
- `pip install segmentation-models-pytorch==0.5.0 onnx onnxruntime` needs Kaggle Internet: On.
- Kaggle cells must not start with `%%` (Jupyter cell magic) — keep the leading `#` on `# %%` headers.

## Files

| Path | What |
|---|---|
| `kaggle/01_prepare_slice.py` | Step 1 (cells A–D) |
| `kaggle/02_export_and_verify_onnx.py` | Steps 2–3 (cells E–H, G2 = diagnosis) |
| `export/input.bin` | `(1,4,240,240)` float32 LE, FLAIR/T1/T1ce/T2 |
| `export/logits_torch.bin` | PyTorch logits `(1,3,240,240)` float32 LE |
| `export/logits_onnx.bin` | Python onnxruntime logits, same layout |
| `export/unet.onnx` | The model |
| `export/meta.json` | Slice name, shapes, versions |
