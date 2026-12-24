# Progress Log

## Where we are

- **Progress:** `█████████████████████` **100%**, 21 of 21 plan rows done (phase 1: 12 of 12, phase 2: 9
  of 9). The bar is 21 characters wide, one per row, filled for each ✅ in the plan table. These count items, not effort:
  phase 2 is a whole Spring Boot service, and step 20 (a Dockerfile) was optional. Update the
  bar, the percentage and the counts whenever a row in the plan table flips to ✅. The latency measurement is done but is not
  one of the 21: unlike the Dice measurement, which has a row, it was never a planned row, and
  inventing a row for it after the fact would make the percentages mean something different than they
  did yesterday.
- **The total moved from 19 to 21 on purpose.** Phase 2 was planned in detail before its first line of
  code and came out as steps 12–19 plus an optional 20, where the earlier outline had 12–17 plus an
  optional 18. Nothing was done and nothing was dropped; the same work is split into eight rows instead
  of six, so 12 of 19 (63%) became 12 of 21 (57%) without any step changing status.
- **Done:** steps 1–11 (reference slice, ONNX export, ONNX verification, Maven project with onnxruntime 1.32.0, Java `.bin` loader, model running from Java, sigmoid + threshold check against PyTorch, mask written as PNG, split into classes, JUnit 5 test, README).
- **Next:** nothing planned; every row is done. What was left out on purpose is under "Known limitations". The
  Spring Boot REST service around the verified path is finished and runs in a container
  (steps 12–20). Phase 1 is closed: the Dice measurement is resolved and published (the training
  notebook's figures belong to a different checkpoint, proven under "Extra measurement" below), and
  the latency measurement is written and run. The suite is 35 tests across `LogitsTest`,
  `MaskWriterTest`, `OverlayRendererTest`, `SegmentationModelTest`, `TensorLoaderTest`,
  `SegmentationControllerTest`, `SegmentationApiTest` and `ConcurrentRequestsTest`, green locally on JDK 25.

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
| —   | Extra measurement: Dice on tumor-only slices vs all slices             | ✅      |
| 11  | README                                                                 | ✅      |

Phase 2 — Spring Boot REST service

| #   | Step                                                                          | Status |
| --- | ----------------------------------------------------------------------------- | ------ |
| 12  | Spring Boot 4.2.0 in the existing Maven project (parent, webmvc starters)     | ✅      |
| 13  | Model loaded once at startup as a bean, session closed on shutdown            | ✅      |
| 14  | `MaskWriter` paints onto a given image; `write` and its PNG unchanged         | ✅      |
| 15  | `OverlayRenderer`: FLAIR as grey, mask painted on top                         | ✅      |
| 16  | `POST /api/segment` (multipart `slice` → PNG) and `GET /api/health`           | ✅      |
| 17  | Errors: 400 for bad input, 500 without engine detail, `ProblemDetail` bodies  | ✅      |
| 18  | Tests: controller (MockMvc), HTTP path against PyTorch, coverage re-measured  | ✅      |
| 19  | README and progress log for phase 2                                           | ✅      |
| 20  | Optional: a Dockerfile (chosen over springdoc-openapi)                        | ✅      |

Not a plan row, recorded under "Results so far": the inference latency measurement (`Benchmark.java`).

## Known limitations

Work deliberately left out. None of it blocks using the service locally.

- **The service does not check that input values are meaningful, only that they are finite.** A single
  1e6 in the T1 channel or a file saved as big-endian still gets a 200 (the first with 31389 coloured
  pixels instead of 2117, the second with an empty mask). A range check is deliberately left out.
- **The service is for local use only.** It has no authentication, HTTPS or rate limit. Started with
  Maven, it listens on 127.0.0.1. In the container it listens on 0.0.0.0, and publishing the port as
  `-p 127.0.0.1:8080:8080` keeps it local on the host.
- **ONNX Runtime telemetry is not turned off on Windows.** `ORT_DISABLE_TELEMETRY` has no effect on the
  Windows DLL; the way there is `OrtEnvironment.setTelemetry(false)`, and the code does not call it.
  Step 20 changed no Java code, and the call can only come after the environment is created, when the
  first events may already be out. The DLL hands its events to Windows (ETW); whether Windows sends
  them on depends on its diagnostic data setting, which was not looked at.
- **Mockito self-attach warning on JDK 25** is accepted for now. Do not touch `argLine` for it.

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

Two items deliberately left for later. Neither blocks phase 2.

- **`TensorLoader` drops a trailing partial float.** (Closed in step 16.) `asFloatBuffer()` takes whole floats only, so a
  file whose size is not a multiple of 4 loses its last 1-3 bytes without complaint. A truncated file
  still fails loudly downstream — `requireSameLength` for the references, `createTensor` for the
  input — but the message points at the shape rather than at the file. A
  `bytes.length % Float.BYTES != 0` check would name the real cause. Not needed while every file is
  generated by `kaggle/01_prepare_slice.py`; fix it when phase 2 reads files this project did not
  generate.
- **Coverage was 54.7% at this point, the target is 80%** (current figures under step 19). JaCoCo 0.8.14 is in `pom.xml` and the report is written to
  `target/site/jacoco/` on every `test` run; 54.7% is instruction coverage over the 12 tests.
  `Benchmark` (205 of 205 instructions missed) and `Main` (86 of 86) have no tests and account for 291
  of the 339 missed instructions; `SegmentationModel` is at about 75%, `MaskWriter` at 94%, and
  `Logits`, `TensorLoader` and `TumorChannel` are fully covered. The build does not enforce the
  target, so it stays a goal until tests are added and a `check` goal with a minimum ratio is.

Two items from this list are closed. `export/dice.json`, written by `kaggle/03_measure_dice.py` but
left in `/kaggle/working`, so the Dice table was first transcribed by hand, is now committed under
`export/` with the full environment, and its figures match the tables here and in the README. The
surefire `argLine` now reads `@{argLine} --enable-native-access=ALL-UNNAMED`, so the JaCoCo agent
attaches; the log shows `argLine set to -javaagent:…org.jacoco.agent-0.8.14-runtime.jar`, and coverage
is recorded instead of sitting silently at 0.

### Step 12 — Spring Boot in the existing Maven project
- `spring-boot-starter-parent` 4.2.0 is the parent, with `java.version` 25. The project's own
  `junit-bom` import is gone: Boot manages JUnit at the same 6.1.3, and a second source would silently
  override Boot's version after an upgrade. `onnxruntime` keeps an explicit version, Boot does not
  manage it.
- Starters: `spring-boot-starter-webmvc`, and `spring-boot-starter-webmvc-test` in test scope.
- `BratsApiApplication` sits in `com.mehmetgokgul.api`, so component scanning covers only that package
  and the core classes stay free of Spring. `spring-boot-maven-plugin` names it as `mainClass`, because
  the project has three classes with a `main`.
- Checked: the 12 tests of that time stayed green, the JaCoCo agent still attaches, `effective-pom`
  keeps surefire 3.6.1 and JaCoCo 0.8.14, and the class files are major version 69 (Java 25).

### Step 13 — model as a Spring bean
- `com.mehmetgokgul.api.ModelConfig` is a separate `@Configuration` with one `@Bean`,
  `segmentationModel`. It is not on `BratsApiApplication`, so a later `@WebMvcTest` will not load
  ONNX Runtime. The model path comes from `brats.model-path` in `application.properties`
  (`export/unet.onnx`, relative to the working directory, so run from the project root).
- No `destroyMethod` is set: Spring infers `close()` on a bean that is `AutoCloseable`. Checked with a
  temporary `println` in `close()`: it printed once after `Graceful shutdown complete` on Ctrl+C.
  The `println` was removed afterwards.
- Failure path checked: starting with `--brats.model-path=export/nope.onnx` stops the app with
  `InferenceException: Could not load the ONNX model from export/nope.onnx`.
- Starting normally: `Tomcat started on port 8080`, and `mvnw test` stays green.
- No lock around `infer`. ONNX Runtime's own design page allows it: "Multiple threads can invoke the
  `Run()` method on the same inference session object"
  (https://onnxruntime.ai/docs/reference/high-level-design.html, found in step 19). The Java API pages
  do not mention it, and concurrent requests have not been tested here.
- `out/mask.png`, last written by `Main` in step 14, is byte-identical to `docs/mask.png`, the copy
  made in step 11 (`cmp`), so phase 2 has not changed the output so far.

### Step 14 — MaskWriter paints onto a given image
- `MaskWriter.paint(boolean[] mask, BufferedImage image)` is new and package-private. It takes width
  and height from the image, not from parameters, so they cannot disagree with it. It owns the mask
  length check and the `inPaintOrder()` loop, and it only sets pixels where the mask is true.
- `write` keeps its signature. It builds the image, calls `paint`, then creates the parent directory
  and encodes the PNG. The directory is created after `paint`, so a rejected mask creates nothing.
- Two tests added (14 in total, all green): `paint` leaves unmasked pixels of a grey image grey, and
  `paint` rejects a mask whose length does not match the image. The three earlier `MaskWriterTest`
  tests pass unedited.
- `out/mask.png` from `Main` is byte-identical before and after (`cmp` printed nothing, both 614
  bytes). The "before" file was made by stashing the change and running the previous code.

### Step 15 — OverlayRenderer
- `OverlayRenderer.render(float[] flair, boolean[] mask, int width, int height)` returns a
  `BufferedImage`: the FLAIR plane as grey, with the mask painted on top by `MaskWriter.paint`. It is
  package-private in the core package, a `final` class with a private constructor like `MaskWriter`.
  It takes the FLAIR plane only, not the 4-channel input, so it does not know the tensor layout; step
  16 slices channel 0 out. It returns an image, not a file, because PNG encoding belongs to the HTTP
  response in step 16.
- Grey is min-max over the slice: `round((v - min) / (max - min) * 255)`, packed as
  `g<<16 | g<<8 | g`. The background is black, so the brain looks slightly dim; percentile clipping
  would look better and nobody asked for it.
- A FLAIR plane of the wrong length throws `IllegalArgumentException` naming both numbers. The mask
  length check is not repeated: it lives in `paint`, and a test proves `render` goes through it.
- Paint is solid, no alpha, in the order WT, TC, ET, exactly as `write` does.
- Seven tests added (21 in total, all green). Written first and run red against a stub that threw
  `UnsupportedOperationException`: 7 failed, the other 14 stayed green. The image is 4x2, not square.
  Expected greys are hardcoded literals (0, 36, 73, 109, 146, 182, 219, 255), not recomputed with the
  formula.
- **The constant-plane test cannot catch removal of its own guard.** With `min == max` the formula
  gives `0f/0f` = NaN, `NaN * 255` = NaN and `Math.round(NaN)` = 0, which is black, the intended
  result. Deleting the `max > min` check leaves `constantPlaneRendersBlackWithoutThrowing` green.
  The guard stays for explicit intent and the test is a regression test (does not throw, renders
  black). `constantPlaneStillGetsTheMaskPainted` guards the other risk, an early return that skips
  `paint`.
- Mutations, each applied, run and reverted:

| Mutation | Caught by |
|---|---|
| `row*width+col` → `col*height+row` in the grey loop | `greyScaleIsExactOnA4x2Image` (6 pixels), `maskedPixelGetsTheChannelColourAndOthersKeepTheirGrey` |
| remove the `MaskWriter.paint` call | `constantPlaneStillGetsTheMaskPainted`, `innerRegionWinsWhereChannelsOverlap`, `maskedPixelGetsTheChannelColourAndOthersKeepTheirGrey`, `rejectsMaskOfTheWrongLength` |
| pack `(g<<16)\|(g<<8)` instead of all three channels | `greyScaleIsExactOnA4x2Image` (7 pixels), `maskedPixelGetsTheChannelColourAndOthersKeepTheirGrey` |

- NaN and Inf in `flair` are not checked here. Min and max would become NaN and the grey is garbage.
  Step 17 rejects them at the API boundary with a 400, as agreed.
- Coverage re-measured after this step: 59.9%, with `OverlayRenderer` fully covered.

### Step 16 — the segment and health endpoints
- `TensorLoader.fromBytes(byte[])` is new and `load(path)` delegates to it. A length that is not a
  multiple of 4 throws `IllegalArgumentException` naming the length, which closes the partial float
  item. Two tests added (23 in total, all green), run red first against a stub that threw
  `UnsupportedOperationException`. The expected bytes are written by hand, not built with `ByteBuffer`.
- `SegmentationModel.inputLength()` multiplies `INPUT_SHAPE` (230400 floats), so the expected upload
  size of 921600 bytes is not repeated in the API. `OverlayRenderer.render` is now `public`.
- `SegmentationService` runs the model, thresholds, takes channel 0 as FLAIR, renders the overlay and
  encodes the PNG in memory. It knows nothing about HTTP.
- `SegmentationController` checks the upload size before calling the service. The check lives there so
  that a controller test with a mocked service still exercises it.
- `consumes = multipart/form-data` on the POST: without it, a request that is not multipart ended in a
  500 in a throwaway app; with it the answer is 415.
- The multipart limits (1MB per file, 10MB per request) are Spring's defaults, written out explicitly.
- Checked against the running application with `curl`:

| Request | Status |
|---|---|
| `GET /api/health` | 200, `ok` |
| `slice` = `export/input.bin` | 200, `image/png` |
| `slice` = `export/logits_onnx.bin` (691200 bytes) | 400 |
| file sent under another part name | 400 |
| `slice` of 1200000 bytes | 413 |
| POST without multipart | 415 |

- The returned overlay has 2117 coloured pixels. All of them match `docs/mask.png` in place and colour,
  and every other pixel is grey.
- `/api/health` answering means the model loaded, because a failed bean stops startup. It does not
  prove that inference works.
- No automated test covered the service or the controller at this point; step 18 added them.

### Step 17 — error responses
- **A single NaN used to get a 200.** It makes all 172800 logits non-finite, `NaN > 0` is false, and the
  mask comes out empty. With the NaN in FLAIR the picture is black; in T1 it is a normal-looking brain
  with no tumour, which is worse. The controller now answers 400 and names the index.
- **Checking the input is not enough.** One value of 3e38 is finite, passes that check and overflows
  inside the model, with the same result. `SegmentationService` therefore checks the logits too and
  throws `IllegalStateException`. That is a 500, because at that point the server cannot tell whether
  the input or the model is at fault.
- `spring.mvc.problemdetails.enabled=true` gives Spring's own errors an RFC 9457 body. The status codes
  do not change.
- `ApiExceptionHandler` covers the rest: `MultipartException` is a 400, any other exception a 500 with
  a fixed sentence. The exception itself goes to the log only.
- The property and the handler belong together. Without the property, the `Exception` method also catches
  Spring's errors, and 400, 404, 405, 413 and 415 all became 500 in a throwaway copy.
- `MultipartException` needs its own method because Spring's advice only knows its subclass
  `MaxUploadSizeExceededException`. Without it, a missing boundary or a cut-off body was a 500.
- `server.address=127.0.0.1`: by default Tomcat listens on every network interface.
- Checked against the running application with `curl`; every error body is `application/problem+json`:

| Request | Status | `detail` |
|---|---|---|
| `slice` = `export/input.bin` | 200 | PNG, byte-identical to the one before this step |
| `slice` of 691200 bytes | 400 | `Expected 921600 bytes but got 691200` |
| empty file | 400 | `Expected 921600 bytes but got 0` |
| another part name | 400 | `Required part 'slice' is not present.` |
| NaN in FLAIR / in T1 | 400 | `Value at index 1000 ...` / `Value at index 58600 is not a finite number` |
| +Infinity / -Infinity | 400 | same sentence, with the index |
| multipart without a boundary, or cut off | 400 | `The request is not valid multipart data.` |
| one value of 3e38 | 500 | `The request could not be processed.` |
| `slice` of 1200000 bytes | 413 | `Maximum upload size exceeded` |
| POST without multipart | 415 | `Content-Type 'null' is not supported.` |
| `GET /api/segment` | 405 | `Method 'GET' is not supported.` |

- An `InferenceException("SECRET")` thrown on purpose in a throwaway copy gave the generic 500 body;
  `SECRET` appeared only in the log.
- Requests that Tomcat rejects before they reach Spring do not get this body.
- No automated test covered any of this at this point; step 18 added them.

### Step 18 — tests for the API
- `SegmentationControllerTest` (9 tests) starts the web layer only, with `SegmentationService` as a
  mock, so the model is never loaded. Every request the controller must reject also checks that the
  service was not called.
- `SegmentationApiTest` (2 tests) starts the whole application with the real model. The overlay for
  `export/input.bin` must equal, pixel for pixel, the one drawn from the PyTorch logits
  (`logits_torch.bin`). One value of 3e38 in T1 must end in a 500.
- **What the overlay test does not prove:** the expected picture goes through the same `Logits.toMask`
  and `OverlayRenderer.render` as the actual one, so a bug in either appears on both sides. Their own
  tests cover them with hand-written expected values.
- Both classes sit in `com.mehmetgokgul.api`, because the test looks for `BratsApiApplication` in its own
  package and the ones above it.
- MockMvc calls Spring without Tomcat or a socket. A 413 and a broken multipart body are therefore not
  tested here; the `curl` checks of step 17 cover them.
- The suite is 34 tests, all green. Each new test was seen failing. The breaks were applied one at a
  time in a throwaway copy, with the whole suite run after each:

| Break | Caught by |
|---|---|
| `health()` returns another text | `healthAnswersOk` |
| `IMAGE_PNG` → `IMAGE_JPEG` | `validSliceReturnsThePngFromTheService` |
| size check disabled | `sliceOfTheWrongSizeIsRejected`, `emptyFileIsRejected` |
| size check skips empty files | `emptyFileIsRejected` |
| `requireFinite(input)` removed | `nanIsRejectedWithItsIndex`, `infinityIsRejectedWithItsIndex` |
| `!Float.isFinite` → `Float.isNaN` | `infinityIsRejectedWithItsIndex` |
| only FLAIR checked for finite values | `nanIsRejectedWithItsIndex`, `infinityIsRejectedWithItsIndex` |
| `slice` made optional | `missingSlicePartIsRejected` (500) |
| `consumes` removed | `requestThatIsNotMultipartIsUnsupported` (400) |
| `spring.mvc.problemdetails.enabled=false` | all six 4xx tests (500) |
| exception message put into the 500 body | `engineDetailsStayOutOfTheErrorBody`, `finiteInputThatOverflowsInsideTheModelIsAServerError` |
| service draws T1 instead of FLAIR | `overlayMatchesTheOneDrawnFromThePyTorchLogits` |
| `requireFinite(logits)` removed | `finiteInputThatOverflowsInsideTheModelIsAServerError` (200) |

- The comment on `consumes` in the controller was out of date. Since step 17 handles
  `MultipartException`, leaving `consumes` out gives a 400, not a 500. The comment now says so.
- Instruction coverage, before and after:

| | Before (23 tests) | After (34 tests) |
|---|---|---|
| all classes | 50.2% (544 of 1083) | 67.5% (731 of 1083) |
| without `Main` and `Benchmark` | 68.7% (544 of 792) | 92.3% (731 of 792) |

- `Main` and `Benchmark` hold 291 instructions and have no tests, so the first row cannot go above
  73.1% without testing them. The other 61 missed instructions are mostly error branches:
  `SegmentationModel` 37, `ApiExceptionHandler` 8, `MaskWriter` 6, `SegmentationService` 5,
  `BratsApiApplication.main` 5.

### Step 19 — README for the service, coverage enforced
- README has a "Running the service" section: start command, `curl` examples, input format, status codes,
  and what is out of scope with the reasons. The `curl` commands were run against the running service.
  200, 400, 413, 415 and 500 were seen again; the broken multipart body was not repeated, its 400 comes
  from step 17.
- `docs/overlay.png` is the service's answer for `export/input.bin`, byte-identical to the overlay of
  step 16. It is derived from BraTS data, so both licence sentences in the README name it.
- The build now fails below 80% instruction coverage: a JaCoCo `check` on the BUNDLE, in phase `test`,
  after `report`. The default phase is `verify`, which CI never reaches with `clean test`.
- `Main` and `Benchmark` are excluded from the check only. The report still shows them, and both numbers
  are published: 67.5% with them, 92.3% without.
- The check was seen failing: with the minimum at 0.95, in a throwaway copy, the build stopped with
  `instructions covered ratio is 0.92, but expected minimum is 0.95`. At 0.80 all 34 tests and the check
  pass.
- Side effect: `clean test -Dtest=LogitsTest` alone covers 0.14 and fails the build.
  `-Djacoco.haltOnFailure=false` turns the failure into a warning.

### Step 20 — Dockerfile
- Two stages: `eclipse-temurin:25-jdk` builds the jar, `eclipse-temurin:25-jre` runs it. The final image
  gets only the jar and `export/unet.onnx`. Not Alpine, because ONNX Runtime's Linux library needs glibc.
- The tags move with new Temurin releases, so two builds at different times can differ.
- The image build skips the tests: CI runs them, and the reference tensors they need are not copied in.
  Maven's repository is a cache mount, so a source change does not download the dependencies again.
- `SERVER_ADDRESS=0.0.0.0` overrides `server.address=127.0.0.1` in the container only, because a published
  port cannot reach the container's own loopback. `-p 127.0.0.1:8080:8080` keeps it local: a request to
  the host's other IPv4 addresses was refused.
- The process runs as uid 10001 and cannot write to `/app`.
- `.dockerignore` keeps `.git`, the `.pth` file, the notebook and private notes out of the build. None of
  them is in the final image.
- Checked against the running container: health 200; `export/input.bin` gives a PNG byte-identical to
  `docs/overlay.png`; wrong size 400, over 1 MB 413, not multipart 415. The 400, 413 and 415 were seen
  before the telemetry variable was added and not repeated after it.
- Measured on this laptop with Rancher Desktop, one run each: startup 1.7 s, 286 MiB of memory after one
  segmentation, `docker stop` 0.4 s with a graceful shutdown. Image: 213 MB content size, 670 MB on disk.
- **Telemetry finding.** The first container logged `Failed to persist telemetry device ID`. ONNX
  Runtime's Privacy.md says telemetry is on by default in the official builds and goes to Microsoft over
  HTTPS on Linux. The image now sets `ORT_DISABLE_TELEMETRY=1`.
  - Two containers were watched side by side for about 12 seconds. The one without the variable had
    outgoing connections to port 443 and the warning; the one with it had neither.
  - Not checked: what those connections carried, and who owns the IP address.
  - The Windows DLL in the 1.32.0 Maven jar contains neither the collector address nor the variable's
    name, but it does contain the ETW provider. Privacy.md describes the official Windows builds
    differently, so this rests on the strings in the file.
  - The Linux and macOS libraries in the jar contain both strings. Only Linux was run.

### Update — Spring Boot 4.2.1
- The parent went from 4.2.0 to 4.2.1; no other version was edited. Reason: 4.2.0 brings Tomcat 11.0.27,
  which is in the affected range of CVE-2026-118028 (RewriteValve, fixed in 11.0.29). 4.2.1 brings 11.0.30.
- This is a dependency update. The project does not use RewriteValve: neither the code nor the
  configuration mentions it.
- `dependency:list`: `tomcat-embed-core` 11.0.30, JUnit still 6.1.3.
- `./mvnw clean test`: 34 tests pass and the coverage check is met.
- The 4.2.0 and 4.2.1 images got the same eight requests side by side. Status, content type and body were
  identical: health 200, `export/input.bin` 200, 400 for a wrong size, a missing part and a missing
  boundary, 413, 415, and 500 for a copy of `input.bin` with one T1 value set to 3e38. Every error is
  `application/problem+json`, and the PNG is byte-identical to `docs/overlay.png`.

### Update — shorter README
- The README went from 468 to 171 lines. The details moved to [engineering-notes.md](engineering-notes.md),
  [measurements.md](measurements.md) and [testing.md](testing.md). What this log already had is linked there,
  not copied.
- Older entries here that say "the README" describe the README of their day.

### Update — concurrent requests and the Docker image in CI
- `ConcurrentRequestsTest`: 8 threads start together and send 40 requests to the real model. All must get a
  200 and the picture a single request gets, pixel for pixel. Step 13 had left this untested.
- It uses a real port, not MockMvc. MockMvc runs the controller on the calling thread, so Tomcat's worker
  threads and multipart parsing would stay out of the test.
- Four different slices are used: the reference slice and its three mirror images. With one slice, a request
  that got another request's data would still return the right picture.
- It cannot hang: 30 s per request, 60 s for the 40 together.
- The service was broken in copies outside the repository. "Red" counts failed runs:

| Break | Red |
|---|---|
| input kept in a field of the service | 3 of 3 |
| PNG buffer shared between requests | 3 of 3 |
| logits kept in a field of the service | 5 of 10 |
| input kept in a field, test sends one slice only | 0 of 3 |
| service blocks after ten calls | 1 of 1, build over in 82 s |

- **A green run is not a proof.** The logits break leaves a short window and is missed about half the time.
  The unbroken service was green in 5 of 5 runs.
- This is not a load test. It measures no speed and no capacity.
- The suite is 35 tests. Coverage is unchanged: 67.5% (731 of 1083), and 92.3% (731 of 792) without `Main` and
  `Benchmark`.
- CI has a second job, `docker`: it builds the image, starts the container, waits for `/api/health`, sends
  `export/input.bin` and requires a 200 with `image/png`. The image is not pushed anywhere and the token stays
  `contents: read`. It does not look at the picture; the tests do that.
- The job's commands were tried locally first. With a wrong model path the health step failed, as it should.

### Update — project metadata and version 1.0.0
- `pom.xml` now states its own name, licence (MIT), developer and repository, because Maven was inheriting
  Apache 2.0 and the Spring team from `spring-boot-starter-parent`. The version went from 1.0-SNAPSHOT to
  1.0.0 because the project is finished; `./mvnw clean test` passes with 35 tests.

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

### Extra measurement — Dice in three columns (measured and resolved)
Measured with `kaggle/03_measure_dice.py` on a Tesla T4, three runs. The three columns are the
result. The training notebook's figures cannot be reproduced with the committed weights, and the
reason is now established rather than suspected: **the committed `.pth` is not the checkpoint that
produced them.**

| Channel | all slices | tumour slices | that channel's slices | `brats-v2.ipynb` | difference |
|---|---|---|---|---|---|
| WT | 0.9017 (n=4053) | 0.8374 (n=1829) | 0.8374 (n=1829) | 0.8980 | +0.00372 |
| TC | 0.9311 (n=4053) | 0.8507 (n=1829) | 0.8346 (n=1222) | 0.9363 | -0.00516 |
| ET | 0.9208 (n=4053) | 0.8273 (n=1829) | 0.8065 (n=1188) | 0.9290 | -0.00818 |

The figure that belongs in the README is the tumour-only column: **WT 0.8374, TC 0.8346 on its own
1222 slices, ET 0.8065 on its own 1188.** The first column is the one the notebook reported and it is
inflated by empty slices scoring 1; it is kept here only because it is the column the comparison was
made against.

Third run environment: torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, numpy 2.1.3, scipy 1.16.3,
nibabel 5.4.2, smp 0.5.0, Tesla T4. All of it is written to `export/dice.json` alongside the figures.

#### How the checkpoint was identified as the cause

The first two runs only produced the three columns, which is a yes-or-no answer and cannot say where
a difference comes from. The third run added three measurements taken from numbers `brats-v2.ipynb`
itself printed and that the earlier runs had ignored — its per-channel Dice std, and the `support`
and `f1` of the `classification_report` it printed next to the Dice. Two of them are diagnostic
because each is blind to a different half of the pipeline.

**1. Ground-truth pixel totals — blind to the model.** Only preprocessing and the slice set feed
them. The notebook's `support` is a seedless random 500,000-pixel subsample of 4053 x 57600
= 233,452,800 pixels per channel, so it is compared as a 95% confidence interval, not for equality.

| Channel | measured GT pixels | implied by the notebook | 95% CI | z |
|---|---|---|---|---|
| WT | 6,881,062 | ~6,985,000 | [6,875,000, 7,096,000] | +1.87 |
| TC | 2,488,992 | ~2,490,000 | [2,424,000, 2,557,000] | +0.04 |
| ET | 1,592,257 | ~1,614,000 | [1,560,000, 1,668,000] | +0.80 |

TC lands on the point estimate, ET is comfortably inside, WT sits at the edge of the interval. So the
dataset, the split, the slice set, the crop and the zoom all reproduce the training run's ground
truth. The GT side is not the cause.

**2. Pooled pixel-level Dice — blind to the per-slice averaging and to the empty-slice branches.**
Every pixel of all 4053 slices in one pool, which is the same quantity as the `f1` of the
`classification_report`'s `Positive` row.

| Channel | pooled f1 | notebook f1 | difference | precision (ours / notebook) | recall (ours / notebook) |
|---|---|---|---|---|---|
| WT | 0.9368 | 0.9351 | +0.0017 (+0.84σ) | 0.9441 / 0.9547 | 0.9297 / 0.9162 |
| TC | 0.9207 | 0.9136 | +0.0071 (+1.85σ) | 0.9403 / 0.9482 | 0.9020 / 0.8815 |
| ET | 0.8882 | 0.8885 | -0.0003 (-0.06σ) | 0.8611 / 0.8687 | 0.9171 / 0.9092 |

The f1 figures agree within the subsample noise, so the model is of the same quality. The
precision and recall do not agree in a way that could be noise: **precision is lower and recall is
higher in all three channels, six signs out of six in the same direction.** Dividing recall by
precision gives the predicted positive area as a fraction of the ground-truth area, and it is
systematically larger here:

| Channel | predicted / GT area, ours | the notebook's | ours is larger by |
|---|---|---|---|
| WT | 0.9847 | 0.9597 | 2.61% |
| TC | 0.9593 | 0.9297 | 3.19% |
| ET | 1.0650 | 1.0466 | 1.76% |

**The conclusion is forced.** The input is bit-identical (measured, see below), the ground truth is
the same (above), the threshold is the same line of code (`sigmoid(logit) > 0.5`), and yet the
predicted area is 1.8-3.2% larger in every channel. Same input and same threshold with a different
output leaves only one free variable: the weights. A different training run of the same recipe for
the same 20 epochs is exactly what this looks like — equal pixel-level quality, a slightly different
decision boundary, per-slice means off by 0.004 to 0.008 and std off by 0.005 to 0.016
(WT 0.2428 vs 0.2480, TC 0.2086 vs 0.1975, ET 0.2107 vs 0.1943).

This is an inference from measurements, not a byte comparison: the checkpoint that printed
0.8980 / 0.9363 / 0.9290 no longer exists, so it cannot be compared directly. A difference confined
to the BatchNorm buffers would produce the same picture, and that is also "different weights".

#### Two independent traces of the same provenance break

- `brats-v2.ipynb` carries `execution_count` 3 on **two different cells**. Within one kernel session
  that counter is unique and increasing, so the saved notebook mixes the output of more than one
  session. The figures and the file were not necessarily written by the same run.
- `brats_unet_model_4channel.pth` has a local mtime of 6 March 2026; `export/unet.onnx` and the first
  commit are 5 December 2026. The weights file is nine months older than the project that exports it.

#### What was eliminated first, each by measurement rather than by argument

- **Conv kernel selection / cuDNN.** The first run used torch 2.11.0+cu130 and the suspicion was that
  a different cuDNN picks a different convolution kernel and flips pixels whose logits sit near zero.
  The second run pinned `torch==2.8.0 torchvision==0.23.0` from the cu126 index and landed on the
  training run's exact stack: torch 2.8.0+cu126, CUDA 12.6, cuDNN 91002, matching the
  `nvidia-cudnn-cu12==9.10.2.21` in the training notebook's own pip log. The result moved by 6.9e-8
  for WT and not at all for TC and ET — digit for digit identical. Four orders of magnitude below the
  gap, so kernel selection is not the cause.
- **numpy and scipy in the preprocessing.** `scipy.ndimage.zoom` resizes every MR slice and every
  ground-truth mask, and numpy computes the z-score, so a version change there would move both the
  input and the label. The training environment had numpy 2.0.2 / scipy 1.15.3 and the Dice runs had
  2.1.3 / 1.16.3. `HÜCRE A2` in `kaggle/01_prepare_slice.py` measures it directly: with the versions
  pinned to 2.0.2 / 1.15.3, the reference slice comes out **bit-identical** to the file written on
  5 December — max abs difference 0.0, 0 of 230400 input values differ, 0 of 172800 mask pixels
  differ, and the mask counts are still WT 2192 / TC 398 / ET 298. Two scipy releases a year apart
  give the same output, so "the zoom drifted with the version" is not a mechanism that exists here.
  Caveats on that measurement: one slice, and `preprocess_slice` returns float16, whose relative
  resolution is about 1e-3 — a smaller difference would not show. What the model is fed is that
  float16, which is the quantity that matters.
- **The slice set and the metric definition.** Test slice count 4053 and the same 16 skipped patients
  as the notebook printed; the Dice function copied line by line, including the three branches that
  cause the inflation.

#### A correction to an earlier entry

The inverse size ordering — WT +0.0037, TC -0.0052, ET -0.0082, largest structure smallest delta —
was recorded here as a coincidence after the cuDNN hypothesis was ruled out. It is not a coincidence;
it is what slight over-prediction does under per-slice averaging. Extra predicted pixels barely move
a large structure's Dice but wreck a small one: a slice with 3 ground-truth pixels and 30 predicted
pixels scores 2*3/33 = 0.18, while the pooled pixel Dice hardly notices the same pixels. So WT gains
and ET loses most. What stays ruled out is the cuDNN *explanation* for the ordering, not the ordering
itself.

#### What the three columns say on their own

Arithmetic on the measured output, independent of everything above:

- 1829 of 4053 slices (45.1%) contain any tumour; 2224 (54.9%) are tumour-free.
- WT's "tumour slices" and "that channel's slices" columns are identical, 0.8374 at n=1829. They have
  to be: WT ⊇ TC ⊇ ET, so "any channel non-empty" and "WT non-empty" are the same set. It is a free
  check that the channel slicing does what it claims.
- On a tumour-free slice the Dice is exactly 1.0 or exactly 0.0, so the inflation can be counted
  rather than described. The mean over the 2224 tumour-free slices is 0.9546 for WT, 0.9973 for TC and
  0.9978 for ET, which means roughly 101 slices got a false-positive WT, 6 a false-positive TC and 5 a
  false-positive ET. The remaining ~2123 slices contribute a free 1.0 each. That is what the 0.9017 in
  column 1 is mostly made of.
- ET being the lowest of the three matches its 0.806 on the reference slice in step 1.

#### A bug in the training notebook, found while reading it

`EarlyStopping` stores its best weights as `model.state_dict().copy()`. That is a shallow copy: the
dictionary is new but the tensors are the same objects, and the optimizer keeps updating them in
place. So `best_weights` always equals the current weights and `restore_model` can only ever restore
the last epoch. The run completed all 20 epochs without triggering early stopping, so nothing was
restored and the saved file is the last epoch either way — the bug changed nothing here, but the
"best validation loss" weights the class advertises were never being kept.

### Extra measurement — inference latency (measured)
Measured with `src/main/java/com/mehmetgokgul/Benchmark.java` on 2026-12-11. The design decisions
behind it are under "Decisions for later steps" below and were followed as written.

| | measured |
|---|---|
| Model load, one cold measurement | 396.163 ms |
| Inference median of 100 runs | 20.113 ms |
| Inference p95, nearest-rank | 23.902 ms |
| min / max of the 100 | 13.522 ms / 28.706 ms |

Machine: AMD Ryzen 5 5600H, 6 cores / 12 logical processors, Windows 11 amd64, OpenJDK 64-Bit Server
VM 25.0.5.1, onnxruntime 1.32.0 with its own default thread counts left in place. A latency figure
without the machine beside it says nothing.

Scope, stated because the number invites over-reading: one 240x240 slice, one request at a time, no
concurrency, no batching. This is not throughput under load.

min and max are reported as the check that the machine was quiet, and they say it was not especially
quiet — max is 2.1x min on a laptop CPU with background work. That is why the headline figures are
the median and p95 rather than the mean, which a few slow runs would drag.

A bug the first run caught: `String.format("%.3f", …)` without a locale printed `21,488` for 21.488
on a Turkish-locale machine. `Locale.ROOT` is now passed explicitly. A measurement whose decimal
separator depends on the machine's language cannot be pasted into a README.

### Extra measurement — Java and PyTorch on 30 slices
**17 of 30 slices pass, 13 fail.** All 13 fail on the logit difference; no mask pixel differs on any slice.
The criterion and the slice list were not changed after seeing this.

**Method.** `kaggle/04_prepare_slices.py` rebuilds the test split and picks 20 tumour and 10 tumour-free slices
with seed 42, from the ground truth only, at most two per patient, without the reference slice. It stops
unless the weights and the regenerated reference input match the SHA-256 of the files in this repository.
PyTorch 2.11.0 ran on Kaggle's CPU. `SliceComparison` (in `src/test/java`, a program that Surefire does not
run) feeds the same inputs through `SegmentationModel` and `Logits` and writes `export/slice_comparison.json`.
- All 61 files matched their SHA-256. The new PyTorch logits for the reference slice equal
  `export/logits_torch.bin`: difference 0.0.
- A PyTorch logit flipped on purpose in a copy was reported with the right slice, channel, row and column.

**Result.** Max abs logit difference: 2.14e-4 to 7.58e-3 (`BraTS2021_00162_slice_29`). Passed: 13 of 20
tumour and 4 of 10 tumour-free slices. The closest logit to zero is 4.10e-4 in PyTorch and 3.39e-4 in Java.
On three slices the largest difference is bigger than the closest logit to zero, so margin alone does not
explain the equal masks there.

**Cause: rounding in ONNX Runtime's `GlobalAveragePool`.** Checked with one-off Python scripts, not committed:
- Python onnxruntime 1.32.0 gives the same maximum as Java on all 30 slices, so it is not the Java code.
- Against PyTorch in float64, PyTorch's float32 error is at most 9.9e-5 over the 30 slices and ONNX Runtime's
  is up to 7.5e-3. The noise is not shared evenly between the two engines.
- The 16 pooling layers average whole feature maps. With only those computed in float64 and everything else
  unchanged, all 30 slices pass and the largest difference is 2.61e-4.
- Most of the error appears at the default optimisation level, where the pooling runs in ONNX Runtime's
  blocked (NCHWc) layout: on the 13 failing slices up to 7.5e-3, against 1.9e-3 at the levels
  below. Two slices would fail at any level.
- This refines steps 2–3, which put the difference down to summation order in general.

**Limits.** 30 slices from one seed, one laptop CPU against one Kaggle CPU; other hardware can give other
figures. The slices are BraTS data and are not in the repository, so CI does not repeat this. The model was
not changed: exporting the pooling in float64 would be a new model file, and every reference and latency
figure would have to be measured again.

### Step 5 — Java loader
- `TensorLoader.load(path)` reads little-endian float32 (`ByteOrder.LITTLE_ENDIAN` set before `asFloatBuffer()`).
- Verified against Python values: length 230400, first 3 = -1.1757812, min -1.2578125, max 4.1054688, `[0,2,120,120]` = 0.7319336.

## Decisions for later steps

- Java reads the output shape from the result tensor and asserts `(1, 3, 240, 240)`; no hard-coded shape.
- Java onnxruntime version = Python onnxruntime version (1.32.0).
- PNG colors follow the original project: WT red, TC green, ET blue; draw WT → TC → ET (ET ⊂ TC ⊂ WT).
- Extra Dice measurement: three columns — all slices (must reproduce 0.8980 / 0.9363 / 0.9290),
  tumor slices (WT+TC+ET > 0), and per-channel (only slices where that channel's GT is non-empty). Run on GPU.
  `kaggle/03_measure_dice.py` implements it and has been run three times on Kaggle; see "Extra
  measurement" above for the figures and for why column 1 cannot reproduce the notebook. The script
  reuses step 1's `HÜCRE A` preprocessing rather than copying it, rebuilds the same split (first 300
  patients sorted, `random.seed(42)`, 70/15/15) and checks the test slice count against 4053. Its
  `slice_dice` is a line-by-line copy of `compute_clinical_metrics` from `brats-v2.ipynb`, including
  the three branches that produce the inflation: empty ground truth with an empty prediction scores
  1.0, empty ground truth with any predicted pixel scores 0.0, otherwise
  `2*intersection / (sums + 1e-8)`. Column 1 is compared against the training run's figures and the
  script says TUTMUYOR rather than printing a number it cannot justify. Results are written to
  `export/dice.json` so the figures get copied into the docs instead of retyped.

- Latency measurement — **written and run**; see "Extra measurement — inference latency" above for
  the figures. The decisions below were made before the code existed and were followed as written,
  so they are left here as the design record rather than rewritten in the past tense:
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
    takes options — something phase 2 will want anyway. Taken the first way: the default is left in
    place and the logical processor count is printed next to it. The second way means adding a
    constructor for a single caller, and phase 2 can add it when it has a reason to.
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
| `kaggle/01_prepare_slice.py` | Step 1 (cells A–D), plus cell A2: is the preprocessing version-dependent |
| `kaggle/02_export_and_verify_onnx.py` | Steps 2–3 (cells E–H, G2 = diagnosis) |
| `export/input.bin` | `(1,4,240,240)` float32 LE, FLAIR/T1/T1ce/T2 |
| `export/logits_torch.bin` | PyTorch logits `(1,3,240,240)` float32 LE |
| `export/logits_onnx.bin` | Python onnxruntime logits, same layout |
| `export/unet.onnx` | The model |
| `export/meta.json` | Slice name, shapes, versions |
| `kaggle/03_measure_dice.py` | Dice in three columns + the three diagnostics (cells I–M) |
| `src/main/java/com/mehmetgokgul/Benchmark.java` | Latency: model load, 10 warm-up + 100 timed runs |
| `Dockerfile`, `.dockerignore` | Image of the service |
