# Progress Log

## Where we are

- **Progress:** 9 of 12 phase-1 items (75%), 9 of 19 overall (47%). These count items, not effort:
  phase 2 is a whole Spring Boot service, and step 18 (Docker) is optional. Update the two counts
  whenever a row in the plan table flips to ✅.
- **Done:** steps 1–9 (reference slice, ONNX export, ONNX verification, Maven project with onnxruntime 1.32.0, Java `.bin` loader, model running from Java, sigmoid + threshold check against PyTorch, mask written as PNG, split into classes).
- **Next:** step 10 — the JUnit 5 test.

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
| 10  | JUnit 5 test (two checks, see below)                                   |        |
| —   | Extra measurement: Dice on tumor-only slices vs all slices             |        |
| 11  | README                                                                 |        |

Phase 2 — Spring Boot REST service (starts after the core test is green): steps 12–17, Docker optional (18).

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
- `Main` went from 146 lines doing four jobs to 48 lines that only wire the parts together.

  | Class | Job |
  |---|---|
  | `SegmentationModel` | owns the ORT session, `float[] infer(float[])`, `AutoCloseable`; checks input length and output shape |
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

### Step 5 — Java loader
- `TensorLoader.load(path)` reads little-endian float32 (`ByteOrder.LITTLE_ENDIAN` set before `asFloatBuffer()`).
- Verified against Python values: length 230400, first 3 = -1.1757812, min -1.2578125, max 4.1054688, `[0,2,120,120]` = 0.7319336.

## Decisions for later steps

- Java reads the output shape from the result tensor and asserts `(1, 3, 240, 240)`; no hard-coded shape.
- JUnit test makes two separate checks:
  1. Java vs Python-ONNX (`export/logits_onnx.bin`) — tight tolerance (same engine, same version).
  2. Java vs PyTorch (`export/logits_torch.bin`) — max abs diff < 1e-3 and 0 mask pixels differ.
- Java onnxruntime version = Python onnxruntime version (1.32.0).
- PNG colors follow the original project: WT red, TC green, ET blue; draw WT → TC → ET (ET ⊂ TC ⊂ WT).
- Extra Dice measurement: three columns — all slices (must reproduce 0.8980 / 0.9363 / 0.9290),
  tumor slices (WT+TC+ET > 0), and per-channel (only slices where that channel's GT is non-empty). Run on GPU.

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
