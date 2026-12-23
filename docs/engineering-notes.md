# Engineering notes

Back to the [README](../README.md). The full measurements and dead ends are in the [progress log](progress.md).

## Data flow

The point of the project is the hand-off, not the model: a model that scores well in a notebook has not
been delivered until the runtime that serves it produces the same numbers. So the Java path is held to a
measured criterion against the PyTorch output on one fixed reference slice, and the service was built only
after Java met it.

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

The ONNX export left the output dims dynamic (`[?, 3, ?, ?]`), so Java reads the shape from the result
tensor and compares it with `(1, 3, 240, 240)`.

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

## Six findings

- **The acceptance criterion is measured, not assumed.** The obvious `atol=1e-4` failed because of float32
  summation order, not because of a conversion error. The criterion was then set from the measurement. The
  masks agree exactly because of margin: the logit closest to zero on this slice is 4.67e-3, about seven
  times the largest Java–PyTorch difference. On 30 more slices 13 miss the logit limit;
  the cause is in
  [the 30-slice check](progress.md#extra-measurement--java-and-pytorch-on-30-slices). Diagnosis: [steps 2–3](progress.md#steps-23--onnx); margin:
  [step 7](progress.md#step-7--sigmoid--threshold-vs-pytorch).
- **`logit > 0`, not `sigmoid(logit) > 0.5f`.** A very small positive logit gives a sigmoid that rounds to
  exactly `0.5f`, so the second form would mark it as background. WT, TC and ET nest, so each channel gets
  its own yes or no instead of a softmax. Details: [step 7](progress.md#step-7--sigmoid--threshold-vs-pytorch).
- **Paint order is its own field, not the declaration order.** Declaring ET first kept every channel index
  correct and still painted the whole tumour red. Details: [review pass](progress.md#review-pass-after-step-10).
- **CI's first run was a measurement, not a formality.** The tolerance against Python onnxruntime was 1e-5,
  set on the one machine where the difference is 0.0. The GitHub runner measured 1.5258789e-5 and the suite
  went red. The tolerance is now 1e-4. Details: [continuous integration](progress.md#continuous-integration).
- **The mask test needed an absolute number.** Both masks ran through the same `toMask`, so inverting the
  threshold flipped them together and the test stayed green. The pixel counts measured in Python catch it.
  Details: [review pass](progress.md#review-pass-after-step-10).
- **A shallow copy quietly disabled early stopping in the training notebook.** `model.state_dict().copy()`
  keeps the same tensors, so `restore_model` can only restore the last epoch. It cost nothing here, because
  the run finished all 20 epochs. The failure gives no exception and no warning. The fix is `copy.deepcopy`
  or `{k: v.detach().clone() for ...}`. Details:
  [the bug in the notebook](progress.md#a-bug-in-the-training-notebook-found-while-reading-it).

## Out of scope, and why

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

`preprocess_slice` in [`01_prepare_slice.py`](../kaggle/01_prepare_slice.py) crops all four channels to the
FLAIR bounding box plus 5 pixels, zooms them to 240x240 and then z-scores each channel. The service does
none of this.
