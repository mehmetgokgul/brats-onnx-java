# 🧠 BraTS U-Net (EfficientNet-B0) — ONNX + Java

[![Java](https://img.shields.io/badge/Java-25-ED8B00?logo=openjdk&logoColor=white)](https://openjdk.org)
[![Spring Boot](https://img.shields.io/badge/Spring%20Boot-4.2.1-6DB33F?logo=springboot&logoColor=white)](https://spring.io/projects/spring-boot)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32.0-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Docker](https://img.shields.io/badge/Docker-image-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![JUnit](https://img.shields.io/badge/JUnit-6.1.3-25A162?logo=junit5&logoColor=white)](https://junit.org)
[![Maven](https://img.shields.io/badge/Maven-wrapper-C71A36?logo=apachemaven&logoColor=white)](https://maven.apache.org)
[![CI](https://github.com/mehmetgokgul/brats-onnx-java/actions/workflows/ci.yml/badge.svg)](https://github.com/mehmetgokgul/brats-onnx-java/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**A Spring Boot REST service that runs a PyTorch brain-tumour segmentation model from Java through ONNX
Runtime, checked against the PyTorch output on a reference slice.**

> **It is not a medical device and must not be used for diagnosis or any clinical decision.** This is a
> learning and portfolio project.

<img src="docs/overlay.png" width="240" alt="Predicted mask drawn over the FLAIR channel of the reference slice">

The service's answer for the reference slice: FLAIR in grey, WT red, TC green, ET blue. With JDK 25, from
the repository root:

```bash
./mvnw spring-boot:run

# in a second terminal
curl -F "slice=@export/input.bin" http://localhost:8080/api/segment -o overlay.png
```

## Results

| Measurement | Result | Criterion |
|---|---|---|
| Java vs PyTorch, max abs logit difference | **6.904602e-4** | < 1e-3 |
| Java vs PyTorch, differing mask pixels | **0 of 57600** in each of WT, TC, ET | 0 |
| Java vs Python onnxruntime, max abs logit difference | **0.0** on the development laptop | < 1e-4 |
| Predicted pixels (WT / TC / ET) | **2117 / 401 / 397** | matches the Python measurement |
| Java vs PyTorch on 30 more test slices | **17 of 30 pass**: 0 differing mask pixels in all 30, but 13 exceed the logit limit (largest 7.58e-3) | < 1e-3 and 0 pixels |
| Dice on the test set, measured in Python | **WT 0.8374** (n=1829), **TC 0.8346** (n=1222), **ET 0.8065** (n=1188) | measured, not a target |
| Inference latency, median / p95 of 100 runs | **20.113 ms / 23.902 ms** | measured, not a target |

The first four rows and the latency are for one reference slice. The 13 failures come from rounding in ONNX
Runtime's average pooling: see [the 30-slice check](docs/measurements.md#java-and-pytorch-on-30-slices). In the Dice
row, n is the number of test slices where that channel's ground truth is not empty. The training notebook averaged over all slices; its
figures are higher and cannot be reproduced with the committed weights: see
[the Dice section](docs/measurements.md#dice-on-the-test-set).

## Run it

### Maven

Requires JDK 25; Maven comes from the wrapper. On Windows call `mvnw.cmd` instead of `./mvnw`, and in
PowerShell `curl.exe` instead of `curl`. `./mvnw spring-boot:run` starts the service. The model is loaded
once at startup, and a missing model file stops the startup. Without the service, from the repository root:

```bash
./mvnw compile dependency:copy-dependencies -DoutputDirectory=target/deps

# Compares with the references and writes out/mask.png; use com.mehmetgokgul.Benchmark for the latency.
# Windows: use ';' as the classpath separator instead of ':'.
java --enable-native-access=ALL-UNNAMED -cp "target/classes:target/deps/*" com.mehmetgokgul.Main
```

### Docker

Needs only Docker, no JDK. The image build skips the tests; CI runs them in a separate job.

```bash
docker build -t brats-onnx-api .
docker run --rm -p 127.0.0.1:8080:8080 brats-onnx-api
```

### Tests

`./mvnw clean test` runs 35 tests; no data setup is needed. [CI](.github/workflows/ci.yml) runs the same
command on every push to `main` and every pull request against it. A second job builds the Docker image,
starts it and sends it the reference slice. One test sends 40 requests from 8 threads and compares every
picture with the one from a single request; it is not a load test. Instruction coverage is 67.5% over all
classes and 92.3% without `Main` and `Benchmark`, which have no tests. The build fails below 80%, a check
that leaves those two out.

### Telemetry

The official ONNX Runtime packages have usage telemetry on by default
([Privacy.md](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/Privacy.md)).

- **Docker image:** turned off with `ORT_DISABLE_TELEMETRY=1`.
- **Linux and macOS (Apple Silicon) without Docker:** on, unless you set the same variable before the start.
- **Windows without Docker:** the variable has no effect on the DLL in the Maven package. That DLL hands its
  events to Windows (ETW), and the service does not turn this off.

## API

`GET /api/health` answers `ok`. `POST /api/segment` takes one multipart part named `slice`.

### Input format

| Property | Value |
|---|---|
| Size | exactly 921600 bytes (230400 values of 4 bytes), no header |
| Type | float32, little-endian |
| Layout | NCHW `(1, 4, 240, 240)`, row by row |
| Channel order | FLAIR, T1, T1ce, T2 |
| Values | already cropped, zoomed and z-scored by `preprocess_slice` in [`01_prepare_slice.py`](kaggle/01_prepare_slice.py) |

### Responses

| Status | When |
|---|---|
| 200 | `image/png`, 240x240 overlay |
| 400 | wrong file size, a NaN or infinite value, no part named `slice`, or a broken multipart body |
| 413 | file larger than 1 MB |
| 415 | the request is not `multipart/form-data` |
| 500 | inference failed; the reason goes to the server log, not to the client |

Errors are `application/problem+json`:
`{"detail":"Expected 921600 bytes but got 691200","status":400,"title":"Bad Request"}`

## Limits

- **Local use only.** There is no authentication, HTTPS or rate limit. Started with Maven, the service
  listens on 127.0.0.1. The container listens on 0.0.0.0, and `-p 127.0.0.1:8080:8080` is what keeps it
  local; `-p 8080:8080` would open it to the network.
- **Only the size and the finiteness of the values are checked.** A big-endian file or unnormalised values can
  still get a 200 with a meaningless mask.
- **The overlay is in the cropped and zoomed frame**, not in the coordinates of the original scan.
- **Out of scope:** NIfTI reading, preprocessing in Java, resizing the input, OpenCV
  ([reasons](docs/engineering-notes.md#out-of-scope-and-why)).

## Code

| Path | What |
|---|---|
| `SegmentationModel` | owns the ONNX Runtime session, checks the output shape, wraps `OrtException` in `InferenceException` |
| `TensorLoader`, `Logits` | little-endian float32 to `float[]`; threshold and comparison |
| `MaskWriter`, `OverlayRenderer`, `TumorChannel` | the mask PNG, the overlay, channel index, colour and paint order |
| `Main`, `Benchmark` | console comparison; latency |
| `api/` | Spring Boot: entry point, model bean, controller, service, exception handler |
| `kaggle/` | Python: reference slice, ONNX export and verification, Dice, the 30 slices |
| `export/` | `unet.onnx`, reference tensors, `meta.json`, `dice.json`, `slice_comparison.json` |

## More detail

- [Engineering notes](docs/engineering-notes.md): data flow, tech stack, six findings, what is out of scope and why
- [Measurements](docs/measurements.md): reference slice, the 30-slice check, Dice in three columns, latency
- [Testing](docs/testing.md): what the tests prove, and the deliberate breaks they caught
- [Progress log](docs/progress.md): decisions, investigations and mistakes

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

## License

The code in this repository (`src/`, `kaggle/`, `pom.xml`, `Dockerfile`) is MIT licensed — see [LICENSE](LICENSE).

The license does **not** cover the BraTS-derived tensors in `export/`, the trained weights, or the
images in `docs/` (`mask.png`, `overlay.png`); those stay under the BraTS terms described above.
