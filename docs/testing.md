# Testing

Back to the [README](../README.md).

35 tests in eight classes:

- `SegmentationModelTest` loads the model once, runs inference and compares against both references.
- `LogitsTest`, `MaskWriterTest`, `OverlayRendererTest` and `TensorLoaderTest` use arrays small enough to work
  out by hand and never touch the model.
- `SegmentationControllerTest` checks status codes and error bodies with a mocked service.
- `SegmentationApiTest` sends the reference slice through the whole application and compares the returned
  overlay, pixel by pixel, with the one drawn from the PyTorch logits.
- `ConcurrentRequestsTest` sends 40 requests from 8 threads to the real model over a real port. Each picture
  must equal the one a single request gets.

## Deliberate breaks

A test that has only ever been green has not been shown to test anything. These breaks were made on purpose,
and each one was caught:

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

The breaks for the API tests, including the NaN check, the logit check and the 500 body, are in
[step 18](progress.md#step-18--tests-for-the-api).

The `MaskWriter` test uses a 4x2 mask, not 240x240: on a square image a transposed `setRGB` gives a rotated
picture without throwing, so only the eye would catch it.

The breaks for the concurrency test, including one it misses about half the time, are in the
[progress log](progress.md#update--concurrent-requests-and-the-docker-image-in-ci). **It is not a load test:** it
checks that requests do not mix, and says nothing about speed or capacity.

## Coverage

Instruction coverage is 67.5% over all classes, and 92.3% without `Main` and `Benchmark`, which have no
tests. The build fails below 80%. That check leaves the two classes out; the JaCoCo report still shows them.
A run of a single test class covers too little to pass, so add `-Djacoco.haltOnFailure=false`:

```bash
./mvnw clean test -Dtest=LogitsTest -Djacoco.haltOnFailure=false
```
