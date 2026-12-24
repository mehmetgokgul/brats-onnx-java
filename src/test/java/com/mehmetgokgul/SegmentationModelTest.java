package com.mehmetgokgul;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

class SegmentationModelTest {

    // Repeated from Main on purpose: this test verifies the inference path, not Main's wiring.
    private static final String MODEL_PATH = "export/unet.onnx";
    private static final String INPUT_PATH = "export/input.bin";
    private static final String ONNX_LOGIT_PATH = "export/logits_onnx.bin";
    private static final String TORCH_LOGIT_PATH = "export/logits_torch.bin";

    // Same engine, version and graph as the Python run, so only float noise is expected. Not
    // equality: ORT's CPU kernels pick the summation order by instruction set and thread count,
    // and float addition is not associative, so this figure belongs to the machine, not to the
    // code. Measured 0.0 here and 1.5258789e-5 on the GitHub Actions runner, which is the second
    // machine the project has run on. 1e-4 leaves about 6.5x headroom over that measurement and
    // is still 10x tighter than the acceptance criterion below.
    private static final float ONNX_TOLERANCE = 1e-4f;

    // The project's written acceptance criterion. Observed on this slice: 6.904602e-4.
    private static final float TORCH_TOLERANCE = 1e-3f;

    // Absolute counts measured on the Python side (docs/progress.md, "Reference slice"). The mask comparison
    // below only shows that Java and PyTorch agree, so it would stay green if toMask inverted the
    // threshold for both; these numbers would not. They hold for the Java logits as well because
    // the logit closest to 0 on this slice is 4.67e-3, about 7x the largest Java-PyTorch
    // difference, so no pixel can cross the threshold.
    private static final Map<TumorChannel, Integer> PREDICTED_PIXELS = Map.of(
            TumorChannel.WT, 2117,
            TumorChannel.TC, 401,
            TumorChannel.ET, 397);

    private static float[] javaLogits, pythonRef, torchRef;

    // Loading the model is expensive, and all three tests compare the same logits.
    @BeforeAll
    static void runInferenceOnce() throws IOException {
        // Checked before the session opens, so a missing file fails with its own message.
        requireFile(MODEL_PATH);
        requireFile(INPUT_PATH);
        requireFile(ONNX_LOGIT_PATH);
        requireFile(TORCH_LOGIT_PATH);

        // Local, not a field: no test looks at the input, it only passes through infer.
        float[] input = TensorLoader.load(INPUT_PATH);
        pythonRef = TensorLoader.load(ONNX_LOGIT_PATH);
        torchRef = TensorLoader.load(TORCH_LOGIT_PATH);

        // infer returns a plain float[], which stays valid after the session closes. That is why
        // the model is closed here and no @AfterAll is needed.
        try (SegmentationModel model = new SegmentationModel(MODEL_PATH)) {
            javaLogits = model.infer(input);
        }
    }

    // isRegularFile, not exists: a directory of the same name would pass exists and then fail in
    // readAllBytes. The paths above are relative, so the message carries the absolute one.
    private static void requireFile(String path) {
        Path file = Path.of(path);
        if (!Files.isRegularFile(file)) {
            fail("Reference file is missing: " + file.toAbsolutePath());
        }
    }

    @Test
    void javaLogitsMatchThePythonOnnxReference() {
        float diff = Logits.maxDiff(pythonRef, javaLogits);
        assertTrue(diff < ONNX_TOLERANCE,
                () -> "max |Java - Python ONNX| = " + diff + ", tolerance " + ONNX_TOLERANCE);
    }

    @Test
    void javaLogitsMatchPyTorchWithinTheAcceptanceCriterion() {
        float diff = Logits.maxDiff(torchRef, javaLogits);
        assertTrue(diff < TORCH_TOLERANCE,
                () -> "max |Java - PyTorch| = " + diff + ", tolerance " + TORCH_TOLERANCE);
    }

    @Test
    void javaAndPyTorchMasksAgreeOnEveryPixel() {
        boolean[] javaMask = Logits.toMask(javaLogits);
        boolean[] torchMask = Logits.toMask(torchRef);
        int pixelsPerChannel = SegmentationModel.pixelsPerChannel();

        // From values(), not the three constants by name, so a new channel cannot go unchecked.
        List<Executable> checks = new ArrayList<>();
        for (TumorChannel channel : TumorChannel.values()) {
            checks.add(() -> assertEquals(0,
                    Logits.countDifferentPixels(torchMask, javaMask, channel.index(), pixelsPerChannel),
                    channel + " differs from the PyTorch mask"));
        }

        // assertAll runs every check even after one fails, so the report shows whether one channel
        // or all three went wrong.
        assertAll(checks);
    }
    @Test
    void predictedPixelCountsMatchThePythonMeasurement() {
        boolean[] javaMask = Logits.toMask(javaLogits);
        int pixelsPerChannel = SegmentationModel.pixelsPerChannel();

        List<Executable> checks = new ArrayList<>();
        for (TumorChannel channel : TumorChannel.values()) {
            // Counted here rather than through a production helper, so a wrong index formula in the
            // main code cannot hide behind the same formula in the test.
            int start = channel.index() * pixelsPerChannel;
            int painted = 0;
            for (int i = start; i < start + pixelsPerChannel; i++) {
                if (javaMask[i]) {
                    painted++;
                }
            }

            int measured = painted;
            checks.add(() -> assertEquals(PREDICTED_PIXELS.get(channel), measured,
                    channel + " predicted pixel count"));
        }

        assertAll(checks);
    }
}
