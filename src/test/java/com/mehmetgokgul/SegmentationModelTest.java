package com.mehmetgokgul;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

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
    // and float addition is not associative, so another machine may differ by about 1e-6.
    private static final float ONNX_TOLERANCE = 1e-5f;

    // The project's written acceptance criterion. Observed on this slice: 6.904602e-4.
    private static final float TORCH_TOLERANCE = 1e-3f;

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
}
