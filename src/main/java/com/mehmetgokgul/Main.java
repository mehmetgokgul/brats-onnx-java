package com.mehmetgokgul;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Map;

import ai.onnxruntime.*;

public class Main {

    private static final String MODEL_PATH = "export/unet.onnx";
    private static final String INPUT_PATH = "export/input.bin";
    private static final String ONNX_LOGIT_PATH = "export/logits_onnx.bin";

    // NCHW: 1 slice, 4 MRI channels (FLAIR/T1/T1ce/T2), 240x240 after crop + zoom.
    private static final long[] INPUT_SHAPE = {1, 4, 240, 240};
    private static final long[] OUTPUT_SHAPE = {1, 3, 240, 240};

    static void main() throws IOException, OrtException {
        float[] input = TensorLoader.load(INPUT_PATH);
        float[] pythonRef = TensorLoader.load(ONNX_LOGIT_PATH);
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        // Declared out here so it outlives the try. No `= null` needed: with no catch, reaching
        // past the try means the body ran and assigned it.
        float[] logitValues;

        // All three hold native memory. One try-with-resources closes them in reverse order.
        try (OrtSession session = env.createSession(MODEL_PATH, new OrtSession.SessionOptions());
             OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), INPUT_SHAPE);
             // "image" and "logits" are the names I gave the graph during the ONNX export.
             OrtSession.Result result = session.run(Map.of("image", inputTensor))) {

            // result owns this tensor and closes it along with itself, so it gets no try-with-resources
            // of its own. IntelliJ still warns, because it cannot see who owns what.
            OnnxTensor logits = (OnnxTensor) result.get("logits").orElseThrow();

            // The export left the output dims dynamic ([?, 3, ?, ?]), so read the real shape instead of assuming it.
            long[] outputShape = logits.getInfo().getShape();
            System.out.println("Output shape: " + Arrays.toString(outputShape));

            if (!Arrays.equals(outputShape, OUTPUT_SHAPE)) {
                throw new IllegalStateException("Expected " + Arrays.toString(OUTPUT_SHAPE)
                        + " but the model returned " + Arrays.toString(outputShape));
            }

            FloatBuffer logitBuffer = logits.getFloatBuffer();
            logitValues = new float[logitBuffer.remaining()];
            logitBuffer.get(logitValues);
            System.out.println("Logits length: " + logitValues.length);
        }
        // same ORT version as the Python run, so expect float noise at most
        System.out.println("Max diff= " + maxDiff(pythonRef, logitValues));

    }

    private static float maxDiff(float[] reference, float[] actual) {
        if (reference.length != actual.length) {
            throw new IllegalArgumentException("Length mismatch:\nreference= " + reference.length
                    + "\nactual= " + actual.length);
        }
        float largest = 0f;
        for (int i = 0; i < reference.length; i++) {
            largest = Math.max(largest, Math.abs(reference[i] - actual[i]));
        }
        return largest;
    }
}

