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
        // Same engine and version as the Python run, so these should match bit for bit.
        float[] pythonRef = TensorLoader.load(ONNX_LOGIT_PATH);

        System.out.println("Max diff= " + maxDiff(pythonRef, logitValues));

    }

    private static float maxDiff(float[] reference, float[] actual) {
        if (reference.length != actual.length) {
            throw new IllegalArgumentException("Length mismatch:\nreference= " + reference.length
                    + "\nactual= " + actual.length);
        }
        float maxDiff = 0f;
        for (int i = 0; i < reference.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(reference[i] - actual[i]));
        }
        return maxDiff;
    }

    /*public static void testLoad(float[] floats) {
        System.out.println("The length: " + floats.length);
        System.out.println("First 3 element: " + floats[0] + ", " + floats[1] + ", " + floats[2]);

        float min = Float.MAX_VALUE;
        float max = -Float.MAX_VALUE;
        for (float v : floats) {
            min = Math.min(min, v);
            max = Math.max(max, v);
        }
        System.out.println("Min element: " + min + "\nMax element: " + max);

        int n = 0, c = 2, h = 120, w = 120;
        int index = ((n * 4 + c) * 240 + h) * 240 + w;   // = 2*57600 + 120*240 + 120
        // NCHW 4D -> 1D index: index = n * (C * H * W) + c * (H * W) + h * W + w
        System.out.println("Coordinate [0, 2, 120, 120]: " + floats[index]);              // 0.7319336
    }*/
}

