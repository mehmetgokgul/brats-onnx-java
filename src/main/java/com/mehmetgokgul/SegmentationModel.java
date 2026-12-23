package com.mehmetgokgul;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Map;

public final class SegmentationModel implements AutoCloseable {
    private static final int IMAGE_SIZE = 240;
    // NCHW: 1 slice, 4 MRI channels (FLAIR/T1/T1ce/T2), 240x240 after crop + zoom.
    private static final long[] INPUT_SHAPE = {1, 4, IMAGE_SIZE, IMAGE_SIZE};
    private static final long[] OUTPUT_SHAPE = {1, TumorChannel.values().length, IMAGE_SIZE, IMAGE_SIZE};
    private final OrtEnvironment ortEnvironment;
    private final OrtSession ortSession;

    public SegmentationModel(String modelPath) {
        // getEnvironment() hands out one shared instance per JVM; this class borrows it.
        ortEnvironment = OrtEnvironment.getEnvironment();
        // Plain try, not try-with-resources: the session outlives this call and is closed by close().
        try {
            ortSession = ortEnvironment.createSession(modelPath);
        } catch (OrtException e) {
            throw new InferenceException("Could not load the ONNX model from " + modelPath, e);
        }
    }

    // A copy, so a caller cannot change the constant through the returned array.
    public static long[] outputShape() {
        return OUTPUT_SHAPE.clone();
    }

    public float[] infer(float[] input) {
        // Both resources live only for this call. FloatBuffer.wrap avoids copying the 900 KB input.
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(ortEnvironment,
                FloatBuffer.wrap(input), INPUT_SHAPE);
             // "image" and "logits" are the names I gave the graph during the ONNX export.
             OrtSession.Result result = ortSession.run(Map.of("image", inputTensor))) {

            // result owns this tensor and closes it along with itself, so it gets no try-with-resources
            // of its own. IntelliJ still warns, because it cannot see who owns what.
            OnnxTensor logits = (OnnxTensor) result.get("logits").orElseThrow();

            // The export left the output dims dynamic ([?, 3, ?, ?]), so read the real shape instead of assuming it.
            long[] outputShape = logits.getInfo().getShape();
            if (!Arrays.equals(outputShape, OUTPUT_SHAPE)) {
                throw new IllegalStateException("Expected " + Arrays.toString(OUTPUT_SHAPE)
                        + " but the model returned " + Arrays.toString(outputShape));
            }

            FloatBuffer logitBuffer = logits.getFloatBuffer();
            float[] logitValues = new float[logitBuffer.remaining()];
            logitBuffer.get(logitValues);
            return logitValues;

            // Covers both the body and the close() of the two resources above.
        } catch (OrtException e) {
            throw new InferenceException("Inference failed on an input of "
                    + input.length + " floats", e);
        }
    }

    public static int imageHeight() {
        return IMAGE_SIZE;
    }

    public static int imageWidth() {
        return IMAGE_SIZE;
    }

    public static int pixelsPerChannel() {
        return imageWidth() * imageHeight();
    }

    public static int inputLength() {
        long total = 1;
        for (long dimension : INPUT_SHAPE) {
            total *= dimension;
        }
        return Math.toIntExact(total);
    }

    // Closes the session only: the environment is shared, so closing it would break other sessions.
    @Override
    public void close() {
        try {
            ortSession.close();
        } catch (OrtException e) {
            throw new InferenceException("Could not close the ONNX session", e);
        }
    }
}
