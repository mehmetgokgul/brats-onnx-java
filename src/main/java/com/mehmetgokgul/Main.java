package com.mehmetgokgul;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;

import ai.onnxruntime.*;

public class Main {

    private static final String MODEL_PATH = "export/unet.onnx";
    private static final String INPUT_PATH = "export/input.bin";
    private static final String ONNX_LOGIT_PATH = "export/logits_onnx.bin";
    private static final String TORCH_LOGIT_PATH = "export/logits_torch.bin";

    // NCHW: 1 slice, 4 MRI channels (FLAIR/T1/T1ce/T2), 240x240 after crop + zoom.
    private static final long[] INPUT_SHAPE = {1, 4, 240, 240};
    private static final long[] OUTPUT_SHAPE = {1, 3, 240, 240};
    private static final int IMAGE_WIDTH = 240;
    private static final int IMAGE_HEIGHT = 240;
    private static final int PIXELS_PER_CHANNEL = IMAGE_HEIGHT * IMAGE_WIDTH;
    // Output channel order from the export.
    private static final String[] CHANNEL_NAMES = {"WT", "TC", "ET"};
    private static final String OUT_PATH = "out/mask.png";
    private static final int[] CHANNEL_COLORS = {0xFF0000, 0x00FF00, 0x0000FF};

    static void main() throws IOException, OrtException {
        float[] input = TensorLoader.load(INPUT_PATH);
        float[] pythonRef = TensorLoader.load(ONNX_LOGIT_PATH);
        float[] torchRef = TensorLoader.load(TORCH_LOGIT_PATH);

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
        // Same ORT version as the Python run, so expect float noise at most
        System.out.println("Max diff vs Python ONNX= " + maxDiff(pythonRef, logitValues));
        System.out.println("Max diff vs PyTorch= " + maxDiff(torchRef, logitValues));

        boolean[] javaMask = toMask(logitValues);
        boolean[] torchMask = toMask(torchRef);
        for (int channel = 0; channel < CHANNEL_NAMES.length; channel++) {
            System.out.println(CHANNEL_NAMES[channel] + " differ= "
                    + countDifferentPixels(torchMask, javaMask, channel) + " / " + PIXELS_PER_CHANNEL);
        }
        writeMaskPng(javaMask, OUT_PATH);
        System.out.println("maskPng is written, the path: " + OUT_PATH);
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

    private static boolean[] toMask(float[] logits) {
        boolean[] tumors = new boolean[logits.length];
        for (int i = 0; i < logits.length; i++) {
            // sigmoid(x) > 0.5 is the same test as x > 0, and skipping it avoids float rounding near 0.5.
            tumors[i] = logits[i] > 0;
        }
        return tumors;
    }

    private static int countDifferentPixels(boolean[] reference, boolean[] actual, int channel) {
        if (reference.length != actual.length) {
            throw new IllegalArgumentException("Length mismatch:" + reference.length + " != " + actual.length);
        }
        // NCHW with N = 1: each channel is one contiguous block of 240x240 values.
        int start = channel * PIXELS_PER_CHANNEL;
        int end = start + PIXELS_PER_CHANNEL;
        int count = 0;
        for (int i = start; i < end; i++) {
            if (reference[i] != actual[i]) {
                count++;
            }
        }
        return count;
    }

    private static void writeMaskPng(boolean[] mask, String path) throws IOException {
        Path file = Path.of(path);
        Path directory = file.getParent();
        // getParent() is null for a bare file name, and that needs no directory created.
        if (directory != null) {
            Files.createDirectories(directory);
        }

        BufferedImage image = new BufferedImage(IMAGE_WIDTH, IMAGE_HEIGHT, BufferedImage.TYPE_INT_RGB);

        // Drawn in CHANNEL_NAMES order, outer region first (WT, TC, ET): setRGB replaces a pixel, so
        // the inner region wins where they overlap. Reordering the arrays would hide a channel silently.
        for (int channel = 0; channel < CHANNEL_NAMES.length; channel++) {
            for (int row = 0; row < IMAGE_HEIGHT; row++) {
                for (int col = 0; col < IMAGE_WIDTH; col++) {
                    int index = channel * PIXELS_PER_CHANNEL + row * IMAGE_WIDTH + col;
                    if (mask[index]) {
                        image.setRGB(col, row, CHANNEL_COLORS[channel]);
                    }
                }
            }
        }

        boolean written = ImageIO.write(image, "png", file.toFile());
        if (!written) {
            throw new IOException("No PNG encoder found for path: " + path);
        }
    }

}
