package com.mehmetgokgul;

import java.io.IOException;
import java.util.Arrays;

import ai.onnxruntime.OrtException;

public class Main {

    private static final String MODEL_PATH = "export/unet.onnx";
    private static final String INPUT_PATH = "export/input.bin";
    private static final String ONNX_LOGIT_PATH = "export/logits_onnx.bin";
    private static final String TORCH_LOGIT_PATH = "export/logits_torch.bin";

    private static final String OUT_PATH = "out/mask.png";

    static void main() throws IOException, OrtException {
        float[] input = TensorLoader.load(INPUT_PATH);
        float[] pythonRef = TensorLoader.load(ONNX_LOGIT_PATH);
        float[] torchRef = TensorLoader.load(TORCH_LOGIT_PATH);

        // Declared out here so it outlives the try. No `= null` needed: with no catch, reaching
        // past the try means the body ran and assigned it.
        float[] logitValues;
        try (SegmentationModel model = new SegmentationModel(MODEL_PATH)) {
            logitValues = model.infer(input);
        }

        // infer() already compared this against the shape the model reported at runtime.
        System.out.println("Output shape: " + Arrays.toString(SegmentationModel.outputShape()));
        System.out.println("Logits length: " + logitValues.length);

        // Same ORT version as the Python run, so expect float noise at most
        System.out.println("Max diff vs Python ONNX= " + Logits.maxDiff(pythonRef, logitValues));
        System.out.println("Max diff vs PyTorch= " + Logits.maxDiff(torchRef, logitValues));

        boolean[] javaMask = Logits.toMask(logitValues);
        boolean[] torchMask = Logits.toMask(torchRef);
        for (TumorChannel channel : TumorChannel.values()) {
            System.out.println(channel + " differ= "
                    + Logits.countDifferentPixels(torchMask, javaMask, channel.index(),
                    SegmentationModel.pixelsPerChannel()) + " / " + SegmentationModel.pixelsPerChannel());
        }
        MaskWriter.write(javaMask, SegmentationModel.imageWidth(),
                SegmentationModel.imageHeight(), OUT_PATH);
        System.out.println("maskPng is written, the path: " + OUT_PATH);
    }
}
