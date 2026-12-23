package com.mehmetgokgul;

import ai.onnxruntime.OrtEnvironment;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.MapperFeature;
import tools.jackson.databind.SerializationFeature;
import tools.jackson.databind.json.JsonMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Compares Java with PyTorch on the slices from kaggle/04_prepare_slices.py. A program, not a test: the
 * slices are BraTS data and are not in the repository, so CI cannot run it. The name keeps Surefire away.
 */
public class SliceComparison {
    private static final String MODEL_PATH = "export/unet.onnx";
    private static final Path SLICES_DIR = Path.of("out/slices");
    private static final Path RESULT_PATH = Path.of("export/slice_comparison.json");

    // The project's acceptance criterion, the same as in SegmentationModelTest.
    private static final float TORCH_TOLERANCE = 1e-3f;

    record DifferingPixel(String slice, TumorChannel channel, int row, int column,
                          float pytorchLogit, float javaLogit) {
    }

    record SliceResult(String slice, String group, boolean passed, float maxAbsLogitDiff,
                       Map<TumorChannel, Integer> differingPixels,
                       float pytorchLogitClosestToZero, float javaLogitClosestToZero) {
    }

    record Report(String criterion, int slices, int passed, int failed, Map<String, Object> java,
                  JsonNode pytorch, List<SliceResult> results, List<DifferingPixel> differingPixels) {
    }

    static void main() throws IOException {
        // Jackson 3 sorts properties by name by default; the declared order reads better.
        JsonMapper json = JsonMapper.builder()
                .disable(MapperFeature.SORT_PROPERTIES_ALPHABETICALLY)
                .enable(SerializationFeature.INDENT_OUTPUT)
                .build();
        JsonNode manifest = json.readTree(Files.readString(SLICES_DIR.resolve("slices.json")));

        List<SliceResult> results = new ArrayList<>();
        List<DifferingPixel> differing = new ArrayList<>();
        try (SegmentationModel model = new SegmentationModel(MODEL_PATH)) {
            for (JsonNode slice : manifest.get("slices")) {
                String name = slice.get("slice").asString();
                float[] torch = load(slice.get("logits_torch"));
                float[] java = model.infer(load(slice.get("input")));
                SliceResult result = compare(name, slice.get("group").asString(), torch, java);
                results.add(result);
                differing.addAll(findDifferingPixels(name, torch, java));
                System.out.println(result);
            }
        }

        int passed = (int) results.stream().filter(SliceResult::passed).count();
        Report report = new Report("max abs logit difference < 1e-3 and 0 differing pixels in WT, TC and ET",
                results.size(), passed, results.size() - passed, environment(),
                manifest.get("versions"), results, differing);
        Files.writeString(RESULT_PATH, json.writeValueAsString(report) + "\n");
        System.out.println(passed + " of " + results.size() + " slices passed, written to " + RESULT_PATH);
    }

    private static float[] load(JsonNode entry) throws IOException {
        return TensorLoader.load(SLICES_DIR.resolve(entry.get("file").asString()).toString());
    }

    private static SliceResult compare(String name, String group, float[] torch, float[] java) {
        boolean[] torchMask = Logits.toMask(torch);
        boolean[] javaMask = Logits.toMask(java);
        Map<TumorChannel, Integer> differingPixels = new LinkedHashMap<>();
        for (TumorChannel channel : TumorChannel.values()) {
            differingPixels.put(channel, Logits.countDifferentPixels(torchMask, javaMask,
                    channel.index(), SegmentationModel.pixelsPerChannel()));
        }
        float maxDiff = Logits.maxDiff(torch, java);
        boolean passed = maxDiff < TORCH_TOLERANCE
                && differingPixels.values().stream().allMatch(count -> count == 0);
        return new SliceResult(name, group, passed, maxDiff, differingPixels,
                closestToZero(torch), closestToZero(java));
    }

    private static List<DifferingPixel> findDifferingPixels(String name, float[] torch, float[] java) {
        boolean[] torchMask = Logits.toMask(torch);
        boolean[] javaMask = Logits.toMask(java);
        int width = SegmentationModel.imageWidth();
        List<DifferingPixel> pixels = new ArrayList<>();
        for (TumorChannel channel : TumorChannel.values()) {
            int start = channel.index() * SegmentationModel.pixelsPerChannel();
            for (int pixel = 0; pixel < SegmentationModel.pixelsPerChannel(); pixel++) {
                int i = start + pixel;
                if (torchMask[i] != javaMask[i]) {
                    pixels.add(new DifferingPixel(name, channel, pixel / width, pixel % width,
                            torch[i], java[i]));
                }
            }
        }
        return pixels;
    }

    private static float closestToZero(float[] logits) {
        float closest = logits[0];
        for (float logit : logits) {
            if (Math.abs(logit) < Math.abs(closest)) {
                closest = logit;
            }
        }
        return closest;
    }

    private static Map<String, Object> environment() {
        Map<String, Object> facts = new LinkedHashMap<>();
        facts.put("java", System.getProperty("java.version"));
        facts.put("onnxruntime", OrtEnvironment.getEnvironment().getVersion());
        facts.put("os", System.getProperty("os.name") + " " + System.getProperty("os.arch"));
        facts.put("logicalProcessors", Runtime.getRuntime().availableProcessors());
        return facts;
    }
}
