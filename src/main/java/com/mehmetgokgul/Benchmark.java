package com.mehmetgokgul;

import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;

// A main, not a test: surefire would time a shared CI runner, and a benchmark has no pass or fail.
// Not JMH: one call of tens of milliseconds, so warm-up plus a consumed result is proportionate.
public class Benchmark {

    private static final String MODEL_PATH = "export/unet.onnx";
    private static final String INPUT_PATH = "export/input.bin";

    // The JIT, ONNX Runtime's first-call arenas and paging in 23 MB of weights belong to no measurement.
    private static final int WARMUP_RUNS = 10;
    private static final int TIMED_RUNS = 100;

    private static final double NANOS_PER_MILLI = 1_000_000.0;

    static void main() throws IOException {
        // Read outside every timed region: this measures inference, not the file system.
        float[] input = TensorLoader.load(INPUT_PATH);

        // One cold measurement, never an average: a second load in the same JVM is no longer cold.
        long loadStart = System.nanoTime();
        try (SegmentationModel model = new SegmentationModel(MODEL_PATH)) {
            long loadNanos = System.nanoTime() - loadStart;

            // Consumed, or dead-code elimination may delete the infer call and the loop measures nothing.
            long positiveLogits = 0;

            for (int i = 0; i < WARMUP_RUNS; i++) {
                positiveLogits += countPositive(model.infer(input));
            }

            // Every timing is kept: median and p95 need all the values, a running mean produces neither.
            // nanoTime, never currentTimeMillis, which jumps with the clock and resolves to 1-15 ms here.
            long[] timings = new long[TIMED_RUNS];
            for (int i = 0; i < TIMED_RUNS; i++) {
                long start = System.nanoTime();
                float[] logits = model.infer(input);
                timings[i] = System.nanoTime() - start;
                positiveLogits += countPositive(logits);
            }

            Arrays.sort(timings);

            System.out.println("Model load: " + millis(loadNanos) + " ms (one cold measurement)");
            System.out.println("Inference over " + TIMED_RUNS + " runs after " + WARMUP_RUNS
                    + " warm-up runs, one 240x240 slice, single request at a time:");
            System.out.println("  median: " + millis(median(timings)) + " ms");
            System.out.println("  p95   : " + millis(timings[p95Index(TIMED_RUNS)]) + " ms");
            // min and max are the check that the machine was quiet while this ran.
            System.out.println("  min   : " + millis(timings[0]) + " ms");
            System.out.println("  max   : " + millis(timings[TIMED_RUNS - 1]) + " ms");
            // Printed because p95 is nearest-rank in some tools and interpolated in others.
            System.out.println("  median = mean of the two middle values; p95 = nearest-rank, "
                    + "sorted index ceil(0.95 * n) - 1");
            System.out.println("Consumed " + positiveLogits + " positive logits (keeps infer alive)");

            // ORT's own default thread count is left alone, so the core count is what belongs beside it.
            System.out.println("Logical processors (ORT thread defaults left alone): "
                    + Runtime.getRuntime().availableProcessors());
            // Java has no API for the CPU model: that comes from Get-CimInstance Win32_Processor by hand.
            System.out.println("JVM: " + System.getProperty("java.vm.name")
                    + " " + System.getProperty("java.version")
                    + " on " + System.getProperty("os.name")
                    + " " + System.getProperty("os.arch"));
        }
    }

    // Reads every element, so the whole array is used rather than one sampled value.
    private static long countPositive(float[] logits) {
        long count = 0;
        for (float logit : logits) {
            if (logit > 0) {
                count++;
            }
        }
        return count;
    }

    // An even count has no single middle value, so the median is the mean of the two around it.
    private static double median(long[] sorted) {
        int middle = sorted.length / 2;
        if (sorted.length % 2 == 1) {
            return sorted[middle];
        }
        // 2.0, not 2: long / 2 is integer division and would drop half a nanosecond.
        return (sorted[middle - 1] + sorted[middle]) / 2.0;
    }

    // Nearest-rank: indices start at 0, so the 95th value sits at index 94.
    private static int p95Index(int count) {
        return (int) Math.ceil(0.95 * count) - 1;
    }

    // Locale.ROOT, or String.format prints 21,488 for 21.488 on a Turkish-locale machine.
    private static String millis(double nanos) {
        return String.format(Locale.ROOT, "%.3f", nanos / NANOS_PER_MILLI);
    }
}
