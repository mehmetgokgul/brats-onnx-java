package com.mehmetgokgul;

import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;

// A main, not a JUnit test. Surefire would run a test on every build and in CI, where a shared
// runner's timings are noise, and a benchmark has no pass or fail to report.
//
// Not JMH either. JMH is the right tool for a microbenchmark, but this measurement is one README
// line about a single call that takes tens of milliseconds, so warm-up plus a consumed result is
// proportionate. The README says JMH was not used.
public class Benchmark {

    private static final String MODEL_PATH = "export/unet.onnx";
    private static final String INPUT_PATH = "export/input.bin";

    // The JIT needs the hot path interpreted, then C1, then C2 before it settles; ONNX Runtime
    // allocates its arenas on the first call; and the 23 MB of weights have to be paged in. All of
    // that belongs to the warm-up, not to the measurement.
    private static final int WARMUP_RUNS = 10;
    private static final int TIMED_RUNS = 100;

    private static final double NANOS_PER_MILLI = 1_000_000.0;

    static void main() throws IOException {
        // Read outside every timed region: this measures inference, not the file system.
        float[] input = TensorLoader.load(INPUT_PATH);

        // Model load is measured on its own and reported as a single number. It is a cold cost —
        // native library load, session creation, graph optimisation — and a second load in the same
        // JVM is no longer cold, so averaging it would measure the wrong thing.
        long loadStart = System.nanoTime();
        try (SegmentationModel model = new SegmentationModel(MODEL_PATH)) {
            long loadNanos = System.nanoTime() - loadStart;

            // The returned array has to be consumed, or dead-code elimination is free to delete the
            // infer call and the loop would measure an empty body. JMH's Blackhole is the proper
            // tool; here a value that reaches a print at the end does the same job.
            long positiveLogits = 0;

            for (int i = 0; i < WARMUP_RUNS; i++) {
                positiveLogits += countPositive(model.infer(input));
            }

            // Every timing is kept, because median and p95 need all the values; a running mean
            // cannot produce either. nanoTime, never currentTimeMillis: nanoTime is the monotonic
            // elapsed-time clock, while currentTimeMillis can jump when the system clock is adjusted
            // and resolves to roughly 1-15 ms on Windows, the same order as one inference.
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
            System.out.println("  min   : " + millis(timings[0]) + " ms");
            System.out.println("  max   : " + millis(timings[TIMED_RUNS - 1]) + " ms");
            // Both definitions are printed because they are not the only ones in use: p95 means
            // nearest-rank in some tools and linear interpolation in others, and the number moves by
            // a whole sample between them.
            System.out.println("  median = mean of the two middle values; p95 = nearest-rank, "
                    + "sorted index ceil(0.95 * n) - 1");
            // min and max are the check that the machine was quiet while this ran.
            System.out.println("Consumed " + positiveLogits + " positive logits (keeps infer alive)");

            // ONNX Runtime's own default thread count is left in place, so the core count is the
            // only honest thing to report next to it. Java has no API for the CPU model; that line
            // comes from Get-CimInstance Win32_Processor and is pasted into the README by hand.
            System.out.println("Logical processors (ORT thread defaults left alone): "
                    + Runtime.getRuntime().availableProcessors());
            System.out.println("JVM: " + System.getProperty("java.vm.name")
                    + " " + System.getProperty("java.version")
                    + " on " + System.getProperty("os.name")
                    + " " + System.getProperty("os.arch"));
        }
    }

    // Reads every element, so the whole array is genuinely used rather than one sampled value.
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
        return (sorted[middle - 1] + sorted[middle]) / 2.0;
    }

    private static int p95Index(int count) {
        return (int) Math.ceil(0.95 * count) - 1;
    }

    // Locale.ROOT, not the default locale: String.format would otherwise print 21,488 for 21.488
    // on a Turkish machine, and a measurement that changes shape with the machine's language cannot
    // be pasted into a README.
    private static String millis(double nanos) {
        return String.format(Locale.ROOT, "%.3f", nanos / NANOS_PER_MILLI);
    }
}
