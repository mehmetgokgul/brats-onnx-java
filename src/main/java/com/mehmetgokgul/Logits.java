package com.mehmetgokgul;

public final class Logits {
    private Logits() {
    }

    public static float maxDiff(float[] reference, float[] actual) {
        requireSameLength(reference.length, actual.length);

        float largest = 0f;
        for (int i = 0; i < reference.length; i++) {
            largest = Math.max(largest, Math.abs(reference[i] - actual[i]));
        }
        return largest;
    }

    public static boolean[] toMask(float[] logits) {
        boolean[] tumors = new boolean[logits.length];
        for (int i = 0; i < logits.length; i++) {
            // sigmoid(x) > 0.5 is the same test as x > 0, and skipping it avoids float rounding near 0.5.
            tumors[i] = logits[i] > 0;
        }
        return tumors;
    }

    public static int countDifferentPixels(boolean[] reference, boolean[] actual,
                                           int channel, int pixelsPerChannel) {
        requireSameLength(reference.length, actual.length);
        // NCHW with N = 1: each channel is one contiguous block of pixelsPerChannel values.
        int start = channel * pixelsPerChannel;
        int end = start + pixelsPerChannel;
        // Without this a channel past the last one reads out of bounds, or worse, a pixelsPerChannel
        // that does not match the arrays silently compares part of the wrong channel.
        if (channel < 0 || end > reference.length) {
            throw new IllegalArgumentException("Channel " + channel + " covers [" + start + ", "
                    + end + ") but the arrays hold " + reference.length + " values");
        }

        int count = 0;
        for (int i = start; i < end; i++) {
            if (reference[i] != actual[i]) {
                count++;
            }
        }
        return count;
    }

    private static void requireSameLength(int referenceLength, int actualLength) {
        if (referenceLength != actualLength) {
            throw new IllegalArgumentException("Length mismatch: " +
                    referenceLength + " != " + actualLength);
        }
    }
}
