package com.mehmetgokgul;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

// No model here: the inference test compares two masks that both come out of toMask, so a flipped
// comparison inside toMask would cancel out and leave it green. These checks pin the methods
// against values worked out by hand instead.
class LogitsTest {

    private static final int PIXELS_PER_CHANNEL = 4;

    @Test
    void toMaskMarksOnlyStrictlyPositiveLogits() {
        // -0.0f and 0f are background: the PyTorch side uses a strict >, and Float.MIN_VALUE is the
        // smallest positive float, not the most negative one.
        float[] logits = {1f, 0f, -1f, Float.MIN_VALUE, -0.0f, -1e-7f};
        boolean[] expected = {true, false, false, true, false, false};

        assertArrayEquals(expected, Logits.toMask(logits));
    }

    @Test
    void countDifferentPixelsCountsTheGivenChannelOnly() {
        // Three channels of four pixels. Channel 1 differs at its pixels 0 and 2, nothing else does.
        boolean[] reference = {
                true, false, true, false,
                true, true, false, false,
                false, false, true, true};
        boolean[] actual = {
                true, false, true, false,
                false, true, true, false,
                false, false, true, true};

        assertAll(
                () -> assertEquals(0, Logits.countDifferentPixels(reference, actual, 0, PIXELS_PER_CHANNEL)),
                () -> assertEquals(2, Logits.countDifferentPixels(reference, actual, 1, PIXELS_PER_CHANNEL)),
                () -> assertEquals(0, Logits.countDifferentPixels(reference, actual, 2, PIXELS_PER_CHANNEL)));
    }

    @Test
    void countDifferentPixelsRejectsAChannelOutsideTheArrays() {
        boolean[] threeChannels = new boolean[3 * PIXELS_PER_CHANNEL];

        IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class,
                () -> Logits.countDifferentPixels(threeChannels, threeChannels, 3, PIXELS_PER_CHANNEL));

        assertTrue(thrown.getMessage().contains("Channel 3"), thrown::getMessage);
    }

    @Test
    void maxDiffReturnsTheLargestAbsoluteDifference() {
        // The largest difference is negative before Math.abs, so dropping abs would return 1.
        assertEquals(3f, Logits.maxDiff(new float[]{1f, -5f}, new float[]{2f, -2f}));
    }

    @Test
    void maxDiffRejectsArraysOfDifferentLength() {
        IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class,
                () -> Logits.maxDiff(new float[]{1f}, new float[]{1f, 2f}));

        assertTrue(thrown.getMessage().contains("1 != 2"), thrown::getMessage);
    }
}
