package com.mehmetgokgul;

import org.junit.jupiter.api.Test;

import java.awt.image.BufferedImage;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OverlayRendererTest {

    // Deliberately not square, for the same reason as in MaskWriterTest: on 240x240 a row/column
    // swap transposes the image without throwing.
    private static final int WIDTH = 4;
    private static final int HEIGHT = 2;
    private static final int PIXELS_PER_CHANNEL = WIDTH * HEIGHT;

    // getRGB returns the alpha byte set on an opaque image, so compare the colour bits only.
    private static final int COLOUR_BITS = 0xFFFFFF;
    private static final int BLACK = 0x000000;

    // Row-major 0..7: row 0 is 0..3, row 1 is 4..7. Min is 0 and max is 7.
    private static final float[] RAMP = {0, 1, 2, 3, 4, 5, 6, 7};

    @Test
    void greyScaleIsExactOnA4x2Image() {
        BufferedImage image = OverlayRenderer.render(RAMP, noMask(), WIDTH, HEIGHT);

        // Written out as literals, not recomputed: k * 255 / 7 rounded is 0, 36, 73, 109, 146, 182,
        // 219, 255, and each value g is packed as g<<16 | g<<8 | g (36 = 0x24, 73 = 0x49, ...).
        assertAll(
                () -> assertEquals(WIDTH, image.getWidth(), "width"),
                () -> assertEquals(HEIGHT, image.getHeight(), "height"),
                () -> assertEquals(0x000000, colourAt(image, 0, 0), "min maps to 0"),
                () -> assertEquals(0x242424, colourAt(image, 1, 0)),
                () -> assertEquals(0x494949, colourAt(image, 2, 0)),
                () -> assertEquals(0x6D6D6D, colourAt(image, 3, 0)),
                () -> assertEquals(0x929292, colourAt(image, 0, 1)),
                () -> assertEquals(0xB6B6B6, colourAt(image, 1, 1)),
                () -> assertEquals(0xDBDBDB, colourAt(image, 2, 1)),
                () -> assertEquals(0xFFFFFF, colourAt(image, 3, 1), "max maps to 255"));
    }

    @Test
    void maskedPixelGetsTheChannelColourAndOthersKeepTheirGrey() {
        boolean[] mask = noMask();
        mask[indexOf(TumorChannel.WT, 2, 1)] = true;

        BufferedImage image = OverlayRenderer.render(RAMP, mask, WIDTH, HEIGHT);

        assertAll(
                () -> assertEquals(TumorChannel.WT.rgb(), colourAt(image, 2, 1), "masked pixel"),
                () -> assertEquals(0x000000, colourAt(image, 0, 0), "unmasked pixel"),
                () -> assertEquals(0x6D6D6D, colourAt(image, 3, 0), "unmasked pixel in the other row"));
    }

    @Test
    void innerRegionWinsWhereChannelsOverlap() {
        boolean[] mask = noMask();
        mask[indexOf(TumorChannel.WT, 1, 1)] = true;
        mask[indexOf(TumorChannel.TC, 1, 1)] = true;
        mask[indexOf(TumorChannel.ET, 1, 1)] = true;

        BufferedImage image = OverlayRenderer.render(RAMP, mask, WIDTH, HEIGHT);

        assertEquals(TumorChannel.ET.rgb(), colourAt(image, 1, 1));
    }

    // Regression test, not a guard test: without the min == max guard 0/0 is NaN, and
    // Math.round(NaN) is 0, so the image is black anyway. Deleting the guard keeps this green.
    @Test
    void constantPlaneRendersBlackWithoutThrowing() {
        float[] constant = new float[PIXELS_PER_CHANNEL];
        Arrays.fill(constant, 3.0f);

        BufferedImage image = OverlayRenderer.render(constant, noMask(), WIDTH, HEIGHT);

        assertAll(
                () -> assertEquals(BLACK, colourAt(image, 0, 0)),
                () -> assertEquals(BLACK, colourAt(image, 3, 0)),
                () -> assertEquals(BLACK, colourAt(image, 0, 1)),
                () -> assertEquals(BLACK, colourAt(image, 3, 1)));
    }

    @Test
    void constantPlaneStillGetsTheMaskPainted() {
        float[] constant = new float[PIXELS_PER_CHANNEL];
        Arrays.fill(constant, 3.0f);
        boolean[] mask = noMask();
        mask[indexOf(TumorChannel.WT, 2, 0)] = true;

        BufferedImage image = OverlayRenderer.render(constant, mask, WIDTH, HEIGHT);

        assertAll(
                () -> assertEquals(TumorChannel.WT.rgb(), colourAt(image, 2, 0), "masked pixel"),
                () -> assertEquals(BLACK, colourAt(image, 1, 0), "unmasked pixel"));
    }

    @Test
    void rejectsFlairOfTheWrongLength() {
        float[] oneTooShort = new float[PIXELS_PER_CHANNEL - 1];

        assertThrows(IllegalArgumentException.class,
                () -> OverlayRenderer.render(oneTooShort, noMask(), WIDTH, HEIGHT));
    }

    @Test
    void rejectsMaskOfTheWrongLength() {
        boolean[] oneTooShort = new boolean[TumorChannel.values().length * PIXELS_PER_CHANNEL - 1];

        assertThrows(IllegalArgumentException.class,
                () -> OverlayRenderer.render(RAMP, oneTooShort, WIDTH, HEIGHT));
    }

    private static boolean[] noMask() {
        return new boolean[TumorChannel.values().length * PIXELS_PER_CHANNEL];
    }

    // NCHW with N = 1, spelled out here instead of calling into the main code.
    private static int indexOf(TumorChannel channel, int column, int row) {
        return channel.index() * PIXELS_PER_CHANNEL + row * WIDTH + column;
    }

    private static int colourAt(BufferedImage image, int column, int row) {
        return image.getRGB(column, row) & COLOUR_BITS;
    }
}
