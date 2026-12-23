package com.mehmetgokgul;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MaskWriterTest {

    // Deliberately not square. The real mask is 240x240, where swapping setRGB's column and row
    // arguments transposes the image without throwing, so only the eye would catch it.
    private static final int WIDTH = 4;
    private static final int HEIGHT = 2;
    private static final int PIXELS_PER_CHANNEL = WIDTH * HEIGHT;

    // getRGB returns the alpha byte set on an opaque image, so compare the colour bits only.
    private static final int COLOUR_BITS = 0xFFFFFF;
    private static final int BLACK = 0x000000;
    private static final int GREY = 0x808080;

    @Test
    void writesEachChannelInItsOwnColourWithTheInnerRegionOnTop(@TempDir Path directory) throws IOException {
        boolean[] mask = new boolean[TumorChannel.values().length * PIXELS_PER_CHANNEL];
        mask[indexOf(TumorChannel.WT, 3, 0)] = true;
        mask[indexOf(TumorChannel.TC, 0, 1)] = true;
        // One pixel in all three channels: the nesting ET < TC < WT means ET has to win there.
        mask[indexOf(TumorChannel.WT, 1, 1)] = true;
        mask[indexOf(TumorChannel.TC, 1, 1)] = true;
        mask[indexOf(TumorChannel.ET, 1, 1)] = true;

        Path file = directory.resolve("mask.png");
        MaskWriter.write(mask, WIDTH, HEIGHT, file.toString());

        assertTrue(Files.isRegularFile(file), () -> "no file at " + file);
        BufferedImage image = ImageIO.read(file.toFile());
        assertAll(
                // A transposed image would be 2x4 here, or would have thrown on write.
                () -> assertEquals(WIDTH, image.getWidth(), "width"),
                () -> assertEquals(HEIGHT, image.getHeight(), "height"),
                () -> assertEquals(TumorChannel.WT.rgb(), colourAt(image, 3, 0), "WT pixel"),
                () -> assertEquals(TumorChannel.TC.rgb(), colourAt(image, 0, 1), "TC pixel"),
                () -> assertEquals(TumorChannel.ET.rgb(), colourAt(image, 1, 1), "overlapping pixel"),
                () -> assertEquals(BLACK, colourAt(image, 0, 0), "untouched pixel"));
    }

    @Test
    void paintLeavesUnmaskedPixelsOfTheGivenImageUntouched() {
        BufferedImage image = new BufferedImage(WIDTH, HEIGHT, BufferedImage.TYPE_INT_RGB);
        // Fill with grey first: on a black image, "untouched" and "painted black" look the same.
        for (int row = 0; row < HEIGHT; row++) {
            for (int col = 0; col < WIDTH; col++) {
                image.setRGB(col, row, GREY);
            }
        }
        boolean[] mask = new boolean[TumorChannel.values().length * PIXELS_PER_CHANNEL];
        mask[indexOf(TumorChannel.TC, 2, 1)] = true;

        MaskWriter.paint(mask, image);

        assertAll(
                () -> assertEquals(TumorChannel.TC.rgb(), colourAt(image, 2, 1), "masked pixel"),
                () -> assertEquals(GREY, colourAt(image, 0, 0), "unmasked pixel"),
                () -> assertEquals(GREY, colourAt(image, 3, 1), "unmasked pixel in the same row"));
    }

    @Test
    void paintRejectsAMaskThatDoesNotMatchTheImageSize() {
        BufferedImage image = new BufferedImage(WIDTH, HEIGHT, BufferedImage.TYPE_INT_RGB);
        // One value too many for 3 channels of 4x2: paint must check against the image it was given.
        boolean[] wrongSize = new boolean[TumorChannel.values().length * PIXELS_PER_CHANNEL + 1];

        assertThrows(IllegalArgumentException.class, () -> MaskWriter.paint(wrongSize, image));
    }

    @Test
    void createsTheParentDirectory(@TempDir Path directory) throws IOException {
        Path file = directory.resolve("nested").resolve("mask.png");

        MaskWriter.write(new boolean[TumorChannel.values().length * PIXELS_PER_CHANNEL],
                WIDTH, HEIGHT, file.toString());

        assertTrue(Files.isRegularFile(file), () -> "no file at " + file);
    }

    @Test
    void rejectsAMaskThatDoesNotCoverEveryChannel(@TempDir Path directory) {
        // One channel short of what 3 channels of 4x2 need.
        boolean[] tooShort = new boolean[PIXELS_PER_CHANNEL];
        Path file = directory.resolve("mask.png");

        IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class,
                () -> MaskWriter.write(tooShort, WIDTH, HEIGHT, file.toString()));

        assertAll(
                () -> assertTrue(thrown.getMessage().contains("24"), thrown::getMessage),
                () -> assertTrue(thrown.getMessage().contains("8"), thrown::getMessage),
                // Nothing is written when the input is rejected.
                () -> assertTrue(Files.notExists(file), () -> "wrote " + file));
    }

    // NCHW with N = 1, spelled out here instead of calling into the main code, so the test does not
    // confirm a wrong formula with the same wrong formula.
    private static int indexOf(TumorChannel channel, int column, int row) {
        return channel.index() * PIXELS_PER_CHANNEL + row * WIDTH + column;
    }

    private static int colourAt(BufferedImage image, int column, int row) {
        return image.getRGB(column, row) & COLOUR_BITS;
    }
}
