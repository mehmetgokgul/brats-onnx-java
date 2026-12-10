package com.mehmetgokgul;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

public final class MaskWriter {

    private MaskWriter() {
    }

    public static void write(boolean[] mask, int width, int height, String path) throws IOException {
        // Validated before anything is created on disk: without this a short mask fails with a bare
        // ArrayIndexOutOfBoundsException that names neither the channel nor the expected length.
        int pixelsPerChannel = width * height;
        int expectedLength = TumorChannel.values().length * pixelsPerChannel;
        if (mask.length != expectedLength) {
            throw new IllegalArgumentException("Expected " + expectedLength + " mask values ("
                    + TumorChannel.values().length + " channels of " + width + "x" + height
                    + ") but got " + mask.length);
        }

        Path file = Path.of(path);
        Path directory = file.getParent();
        // getParent() is null for a bare file name, and that needs no directory created.
        if (directory != null) {
            Files.createDirectories(directory);
        }

        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        // Outer region first (WT, TC, ET): setRGB replaces a pixel, so the inner region wins where
        // they overlap. The order comes from inPaintOrder(), not from the declaration order.
        for (TumorChannel channel : TumorChannel.inPaintOrder()) {
            for (int row = 0; row < height; row++) {
                for (int col = 0; col < width; col++) {
                    int index = channel.index() * pixelsPerChannel + row * width + col;
                    if (mask[index]) {
                        image.setRGB(col, row, channel.rgb());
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
