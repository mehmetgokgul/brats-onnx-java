package com.mehmetgokgul;

import java.awt.image.BufferedImage;

public final class OverlayRenderer {

    private static final int MAX_GREY = 255;

    private OverlayRenderer() {
    }

    public static BufferedImage render(float[] flair, boolean[] mask, int width, int height) {
        if (flair.length != width * height) {
            throw new IllegalArgumentException("Expected " + width * height + " FLAIR values ("
                    + width + "x" + height + ") but got " + flair.length);
        }

        float min = flair[0];
        float max = flair[0];
        for (float value : flair) {
            min = Math.min(min, value);
            max = Math.max(max, value);
        }

        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        // A constant plane has no range to scale: 0/0 would be NaN, so it is drawn black explicitly.
        // (Math.round(NaN) is also 0, so the result is the same without this check.)
        if (max > min) {
            for (int row = 0; row < height; row++) {
                for (int col = 0; col < width; col++) {
                    float value = flair[row * width + col];
                    int grey = Math.round((value - min) / (max - min) * MAX_GREY);
                    image.setRGB(col, row, (grey << 16) | (grey << 8) | grey);
                }
            }
        }

        MaskWriter.paint(mask, image);
        return image;
    }
}
