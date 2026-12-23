package com.mehmetgokgul;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;

public final class TensorLoader {

    private TensorLoader() {
    }

    public static float[] load(String path) throws IOException {
        return fromBytes(Files.readAllBytes(Path.of(path)));
    }

    public static float[] fromBytes(byte[] bytes) {
        // asFloatBuffer() would silently drop the leftover bytes of a truncated file.
        if (bytes.length % Float.BYTES != 0) {
            throw new IllegalArgumentException("Expected a multiple of " + Float.BYTES
                    + " bytes but got " + bytes.length);
        }

        // The Python side writes little-endian floats; ByteBuffer defaults to big-endian.
        FloatBuffer floatBuffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] floats = new float[floatBuffer.remaining()];
        floatBuffer.get(floats);
        return floats;
    }
}
