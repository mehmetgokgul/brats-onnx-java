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

        byte[] bytes = Files.readAllBytes(Path.of(path));
        FloatBuffer floatBuffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] floats = new float[floatBuffer.remaining()];
        floatBuffer.get(floats);

        return floats;
    }
}
