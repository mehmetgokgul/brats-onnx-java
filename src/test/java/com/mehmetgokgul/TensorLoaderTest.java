package com.mehmetgokgul;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TensorLoaderTest {

    @Test
    void decodesLittleEndianFloats() {
        // Written by hand, not with ByteBuffer, so the test cannot share a byte order bug with the code.
        byte[] bytes = {
                0x00, 0x00, (byte) 0x80, 0x3F, // 1.0f
                0x00, 0x00, 0x20, (byte) 0xC0  // -2.5f
        };

        float[] actual = TensorLoader.fromBytes(bytes);

        assertArrayEquals(new float[]{1.0f, -2.5f}, actual);
    }

    @Test
    void rejectsATrailingPartialFloat() {
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> TensorLoader.fromBytes(new byte[7]));

        assertTrue(error.getMessage().contains("7"), error.getMessage());
    }
}
