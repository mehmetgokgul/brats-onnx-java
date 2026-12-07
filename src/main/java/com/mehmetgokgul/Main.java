package com.mehmetgokgul;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Map;

import ai.onnxruntime.*;

public class Main {
    static void main() throws IOException {

        float[] floats = TensorLoader.load("export/input.bin");
        //testLoad(floats);
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        try (OrtSession session = env.createSession("export/unet.onnx", new OrtSession.SessionOptions())) {
            long[] inputShape = {1, 4, 240, 240};
            try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), inputShape);
                 OrtSession.Result result = session.run(Map.of("image", tensor))) {
                System.out.println("Run OK, outputs: " + result.size());
            }
        } catch (OrtException e) {
            throw new RuntimeException(e);
        }

    }

    /*public static void testLoad(float[] floats) {
        System.out.println("The length: " + floats.length);
        System.out.println("First 3 element: " + floats[0] + ", " + floats[1] + ", " + floats[2]);

        float min = Float.MAX_VALUE;
        float max = -Float.MAX_VALUE;
        for (float v : floats) {
            min = Math.min(min, v);
            max = Math.max(max, v);
        }
        System.out.println("Min element: " + min + "\nMax element: " + max);

        int n = 0, c = 2, h = 120, w = 120;
        int index = ((n * 4 + c) * 240 + h) * 240 + w;   // = 2*57600 + 120*240 + 120
        // NCHW 4D -> 1D index: index = n * (C * H * W) + c * (H * W) + h * W + w
        System.out.println("Coordinate [0, 2, 120, 120]: " + floats[index]);              // 0.7319336
    }*/
}

