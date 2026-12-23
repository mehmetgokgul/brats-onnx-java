package com.mehmetgokgul.api;

import com.mehmetgokgul.SegmentationModel;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClient;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

// A real port, not MockMvc: MockMvc runs the controller on the calling thread, so Tomcat's own worker
// threads and multipart parsing would stay untested. This is not a load test and measures no speed.
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class ConcurrentRequestsTest {

    private static final String INPUT_PATH = "export/input.bin";
    private static final int THREADS = 8;
    private static final int REQUESTS_PER_THREAD = 5;
    private static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(30);
    private static final long TOTAL_TIMEOUT_SECONDS = 60;

    @LocalServerPort
    private int port;

    private record Answer(int slice, ResponseEntity<byte[]> response) {
    }

    @Test
    void concurrentRequestsGetTheSamePicturesAsSingleOnes() throws Exception {
        RestClient client = client();
        // Different slices on purpose: with one slice, a request that got another request's data
        // would still return the right picture.
        byte[] original = Files.readAllBytes(Path.of(INPUT_PATH));
        List<byte[]> slices = List.of(original, mirrored(original, true, false),
                mirrored(original, false, true), mirrored(original, true, true));

        List<int[]> expected = new ArrayList<>();
        for (byte[] slice : slices) {
            int[] picture = pixels(upload(client, slice));
            expected.forEach(other -> assertFalse(Arrays.equals(other, picture), "The slices must differ"));
            expected.add(picture);
        }

        List<Answer> answers = sendConcurrently(client, slices);

        assertEquals(THREADS * REQUESTS_PER_THREAD, answers.size());
        for (Answer answer : answers) {
            assertArrayEquals(expected.get(answer.slice()), pixels(answer.response()),
                    "Picture for slice " + answer.slice());
        }
    }

    private static List<Answer> sendConcurrently(RestClient client, List<byte[]> slices) throws Exception {
        CyclicBarrier start = new CyclicBarrier(THREADS);
        List<Callable<List<Answer>>> tasks = new ArrayList<>();
        for (int t = 0; t < THREADS; t++) {
            int thread = t;
            tasks.add(() -> {
                List<Answer> answers = new ArrayList<>();
                start.await();
                for (int request = 0; request < REQUESTS_PER_THREAD; request++) {
                    int slice = (thread + request) % slices.size();
                    answers.add(new Answer(slice, upload(client, slices.get(slice))));
                }
                return answers;
            });
        }

        ExecutorService pool = Executors.newFixedThreadPool(THREADS);
        try {
            List<Answer> answers = new ArrayList<>();
            // Tasks still running at the timeout are cancelled, and get() then throws.
            for (Future<List<Answer>> task : pool.invokeAll(tasks, TOTAL_TIMEOUT_SECONDS, TimeUnit.SECONDS)) {
                answers.addAll(task.get());
            }
            return answers;
        } finally {
            // Not close(): that waits for the tasks without a limit.
            pool.shutdownNow();
        }
    }

    private RestClient client() {
        JdkClientHttpRequestFactory requests = new JdkClientHttpRequestFactory();
        requests.setReadTimeout(REQUEST_TIMEOUT);
        return RestClient.builder().baseUrl("http://127.0.0.1:" + port).requestFactory(requests).build();
    }

    private static ResponseEntity<byte[]> upload(RestClient client, byte[] slice) {
        MultiValueMap<String, Object> form = new LinkedMultiValueMap<>();
        form.add("slice", new ByteArrayResource(slice) {
            @Override
            public String getFilename() {
                return "slice.bin"; // without a file name the part is not a file for Spring
            }
        });
        ResponseEntity<byte[]> response = client.post().uri("/api/segment").body(form)
                .retrieve().toEntity(byte[].class);
        assertEquals(HttpStatus.OK, response.getStatusCode());
        return response;
    }

    // Moves whole 4-byte floats, so the byte order does not matter.
    private static byte[] mirrored(byte[] slice, boolean rows, boolean columns) {
        int height = SegmentationModel.imageHeight();
        int width = SegmentationModel.imageWidth();
        byte[] result = new byte[slice.length];
        for (int i = 0; i < slice.length / Float.BYTES; i++) {
            int channelStart = i - i % (height * width);
            int row = i % (height * width) / width;
            int column = i % width;
            int target = channelStart + (rows ? height - 1 - row : row) * width
                    + (columns ? width - 1 - column : column);
            System.arraycopy(slice, i * Float.BYTES, result, target * Float.BYTES, Float.BYTES);
        }
        return result;
    }

    private static int[] pixels(ResponseEntity<byte[]> response) throws IOException {
        BufferedImage image = ImageIO.read(new ByteArrayInputStream(response.getBody()));
        return image.getRGB(0, 0, image.getWidth(), image.getHeight(), null, 0, image.getWidth());
    }
}
