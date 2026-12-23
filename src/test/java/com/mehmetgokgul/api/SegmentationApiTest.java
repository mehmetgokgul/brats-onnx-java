package com.mehmetgokgul.api;

import com.mehmetgokgul.Logits;
import com.mehmetgokgul.OverlayRenderer;
import com.mehmetgokgul.SegmentationModel;
import com.mehmetgokgul.TensorLoader;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.ResultActions;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

// The whole application with the real model; only the network is left out.
@SpringBootTest
@AutoConfigureMockMvc
class SegmentationApiTest {

    private static final String INPUT_PATH = "export/input.bin";
    private static final String TORCH_LOGIT_PATH = "export/logits_torch.bin";

    @Autowired
    private MockMvc mockMvc;

    @Test
    void overlayMatchesTheOneDrawnFromThePyTorchLogits() throws Exception {
        byte[] slice = Files.readAllBytes(Path.of(INPUT_PATH));

        byte[] png = upload(slice)
                .andExpect(status().isOk())
                .andReturn().getResponse().getContentAsByteArray();

        // Pixels, not PNG bytes: another encoder may compress the same picture differently.
        BufferedImage actual = ImageIO.read(new ByteArrayInputStream(png));
        assertEquals(SegmentationModel.imageWidth(), actual.getWidth());
        assertEquals(SegmentationModel.imageHeight(), actual.getHeight());
        assertArrayEquals(pixels(overlayFromPyTorch(slice)), pixels(actual));
    }

    @Test
    void finiteInputThatOverflowsInsideTheModelIsAServerError() throws Exception {
        byte[] slice = Files.readAllBytes(Path.of(INPUT_PATH));
        // Finite, so the input check lets it through; only the check on the logits can stop it.
        int firstT1Value = SegmentationModel.pixelsPerChannel() * Float.BYTES;
        ByteBuffer.wrap(slice).order(ByteOrder.LITTLE_ENDIAN).putFloat(firstT1Value, 3e38f);

        upload(slice)
                .andExpect(status().isInternalServerError())
                .andExpect(jsonPath("$.detail").value("The request could not be processed."));
    }

    private ResultActions upload(byte[] slice) throws Exception {
        return mockMvc.perform(multipart("/api/segment").file(new MockMultipartFile("slice", slice)));
    }

    private static BufferedImage overlayFromPyTorch(byte[] slice) throws IOException {
        // FLAIR is the first channel of the slice.
        float[] flair = Arrays.copyOf(TensorLoader.fromBytes(slice), SegmentationModel.pixelsPerChannel());
        boolean[] mask = Logits.toMask(TensorLoader.load(TORCH_LOGIT_PATH));
        return OverlayRenderer.render(flair, mask,
                SegmentationModel.imageWidth(), SegmentationModel.imageHeight());
    }

    private static int[] pixels(BufferedImage image) {
        int width = image.getWidth();
        return image.getRGB(0, 0, width, image.getHeight(), null, 0, width);
    }
}
