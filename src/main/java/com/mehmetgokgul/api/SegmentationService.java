package com.mehmetgokgul.api;

import com.mehmetgokgul.Logits;
import com.mehmetgokgul.OverlayRenderer;
import com.mehmetgokgul.SegmentationModel;
import org.springframework.stereotype.Service;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.Arrays;

@Service
public class SegmentationService {
    private final SegmentationModel model;

    public SegmentationService(SegmentationModel model) {
        this.model = model;
    }

    public byte[] segment(float[] input) throws IOException {
        float[] logits = model.infer(input);
        requireFinite(logits);
        boolean[] mask = Logits.toMask(logits);
        float[] flair = Arrays.copyOfRange(input, 0, SegmentationModel.pixelsPerChannel());
        BufferedImage image = OverlayRenderer.render(flair, mask,
                SegmentationModel.imageWidth(), SegmentationModel.imageHeight());
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        boolean written = ImageIO.write(image, "png", output);

        if (!written) {
            throw new IOException("No PNG encoder found");
        }
        return output.toByteArray();
    }

    // A finite but huge input (3e38) overflows inside the model, so checking the input is not enough.
    private static void requireFinite(float[] logits) {
        for (float logit : logits) {
            if (!Float.isFinite(logit)) {
                throw new IllegalStateException("The model returned a logit that is not finite");
            }
        }
    }
}
