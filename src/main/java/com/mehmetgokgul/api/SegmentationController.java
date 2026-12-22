package com.mehmetgokgul.api;

import com.mehmetgokgul.SegmentationModel;
import com.mehmetgokgul.TensorLoader;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;

import java.io.IOException;

@RestController
@RequestMapping("/api")
public class SegmentationController {
    private final SegmentationService service;

    public SegmentationController(SegmentationService service) {
        this.service = service;
    }

    @GetMapping("/health")
    public String health() {
        return "ok";
    }

    // Without consumes, a POST that is not multipart ends in a 500 instead of a 415.
    @PostMapping(value = "/segment", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<byte[]> segment(@RequestParam("slice") MultipartFile slice) throws IOException {
        int expectedBytes = SegmentationModel.inputLength() * Float.BYTES;
        if (slice.getSize() != expectedBytes) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST,
                    "Expected " + expectedBytes + " bytes but got " + slice.getSize());
        }

        float[] input = TensorLoader.fromBytes(slice.getBytes());
        requireFinite(input);
        byte[] png = service.segment(input);
        return ResponseEntity.ok().contentType(MediaType.IMAGE_PNG).body(png);
    }

    // One NaN spoils every logit, and NaN > 0 is false: the answer would be a tumour-free picture.
    private static void requireFinite(float[] input) {
        for (int i = 0; i < input.length; i++) {
            if (!Float.isFinite(input[i])) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST,
                        "Value at index " + i + " is not a finite number");
            }
        }
    }
}
