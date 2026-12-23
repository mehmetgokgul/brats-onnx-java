package com.mehmetgokgul.api;

import com.mehmetgokgul.InferenceException;
import com.mehmetgokgul.SegmentationModel;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.webmvc.test.autoconfigure.WebMvcTest;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.ResultActions;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.not;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

// Web layer only: the service is a mock, so the ONNX model is never loaded here.
@WebMvcTest(SegmentationController.class)
class SegmentationControllerTest {

    private static final int SLICE_BYTES = 921_600;

    @Autowired
    private MockMvc mockMvc;

    @MockitoBean
    private SegmentationService service;

    @Test
    void healthAnswersOk() throws Exception {
        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(content().string("ok"));
    }

    @Test
    void validSliceReturnsThePngFromTheService() throws Exception {
        byte[] png = {1, 2, 3};
        when(service.segment(any())).thenReturn(png);

        upload("slice", new byte[SLICE_BYTES])
                .andExpect(status().isOk())
                .andExpect(content().contentType(MediaType.IMAGE_PNG))
                .andExpect(content().bytes(png));
    }

    @Test
    void sliceOfTheWrongSizeIsRejected() throws Exception {
        expectBadRequest(upload("slice", new byte[8]), "Expected 921600 bytes but got 8");
    }

    @Test
    void emptyFileIsRejected() throws Exception {
        expectBadRequest(upload("slice", new byte[0]), "Expected 921600 bytes but got 0");
    }

    @Test
    void nanIsRejectedWithItsIndex() throws Exception {
        // 58600 lies in T1, the second channel, so a check of FLAIR alone would miss it.
        expectBadRequest(upload("slice", sliceWith(58_600, Float.NaN)), "Value at index 58600");
    }

    @Test
    void infinityIsRejectedWithItsIndex() throws Exception {
        // The very last value, so the check has to cover the whole array.
        int lastIndex = SegmentationModel.inputLength() - 1;
        expectBadRequest(upload("slice", sliceWith(lastIndex, Float.POSITIVE_INFINITY)),
                "Value at index " + lastIndex);
    }

    @Test
    void missingSlicePartIsRejected() throws Exception {
        expectBadRequest(upload("other", new byte[SLICE_BYTES]), "Required part 'slice' is not present.");
    }

    @Test
    void requestThatIsNotMultipartIsUnsupported() throws Exception {
        mockMvc.perform(post("/api/segment"))
                .andExpect(status().isUnsupportedMediaType());

        verifyNoInteractions(service);
    }

    @Test
    void engineDetailsStayOutOfTheErrorBody() throws Exception {
        when(service.segment(any())).thenThrow(
                new InferenceException("SECRET", new IllegalStateException("SECRET")));

        upload("slice", new byte[SLICE_BYTES])
                .andExpect(status().isInternalServerError())
                .andExpect(jsonPath("$.detail").value("The request could not be processed."))
                .andExpect(content().string(not(containsString("SECRET"))));
    }

    private ResultActions upload(String partName, byte[] bytes) throws Exception {
        return mockMvc.perform(multipart("/api/segment").file(new MockMultipartFile(partName, bytes)));
    }

    private void expectBadRequest(ResultActions response, String detail) throws Exception {
        response.andExpect(status().isBadRequest())
                .andExpect(content().contentType(MediaType.APPLICATION_PROBLEM_JSON))
                .andExpect(jsonPath("$.detail", containsString(detail)));

        verifyNoInteractions(service);
    }

    private static byte[] sliceWith(int index, float value) {
        ByteBuffer slice = ByteBuffer.allocate(SLICE_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        slice.putFloat(index * Float.BYTES, value);
        return slice.array();
    }
}
