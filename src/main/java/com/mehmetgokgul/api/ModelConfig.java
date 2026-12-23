package com.mehmetgokgul.api;

import com.mehmetgokgul.SegmentationModel;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class ModelConfig {

    @Bean
    public SegmentationModel segmentationModel(@Value("${brats.model-path}")
                                                   String modelPath) {
        return new SegmentationModel(modelPath);
    }
}
