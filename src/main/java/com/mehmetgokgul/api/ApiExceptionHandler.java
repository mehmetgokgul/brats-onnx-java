package com.mehmetgokgul.api;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.multipart.MultipartException;

// Needs spring.mvc.problemdetails.enabled=true: Spring's own advice then runs first and answers its
// 4xx errors. Without it, handleUnexpected would turn every one of them into a 500.
@RestControllerAdvice
public class ApiExceptionHandler {
    private static final Logger log = LoggerFactory.getLogger(ApiExceptionHandler.class);

    // Missing boundary or a cut-off body. Logged, because a failed read on the server throws this too.
    @ExceptionHandler(MultipartException.class)
    public ProblemDetail handleMultipart(MultipartException e) {
        log.warn("Could not parse the multipart request", e);
        return ProblemDetail.forStatusAndDetail(HttpStatus.BAD_REQUEST,
                "The request is not valid multipart data.");
    }

    // The exception message stays in the log: it can hold engine details the client should not see.
    @ExceptionHandler(Exception.class)
    public ProblemDetail handleUnexpected(Exception e) {
        log.error("Request failed", e);
        return ProblemDetail.forStatusAndDetail(HttpStatus.INTERNAL_SERVER_ERROR,
                "The request could not be processed.");
    }
}
