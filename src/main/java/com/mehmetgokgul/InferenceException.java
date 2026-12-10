package com.mehmetgokgul;

public final class InferenceException extends RuntimeException {
    // Throwable is Serializable, so every exception class inherits that contract and javac's
    // [serial] check. This one is never serialized; the field only pins the id so the check passes.
    private static final long serialVersionUID = 1L;

    public InferenceException(String message, Throwable cause) {
        super(message, cause);
    }
}
