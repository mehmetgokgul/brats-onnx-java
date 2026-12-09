package com.mehmetgokgul;

public enum TumorChannel {

    WT(0, 0xFF0000),
    TC(1, 0x00FF00),
    ET(2, 0x0000FF);

    private final int index;
    private final int rgb;

    TumorChannel(int index, int rgb) {
        this.index = index;
        this.rgb = rgb;
    }

    /** Position of this channel in the model output, as fixed by the ONNX export. */
    public int index() {
        return index;
    }

    public int rgb() {
        return rgb;
    }
}
