package com.mehmetgokgul;

import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

public enum TumorChannel {

    WT(0, 0xFF0000, 0),
    TC(1, 0x00FF00, 1),
    ET(2, 0x0000FF, 2);

    // Written out per constant rather than taken from the declaration order, so reordering the
    // constants cannot silently change either number.
    private final int index;
    private final int rgb;
    private final int paintOrder;

    TumorChannel(int index, int rgb, int paintOrder) {
        this.index = index;
        this.rgb = rgb;
        this.paintOrder = paintOrder;
    }

    // Built from paintOrder, not from values(), because the two orders answer different questions:
    // index is the channel order fixed by the ONNX export, paintOrder is the nesting ET < TC < WT.
    // They happen to coincide today. toList() is unmodifiable, so it can be handed out as is.
    private static final List<TumorChannel> PAINT_ORDER = Arrays.stream(values())
            .sorted(Comparator.comparingInt(channel -> channel.paintOrder))
            .toList();

    /** Position of this channel in the model output, as fixed by the ONNX export. */
    public int index() {
        return index;
    }

    public int rgb() {
        return rgb;
    }

    /**
     * The channels in the order they must be painted: the outer region first, so that the inner
     * region wins where they overlap. ET is contained in TC, which is contained in WT.
     */
    public static List<TumorChannel> inPaintOrder() {
        return PAINT_ORDER;
    }
}
