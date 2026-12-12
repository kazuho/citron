#pragma once
// IQ4_NL is a row fetch, so keep the original SSD and cache layout.
static inline void unpack16(int8x16_t codes, float scale, float *out) {
    int16x8_t a = vmovl_s8(vget_low_s8(codes)), b = vmovl_high_s8(codes);
    vst1q_f32(out, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))) * scale);
    vst1q_f32(out + 4, vcvtq_f32_s32(vmovl_high_s16(a)) * scale);
    vst1q_f32(out + 8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))) * scale);
    vst1q_f32(out + 12, vcvtq_f32_s32(vmovl_high_s16(b)) * scale);
}

static void iq4_row(const block_iq4_nl *restrict w, float *restrict y, int cols) {
    int8x16_t grid = vld1q_s8(kvalues_iq4nl);
#pragma clang loop unroll_count(4)
    for (int b = 0; b < cols / 32; b++) {
        uint8x16_t q = vld1q_u8(w[b].qs);
        float d = half_value(w[b].d);
        unpack16(vqtbl1q_s8(grid, q & 15), d, y + 32 * b);
        unpack16(vqtbl1q_s8(grid, q >> 4), d, y + 32 * b + 16);
    }
}

// Products for four successive channels. Pairwise reductions yield one
// four-tap sum per lane, with no data transpose.
static void conv4(const void *restrict data, const float *restrict x, float *restrict y, int channels, int fp16) {
    for (int i = 0; i < channels; i += 4) {
        float32x4_t products[4];
        for (int k = 0; k < 4; k++) {
            int j = (i + k) * 4;
            float32x4_t w = fp16 ? vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((const uint16_t *)data + j)))
                                 : vld1q_f32((const float *)data + j);
            products[k] = w * vld1q_f32(x + j);
        }
        float32x4_t lo = vpaddq_f32(products[0], products[1]);
        float32x4_t hi = vpaddq_f32(products[2], products[3]);
        vst1q_f32(y + i, vpaddq_f32(lo, hi));
    }
}
