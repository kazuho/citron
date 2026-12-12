// Lossless 4-row Q4_K panel. Each SDOT lane accumulates one output row.
// Each block uses exactly the original 4 * 144 bytes, including metadata.
#pragma once
#include <arm_neon.h>
#include <string.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

typedef struct {
    uint16_t d[4], dmin[4];
    uint8_t scale[16], min[16], extra[16];
    uint8_t qs[4][8][16];
} Q4Panel;
_Static_assert(sizeof(Q4Panel) == 4 * sizeof(block_q4_K), "panel size");

typedef struct {
    Q4Panel low;
    uint8_t high[8][16];
} Q5Panel;
_Static_assert(sizeof(Q5Panel) == 4 * sizeof(block_q5_K), "Q5 panel size");

// Interleave the four rows in-place, using scratch for just this row group.
static void k_pack(void *weights, int rows, int blocks, void *tmp, int five) {
    size_t size = five ? sizeof(block_q5_K) : sizeof(block_q4_K);
    for (int r = 0; r < rows; r += 4) {
        char *src = (char *)weights + size * r * blocks;
        for (int b = 0; b < blocks; b++) {
            Q5Panel *panel = five ? (Q5Panel *)tmp + b : NULL;
            Q4Panel *p = five ? &panel->low : (Q4Panel *)tmp + b;
            for (int i = 0; i < 4; i++) {
                // Both block types have identical scale and minimum metadata.
                const uint8_t *w = (const uint8_t *)src + size * (i * blocks + b);
                memcpy(p->d + i, w, 2);
                memcpy(p->dmin + i, w + 2, 2);
                for (int j = 0; j < 4; j++) {
                    p->scale[4 * j + i] = w[4 + j];
                    p->min[4 * j + i] = w[8 + j];
                    p->extra[4 * j + i] = w[12 + j];
                    if (!five) {
                        for (int k = 0; k < 8; k++)
                            memcpy(p->qs[j][k] + 4 * i, w + 16 + 32 * j + 4 * k, 4);
                        continue;
                    }
                    // Pack eight five-bit fields into five byte planes for each lane.
                    for (int h = 0; h < 2; h++)
                        for (int u = 0; u < 4; u++) {
                            uint64_t bits = 0;
                            for (int k = 0; k < 8; k++) {
                                uint32_t q = (w[48 + 32 * j + 4 * k + u] >> (4 * h)) & 15;
                                q |= ((w[16 + 4 * k + u] >> (2 * j + h)) & 1) << 4;
                                bits |= (uint64_t)q << (5 * k);
                            }
                            for (int k = 0; k < 4; k++)
                                p->qs[j][4 * h + k][4 * i + u] = bits >> (8 * k);
                            panel->high[2 * j + h][4 * i + u] = bits >> 32;
                        }
                }
            }
        }
        memcpy(src, tmp, 4 * blocks * size);
    }
}

static inline int16x8_t widen8(uint8x8_t v) { return vreinterpretq_s16_u16(vmovl_u8(v)); }

static inline int32x4_t widen4(int16x4_t v) { return vmovl_s16(v); }

static inline int32x4_t dot5(const uint8_t planes[][16], const uint8_t *top, const int8_t *x) {
    uint8x16_t a = vld1q_u8(planes[0]), b = vld1q_u8(planes[1]), c = vld1q_u8(planes[2]), d = vld1q_u8(planes[3]),
               e = vld1q_u8(top);
    int8x16_t u = vld1q_s8(x), v = vld1q_s8(x + 16);
    int32x4_t sum = vdupq_n_s32(0);
#define STEP(x, lane, q) sum = vdotq_laneq_s32(sum, vreinterpretq_s8_u8((q) & 31), x, lane)
    STEP(u, 0, a);
    STEP(u, 1, vsriq_n_u8(b << 3, a, 5));
    STEP(u, 2, b >> 2);
    STEP(u, 3, vsriq_n_u8(c << 1, b, 7));
    STEP(v, 0, vsriq_n_u8(d << 4, c, 4));
    STEP(v, 1, d >> 1);
    STEP(v, 2, vsriq_n_u8(e << 2, d, 6));
    STEP(v, 3, e >> 3);
#undef STEP
    return sum;
}

static inline __attribute__((always_inline)) float32x4_t k_block(const Q4Panel *p, const uint8_t (*high)[16],
                                                                 const block_q8_K *x, float32x4_t sum) {
    uint8x16_t a = vld1q_u8(p->scale);
    uint8x16_t b = vld1q_u8(p->min);
    uint8x16_t e = vld1q_u8(p->extra);
    uint8x16_t s0 = a & 63, s1 = (e & 15) | ((a >> 2) & 48);
    uint8x16_t m0 = b & 63, m1 = (e >> 4) | ((b >> 2) & 48);
    int16x8_t mins[] = {widen8(vget_low_u8(m0)), widen8(vget_high_u8(m0)), widen8(vget_low_u8(m1)),
                        widen8(vget_high_u8(m1))};
    int16x8_t scales[] = {widen8(vget_low_u8(s0)), widen8(vget_high_u8(s0)), widen8(vget_low_u8(s1)),
                          widen8(vget_high_u8(s1))};
    int16x8_t sx = vpaddq_s16(vld1q_s16(x->bsums), vld1q_s16(x->bsums + 8));
    int32x4_t bias = vdupq_n_s32(0), dots = vdupq_n_s32(0);
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; j++) {
        bias = vmlal_n_s16(bias, vget_low_s16(mins[j]), sx[2 * j]);
        bias = vmlal_n_s16(bias, vget_high_s16(mins[j]), sx[2 * j + 1]);
        int32x4_t lo = vdupq_n_s32(0), hi = vdupq_n_s32(0);
        if (high) {
            lo = dot5(p->qs[j], high[2 * j], x->qs + 64 * j);
            hi = dot5(p->qs[j] + 4, high[2 * j + 1], x->qs + 64 * j + 32);
        } else {
            for (int k = 0; k < 8; k += 4) {
                int8x16_t u = vld1q_s8(x->qs + 64 * j + 4 * k);
                int8x16_t v = vld1q_s8(x->qs + 64 * j + 4 * k + 32);
#define DOT(lane)                                                                                                      \
    {                                                                                                                  \
        uint8x16_t q = vld1q_u8(p->qs[j][k + lane]);                                                                   \
        lo = vdotq_laneq_s32(lo, vreinterpretq_s8_u8(q & 15), u, lane);                                                \
        hi = vdotq_laneq_s32(hi, vreinterpretq_s8_u8(q >> 4), v, lane);                                                \
    }
                DOT(0);
                DOT(1);
                DOT(2);
                DOT(3);
#undef DOT
            }
        }
        dots = vmlaq_s32(dots, lo, widen4(vget_low_s16(scales[j])));
        dots = vmlaq_s32(dots, hi, widen4(vget_high_s16(scales[j])));
    }
    float32x4_t d = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p->d)));
    float32x4_t m = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p->dmin)));
    if (high)
        return sum + vfmaq_f32((-m * x->d) * vcvtq_f32_s32(bias), d * x->d, vcvtq_f32_s32(dots));
    sum = vfmsq_f32(sum, m * x->d, vcvtq_f32_s32(bias));
    return vfmaq_f32(sum, d * x->d, vcvtq_f32_s32(dots));
}

static void q4_matvec(int rows, int blocks, const Q4Panel *restrict weights, const block_q8_K *restrict x,
                      float *restrict out) {
    for (int r = 0; r < rows; r += 4) {
        float32x4_t sum = vdupq_n_f32(0);
        for (int b = 0; b < blocks; b++)
            sum = k_block(weights++, NULL, x + b, sum);
        vst1q_f32(out + r, sum);
    }
}

static void q5_matvec(int rows, int blocks, const Q5Panel *restrict weights, const block_q8_K *restrict x,
                      float *restrict out) {
    for (int r = 0; r < rows; r += 4) {
        float32x4_t sum = vdupq_n_f32(0);
        for (int b = 0; b < blocks; b++, weights++)
            sum = k_block(&weights->low, weights->high, x + b, sum);
        vst1q_f32(out + r, sum);
    }
}
