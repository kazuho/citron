// ARM dot-product experiment. Operates on the GGUF rows in the Metal
// allocation, with ggml's Q8_K activation layout. No expanded weight copy.
#pragma once
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace iq {
alignas(64) static int8x8_t one[4096], signs[128];

static void init() {
    for (int i = 0; i < 4096; i++) {
        auto v = vreinterpret_s8_u64(vcreate_u64(iq1s_grid[i & 2047]));
        one[i] = vadd_s8(vshl_n_s8(v, 3), vdup_n_s8(i < 2048 ? 1 : -1));
    }
    for (int i = 0; i < 128; i++) {
        auto mask = vreinterpret_s8_u64(vcreate_u64(ksigns64[i]));
        signs[i] = vorr_s8(mask, vdup_n_s8(1));
    }
}

// 32 codes form one GGUF block. Co-locate low and high bits, without
// expanding the block. Save scale bits in the gaps between groups.
static void repack(ggml_type type, int cols, void *row) {
    for (int b = 0; b < cols / 256; b++) {
        if (type == GGML_TYPE_IQ1_S) {
            auto &w = ((block_iq1_s *)row)[b];
            auto old = w;
            for (int j = 0; j < 8; j++) {
                uint64_t h = old.qh[j], data = (h >> 12) << 44;
                for (int k = 0; k < 4; k++)
                    data |= (uint64_t(old.qs[4 * j + k]) | (((h >> (3 * k)) & 7) << 8)) << (11 * k);
                memcpy((char *)&w + 2 + j * 6, &data, 6);
            }
        } else if (type == GGML_TYPE_IQ1_M) {
            auto &w = ((block_iq1_m *)row)[b];
            auto old = w;
            for (int j = 0; j < 8; j++) {
                uint64_t data = 0;
                for (int k = 0; k < 4; k++) {
                    unsigned high = old.qh[2 * j + k / 2] >> (4 * (k % 2));
                    data |= (uint64_t(old.qs[4 * j + k]) | ((high & 15) << 8)) << (12 * k);
                }
                memcpy((char *)&w + j * 6, &data, 6);
            }
        } else if (type == GGML_TYPE_IQ2_XXS) {
            auto &w = ((block_iq2_xxs *)row)[b];
            for (int j = 0; j < 8; j++) {
                uint64_t data;
                memcpy(&data, w.qs + 4 * j, 8);
                uint64_t packed = data & (15ull << 60);
                for (int k = 0; k < 4; k++) {
                    packed |= (((data >> (8 * k)) & 255) | (((data >> (32 + 7 * k)) & 127) << 8)) << (k * 15);
                }
                memcpy(w.qs + 4 * j, &packed, 8);
            }
        }
    }
}

static inline float fp16(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return h;
}

static inline int32x4_t dot16(const int8x8_t *table, int i, int j, const int8_t *x) {
    return vdotq_s32(vdupq_n_s32(0), vcombine_s8(table[i], table[j]), vld1q_s8(x));
}

static inline float dot_block(const block_iq1_s &w, const block_q8_K &x) {
    int32x4_t sum = {};
#pragma clang loop unroll_count(2)
    for (int j = 0; j < 8; j++) {
        uint64_t h;
        memcpy(&h, (const char *)&w + 6 * j, 8);
        int bias = (h >> 52) & 2048;
        auto code = [=](int i) { return bias | ((h >> (16 + 11 * i)) & 2047); };
        auto lo = dot16(one, code(0), code(1), x.qs + 32 * j);
        auto hi = dot16(one, code(2), code(3), x.qs + 32 * j + 16);
        sum = vmlaq_n_s32(sum, vaddq_s32(lo, hi), 1 + 2 * ((h >> 60) & 7));
    }
    return fp16(w.d) * x.d * (0.125f * vaddvq_s32(sum));
}

static inline float dot_block(const block_iq1_m &w, const block_q8_K &x) {
    uint16_t sc[4];
    memcpy(sc, w.scales, 8);
    uint16_t d = (sc[0] >> 12) | ((sc[1] >> 8) & 240) | ((sc[2] >> 4) & 3840) | (sc[3] & 61440);
    int32x4_t sum = {};
#pragma clang loop unroll_count(2)
    for (int j = 0; j < 8; j++) {
        uint64_t h;
        memcpy(&h, (const char *)&w + 6 * j, 8);
        unsigned scale = sc[j / 2] >> (6 * (j % 2));
        auto lo = dot16(one, h & 4095, (h >> 12) & 4095, x.qs + 32 * j);
        auto hi = dot16(one, (h >> 24) & 4095, (h >> 36) & 4095, x.qs + 32 * j + 16);
        sum = vmlaq_n_s32(sum, lo, 1 + 2 * (scale & 7));
        sum = vmlaq_n_s32(sum, hi, 1 + 2 * ((scale >> 3) & 7));
    }
    return fp16(d) * x.d * (0.125f * vaddvq_s32(sum));
}

template <int bits> static inline int32x4_t signed_dot(const uint64_t *grid, unsigned a, unsigned b, const int8_t *x) {
    constexpr unsigned mask = (1u << bits) - 1;
    int8x16_t g = vreinterpretq_s8_u64(uint64x2_t{grid[a & mask], grid[b & mask]});
    int8x16_t s = vcombine_s8(signs[a >> bits], signs[b >> bits]);
    return vdotq_s32(vdupq_n_s32(0), vmulq_s8(g, s), vld1q_s8(x));
}

static inline float dot_block(const block_iq2_xxs &w, const block_q8_K &x) {
    int32x4_t sum = {};
#pragma clang loop unroll_count(2)
    for (int j = 0; j < 8; j++) {
        uint64_t h;
        memcpy(&h, w.qs + 4 * j, 8);
        auto code = [=](int i) { return (h >> (15 * i)) & 32767; };
        auto lo = signed_dot<8>(iq2xxs_grid, code(0), code(1), x.qs + 32 * j);
        auto hi = signed_dot<8>(iq2xxs_grid, code(2), code(3), x.qs + 32 * j + 16);
        sum = vmlaq_n_s32(sum, vaddq_s32(lo, hi), 1 + 2 * (h >> 60));
    }
    return fp16(w.d) * x.d * (0.125f * vaddvq_s32(sum));
}

static inline float dot_block(const block_iq2_xs &w, const block_q8_K &x) {
    int32x4_t sum = {};
#pragma clang loop unroll_count(2)
    for (int j = 0; j < 16; j++) {
        int scale = 1 + 2 * ((w.scales[j / 2] >> (4 * (j % 2))) & 15);
        sum = vmlaq_n_s32(sum, signed_dot<9>(iq2xs_grid, w.qs[2 * j], w.qs[2 * j + 1], x.qs + 16 * j), scale);
    }
    return fp16(w.d) * x.d * (0.125f * vaddvq_s32(sum));
}

template <class Weight>
static void dot(int n, float *result, size_t, const void *w, size_t, const void *x, size_t, int) {
    float sum = 0;
    for (int i = 0; i < n / 256; i++)
        sum += dot_block(((const Weight *)w)[i], ((const block_q8_K *)x)[i]);
    *result = sum;
}
static ggml_vec_dot_t kernel(ggml_type type) {
    switch (type) {
    case GGML_TYPE_IQ1_S:
        return dot<block_iq1_s>;
    case GGML_TYPE_IQ1_M:
        return dot<block_iq1_m>;
    case GGML_TYPE_IQ2_XXS:
        return dot<block_iq2_xxs>;
    case GGML_TYPE_IQ2_XS:
        return dot<block_iq2_xs>;
    default:
        return nullptr;
    }
}
} // namespace iq
