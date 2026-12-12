// Single-token IQ projections for ARM64 with dot product instructions.
// The lookup table is shared by all matrices of the same type.
#pragma once
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

static inline uint64_t load64(const void *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

// Small sign and magnitude codebooks stay hot in L1.
static void iq2_table(int8x8_t *table) {
    for (int sign = 0; sign < 128; sign++)
        table[sign] = vreinterpret_s8_u64(vcreate_u64(ksigns64[sign])) | 1;
}

static inline int32x4_t signed_dot(const uint64_t *grid, const int8x8_t *signs, int bits, unsigned a, unsigned b,
                                   const int8_t *x) {
    unsigned mask = (1u << bits) - 1;
    int8x16_t q = vreinterpretq_s8_u64((uint64x2_t){grid[a & mask], grid[b & mask]});
    int8x16_t s = vcombine_s8(signs[a >> bits], signs[b >> bits]);
    return vdotq_s32(vdupq_n_s32(0), vmulq_s8(q, s), vld1q_s8(x));
}

static inline float iq2_xs_block(const block_iq2_xs *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    int32x4_t sum = vdupq_n_s32(0);
    uint8x8_t sc = vld1_u8(w->scales);
    uint8x8x2_t zip = vzip_u8(sc & 15, sc >> 4);
#pragma clang loop unroll_count(1)
    for (int g = 0; g < 2; g++) {
        const uint16_t *q = w->qs + 16 * g;
        int16x8_t scale = widen8(1 + 2 * zip.val[g]);
#pragma clang loop unroll(full)
        for (int k = 0; k < 2; k++) {
            int32x4_t d[4];
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                int idx = k * 8 + j * 2;
                d[j] = signed_dot(iq2xs_grid, table, 9, q[idx], q[idx + 1], x->qs + g * 128 + idx * 8);
            }
            int32x4_t v = vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]));
            sum = vmlaq_s32(sum, v, widen4(k ? vget_high_s16(scale) : vget_low_s16(scale)));
        }
    }
    return fmaf(half_value(w->d) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

// Join each eight-bit magnitude index and seven-bit sign index once.
// The high nibble of each word retains the sub-block scale.
static void iq2_xxs_pack(block_iq2_xxs *w, size_t n) {
    for (size_t i = 0; i < n; i++)
        for (int j = 0; j < 8; j++) {
            uint16_t *dst = w[i].qs + 4 * j;
            uint64_t old = load64(dst), packed = old & (UINT64_C(15) << 60);
            for (int k = 0; k < 4; k++) {
                uint64_t code = ((old >> (k * 8)) & 255) | (((old >> (32 + 7 * k)) & 127) << 8);
                packed |= code << (15 * k);
            }
            memcpy(dst, &packed, 8);
        }
}

static inline float iq2_xxs_block(const block_iq2_xxs *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    int32x4_t sum = vdupq_n_s32(0);
#pragma clang loop unroll_count(2)
    for (int j = 0; j < 8; j++) {
        uint64_t v = load64(w->qs + 4 * j);
        int32x4_t lo = signed_dot(iq2xxs_grid, table, 8, v & 32767, (v >> 15) & 32767, x->qs + 32 * j);
        int32x4_t hi = signed_dot(iq2xxs_grid, table, 8, (v >> 30) & 32767, (v >> 45) & 32767, x->qs + 32 * j + 16);
        sum = vmlaq_n_s32(sum, vaddq_s32(lo, hi), 1 + 2 * (v >> 60));
    }
    return fmaf(half_value(w->d) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

#define IQ_MATVEC(name)                                                                                                \
    static void name##_matvec(int rows, int blocks, const block_##name *restrict w, const block_q8_K *restrict x,      \
                              float *restrict out, const int8x8_t *table) {                                            \
        for (int r = 0; r < rows; r++) {                                                                               \
            float sum = 0;                                                                                             \
            for (int b = 0; b < blocks; b++)                                                                           \
                sum = name##_block(w++, x + b, sum, table);                                                            \
            out[r] = sum;                                                                                              \
        }                                                                                                              \
    }
IQ_MATVEC(iq2_xs)
IQ_MATVEC(iq2_xxs)

// IQ1 uses a ternary grid and a signed 1/8 correction. Store both cases
// exactly in 32 KiB, with a common factor of 1/8 outside the integer sum.
static void iq1_table(int8x8_t *table) {
    for (int i = 0; i < 2048; i++) {
        int8x8_t q = vreinterpret_s8_u64(vcreate_u64(iq1s_grid[i])) * 8;
        table[i] = q + 1;
        table[2048 + i] = q - 1;
    }
}

static inline int32x4_t lookup_dot(const int8x8_t *table, unsigned lo, unsigned hi, const int8_t *x) {
    return vdotq_s32(vdupq_n_s32(0), vcombine_s8(table[lo], table[hi]), vld1q_s8(x));
}

// Repack into 48-bit groups, with the first 16 bits of a load belonging
// to the previous group or the block scale. No cross-block loads.
static void iq1_s_pack(block_iq1_s *weights, size_t n) {
    for (size_t i = 0; i < n; i++) {
        block_iq1_s old = weights[i];
        for (int g = 0; g < 8; g++) {
            uint64_t h = old.qh[g], word = (h >> 12) << 44;
            for (int j = 0; j < 4; j++) {
                uint64_t code = old.qs[4 * g + j] | (((h >> (3 * j)) & 7) << 8);
                word |= code << (j * 11);
            }
            memcpy((char *)(weights + i) + 2 + 6 * g, &word, 6);
        }
    }
}

static inline float iq1_s_block(const block_iq1_s *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    int32x4_t sum = vdupq_n_s32(0);
#pragma clang loop unroll_count(4)
    for (int g = 0; g < 8; g++) {
        uint64_t v = load64((const char *)w + 6 * g);
        const int8x8_t *base = table + ((v >> 52) & 2048);
        int32x4_t lo = lookup_dot(base, ((v >> 16) & 2047), ((v >> 27) & 2047), x->qs + 32 * g);
        int32x4_t hi = lookup_dot(base, ((v >> 38) & 2047), ((v >> 49) & 2047), x->qs + 32 * g + 16);
        sum = vmlaq_n_s32(sum, vaddq_s32(lo, hi), 1 + 2 * ((v >> 60) & 7));
    }
    return fmaf(half_value(w->d) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

typedef struct {
    uint16_t d;
    uint8_t scales[6], codes[48];
} IQ1M;
_Static_assert(sizeof(IQ1M) == sizeof(block_iq1_m), "IQ1_M size");

static void iq1_m_pack(block_iq1_m *weights, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const block_iq1_m *w = weights + i;
        uint16_t scales[4];
        memcpy(scales, w->scales, 8);
        IQ1M p = {0};
        uint64_t sc = 0;
        for (int j = 0; j < 4; j++) {
            p.d |= (scales[j] >> 12) << (4 * j);
            sc |= (uint64_t)(scales[j] & 4095) << (12 * j);
        }
        memcpy(p.scales, &sc, 6);
        for (int g = 0; g < 8; g++) {
            uint64_t word = 0;
            for (int j = 0; j < 4; j++) {
                unsigned high = (w->qh[2 * g + j / 2] >> (4 * (j % 2))) & 15;
                word |= (uint64_t)(w->qs[4 * g + j] | (high << 8)) << (12 * j);
            }
            memcpy(p.codes + 6 * g, &word, 6);
        }
        memcpy(weights + i, &p, sizeof(p));
    }
}

static inline float iq1_m_block(const block_iq1_m *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    uint64_t header = load64(w);
    int32x4_t sum = vdupq_n_s32(0);
#pragma clang loop unroll_count(2)
    for (int g = 0; g < 8; g++) {
        uint64_t v = load64((const char *)w + 6 + 6 * g);
        int32x4_t lo = lookup_dot(table, (v >> 16) & 4095, (v >> 28) & 4095, x->qs + 32 * g);
        int32x4_t hi = lookup_dot(table, (v >> 40) & 4095, v >> 52, x->qs + 32 * g + 16);
        sum = vmlaq_n_s32(sum, lo, 1 + 2 * ((header >> (16 + 6 * g)) & 7));
        sum = vmlaq_n_s32(sum, hi, 1 + 2 * ((header >> (19 + 6 * g)) & 7));
    }
    return fmaf(half_value((uint16_t)header) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

IQ_MATVEC(iq1_s)
IQ_MATVEC(iq1_m)
#undef IQ_MATVEC
