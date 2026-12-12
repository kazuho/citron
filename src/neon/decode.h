// Single-position operations for the Qwen4 target graph. Each thread
// owns whole output rows. Only reductions within a row use SIMD lanes.
#pragma once
#include "q4-neon.h"

static inline float half_value(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return h;
}
#include "dense-neon.h"
#include "iq-neon.h"
#include "rows-neon.h"

static inline float dot(const float *x, const float *y, int n) {
    float32x4_t s[4] = {0};
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++)
            s[j] = vfmaq_f32(s[j], vld1q_f32(x + i + 4 * j), vld1q_f32(y + i + 4 * j));
    return vaddvq_f32((s[0] + s[1]) + (s[2] + s[3]));
}

static inline float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// Range reduction to [-ln(2)/2, ln(2)/2], then a degree-six polynomial.
static inline float32x4_t sigmoid4(float32x4_t x) {
    x = vminq_f32(vdupq_n_f32(80), vmaxq_f32(-x, vdupq_n_f32(-80)));
    float32x4_t n = vrndnq_f32(x * 1.44269504089f);
    float32x4_t r = vfmsq_n_f32(x, n, 0.69314718056f);
    float32x4_t y = vdupq_n_f32(1.f / 720);
    y = vfmaq_f32(vdupq_n_f32(1.f / 120), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.f / 24), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.f / 6), y, r);
    y = vfmaq_f32(vdupq_n_f32(0.5f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1), y, r);
    y = vfmaq_f32(vdupq_n_f32(1), y, r);
    return vdupq_n_f32(1) / (1.f + y * vreinterpretq_f32_s32((vcvtq_s32_f32(n) + 127) << 23));
}

static inline int8x16_t quant16(const float *x, float scale) {
    int16x4_t a[4];
    for (int j = 0; j < 4; j++)
        a[j] = vmovn_s32(vcvtnq_s32_f32(vld1q_f32(x + 4 * j) * scale));
    return vcombine_s8(vmovn_s16(vcombine_s16(a[0], a[1])), vmovn_s16(vcombine_s16(a[2], a[3])));
}

static inline float absmax(const float *x, int n) {
    float32x4_t m[4] = {0};
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++)
            m[j] = vmaxq_f32(m[j], vabsq_f32(vld1q_f32(x + i + j * 4)));
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
}

static inline void pack_k(const float *x, block_q8_K *y, int blocks) {
    for (int b = 0; b < blocks; b++, x += 256, y++) {
        float max = absmax(x, 256), scale = max ? 127.f / max : 0;
        y->d = max ? 1.f / scale : 0;
        for (int j = 0; j < 16; j++) {
            int8x16_t q = quant16(x + 16 * j, scale);
            vst1q_s8(y->qs + 16 * j, q);
            y->bsums[j] = vaddlvq_s8(q);
        }
    }
}

static inline void pack_q8(const float *x, block_q8_0 *y, int blocks) {
    for (int b = 0; b < blocks; b++, x += 32, y++) {
        float max = absmax(x, 32), scale = max ? 127.f / max : 0;
        __fp16 d = max / 127.f;
        memcpy(&y->d, &d, 2);
        for (int j = 0; j < 32; j += 16)
            vst1q_s8(y->qs + j, quant16(x + j, scale));
    }
}

static void normalize(const float *x, const float *w, float *out, int n, const float *gate) {
    float inv = 1.f / sqrtf(dot(x, x, n) / n + 1e-6f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i) * inv * vld1q_f32(w + i);
        if (gate)
            v *= sigmoid4(vld1q_f32(gate + i));
        vst1q_f32(out + i, v);
    }
}

static void rotary(float *x, const float *cs) {
    for (int i = 0; i < 32; i++) {
        float a = x[i], b = x[i + 32];
        x[i] = a * cs[i] - b * cs[i + 32];
        x[i + 32] = a * cs[i + 32] + b * cs[i];
    }
}

static void delta(float *state, const float *qkv, const float *coef, float *out, int first, int last) {
    for (int r = first; r < last; r++) {
        int h = r / 128;
        const float *q = qkv + (h % 16) * 128, *k = q + 2048;
        float *s = state + r * 128;
        float decay = coef[32 + h];
        float update = (qkv[4096 + r] - dot(s, k, 128) * decay) * coef[h];
        float32x4_t sum[4] = {0};
        for (int i = 0; i < 128; i += 16)
            for (int j = 0; j < 4; j++) {
                int z = i + j * 4;
                float32x4_t v = vfmaq_n_f32(vld1q_f32(s + z) * decay, vld1q_f32(k + z), update);
                vst1q_f32(s + z, v);
                sum[j] = vfmaq_f32(sum[j], v, vld1q_f32(q + z));
            }
        out[r] = vaddvq_f32((sum[0] + sum[1]) + (sum[2] + sum[3]));
    }
}

static void route(float *x, float *ids, float *prob) {
    float peak = 0, sum = 0;
    for (int j = 0; j < 8; j++) {
        int best = 0;
        for (int i = 1; i < 256; i++)
            if (x[i] > x[best])
                best = i;
        if (!j)
            peak = x[best];
        ids[j] = best;
        sum += prob[j] = expf(x[best] - peak);
        x[best] = -INFINITY;
    }
    for (int j = 0; j < 8; j++)
        prob[j] /= sum;
}

// Find the 512th largest nonnegative score with four radix passes.
// Emit strictly higher scores first, then ties in original pool order.
static void select_pools(const float *scores, uint32_t *ids, int n) {
    if (n <= 512) {
        for (int i = 0; i <= n; i++)
            ids[i] = i;
        return;
    }
    uint32_t prefix = 0, mask = 0;
    int rank = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
        int counts[256] = {0};
        for (int i = 0; i < n; i++) {
            uint32_t v;
            memcpy(&v, scores + i, 4);
            if ((v & mask) == prefix)
                counts[(v >> shift) & 255]++;
        }
        int bin = 255;
        while (rank > counts[bin])
            rank -= counts[bin--];
        prefix |= (uint32_t)bin << shift;
        mask |= 255u << shift;
    }
    float cutoff;
    memcpy(&cutoff, &prefix, 4);
    int used = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < n && used < 512; i++)
            if (pass ? scores[i] == cutoff : scores[i] > cutoff)
                ids[used++] = i;
    ids[512] = n;
}

static inline void expand_q8(const block_q8_0 *src, float *dst) {
    for (int j = 0; j < 8; j++) {
        float d = half_value(src[j].d);
        unpack16(vld1q_s8(src[j].qs), d, dst + 32 * j);
        unpack16(vld1q_s8(src[j].qs + 16), d, dst + 32 * j + 16);
    }
}

// Compute adjacent heads together so each packed KV block is expanded once per pair.
static void attention(const float *q, const uint32_t *selected, const block_q8_0 *kv, float *scores, float *out, int h,
                      int pos) {
    int len = pos + 1;
    float tmp[256], peak[2] = {-INFINITY, -INFINITY};
    int n = len < 2052 ? len : 2048 + len % 4;
    for (int i = 0; i < n; i++) {
        unsigned at = selected[i / 4] * 4 + i % 4;
        if (at > (unsigned)pos)
            at = 0;
        expand_q8(kv + at * 32 + h / 8 * 8, tmp);
        for (int j = 0; j < 2; j++) {
            float v = dot(q + (h + j) * 256, tmp, 256) * 0.0625f;
            scores[(h + j) * 2056 + i] = v;
            peak[j] = fmaxf(peak[j], v);
        }
    }
    for (int j = 0; j < 2; j++) {
        float sum = 0, *s = scores + (h + j) * 2056;
        for (int i = 0; i < n; i++)
            sum += s[i] = expf(s[i] - peak[j]);
        for (int i = 0; i < n; i++)
            s[i] /= sum;
    }
    memset(out + h * 256, 0, 512 * sizeof(float));
    for (int i = 0; i < n; i++) {
        unsigned at = selected[i / 4] * 4 + i % 4;
        if (at > (unsigned)pos)
            at = 0;
        expand_q8(kv + at * 32 + 16 + h / 8 * 8, tmp);
        for (int j = 0; j < 2; j++) {
            float *o = out + (h + j) * 256, v = scores[(h + j) * 2056 + i];
            for (int k = 0; k < 256; k += 4)
                vst1q_f32(o + k, vfmaq_n_f32(vld1q_f32(o + k), vld1q_f32(tmp + k), v));
        }
    }
}
