#pragma once
// Interleave 4 output rows by 32-bit words, one lane per row.
typedef struct {
    uint16_t d[4];
    int8_t q[8][16];
} Q8Panel;
_Static_assert(sizeof(Q8Panel) == 4 * sizeof(block_q8_0), "Q8_0 size");

static void q8_pack(void *data, int rows, int nb, Q8Panel *tmp) {
    for (int r = 0; r < rows; r += 4) {
        block_q8_0 *src = (block_q8_0 *)data + r * nb;
        for (int b = 0; b < nb; b++)
            for (int i = 0; i < 4; i++) {
                const block_q8_0 *w = src + i * nb + b;
                tmp[b].d[i] = w->d;
                for (int j = 0; j < 8; j++)
                    memcpy(tmp[b].q[j] + i * 4, w->qs + j * 4, 4);
            }
        memcpy(src, tmp, nb * sizeof(*tmp));
    }
}

static void q8_matvec(int rows, int nb, const Q8Panel *restrict w, const block_q8_0 *restrict x, float *restrict y) {
    for (int r = 0; r < rows; r += 4) {
        float32x4_t sum[2] = {0};
#pragma clang loop unroll_count(2)
        for (int b = 0; b < nb; b++, w++) {
            float32x4_t scale = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w->d))) * half_value(x[b].d);
            int32x4_t dot = vdupq_n_s32(0);
            for (int j = 0; j < 8; j += 4) {
                int8x16_t v = vld1q_s8(x[b].qs + 4 * j);
                dot = vdotq_laneq_s32(dot, vld1q_s8(w->q[j]), v, 0);
                dot = vdotq_laneq_s32(dot, vld1q_s8(w->q[j + 1]), v, 1);
                dot = vdotq_laneq_s32(dot, vld1q_s8(w->q[j + 2]), v, 2);
                dot = vdotq_laneq_s32(dot, vld1q_s8(w->q[j + 3]), v, 3);
            }
            sum[b & 1] = vfmaq_f32(sum[b & 1], scale, vcvtq_f32_s32(dot));
        }
        vst1q_f32(y + r, sum[0] + sum[1]);
    }
}

static void f32_matvec(int rows, int cols, const float *restrict w, const float *restrict x, float *restrict y) {
    for (int r = 0; r + 4 <= rows; r += 4, w += 4 * cols) {
        float32x4_t sum[4][4] = {0};
        for (int k = 0; k < cols; k += 16) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                float32x4_t b = vld1q_f32(x + k + 4 * j);
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; i++) {
                    float32x4_t a = vld1q_f32(w + 4 * k + 4 * (4 * j + i));
                    sum[i][j] = vfmaq_f32(sum[i][j], a, b);
                }
            }
        }
        for (int i = 0; i < 4; i++)
            y[r + i] = vaddvq_f32((sum[i][0] + sum[i][1]) + (sum[i][2] + sum[i][3]));
    }

    for (int r = rows & ~3; r < rows; r++, w += cols) {
        float32x4_t sum[8] = {0};
        for (int k = 0; k < cols; k += 32) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++)
                sum[j] = vfmaq_f32(sum[j], vld1q_f32(w + k + 4 * j), vld1q_f32(x + k + 4 * j));
        }
        y[r] = vaddvq_f32(((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7])));
    }
}

static void bf16_matvec(int rows, int cols, const uint16_t *restrict w, const uint16_t *restrict x, float *restrict y) {
    for (int r = 0; r + 4 <= rows; r += 4, w += 4 * cols) {
        float32x4_t sum[4][4] = {0};
        for (int k = 0; k < cols; k += 32) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                bfloat16x8_t b = vreinterpretq_bf16_u16(vld1q_u16(x + k + 8 * j));
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; i++) {
                    bfloat16x8_t a = vreinterpretq_bf16_u16(vld1q_u16(w + 4 * k + 8 * (4 * j + i)));
                    sum[i][j] = vbfdotq_f32(sum[i][j], a, b);
                }
            }
        }
        for (int i = 0; i < 4; i++)
            y[r + i] = vaddvq_f32((sum[i][0] + sum[i][1]) + (sum[i][2] + sum[i][3]));
    }
}

// Traverse the four output rows with a single sequential stream.
static void interleave(void *weights, int rows, size_t stride, void *tmp) {
    for (int r = 0; r + 4 <= rows; r += 4) {
        char *src = (char *)weights + r * stride;
        for (int i = 0; i < 4; i++)
            for (size_t k = 0; k < stride; k += 16)
                memcpy((char *)tmp + 4 * k + 16 * i, src + i * stride + k, 16);
        memcpy(src, tmp, 4 * stride);
    }
}
