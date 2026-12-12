// Single-thread CPU-only comparison. Reuse the same allocation before and
// after repacking. File I/O, validation and activation packing are untimed.
#include <stdint.h>
#include <math.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "ggml-cpu.h"
#include "gguf.h"
#include "q4-neon.h"

typedef struct {
    size_t offset;
    int rows, cols;
    void *weights;
    float *out, *ref, *tolerance;
    size_t stride;
} Matrix;

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW); }

static float half_value(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return h;
}

// Decode directly from the original bytes. Sum the Q8 values directly
// instead of using the packed activation sums or any ggml dot routine.
static float scalar_k(int blocks, const void *data, const block_q8_K *x, int five) {
    float result = 0;
    for (int i = 0; i < blocks; i++) {
        const block_q4_K *w = data;
        const block_q5_K *u = data;
        const uint8_t *s = five ? u[i].scales : w[i].scales;
        const uint8_t *qs = five ? u[i].qs : w[i].qs;
        int dot = 0, bias = 0;
        for (int g = 0; g < 8; g++) {
            int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
            int min = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
            for (int k = 0; k < 32; k++) {
                int q = (qs[(g / 2) * 32 + k] >> (4 * (g % 2))) & 15;
                if (five)
                    q |= ((u[i].qh[k] >> g) & 1) << 4;
                int y = x[i].qs[g * 32 + k];
                dot += scale * q * y;
                bias += min * y;
            }
        }
        // Match the FP32 correction and accumulation order in both kernels.
        if (five) {
            result += fmaf(half_value(u[i].d) * x[i].d, dot, (-half_value(u[i].dmin) * x[i].d) * bias);
            continue;
        }
        result = fmaf(-half_value(w[i].dmin) * x[i].d, bias, result);
        result = fmaf(half_value(w[i].d) * x[i].d, dot, result);
    }
    return result;
}

static uint64_t scan(const void *data, size_t bytes) {
    const uint64_t *p = data;
    uint64x2_t a = {0}, b = {0}, c = {0}, d = {0};
    for (size_t i = 0; i < bytes / 8; i += 8) {
        a += vld1q_u64(p + i);
        b += vld1q_u64(p + i + 2);
        c += vld1q_u64(p + i + 4);
        d += vld1q_u64(p + i + 6);
    }
    return vaddvq_u64(a + b + c + d);
}

#include "iq-neon.h"
#include "dense-neon.h"
#include "rows-neon.h"

static float bf_value(uint16_t val) {
    uint32_t bits = (uint32_t)val << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Different reduction orders change rounding on floating-point matrices.
// Accumulate the reference in double, and bound the absolute difference
// relative to the sum of absolute terms to account for cancellation.
static float scalar_dense(enum ggml_type type, const void *w, const void *x, int cols, float *tolerance) {
    double sum = 0, norm = 0;
    if (type == GGML_TYPE_Q8_0) {
        const block_q8_0 *a = w, *b = x;
        for (int j = 0; j < cols / 32; j++) {
            int dot = 0;
            for (int i = 0; i < 32; i++)
                dot += a[j].qs[i] * b[j].qs[i];
            double v = (double)half_value(a[j].d) * half_value(b[j].d) * dot;
            sum += v;
            norm += fabs(v);
        }
    } else {
        for (int i = 0; i < cols; i++) {
            double v = type == GGML_TYPE_F32
                           ? (double)((const float *)w)[i] * ((const float *)x)[i]
                           : (double)bf_value(((const uint16_t *)w)[i]) * bf_value(((const uint16_t *)x)[i]);
            sum += v;
            norm += fabs(v);
        }
    }
    *tolerance = 3e-6f * norm;
    return sum;
}

// Scalar oracle reads unmodified GGUF bytes. Neither the panel packing nor
// the lookup tables used by the NEON kernels participate in this calculation.
static float scalar_iq(enum ggml_type type, int nb, const void *data, const block_q8_K *x) {
    float result = 0;
    for (int b = 0; b < nb; b++) {
        int dot = 0;
        uint16_t d;
        for (int g = 0; g < 32; g++) {
            uint64_t code;
            int scale, sign;
            if (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
                int idx, delta;
                if (type == GGML_TYPE_IQ1_S) {
                    const block_iq1_s *w = (const block_iq1_s *)data + b;
                    d = w->d;
                    uint16_t h = w->qh[g / 4];
                    idx = w->qs[g] | (((h >> (3 * (g % 4))) & 7) << 8);
                    delta = (h & 0x8000) ? -1 : 1;
                    scale = (h >> 12) & 7;
                } else {
                    const block_iq1_m *w = (const block_iq1_m *)data + b;
                    uint16_t sc[4];
                    memcpy(sc, w->scales, 8);
                    d = (sc[0] >> 12) | ((sc[1] >> 8) & 240) | ((sc[2] >> 4) & 3840) | (sc[3] & 61440);
                    unsigned h = w->qh[g / 2] >> (4 * (g % 2));
                    idx = w->qs[g] | ((h & 7) << 8);
                    delta = (h & 8) ? -1 : 1;
                    scale = (sc[g / 8] >> (3 * ((g / 2) % 4))) & 7;
                }
                const int8_t *grid = (const int8_t *)&iq1s_grid[idx];
                for (int i = 0; i < 8; i++)
                    dot += (2 * scale + 1) * (8 * grid[i] + delta) * x[b].qs[8 * g + i];
                continue;
            }
            if (type == GGML_TYPE_IQ2_XS) {
                const block_iq2_xs *w = (const block_iq2_xs *)data + b;
                d = w->d;
                scale = (w->scales[g / 4] >> (4 * ((g / 2) % 2))) & 15;
                code = iq2xs_grid[w->qs[g] & 511];
                sign = ksigns_iq2xs[w->qs[g] >> 9];
            } else {
                const block_iq2_xxs *w = (const block_iq2_xxs *)data + b;
                d = w->d;
                const uint8_t *q = (const uint8_t *)w->qs + 8 * (g / 4);
                uint32_t aux;
                memcpy(&aux, q + 4, 4);
                scale = aux >> 28;
                code = iq2xxs_grid[q[g % 4]];
                sign = ksigns_iq2xs[(aux >> (7 * (g % 4))) & 127];
            }
            for (int i = 0; i < 8; i++) {
                int coef = (code >> (i * 8)) & 255;
                if (sign & (1 << i))
                    coef = -coef;
                dot += (1 + 2 * scale) * coef * x[b].qs[8 * g + i];
            }
        }
        result = fmaf(half_value(d) * x[b].d, dot * 0.125f, result);
    }
    return result;
}

static int compare(const void *a, const void *b) {
    return (*(double *)a > *(double *)b) - (*(double *)a < *(double *)b);
}

typedef struct {
    enum ggml_type type;
    Matrix *ops;
    int count, sets;
    void *x;
    int8x8_t *table;
    ggml_vec_dot_t ggml;
} Case;

enum Mode { READ, GGML, NEON };

static void run(const Case *c, const Matrix *m, enum Mode mode) {
    if (mode == GGML) {
        for (int r = 0; r < m->rows; r++)
            c->ggml(m->cols, m->out + r, 0, (char *)m->weights + r * m->stride, 0, c->x, 0, 1);
        return;
    }
    int nb = m->cols / 256;
    switch (c->type) {
    case GGML_TYPE_Q8_0:
        q8_matvec(m->rows, m->cols / 32, m->weights, c->x, m->out);
        break;
    case GGML_TYPE_F32:
        f32_matvec(m->rows, m->cols, m->weights, c->x, m->out);
        break;
    case GGML_TYPE_BF16:
        bf16_matvec(m->rows, m->cols, m->weights, c->x, m->out);
        break;
    case GGML_TYPE_Q5_K:
        q5_matvec(m->rows, nb, m->weights, c->x, m->out);
        break;
    case GGML_TYPE_Q4_K:
        q4_matvec(m->rows, nb, m->weights, c->x, m->out);
        break;
    case GGML_TYPE_IQ2_XS:
        iq2_xs_matvec(m->rows, nb, m->weights, c->x, m->out, c->table);
        break;
    case GGML_TYPE_IQ2_XXS:
        iq2_xxs_matvec(m->rows, nb, m->weights, c->x, m->out, c->table);
        break;
    case GGML_TYPE_IQ1_M:
        iq1_m_matvec(m->rows, nb, m->weights, c->x, m->out, c->table);
        break;
    case GGML_TYPE_IQ1_S:
        iq1_s_matvec(m->rows, nb, m->weights, c->x, m->out, c->table);
        break;
    default:
        abort();
    }
}

static void verify(const Case *c, enum Mode mode) {
    size_t n = 0;
    double worst = 0;
    for (int i = 0; i < c->count; i++) {
        Matrix *m = c->ops + i;
        run(c, m, mode);
        for (int r = 0; r < m->rows; r++) {
            double err = fabs((double)m->out[r] - m->ref[r]);
            if (!(err <= m->tolerance[r])) {
                fprintf(stderr, "%s %s mismatch matrix %d row %d: %.9g vs %.9g\n", ggml_type_name(c->type),
                        mode == GGML ? "ggml" : "neon", i, r, m->out[r], m->ref[r]);
                exit(2);
            }
            worst = fmax(worst, err);
            n++;
        }
    }
    printf("  %s %zu rows, max abs error %.3g\n", mode == GGML ? "ggml" : "neon", n, worst);
}

static void measure(const Case *c, enum Mode mode) {
    size_t bytes = 0;
    for (int i = 0; i < c->count; i++)
        bytes += c->ops[i].stride * c->ops[i].rows;
    double times[11], check = 0;
    for (int pass = -1; pass < 11; pass++) {
        uint64_t checksum = 0;
        uint64_t start = now();
        for (int i = 0; i < c->count; i++) {
            Matrix *m = c->ops + i;
            if (mode == READ)
                checksum += scan(m->weights, m->stride * m->rows);
            else
                run(c, m, mode);
        }
        double elapsed = (now() - start) * 1e-6;
        if (pass >= 0)
            times[pass] = elapsed;
        check += checksum;
        if (mode != READ)
            for (int i = 0; i < c->count; i++)
                for (int r = 0; r < c->ops[i].rows; r++)
                    check += c->ops[i].out[r];
    }
    qsort(times, 11, sizeof(double), compare);
    const char *label[] = {"read", "ggml", "neon"};
    printf("  %-5s %7.3f ms  %6.2f GB/s (%.2f..%.2f) %.4f ms/set check %.8g\n", label[mode], times[5],
           bytes / 1e6 / times[5], bytes / 1e6 / times[10], bytes / 1e6 / times[0], times[5] / c->sets, check);
}

static void benchmark(struct gguf_context *ctx, FILE *file, enum ggml_type type) {
    const struct ggml_type_traits_cpu *traits = ggml_get_type_traits_cpu(type);
    Case c = {.type = type, .ggml = traits->vec_dot};
    // Sample eight experts per layer. Rotate over disjoint sets until even
    // the least frequent format has a large working set for the timed scan.
    size_t active = 0, bytes = 0, rows = 0;
    int maxcols = 0, sets = 1;
    int64_t nt = gguf_get_n_tensors(ctx);
    c.ops = calloc(nt * 8, sizeof(Matrix));
    if (!c.ops)
        exit(1);
    for (int set = 0; set < sets; set++) {
        for (int i = 0; i < nt; i++) {
            const char *name = gguf_get_tensor_name(ctx, i);
            if (gguf_get_tensor_type(ctx, i) != type || !strncmp(name, "blk.40.", 7) ||
                !strcmp(name, "token_embd.weight"))
                continue;
            const int64_t *dims = gguf_get_tensor_ne(ctx, i);
            if (type == GGML_TYPE_F32 && !strstr(name, "ffn_gate_inp"))
                continue;
            if (dims[0] <= 0 || dims[0] > 8192 || dims[1] <= 0 || dims[1] > 248320 || dims[0] % 256 ||
                (dims[1] % 4 && type != GGML_TYPE_F32) || (dims[2] != 1 && dims[2] != 256) || dims[3] != 1)
                abort();
            if (dims[0] > maxcols)
                maxcols = dims[0];
            int n = dims[2] == 1 ? 1 : 8;
            size_t stride = ggml_row_size(type, dims[0]);
            size_t len = stride * dims[1];
            if (len * dims[2] != gguf_get_tensor_size(ctx, i))
                abort();
            for (int j = 0; j < n; j++) {
                // Give gate, up and down the same expert IDs within a layer.
                int layer = 0;
                if (n > 1 && sscanf(name, "blk.%d.", &layer) != 1)
                    abort();
                int expert = n == 1 ? 0 : (layer * 17 + set * 8 + j) * 37 % 256;
                c.ops[c.count++] =
                    (Matrix){.offset = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, i) + expert * len,
                             .cols = dims[0],
                             .rows = dims[1],
                             .stride = stride};
                bytes += len;
                rows += dims[1];
            }
        }
        if (!set) {
            if (!bytes) {
                fprintf(stderr, "No %s matrices\n", ggml_type_name(type));
                exit(1);
            }
            active = bytes;
            if (type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_XS ||
                type == GGML_TYPE_IQ2_XXS) {
                while (active * sets < 128 * 1024 * 1024 && sets < 8)
                    sets *= 2;
                c.ops = realloc(c.ops, nt * 8 * sets * sizeof(Matrix));
                if (!c.ops)
                    exit(1);
            }
        }
    }

    c.sets = sets;
    char *base = malloc(bytes);
    float *output = calloc(3 * rows, sizeof(float)), *in = malloc(maxcols * sizeof(float));
    c.x = malloc(ggml_row_size(traits->vec_dot_type, maxcols));
    if (!base || !output || !in || !c.x)
        exit(1);
    for (int i = 0; i < maxcols; i++)
        in[i] = sinf(0.01f * i);
    ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(in, c.x, maxcols);
    printf("%s %d sets, %.3f MB per token, %.3f MB scanned\n", ggml_type_name(type), sets, active / 1e6, bytes / 1e6);
    size_t off = 0, idx = 0;
    for (int i = 0; i < c.count; i++) {
        Matrix *m = c.ops + i;
        size_t len = m->rows * m->stride;
        m->weights = base + off;
        m->out = output + idx;
        m->ref = m->out + rows;
        m->tolerance = m->ref + rows;
        if (fseeko(file, m->offset, SEEK_SET) || fread(m->weights, 1, len, file) != len)
            exit(1);
        for (int r = 0; r < m->rows; r++) {
            const void *w = (char *)m->weights + r * m->stride;
            if (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0)
                m->ref[r] = scalar_dense(type, w, c.x, m->cols, m->tolerance + r);
            else
                m->ref[r] = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)
                                ? scalar_k(m->cols / 256, w, c.x, type == GGML_TYPE_Q5_K)
                                : scalar_iq(type, m->cols / 256, w, c.x);
        }
        off += len;
        idx += m->rows;
    }
    verify(&c, GGML);
    measure(&c, READ);
    measure(&c, GGML);
    uint64_t start = now();
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16) {
        void *tmp = malloc(4 * maxcols * 4);
        if (!tmp)
            exit(1);
        for (int i = 0; i < c.count; i++)
            interleave(c.ops[i].weights, c.ops[i].rows, c.ops[i].stride, tmp);
        free(tmp);
    } else if (type == GGML_TYPE_Q8_0) {
        Q8Panel *tmp = malloc(maxcols / 32 * sizeof(*tmp));
        if (!tmp)
            exit(1);
        for (int i = 0; i < c.count; i++)
            q8_pack(c.ops[i].weights, c.ops[i].rows, c.ops[i].cols / 32, tmp);
        free(tmp);
    } else if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        void *tmp = malloc((maxcols / 256) * sizeof(Q5Panel));
        if (!tmp)
            exit(1);
        for (int i = 0; i < c.count; i++)
            k_pack(c.ops[i].weights, c.ops[i].rows, c.ops[i].cols / 256, tmp, type == GGML_TYPE_Q5_K);
        free(tmp);
    } else if (type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ1_S) {
        c.table = malloc(4096 * sizeof(*c.table));
        if (!c.table)
            exit(1);
        iq1_table(c.table);
        if (type == GGML_TYPE_IQ1_M)
            iq1_m_pack((void *)base, bytes / sizeof(block_iq1_m));
        else
            iq1_s_pack((void *)base, bytes / sizeof(block_iq1_s));
    } else if (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_XXS) {
        int xs = type == GGML_TYPE_IQ2_XS;
        c.table = malloc(128 * sizeof(*c.table));
        if (!c.table)
            exit(1);
        iq2_table(c.table);
        if (!xs)
            iq2_xxs_pack((void *)base, bytes / sizeof(block_iq2_xxs));
    }
    printf("  setup %.2f ms\n", (now() - start) * 1e-6);
    verify(&c, NEON);
    measure(&c, NEON);
    free(c.table);
    free(c.x);
    free(in);
    free(output);
    free(base);
    free(c.ops);
}

// Use rows from disk, with I/O outside the timed section. A token needs
// one main row and sixteen smaller rows, or one pass over each filter.
// The output scratch is reused, just as it is during generation.
static void rows_bench(struct gguf_context *ctx, FILE *file, enum ggml_type type) {
    const int embedding = type == GGML_TYPE_IQ4_NL;
    int cols = 0, n = 0, channels = 0;
    size_t bytes = 0;
    for (int i = 0; i < gguf_get_n_tensors(ctx); i++) {
        const char *name = gguf_get_tensor_name(ctx, i);
        if (gguf_get_tensor_type(ctx, i) != type || !strncmp(name, "blk.40.", 7))
            continue;
        if (!embedding && !strstr(name, "conv1d."))
            continue;
        const int64_t *dims = gguf_get_tensor_ne(ctx, i);
        cols = dims[0];
        if (embedding) {
            if (cols != 2048 && cols != 128)
                abort();
            n = cols == 2048 ? 1 : 16;
            channels = 1;
        } else {
            if (cols != 4 || dims[1] != 8192)
                abort();
            channels = dims[1];
            n++;
        }
        bytes += gguf_get_tensor_size(ctx, i);
    }
    if (!n) {
        fprintf(stderr, "no rows found\n");
        exit(1);
    }
    const size_t stride = ggml_row_size(type, cols);
    const int samples = embedding ? 16384 : (type == GGML_TYPE_F16 ? 256 : 8);
    const int calls = n * samples;
    size_t chunk = stride * channels;
    size_t size = chunk * (embedding ? calls : n);
    if (size > bytes)
        abort();
    char *w = malloc(size);
    float *x = malloc(4 * channels * sizeof(float)), *y = malloc((embedding ? cols : channels) * sizeof(float));
    if (!w || !x || !y)
        exit(1);
    size_t off = 0;
    for (int i = 0; i < gguf_get_n_tensors(ctx); i++) {
        const char *name = gguf_get_tensor_name(ctx, i);
        if (gguf_get_tensor_type(ctx, i) != type || !strncmp(name, "blk.40.", 7))
            continue;
        if (!embedding && !strstr(name, "conv1d."))
            continue;
        size_t length = embedding ? size : chunk;
        if (length > size - off || fseeko(file, gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, i), SEEK_SET) ||
            fread(w + off, 1, length, file) != length)
            exit(1);
        off += length;
    }
    for (int i = 0; i < 4 * channels; i++)
        x[i] = sinf(i * 0.01f);
    ggml_to_float_t decode = ggml_get_type_traits(type)->to_float;
    ggml_vec_dot_t dot = ggml_get_type_traits_cpu(type)->vec_dot;
    printf("%s %s %d x %d, %d evaluations per pass\n", ggml_type_name(type), embedding ? "row" : "conv", n,
           embedding ? cols : channels, samples);
    for (int fast = 0; fast <= 1; fast++) {
        double times[11], check = 0, worst = 0;
        for (int pass = -1; pass < 11; pass++) {
            uint64_t start = now();
            for (int i = 0; i < calls; i++) {
                const char *p = w + (embedding ? i : i % n) * chunk;
                if (embedding) {
                    if (fast)
                        iq4_row((const void *)p, y, cols);
                    else
                        decode(p, y, cols);
                } else if (fast)
                    conv4(p, x, y, channels, type == GGML_TYPE_F16);
                else
                    for (int j = 0; j < channels; j++)
                        dot(4, y + j, 0, p + j * stride, 0, x + 4 * j, 0, 1);
                // Make every output observable without charging a checksum
                // pass or keeping all the expanded embeddings around.
                __asm__ volatile("" ::"r"(y) : "memory");
                if (pass == -1 && (embedding || i < n)) {
                    if (embedding) {
                        const block_iq4_nl *q = (const void *)p;
                        for (int j = 0; j < cols; j++) {
                            int code = (q[j / 32].qs[j % 16] >> (4 * ((j / 16) % 2))) & 15;
                            float ref = half_value(q[j / 32].d) * kvalues_iq4nl[code];
                            if (y[j] != ref)
                                abort();
                        }
                    } else
                        for (int j = 0; j < channels; j++) {
                            double ref = 0, norm = 0;
                            for (int k = j * 4; k < j * 4 + 4; k++) {
                                float a = type == GGML_TYPE_F16 ? half_value(((const uint16_t *)p)[k])
                                                                : ((const float *)p)[k];
                                double term = (double)a * x[k];
                                ref += term;
                                norm += fabs(term);
                            }
                            double err = fabs(ref - y[j]);
                            if (!(err <= 1e-6 * norm))
                                abort();
                            worst = fmax(worst, err);
                        }
                }
            }
            if (pass >= 0)
                times[pass] = (now() - start) * 1e-6;
            check += y[0];
        }
        qsort(times, 11, sizeof(double), compare);
        printf("  %-5s %.3f us/token, %.2f GB/s, max abs error %.3g check %.8g\n", fast ? "neon" : "ggml",
               times[5] * 1000 / samples, chunk * calls / 1e6 / times[5], worst, check);
    }
    free(w);
    free(x);
    free(y);
}

static void embeddings(struct gguf_context *ctx, FILE *file, const char *path) {
    rows_bench(ctx, file, GGML_TYPE_IQ4_NL);
    char *second = strdup(path);
    if (!second)
        exit(1);
    char *part = strstr(second, "-00001-of-00002.gguf");
    if (!part) {
        fprintf(stderr, "expected first of two shards\n");
        exit(1);
    }
    part[5] = '2';
    struct gguf_context *other = gguf_init_from_file(second, (struct gguf_init_params){.no_alloc = true});
    FILE *table = fopen(second, "rb");
    if (!other || !table)
        exit(1);
    rows_bench(other, table, GGML_TYPE_IQ4_NL);
    fclose(table);
    gguf_free(other);
    free(second);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s FIRST.gguf [format]\n", argv[0]);
        return 1;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    ggml_cpu_init();
    struct gguf_context *ctx = gguf_init_from_file(argv[1], (struct gguf_init_params){.no_alloc = true});
    FILE *file = fopen(argv[1], "rb");
    if (!ctx || !file)
        return 1;
    if (gguf_get_n_tensors(ctx) < 1)
        return 1;
    const char *filter = argc == 3 ? argv[2] : strstr(argv[0], "bench-q4") ? "q4_K" : NULL;
    enum ggml_type formats[] = {GGML_TYPE_F32,   GGML_TYPE_BF16,   GGML_TYPE_Q8_0,    GGML_TYPE_Q5_K,
                                GGML_TYPE_Q4_K,  GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M,
                                GGML_TYPE_IQ1_S, GGML_TYPE_IQ4_NL, GGML_TYPE_F16};
    int found = 0;
    for (size_t i = 0; i < sizeof(formats) / sizeof(*formats); i++) {
        if (filter && strcasecmp(filter, ggml_type_name(formats[i])))
            continue;
        if (formats[i] == GGML_TYPE_IQ4_NL)
            embeddings(ctx, file, argv[1]);
        else if (formats[i] == GGML_TYPE_F16)
            rows_bench(ctx, file, formats[i]);
        else {
            benchmark(ctx, file, formats[i]);
            if (formats[i] == GGML_TYPE_F32)
                rows_bench(ctx, file, formats[i]);
        }
        found++;
    }
    fclose(file);
    gguf_free(ctx);
    if (!found)
        fprintf(stderr, "Unknown format: %s\n", filter);
    return !found;
}
