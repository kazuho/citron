#include "bindings.h"
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#include <ruby/thread.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <fcntl.h>
#include <unistd.h>
#include <math.h>
#include "neon/decode.h"

// Compile the single-token graph once. Offsets stay in words just as in
// the Metal graph. Only the last few instructions depend on requesting logits.
#define OPS(X)                                                                                                         \
    X(mv_q4_k)                                                                                                         \
    X(mv_q5_k) X(mv_q8_0) X(mv_bf16) X(mv_f32) X(mv_iq1_s) X(mv_iq1_m) X(mv_iq2_xs) X(mv_iq2_xxs) X(embedding) X(rms)  \
        X(norm) X(low_rank) X(mix_streams) X(combine) X(route) X(swiglu) X(experts) X(ple_gate) X(ple_conv) X(conv)    \
            X(delta_prepare) X(delta_net) X(rope) X(cache_kv) X(pool_keys) X(pool_scores) X(select_pools) X(qk)        \
                X(softmax) X(attend) X(attention_gate)
#define TAG(x) OP_##x,
#define NAME(x) #x,
enum Op { OPS(TAG) OP_COUNT };
static const char *names[] = {OPS(NAME)};
typedef struct {
    enum Op op;
    uint32_t p[8];
    size_t stride;
} Command;
typedef struct CPU CPU;
typedef struct {
    CPU *cpu;
    int id;
    pthread_t thread;
} Worker;
struct CPU {
    float *w, *a;
    size_t bytes, arena;
    int cap, nt, created, stop, busy, done;
    unsigned generation;
    pthread_mutex_t lock;
    pthread_cond_t start, finish;
    Worker workers[16];
    Command *cmd;
    int prompt, total, end, pos;
    float cs[2][64];
    int8x8_t iq1[4096], iq2[128];
    atomic_uint arrived;
    int profile, steps;
    uint64_t elapsed[OP_COUNT], waited[OP_COUNT];
};

static void check(int ok) {
    if (!ok)
        rb_raise(rb_eArgError, "invalid CPU graph or buffer extent");
}
static void extent(size_t bytes, uint32_t offset, size_t size) {
    check((size_t)offset * 4 <= bytes && size <= bytes - (size_t)offset * 4);
}

static void compile(CPU *d, Command *c, VALUE cmd, void *tmp) {
    VALUE tag = rb_ary_entry(cmd, 0), args = rb_ary_entry(cmd, 3);
    const char *name = StringValueCStr(tag);
    int op = 0;
    while (op < OP_COUNT && strcmp(name, names[op]))
        op++;
    if (op == OP_COUNT)
        rb_raise(rb_eArgError, "unknown CPU kernel %s", name);
    c->op = op;
    StringValue(args);
    check(RSTRING_LEN(args) <= sizeof(c->p) && RSTRING_LEN(args) % 4 == 0);
    uint32_t *p = c->p;
    memcpy(p, RSTRING_PTR(args), RSTRING_LEN(args));
#define A(i, n) extent(d->arena, p[i], (size_t)(n) * 4)
#define W(i, n) extent(d->bytes, p[i], (size_t)(n) * 4)
    if (op <= OP_mv_iq2_xxs) {
        int cols = p[3], rows = p[4], slots = p[5], routed = op >= OP_mv_iq1_s;
        check(cols >= 256 && cols <= 8192 && cols % 256 == 0 && rows > 0 && rows <= 248320 &&
              (rows % 4 == 0 || (rows == 1 && op == OP_mv_f32)) && slots == (routed ? 8 : 1) &&
              (p[7] == 1 || (routed && p[7] == 8)));
        if (routed) {
            check((cols == 2048 && rows == 512 && p[7] == 1) || (cols == 512 && rows == 2048 && p[7] == 8));
            A(6, 8);
        }
        A(1, cols * p[7]);
        A(2, rows * slots);
        static const int block[] = {
            sizeof(block_q4_K),  sizeof(block_q5_K),   8 * sizeof(block_q8_0), 512, 1024, sizeof(block_iq1_s),
            sizeof(block_iq1_m), sizeof(block_iq2_xs), sizeof(block_iq2_xxs)};
        c->stride = cols / 256 * block[op];
        size_t size = c->stride * rows * (routed ? 256 : 1);
        extent(d->bytes, p[0], size);
        void *w = d->w + p[0];
        switch (op) {
        case OP_mv_q4_k:
        case OP_mv_q5_k:
            k_pack(w, rows, cols / 256, tmp, op == OP_mv_q5_k);
            break;
        case OP_mv_q8_0:
            q8_pack(w, rows, cols / 32, tmp);
            break;
        case OP_mv_f32:
        case OP_mv_bf16:
            interleave(w, rows, c->stride, tmp);
            break;
        case OP_mv_iq1_s:
            iq1_s_pack(w, size / sizeof(block_iq1_s));
            break;
        case OP_mv_iq1_m:
            iq1_m_pack(w, size / sizeof(block_iq1_m));
            break;
        case OP_mv_iq2_xxs:
            iq2_xxs_pack(w, size / sizeof(block_iq2_xxs));
            break;
        default:
            break;
        }
        return;
    }
    int pools = (d->cap + 3) / 4;
    switch (op) {
    case OP_embedding:
        check(p[2] == 8192 || p[2] == 2048);
        A(0, 288);
        A(1, p[2]);
        break;
    case OP_rms:
        check(p[3] == 4);
        A(0, 8192);
        W(1, 8192);
        A(2, 8192);
        break;
    case OP_norm:
        check(p[3] == 128 && p[4] == 32 && p[5] == 0);
        A(0, 4096);
        W(1, 128);
        A(2, 4096);
        A(6, 12288);
        break;
    case OP_low_rank:
        A(0, 256);
        A(1, 256);
        break;
    case OP_mix_streams:
        A(0, 8192);
        A(1, 8192);
        A(2, 2048);
        break;
    case OP_combine:
        A(0, 8192);
        A(1, 2048);
        A(2, 260);
        break;
    case OP_route:
        A(0, 256);
        A(1, 8);
        A(2, 8);
        break;
    case OP_swiglu:
        check(p[2] == 4096 || p[2] == 512);
        A(0, p[2]);
        A(1, p[2]);
        break;
    case OP_experts:
        A(0, 16384);
        A(1, 8);
        A(2, 2048);
        A(3, 1);
        break;
    case OP_ple_gate:
        A(0, 8192);
        A(1, 8192);
        A(2, 2048);
        break;
    case OP_ple_conv:
        A(0, 8192);
        A(1, 8192);
        A(2, 8192);
        W(3, 16384);
        A(4, 8192 * 9);
        break;
    case OP_conv:
        A(0, 12288);
        W(1, 32768);
        A(2, 8192 * 3);
        A(3, 8192);
        break;
    case OP_delta_prepare:
        A(0, 8192);
        A(1, 64);
        W(2, 32);
        W(3, 32);
        break;
    case OP_delta_net:
        A(0, 8192);
        A(1, 64);
        A(2, 4096 * 128);
        A(3, 4096);
        break;
    case OP_rope:
        check((p[3] == 256 || p[3] == 128) && p[4] <= 16 && p[5] <= 512);
        A(0, p[4] ? (p[4] - 1) * p[5] + p[3] : 0);
        W(1, p[3]);
        A(2, p[3] * p[4]);
        break;
    case OP_cache_kv:
        A(0, 512);
        A(1, 512);
        A(2, d->cap * 272);
        break;
    case OP_pool_keys:
        A(0, 128);
        W(1, 128);
        A(2, 512);
        A(3, pools * 64);
        break;
    case OP_pool_scores:
        A(0, 512);
        A(1, pools * 64);
        A(2, pools);
        break;
    case OP_select_pools:
        A(0, pools);
        A(1, 513);
        break;
    case OP_qk:
        A(0, 4096);
        A(1, 513);
        A(2, d->cap * 272);
        A(3, 16 * 2056);
        break;
    case OP_attend:
        A(0, 16 * 2056);
        A(1, 513);
        A(2, d->cap * 272);
        A(3, 4096);
        break;
    case OP_attention_gate:
        A(0, 4096);
        A(1, 8192);
        A(2, 4096);
        break;
    default:
        break;
    }
#undef A
#undef W
}

// Dense projections split four-row panels. Routed projections split the
// eight real expert slices without copying or expanding the experts.
static void projection(CPU *d, const Command *c, int id, int nt) {
    const uint32_t *p = c->p;
    int cols = p[3], rows = p[4], slots = p[5], nb = cols / 256;
    const char *w = (const char *)(d->w + p[0]);
    const float *x = d->a + p[1];
    float *y = d->a + p[2];
    union {
        block_q8_K k[32];
        block_q8_0 q[256];
        uint16_t bf[8192];
    } input;
    if (slots == 8) {
        int first = id * (rows * 8) / nt, last = (id + 1) * (rows * 8) / nt;
        if (p[7] == 1)
            pack_k(x, input.k, nb);
        for (int r = first; r < last;) {
            int slot = r / rows, n = (last - r < rows - r % rows ? last - r : rows - r % rows);
            float selected = d->a[p[6] + slot];
            int expert = (selected >= 0 && selected < 256) ? (int)selected : 0;
            const void *src = w + (expert * rows + r % rows) * c->stride;
            if (p[7] == 8)
                pack_k(x + slot * cols, input.k, nb);
            switch (c->op) {
            case OP_mv_iq1_s:
                iq1_s_matvec(n, nb, src, input.k, y + r, d->iq1);
                break;
            case OP_mv_iq1_m:
                iq1_m_matvec(n, nb, src, input.k, y + r, d->iq1);
                break;
            case OP_mv_iq2_xxs:
                iq2_xxs_matvec(n, nb, src, input.k, y + r, d->iq2);
                break;
            case OP_mv_iq2_xs:
                iq2_xs_matvec(n, nb, src, input.k, y + r, d->iq2);
                break;
            default:
                break;
            }
            r += n;
        }
        return;
    }
    int first = (rows / 4 * id / nt) * 4, last = (rows / 4 * (id + 1) / nt) * 4;
    if (rows == 1)
        last = (id == 0);
    int n = last - first;
    if (!n)
        return;
    const void *src = w + first * c->stride;
    y += first;
    switch (c->op) {
    case OP_mv_q4_k:
        pack_k(x, input.k, nb);
        q4_matvec(n, nb, src, input.k, y);
        break;
    case OP_mv_q5_k:
        pack_k(x, input.k, nb);
        q5_matvec(n, nb, src, input.k, y);
        break;
    case OP_mv_q8_0:
        pack_q8(x, input.q, cols / 32);
        q8_matvec(n, cols / 32, src, input.q, y);
        break;
    case OP_mv_bf16:
        for (int i = 0; i < cols; i += 4)
            vst1_u16(input.bf + i, vreinterpret_u16_bf16(vcvt_bf16_f32(vld1q_f32(x + i))));
        bf16_matvec(n, cols, src, input.bf, y);
        break;
    case OP_mv_f32:
        f32_matvec(n, cols, src, x, y);
        break;
    default:
        break;
    }
}

static void execute(CPU *d, int id) {
    int nt = d->nt, pos = d->pos, pools = (pos + 1) / 4;
    unsigned target = 0;
    int profile = d->profile && !id && d->end == d->total;
    if (profile)
        d->steps++;
    uint64_t t = profile ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
    for (int step = 0; step < d->end; step++) {
        const Command *c = d->cmd + step;
        const uint32_t *p = c->p;
#define A(i) (d->a + p[i])
#define W(i) (d->w + p[i])
#define EACH(i, count) for (int i = (int)(count) * id / nt; i < (int)(count) * (id + 1) / nt; i++)
#define VECTORS(i, count) for (int i = (int)(count) / 4 * id / nt * 4; i < (int)(count) / 4 * (id + 1) / nt * 4; i += 4)
        if (c->op <= OP_mv_iq2_xxs)
            projection(d, c, id, nt);
        else
            switch (c->op) {
            case OP_embedding:
                EACH(j, p[2] / 2048) iq4_row((const void *)A(0), A(1) + j * 2048, 2048);
                break;
            case OP_rms:
                EACH(h, 4) normalize(A(0) + 2048 * h, W(1) + 2048 * h, A(2) + 2048 * h, 2048, NULL);
                break;
            case OP_norm:
                EACH(h, 32) normalize(A(0) + 128 * h, W(1), A(2) + 128 * h, 128, A(6) + 8192 + 128 * h);
                break;
            case OP_low_rank:
                VECTORS(i, 256) {
                    float32x4_t v = vld1q_f32(A(0) + i) * 0.25f;
                    vst1q_f32(A(1) + i, v * sigmoid4(v));
                }
                break;
            case OP_mix_streams:
                VECTORS(i, 2048) {
                    float32x4_t sum = {0};
                    for (int j = i; j < 8192; j += 2048)
                        sum = vfmaq_f32(sum, vld1q_f32(A(0) + j), sigmoid4(vld1q_f32(A(1) + j)));
                    vst1q_f32(A(2) + i, sum * 0.25f);
                }
                break;
            case OP_combine:
                for (int j = 0; j < 4; j++) {
                    float gate = 2 * sigmoid(A(2)[256 + j] * 0.25f);
                    EACH(i, 2048) A(0)[2048 * j + i] += gate * A(1)[i];
                }
                break;
            case OP_route:
                if (!id)
                    route(A(0), A(1), A(2));
                break;
            case OP_swiglu:
                VECTORS(i, p[2]) {
                    float32x4_t v = vld1q_f32(A(0) + i);
                    vst1q_f32(A(0) + i, v * sigmoid4(v) * vld1q_f32(A(1) + i));
                }
                break;
            case OP_experts: {
                float gate = sigmoid(*A(3));
                VECTORS(i, 2048) {
                    float32x4_t sum = {0};
                    for (int j = 0; j < 8; j++)
                        sum = vfmaq_n_f32(sum, vld1q_f32(A(0) + 2048 * j + i), A(1)[j]);
                    vst1q_f32(A(2) + i, vfmaq_n_f32(sum, vld1q_f32(A(2) + i), gate));
                }
                break;
            }
            case OP_ple_gate:
                EACH(j, 4) {
                    float *key = A(0) + 2048 * j;
                    float s = dot(key, A(1) + 2048 * j, 2048) / sqrtf(2048);
                    float gate = sigmoid(s ? copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s) : 0);
                    for (int i = 0; i < 2048; i++)
                        key[i] = gate * A(2)[i];
                }
                break;
            case OP_ple_conv:
                EACH(i, 8192) {
                    const __fp16 *w = (const __fp16 *)W(3) + 4 * i;
                    float *h = A(4) + i * 9, x = A(2)[i];
                    float v = h[0] * w[0] + h[3] * w[1] + h[6] * w[2] + x * w[3];
                    A(0)[i] += A(1)[i] + v * sigmoid(v);
                    memmove(h, h + 1, 8 * sizeof(float));
                    h[8] = x;
                }
                break;
            case OP_conv:
                VECTORS(i, 8192) {
                    float *h = A(2) + 3 * i;
                    float32x4x3_t prev = vld3q_f32(h);
                    float32x4x4_t w = vld4q_f32(W(1) + 4 * i);
                    float32x4_t x = vld1q_f32(A(0) + i), v = x * w.val[3];
                    for (int j = 0; j < 3; j++)
                        v = vfmaq_f32(v, prev.val[j], w.val[j]);
                    vst3q_f32(h, ((float32x4x3_t){{prev.val[1], prev.val[2], x}}));
                    vst1q_f32(A(3) + i, v * sigmoid4(v));
                }
                break;
            case OP_delta_prepare:
                EACH(j, 32) {
                    float *v = A(0) + 128 * j;
                    float inv = (j < 16 ? 1.f / sqrtf(128) : 1.f) / sqrtf(dot(v, v, 128) + 1e-6f);
                    for (int i = 0; i < 128; i++)
                        v[i] *= inv;
                    float alpha = A(1)[32 + j] + W(2)[j];
                    A(1)[j] = sigmoid(A(1)[j]);
                    A(1)[32 + j] = expf(W(3)[j] * (fmaxf(alpha, 0) + log1pf(expf(-fabsf(alpha)))));
                }
                break;
            case OP_delta_net:
                delta(A(2), A(0), A(1), A(3), 4096 * id / nt, 4096 * (id + 1) / nt);
                break;
            case OP_rope:
                EACH(h, p[4]) {
                    float *dst = A(2) + h * p[3];
                    normalize(A(0) + h * p[5], W(1), dst, p[3], NULL);
                    rotary(dst, d->cs[0]);
                }
                break;
            case OP_cache_kv:
                EACH(i, 2) pack_q8(A(i), (block_q8_0 *)A(2) + pos * 32 + 16 * i, 16);
                break;
            case OP_pool_keys:
                if (!id) {
                    float *hist = A(2);
                    memcpy(hist + (pos % 4) * 128, A(0), 512);
                    if (pos % 4 == 3) {
                        float x[128];
                        for (int i = 0; i < 128; i++)
                            x[i] = (hist[i] + hist[128 + i] + hist[256 + i] + hist[384 + i]) * 0.25f;
                        normalize(x, W(1), x, 128, NULL);
                        rotary(x, d->cs[1]);
                        __fp16 *dst = (__fp16 *)A(3) + pos / 4 * 128;
                        for (int i = 0; i < 128; i++)
                            dst[i] = x[i];
                    }
                }
                break;
            case OP_pool_scores:
                if (pools <= 512)
                    continue;
                EACH(j, pools) {
                    float x[128], sum = 0;
                    const __fp16 *src = (const __fp16 *)A(1) + 128 * j;
                    for (int i = 0; i < 128; i++)
                        x[i] = src[i];
                    for (int h = 0; h < 4; h++)
                        sum += fmaxf(dot(x, A(0) + 128 * h, 128), 0);
                    A(2)[j] = sum;
                }
                break;
            case OP_select_pools:
                if (!id)
                    select_pools(A(0), (uint32_t *)A(1), pools);
                break;
            case OP_qk:
                EACH(j, 8) attention(A(0), (const uint32_t *)A(1), (const block_q8_0 *)A(2), A(3), A(4), 2 * j, pos);
                break;
            case OP_softmax:
            case OP_attend:
                continue; // fused into qk
            case OP_attention_gate:
                VECTORS(i, 4096)
                vst1q_f32(A(2) + i, vld1q_f32(A(0) + i) * sigmoid4(vld1q_f32(A(1) + i / 256 * 512 + 256 + i % 256)));
                break;
            default:
                break;
            }
#undef A
#undef W
#undef EACH
#undef VECTORS
        uint64_t t2 = profile ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
        // Each arrival publishes a worker's writes. A worker entering
        // the next operation cannot reach its next barrier until every
        // worker has contributed to this one. Reset only between tokens.
        if (nt > 1) {
            target += nt;
            atomic_fetch_add_explicit(&d->arrived, 1, memory_order_acq_rel);
            while (atomic_load_explicit(&d->arrived, memory_order_acquire) < target)
                __asm__ volatile("yield");
        }
        if (profile) {
            uint64_t t3 = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            d->elapsed[c->op] += t3 - t;
            d->waited[c->op] += t3 - t2;
            t = t3;
        }
    }
}

// Keep workers alive for a whole session. Sleep between calls, spin only
// at graph dependencies within a single token.
static void *worker_main(void *arg) {
    Worker *w = arg;
    CPU *d = w->cpu;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    unsigned seen = 0;
    pthread_mutex_lock(&d->lock);
    for (;;) {
        while (!d->stop && seen == d->generation)
            pthread_cond_wait(&d->start, &d->lock);
        if (d->stop)
            break;
        seen = d->generation;
        pthread_mutex_unlock(&d->lock);
        execute(d, w->id);
        pthread_mutex_lock(&d->lock);
        if (++d->done == d->nt)
            pthread_cond_signal(&d->finish);
    }
    pthread_mutex_unlock(&d->lock);
    return NULL;
}

static void *forward(void *arg) {
    CPU *d = arg;
    for (int i = 0; i < 32; i++) {
        float freq = powf(1e7f, -i / 32.f);
        for (int j = 0; j < 2; j++) {
            float theta = (d->pos - 3 * j) * freq;
            d->cs[j][i] = cosf(theta);
            d->cs[j][32 + i] = sinf(theta);
        }
    }
    pthread_mutex_lock(&d->lock);
    atomic_store(&d->arrived, 0);
    d->done = 0;
    d->generation++;
    pthread_cond_broadcast(&d->start);
    while (d->done < d->nt)
        pthread_cond_wait(&d->finish, &d->lock);
    pthread_mutex_unlock(&d->lock);
    return NULL;
}

static void release(void *ptr) {
    CPU *d = ptr;
    pthread_mutex_lock(&d->lock);
    d->stop = 1;
    pthread_cond_broadcast(&d->start);
    pthread_mutex_unlock(&d->lock);
    for (int i = 0; i < d->created; i++)
        pthread_join(d->workers[i].thread, NULL);
    pthread_cond_destroy(&d->start);
    pthread_cond_destroy(&d->finish);
    pthread_mutex_destroy(&d->lock);
    if (d->steps)
        for (int i = 0; i < OP_COUNT; i++)
            if (d->elapsed[i])
                fprintf(stderr, "cpu %-15s %7.1f us %7.1f wait\n", names[i], d->elapsed[i] / 1e3 / d->steps,
                        d->waited[i] / 1e3 / d->steps);
    free(d->cmd);
    free(d->w);
    free(d->a);
    free(d);
}
static const rb_data_type_t cpu_type = {"Citron::CPUDevice", {NULL, release}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY};
static CPU *device(VALUE self) {
    CPU *d = rb_check_typeddata(self, &cpu_type);
    if (!d || d->busy)
        rb_raise(rb_eIOError, "CPU session closed or busy");
    return d;
}
static VALUE close_cpu(VALUE self) {
    if (RTYPEDDATA_DATA(self)) {
        release(device(self));
        RTYPEDDATA_DATA(self) = NULL;
    }
    return Qnil;
}

static VALUE open_cpu(VALUE klass, VALUE fdv, VALUE ranges, VALUE arena, VALUE cap, VALUE threads, VALUE commands,
                      VALUE prefix) {
    Check_Type(ranges, T_ARRAY);
    Check_Type(commands, T_ARRAY);
    int fd = NUM2INT(fdv);
    check(RARRAY_LEN(ranges) % 2 == 0 && RARRAY_LEN(commands) <= 4096);
    CPU *d = calloc(1, sizeof(*d));
    if (!d)
        rb_memerror();
    atomic_init(&d->arrived, 0);
    pthread_mutex_init(&d->lock, NULL);
    pthread_cond_init(&d->start, NULL);
    pthread_cond_init(&d->finish, NULL);
    VALUE self = TypedData_Wrap_Struct(klass, &cpu_type, d);
    d->profile = getenv("CITRON_CPU_PROFILE") != NULL;
    d->nt = NUM2INT(threads);
    d->cap = NUM2INT(cap);
    d->arena = NUM2SIZET(arena);
    d->total = RARRAY_LEN(commands);
    d->prompt = NUM2INT(prefix);
    check(d->nt >= 1 && d->nt <= 16 && d->cap >= 1 && d->cap <= 65536 && d->prompt >= 0 && d->prompt < d->total);
    for (long i = 0; i < RARRAY_LEN(ranges); i += 2) {
        size_t n = NUM2SIZET(rb_ary_entry(ranges, i + 1));
        check(n <= (1ULL << 34) - d->bytes);
        d->bytes += n;
    }
    d->w = malloc(d->bytes);
    d->a = calloc(1, d->arena);
    d->cmd = calloc(d->total, sizeof(Command));
    if (!d->w || !d->a || !d->cmd)
        rb_memerror();
    if (fcntl(fd, F_NOCACHE, 1) < 0)
        rb_sys_fail("F_NOCACHE");
    size_t off = 0;
    for (long i = 0; i < RARRAY_LEN(ranges); i += 2) {
        off_t at = NUM2LL(rb_ary_entry(ranges, i));
        size_t n = NUM2SIZET(rb_ary_entry(ranges, i + 1));
        check(at >= 0 && n <= INT64_MAX - at && n <= d->bytes - off);
        while (n) {
            ssize_t got = pread(fd, (char *)d->w + off, n < (8 << 20) ? n : 8 << 20, at);
            if (got < 0 && errno == EINTR)
                continue;
            if (got < 0)
                rb_sys_fail("reading weights");
            if (!got)
                rb_raise(rb_eEOFError, "short CPU weight file");
            off += got;
            n -= got;
            at += got;
        }
    }
    check(off == d->bytes);
    iq1_table(d->iq1);
    iq2_table(d->iq2);
    VALUE scratch = rb_str_new(NULL, 4 * 8192 * 4);
    for (int i = 0; i < d->total; i++)
        compile(d, d->cmd + i, rb_ary_entry(commands, i), RSTRING_PTR(scratch));
    RB_GC_GUARD(scratch);
    for (int i = 0; i < d->total; i++)
        if (d->cmd[i].op == OP_qk) {
            // The fused attention kernel writes one complete result directly.
            check(i + 2 < d->total && d->cmd[i + 1].op == OP_softmax && d->cmd[i + 2].op == OP_attend);
            d->cmd[i].p[4] = d->cmd[i + 2].p[3];
        }
    for (int i = 0; i < d->nt; i++) {
        Worker *w = d->workers + i;
        w->cpu = d;
        w->id = i;
        int err = pthread_create(&w->thread, NULL, worker_main, w);
        if (err)
            rb_syserr_fail(err, "starting CPU worker");
        d->created++;
    }
    return self;
}

static VALUE run_unlocked(VALUE self) {
    rb_thread_call_without_gvl(forward, RTYPEDDATA_DATA(self), NULL, NULL);
    return Qnil;
}
static VALUE clear_busy(VALUE self) {
    ((CPU *)RTYPEDDATA_DATA(self))->busy = 0;
    return Qnil;
}
static VALUE run_cpu(VALUE self, VALUE position, VALUE head) {
    CPU *d = device(self);
    int pos = NUM2INT(position);
    check(pos >= 0 && pos < d->cap);
    d->pos = pos;
    d->end = RTEST(head) ? d->total : d->prompt;
    d->busy = 1;
    return rb_ensure(run_unlocked, self, clear_busy, self);
}

static char *region(VALUE self, VALUE offset, size_t size) {
    CPU *d = device(self);
    size_t off = NUM2SIZET(offset);
    check(off <= d->arena && size <= d->arena - off);
    return (char *)d->a + off;
}
static VALUE read_cpu(VALUE self, VALUE offset, VALUE size) {
    size_t n = NUM2SIZET(size);
    return rb_str_new(region(self, offset, n), n);
}
static VALUE write_cpu(VALUE self, VALUE offset, VALUE data) {
    StringValue(data);
    size_t n = RSTRING_LEN(data);
    memcpy(region(self, offset, n), RSTRING_PTR(data), n);
    return Qnil;
}
static VALUE candidates_cpu(VALUE self, VALUE offset, VALUE count, VALUE width, VALUE history, VALUE presence,
                            VALUE repetition) {
    unsigned n = NUM2UINT(count), k = NUM2UINT(width);
    check(k && k <= 64 && k <= n && NUM2SIZET(offset) % 4 == 0);
    return citron_candidates((float *)region(self, offset, n * sizeof(float)), n, k, history, presence, repetition);
}
static VALUE wait_cpu(VALUE self) { return Qnil; }

void citron_init_cpu(VALUE citron) {
    VALUE klass = rb_define_class_under(citron, "CPUDevice", rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "open", open_cpu, 7);
    rb_define_method(klass, "close", close_cpu, 0);
    rb_define_method(klass, "read", read_cpu, 2);
    rb_define_method(klass, "write", write_cpu, 2);
    rb_define_method(klass, "candidates", candidates_cpu, 6);
    rb_define_method(klass, "run", run_cpu, 2);
    rb_define_method(klass, "wait", wait_cpu, 0);
}
#else
void citron_init_cpu(VALUE citron) {}
#endif
