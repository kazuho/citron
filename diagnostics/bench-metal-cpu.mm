// Compare streaming reads with packed dot products on the same shared
// allocation. Deliberately omit layer barriers, activation packing, sampling,
// n-grams, state updates and attention to favor the CPU projection estimate.
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <sys/sysctl.h>
#include <vector>
#include "ggml-cpu.h"
#include "gguf.h"
#include "metal-iq.h"

struct Projection {
    ggml_type type;
    int cols;
    size_t rows, stride, offset;
    const ggml_type_traits_cpu *traits;
};

static uint64_t stream(const char *data, size_t bytes) {
    uint64x2_t a = {}, b = {}, c = {}, d = {};
    for (size_t i = 0; i + 64 <= bytes; i += 64) {
        const uint64_t *ptr = (const uint64_t *)(data + i);
        a = vaddq_u64(a, vld1q_u64(ptr));
        b = vaddq_u64(b, vld1q_u64(ptr + 2));
        c = vaddq_u64(c, vld1q_u64(ptr + 4));
        d = vaddq_u64(d, vld1q_u64(ptr + 6));
    }
    return vaddvq_u64(a + b + c + d);
}

static int cores(const char *key) {
    int n = 0;
    size_t size = sizeof(n);
    sysctlbyname(key, &n, &size, nullptr, 0);
    return n;
}

int main(int argc, const char **argv) {
    if (argc != 2)
        return 1;
    @autoreleasepool {
        ggml_cpu_init();
        auto *gguf = gguf_init_from_file(argv[1], {true, nullptr});
        if (!gguf)
            return 1;
        std::vector<Projection> ops;
        size_t bytes = 0;
        for (int i = 0; i < gguf_get_n_tensors(gguf); i++) {
            auto name = gguf_get_tensor_name(gguf, i);
            auto dims = gguf_get_tensor_ne(gguf, i);
            if (dims[0] < 256 || !strncmp(name, "blk.40.", 7) || !strcmp(name, "token_embd.weight") ||
                (dims[1] == 1 && !strstr(name, "gate_inp")))
                continue;
            auto type = gguf_get_tensor_type(gguf, i);
            auto traits = ggml_get_type_traits_cpu(type);
            if (!traits->vec_dot)
                return 2;
            size_t rows = dims[1] * (strstr(name, "_exps.") ? 8 : 1);
            size_t stride = ggml_row_size(type, dims[0]);
            ops.push_back({type, (int)dims[0], rows, stride,
                           gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, i), traits});
            bytes += rows * stride;
        }
        gguf_free(gguf);
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "no Metal device\n");
            return 1;
        }
        id<MTLBuffer> buffer = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer)
            return 1;
        char *base = (char *)buffer.contents;
        int fd = open(argv[1], O_RDONLY);
        if (fd < 0 || fcntl(fd, F_NOCACHE, 1))
            return 1;
        size_t pos = 0;
        std::vector<float> x(8192);
        for (int i = 0; i < 8192; i++)
            x[i] = std::sin(i * 0.01f);
        std::vector<char> packed[GGML_TYPE_COUNT];
        for (auto &op : ops) {
            size_t size = op.stride * op.rows;
            if (pread(fd, base + pos, size, op.offset) != (ssize_t)size)
                return 1;
            op.offset = pos;
            pos += size;
            auto v = op.traits->vec_dot_type;
            if (packed[v].empty()) {
                packed[v].resize(ggml_row_size(v, 8192));
                if (v == GGML_TYPE_F32)
                    memcpy(packed[v].data(), x.data(), 8192 * 4);
                else
                    ggml_get_type_traits_cpu(v)->from_float(x.data(), packed[v].data(), 8192);
            }
        }
        close(fd);
        iq::init();
        for (const auto &op : ops)
            if (auto fast = iq::kernel(op.type)) {
                const void *input = packed[op.traits->vec_dot_type].data();
                for (size_t i = 0; i < op.rows; i++) {
                    float ref, y;
                    const char *w = base + op.offset + i * op.stride;
                    op.traits->vec_dot(op.cols, &ref, 0, w, 0, input, 0, 1);
                    alignas(64) char tmp[4096];
                    if (op.stride > sizeof(tmp))
                        return 2;
                    memcpy(tmp, w, op.stride);
                    iq::repack(op.type, op.cols, tmp);
                    fast(op.cols, &y, 0, tmp, 0, input, 0, 1);
                    if (!(fabs(ref - y) < 1e-5f * (1 + fabs(ref)))) {
                        fprintf(stderr, "mismatch %s row %zu, %.8g vs %.8g\n", ggml_type_name(op.type), i, ref, y);
                        return 3;
                    }
                }
            }
        auto data = &ops[0];
        auto n = ops.size();
        auto inputs = &packed[0];
        int perf = cores("hw.perflevel0.physicalcpu"), all = cores("hw.physicalcpu");
        printf("%s, %d performance cores, %d total, %.4f GB\n", dev.name.UTF8String, perf, all, bytes / 1e9);
        for (int custom = 0; custom <= 1; custom++) {
            if (custom)
                for (const auto &op : ops)
                    if (iq::kernel(op.type)) {
                        for (size_t i = 0; i < op.rows; i++)
                            iq::repack(op.type, op.cols, base + op.offset + i * op.stride);
                    }
            for (int workers : {4, perf, all}) {
                if (!workers)
                    continue;
                for (int mode = 0; mode < (workers == perf ? 9 : 2); mode++) {
                    if (custom && (workers != perf || (mode != 1 && mode < 4)))
                        continue;
                    std::vector<double> samples;
                    uint64_t counters[64];
                    auto counts = counters;
                    double sums[64];
                    auto out = sums;
                    auto match = [mode](const Projection &op) {
                        bool expert = op.type == GGML_TYPE_IQ1_S || op.type == GGML_TYPE_IQ1_M ||
                                      op.type == GGML_TYPE_IQ2_XXS || op.type == GGML_TYPE_IQ2_XS;
                        if (mode < 2)
                            return true;
                        if (mode < 5)
                            return mode == 2 ? !expert : expert;
                        const ggml_type formats[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                                                     GGML_TYPE_IQ2_XS};
                        return op.type == formats[mode - 5];
                    };
                    size_t active = 0;
                    for (auto &op : ops)
                        if (match(op))
                            active += op.rows * op.stride;
                    for (int pass = 0; pass < 9; pass++) {
                        if (mode >= 3) {
                            // Displace previous samples even for small format subsets.
                            dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t j) {
                              size_t lo = bytes / 64 * j / workers * 64, hi = bytes / 64 * (j + 1) / workers * 64;
                              counts[j] = stream(base + lo, hi - lo);
                            });
                        }
                        auto start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
                        dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t j) {
                          double sum = 0;
                          uint64_t checksum = 0;
                          if (!mode) {
                              size_t lo = bytes / 64 * j / workers * 64, hi = bytes / 64 * (j + 1) / workers * 64;
                              checksum = stream(base + lo, hi - lo);
                          } else
                              for (size_t k = 0; k < n; k++) {
                                  const auto &op = data[k];
                                  if (!match(op))
                                      continue;
                                  if (mode == 3) {
                                      size_t lo = op.rows * j / workers, hi = op.rows * (j + 1) / workers;
                                      checksum += stream(base + op.offset + op.stride * lo, op.stride * (hi - lo));
                                      continue;
                                  }
                                  const void *input = inputs[op.traits->vec_dot_type].data();
                                  auto fn = custom ? iq::kernel(op.type) : nullptr;
                                  if (!fn)
                                      fn = op.traits->vec_dot;
                                  for (size_t r = op.rows * j / workers; r < op.rows * (j + 1) / workers; r++) {
                                      float y;
                                      fn(op.cols, &y, 0, base + op.offset + op.stride * r, 0, input, 0, 1);
                                      sum += y;
                                  }
                              }
                          out[j] = sum;
                          counts[j] = checksum;
                        });
                        samples.push_back((clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start) * 1e-6);
                    }
                    std::sort(samples.begin(), samples.end());
                    double check = 0;
                    for (int j = 0; j < workers; j++)
                        check += sums[j];
                    uint64_t checksum = 0;
                    for (int j = 0; j < workers; j++)
                        checksum += counters[j];
                    if (mode == 0 || mode == 3)
                        check = checksum;
                    const char *label[] = {"stream", "all dot", "dense",   "IQ read", "IQ dot",
                                           "IQ1_S",  "IQ1_M",   "IQ2_XXS", "IQ2_XS"};
                    printf("%2d %s %-8s %6.2f ms  %5.1f GB/s  check %.8g\n", workers, custom ? "neon" : "base",
                           label[mode], samples[4], active / 1e6 / samples[4], check);
                }
            }
        }
        [buffer setLabel:@"CPU read benchmark"];
    }
}
