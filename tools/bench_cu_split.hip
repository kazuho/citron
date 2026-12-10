#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <set>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

static constexpr unsigned groups = 4096, threads = 256;
static constexpr unsigned vectors = 512 * 1024 * 1024 / sizeof(uint4);

// Each block walks a contiguous 128 KiB region. Consume each word once.
__global__ void read_words(const uint4 *data, unsigned *sums) {
    unsigned first = blockIdx.x * (vectors / groups) + threadIdx.x;
    uint4 acc{};
#pragma unroll 4
    for (unsigned i = 0; i < vectors / groups; i += threads) {
        uint4 v = data[first + i];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    unsigned sum = acc.x + acc.y + acc.z + acc.w;
    for (unsigned shift = warpSize / 2; shift; shift /= 2)
        sum += __shfl_down(sum, shift);
    if (threadIdx.x % warpSize == 0) sums[(blockIdx.x * threads + threadIdx.x) / warpSize] = sum;
}

__global__ void identify_workers(unsigned *ids) {
    if (threadIdx.x == 0) ids[blockIdx.x] = __smid();
}

// Both blocks must observe the other before either can exit successfully.
// A bounded wait also lets a serialized driver return a diagnostic.
__global__ void handshake(unsigned *flags, unsigned side, unsigned *result) {
    __hip_atomic_store(flags + side, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    for (unsigned poll = 0; poll < 500000; ++poll) {
        if (__hip_atomic_load(flags + 1 - side, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) {
            result[side] = 1;
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

// All 24 peer groups publish readiness. One wave per group polls the flag
// while the other half reads. A bounded loop reports a scheduling timeout.
constexpr unsigned peer_groups = 24;
__global__ void poll_during_read(unsigned *flags) {
    if (threadIdx.x != 0) return;
    __hip_atomic_fetch_add(flags, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    for (unsigned i = 0; i < 2000000; ++i) {
        if (__hip_atomic_load(flags + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) return;
        __builtin_amdgcn_s_sleep(1);
    }
    __hip_atomic_store(flags + 2, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ void wait_for_pollers(unsigned *flags) {
    for (unsigned i = 0; i < 2000000; ++i) {
        if (__hip_atomic_load(flags, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == peer_groups) return;
        __builtin_amdgcn_s_sleep(1);
    }
    __hip_atomic_store(flags + 2, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ void release_pollers(unsigned *flags) {
    __hip_atomic_store(flags + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

int main() {
    hipDeviceProp_t device{};
    check(hipGetDeviceProperties(&device, 0));
    if ((device.multiProcessorCount != 48 && device.multiProcessorCount != 96) || device.warpSize != 32) {
        std::fprintf(stderr, "Expected 48 WGPs or 96 CUs and wave32, got %d and %d on %s\n",
                     device.multiProcessorCount, device.warpSize, device.name);
        return 1;
    }
    std::printf("%s, %d HIP compute units\n", device.name, device.multiProcessorCount);
    unsigned mask_words = (device.multiProcessorCount + 31) / 32;
    const unsigned patterns[] = {0xffffffffu, 0x33333333u, 0xccccccccu};
    hipStream_t streams[3];
    for (unsigned i = 0; i < 3; ++i) {
        std::vector<unsigned> mask(mask_words, patterns[i]), actual(mask_words);
        unsigned tail = device.multiProcessorCount % 32;
        if (tail) mask.back() &= (1u << tail) - 1;
        check(hipExtStreamCreateWithCUMask(&streams[i], mask.size(), mask.data()));
        check(hipExtStreamGetCUMask(streams[i], actual.size(), actual.data()));
        if (actual != mask) {
            std::fprintf(stderr, "CU mask mismatch\n");
            return 1;
        }
    }

    unsigned *device_ids;
    check(hipMalloc(&device_ids, groups * sizeof(unsigned)));
    std::vector<unsigned> ids(groups);
    std::array<std::set<unsigned>, 3> workers;
    for (unsigned i = 0; i < 3; ++i) {
        identify_workers<<<groups, threads, 0, streams[i]>>>(device_ids);
        check(hipGetLastError());
        check(hipStreamSynchronize(streams[i]));
        check(hipMemcpy(ids.data(), device_ids, groups * sizeof(unsigned), hipMemcpyDeviceToHost));
        workers[i].insert(ids.begin(), ids.end());
    }
    auto combined = workers[1];
    combined.insert(workers[2].begin(), workers[2].end());
    std::printf("Distinct worker IDs on full card and both halves: %zu, %zu, %zu; union %zu\n",
                workers[0].size(), workers[1].size(), workers[2].size(), combined.size());
    if (workers[1].size() != workers[2].size() || 2 * workers[1].size() != combined.size() ||
        combined != workers[0]) {
        std::fprintf(stderr, "Masks did not produce two physical halves\n");
        return 1;
    }
    check(hipFree(device_ids));

    unsigned *flags;
    check(hipMalloc(&flags, 4 * sizeof(unsigned)));
    check(hipMemset(flags, 0, 4 * sizeof(unsigned)));
    check(hipDeviceSynchronize());
    for (unsigned side = 0; side < 2; ++side)
        handshake<<<1, 1, 0, streams[1 + side]>>>(flags, side, flags + 2);
    check(hipGetLastError());
    check(hipDeviceSynchronize());
    unsigned observed[2];
    check(hipMemcpy(observed, flags + 2, sizeof(observed), hipMemcpyDeviceToHost));
    std::printf("Cross-stream ready flags observed %u/%u\n", observed[0], observed[1]);
    if (!observed[0] || !observed[1]) return 1;

    uint4 *data;
    unsigned *sums;
    std::vector<unsigned> input(size_t(vectors) * 4), output(groups * threads / device.warpSize);
    std::mt19937 rng(42);
    std::generate(input.begin(), input.end(), [&] { return rng(); });
    unsigned expected = std::accumulate(input.begin(), input.end(), 0u);
    check(hipMalloc(&data, vectors * sizeof(uint4)));
    check(hipMalloc(&sums, output.size() * sizeof(unsigned)));
    check(hipMemcpy(data, input.data(), vectors * sizeof(uint4), hipMemcpyHostToDevice));
    std::array<std::vector<double>, 5> rates;
    std::array<int, 5> order{0, 1, 2, 3, 4};
    for (int round = 0; round < 41; ++round) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int i : order) {
            bool polling = i >= 3;
            unsigned reader = polling ? i - 2 : i;
            auto stream = streams[reader];
            if (polling) {
                check(hipMemsetAsync(flags, 0, 4 * sizeof(unsigned), stream));
                check(hipStreamSynchronize(stream));
                poll_during_read<<<peer_groups, 32, 0, streams[3 - reader]>>>(flags);
                wait_for_pollers<<<1, 1, 0, stream>>>(flags);
                check(hipGetLastError());
                check(hipStreamSynchronize(stream));
            }
            auto start = std::chrono::steady_clock::now();
            read_words<<<groups, threads, 0, stream>>>(data, sums);
            check(hipGetLastError());
            check(hipStreamSynchronize(stream));
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (polling) {
                release_pollers<<<1, 1, 0, stream>>>(flags);
                check(hipGetLastError());
                check(hipDeviceSynchronize());
                unsigned timeout;
                check(hipMemcpy(&timeout, flags + 2, sizeof(timeout), hipMemcpyDeviceToHost));
                if (timeout) {
                    std::fprintf(stderr, "Peer polling timed out\n");
                    return 1;
                }
            }
            if (round >= 5) rates[i].push_back(vectors * sizeof(uint4) / elapsed / 1e9);
            if (round == 0 || round == 40) {
                check(
                    hipMemcpy(output.data(), sums, output.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
                if (std::accumulate(output.begin(), output.end(), 0u) != expected) {
                    std::fprintf(stderr, "Checksum mismatch\n");
                    return 1;
                }
            }
        }
    }
    for (int i = 0; i < 5; ++i) {
        auto &r = rates[i];
        std::sort(r.begin(), r.end());
        std::printf("%d physical CUs, mask pattern %08x, peer %s, %.1f GB/s (quartiles %.1f, %.1f)\n",
                    i == 0 ? 96 : 48, patterns[i >= 3 ? i - 2 : i], i >= 3 ? "polling" : "idle",
                    r[r.size() / 2], r[r.size() / 4], r[3 * r.size() / 4]);
    }
    for (auto stream : streams)
        check(hipStreamDestroy(stream));
    check(hipFree(data));
    check(hipFree(sums));
    check(hipFree(flags));
}
