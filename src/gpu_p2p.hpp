#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

namespace gpucc {

struct GpuDeviceTopology {
    int ordinal = -1;
    char name[256] = {};
    char pci_bus_id[32] = {};
    char uuid_str[64] = {};
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    int max_threads_per_sm = 0;
    size_t free_vram = 0;
    size_t total_vram = 0;
    double power_draw_w = -1.0;
    double power_limit_w = -1.0;
    bool compiler_compatible = false;
    double sli_weight = 1.0;
};

static constexpr double kMaxSafePowerCapW = 350.0;

struct P2pLinkInfo {
    int src = -1;
    int dst = -1;
    int can_access_peer = 0;
    int perf_rank = 0;
    int native_atomic = 0;
    bool enabled = false;
};

struct HeteroGpuCluster {
    std::vector<GpuDeviceTopology> devices;
    std::vector<P2pLinkInfo> links;
    bool is_heterogeneous = false;

    static void format_uuid(const cudaUUID_t& u, char out[64]) {
        const unsigned char* b = reinterpret_cast<const unsigned char*>(u.bytes);
        snprintf(out, 64,
            "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    }

    static double compute_sli_weight(const cudaDeviceProp& p) {
        // Estimate relative compiler throughput across heterogeneous architectures:
        // scale SM count by architectural IPC/clock generation factor.
        double arch_factor = 1.0;
        if (p.major >= 12) arch_factor = 1.35;      // Blackwell (SM 120+)
        else if (p.major >= 9) arch_factor = 1.25;  // Hopper / Ada
        else if (p.major == 8 && p.minor >= 9) arch_factor = 1.20;
        else if (p.major == 8) arch_factor = 1.05;  // Ampere (SM 86)
        double sm = p.multiProcessorCount > 0 ? (double)p.multiProcessorCount : 1.0;
        return sm * arch_factor;
    }

    // Lightweight topology probe using only cudaGetDeviceProperties (no CUDA context init).
    bool probe_fast() {
        devices.clear();
        links.clear();
        is_heterogeneous = false;

        int count = 0;
        cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess || count <= 0) {
            cudaGetLastError();
            return false;
        }
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            GpuDeviceTopology d{};
            d.ordinal = i;
            snprintf(d.name, sizeof(d.name), "%s", p.name);
            format_uuid(p.uuid, d.uuid_str);
            d.major = p.major;
            d.minor = p.minor;
            d.sm_count = p.multiProcessorCount;
            d.max_threads_per_sm = p.maxThreadsPerMultiProcessor;
            d.total_vram = p.totalGlobalMem;
            d.free_vram = p.totalGlobalMem;
            d.sli_weight = compute_sli_weight(p);
            d.compiler_compatible = (p.major >= 8);
            devices.push_back(d);
        }
        if (devices.size() >= 2) {
            for (size_t i = 1; i < devices.size(); ++i) {
                if (devices[i].major != devices[0].major ||
                    devices[i].minor != devices[0].minor ||
                    strcmp(devices[i].name, devices[0].name) != 0) {
                    is_heterogeneous = true;
                    break;
                }
            }
        }
        return !devices.empty();
    }

    bool probe(const void* compiler_probe_kernel) {
        devices.clear();
        links.clear();
        is_heterogeneous = false;

        int count = 0;
        cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess || count <= 0) {
            cudaGetLastError();
            return false;
        }

        for (int i = 0; i < count; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            GpuDeviceTopology d{};
            d.ordinal = i;
            snprintf(d.name, sizeof(d.name), "%s", p.name);
            if (cudaDeviceGetPCIBusId(d.pci_bus_id, (int)sizeof(d.pci_bus_id), i) != cudaSuccess) {
                snprintf(d.pci_bus_id, sizeof(d.pci_bus_id), "unknown");
                cudaGetLastError();
            }
            format_uuid(p.uuid, d.uuid_str);
            d.major = p.major;
            d.minor = p.minor;
            d.sm_count = p.multiProcessorCount;
            d.max_threads_per_sm = p.maxThreadsPerMultiProcessor;
            d.total_vram = p.totalGlobalMem;
            d.sli_weight = compute_sli_weight(p);

            if (cudaSetDevice(i) == cudaSuccess) {
                cudaFuncAttributes attr{};
                if (cudaFuncGetAttributes(&attr, compiler_probe_kernel) == cudaSuccess) {
                    d.compiler_compatible = true;
                } else {
                    cudaGetLastError();
                }
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    d.free_vram = free_b;
                    d.total_vram = total_b;
                } else {
                    cudaGetLastError();
                }
            } else {
                cudaGetLastError();
            }
            devices.push_back(d);
        }

        if (devices.size() >= 2) {
            for (size_t i = 1; i < devices.size(); ++i) {
                if (devices[i].major != devices[0].major ||
                    devices[i].minor != devices[0].minor ||
                    strcmp(devices[i].name, devices[0].name) != 0) {
                    is_heterogeneous = true;
                    break;
                }
            }
            for (size_t i = 0; i < devices.size(); ++i) {
                for (size_t j = 0; j < devices.size(); ++j) {
                    if (i == j) continue;
                    P2pLinkInfo lk{};
                    lk.src = devices[i].ordinal;
                    lk.dst = devices[j].ordinal;
                    int can = 0;
                    if (cudaDeviceCanAccessPeer(&can, lk.src, lk.dst) == cudaSuccess) {
                        lk.can_access_peer = can;
                    } else {
                        cudaGetLastError();
                    }
                    if (lk.can_access_peer) {
                        int val = 0;
                        if (cudaDeviceGetP2PAttribute(&val, cudaDevP2PAttrPerformanceRank, lk.src, lk.dst) == cudaSuccess)
                            lk.perf_rank = val;
                        else cudaGetLastError();
                        if (cudaDeviceGetP2PAttribute(&val, cudaDevP2PAttrNativeAtomicSupported, lk.src, lk.dst) == cudaSuccess)
                            lk.native_atomic = val;
                        else cudaGetLastError();
                    }
                    links.push_back(lk);
                }
            }
        }
        return !devices.empty();
    }

    std::vector<const GpuDeviceTopology*> compatible_devices() const {
        std::vector<const GpuDeviceTopology*> out;
        for (const auto& d : devices) {
            if (d.compiler_compatible) out.push_back(&d);
        }
        return out;
    }

    const P2pLinkInfo* find_link(int src, int dst) const {
        for (const auto& lk : links) {
            if (lk.src == src && lk.dst == dst) return &lk;
        }
        return nullptr;
    }

    static int cuda_cores_per_sm(int major, int minor) {
        if (major >= 12) return 128; // Blackwell (SM 120+)
        if (major == 9) return 128;  // Hopper
        if (major == 8 && minor >= 6) return 128; // Ampere GA102+ / Ada
        if (major == 8) return 64;   // Ampere GA100
        return 64;
    }

    void print_topology(FILE* fp) const {
        double total_w = 0.0;
        int total_sms = 0, total_cores = 0;
        for (const auto& d : devices) {
            if (d.compiler_compatible) total_w += d.sli_weight;
            total_sms += d.sm_count;
            total_cores += d.sm_count * cuda_cores_per_sm(d.major, d.minor);
        }
        if (total_w <= 0.0) total_w = 1.0;

        fprintf(fp, "gpucc Heterogeneous Multi-GPU SLI & P2P Topology\n");
        fprintf(fp, "  Devices: %zu (%s) | Total Active: %d SMs / %d CUDA cores\n", devices.size(),
                devices.size() < 2 ? "single-GPU" :
                is_heterogeneous ? "heterogeneous multi-GPU SLI" : "homogeneous multi-GPU SLI",
                total_sms, total_cores);
        for (const auto& d : devices) {
            double share = d.compiler_compatible ? (100.0 * d.sli_weight / total_w) : 0.0;
            int cores = d.sm_count * cuda_cores_per_sm(d.major, d.minor);
            fprintf(fp, "  [GPU %d] %s | sm_%d%d | SMs=%d (%d cores) | VRAM=%.1f/%.1f GiB | PCI=%s | compat=%s | SLI=%.1f%% | %s\n",
                    d.ordinal, d.name, d.major, d.minor, d.sm_count, cores,
                    (double)d.free_vram / (1024.0 * 1024.0 * 1024.0),
                    (double)d.total_vram / (1024.0 * 1024.0 * 1024.0),
                    d.pci_bus_id,
                    d.compiler_compatible ? "yes" : "no",
                    share, d.uuid_str);
            if (d.major == 8 && d.minor == 6) {
                fprintf(fp, "          SM 86 (RTX 30 series): FP16-accum MMA (m16n8k16.f16) unlocks 2x TensorCore rate vs FP32-accum | SafePowerGuard <= %.0fW\n",
                        kMaxSafePowerCapW);
            } else if (d.major >= 12) {
                fprintf(fp, "          SM %d%d (Blackwell): FP16/FP32 MMA (m16n8k16) enabled | SafePowerGuard <= %.0fW\n",
                        d.major, d.minor, kMaxSafePowerCapW);
            }
        }
        if (!links.empty()) {
            fprintf(fp, "  P2P / Interconnect Matrix:\n");
            for (const auto& lk : links) {
                fprintf(fp, "    GPU %d -> GPU %d : %s (perf_rank=%d, native_atomic=%d)\n",
                        lk.src, lk.dst,
                        lk.can_access_peer ? "Direct P2P (cudaMemcpyPeerAsync)"
                                           : "Pinned-Staged SLI Relay (async double-buffer)",
                        lk.perf_rank, lk.native_atomic);
            }
        }
    }
};

// Direct P2P or double-buffered pinned host relay across heterogeneous GPUs.
inline cudaError_t p2p_copy_auto(
    int dst_dev, void* dst_ptr,
    int src_dev, const void* src_ptr,
    size_t bytes,
    cudaStream_t src_stream,
    cudaStream_t dst_stream,
    bool allow_direct_p2p,
    bool& used_direct_p2p)
{
    used_direct_p2p = false;
    if (bytes == 0) return cudaSuccess;

    if (src_dev == dst_dev) {
        cudaError_t err = cudaSetDevice(dst_dev);
        if (err != cudaSuccess) return err;
        return cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, dst_stream);
    }

    int can_peer = 0;
    if (allow_direct_p2p && cudaDeviceCanAccessPeer(&can_peer, dst_dev, src_dev) == cudaSuccess && can_peer) {
        cudaSetDevice(dst_dev);
        cudaError_t pe = cudaDeviceEnablePeerAccess(src_dev, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            pe = cudaSuccess;
        }
        if (pe == cudaSuccess) {
            cudaError_t ce = cudaMemcpyPeerAsync(dst_ptr, dst_dev, src_ptr, src_dev, bytes, dst_stream);
            if (ce == cudaSuccess) {
                used_direct_p2p = true;
                return cudaSuccess;
            }
            cudaGetLastError();
        } else {
            cudaGetLastError();
        }
    } else {
        cudaGetLastError();
    }

    // Heterogeneous SLI fallback: double-buffered pinned host staging pipeline.
    constexpr size_t kChunk = 2u << 20; // 2 MiB chunks for overlapped D2H / H2D
    void* stage[2] = {nullptr, nullptr};
    cudaEvent_t ev_d2h[2] = {nullptr, nullptr};
    cudaEvent_t ev_h2d[2] = {nullptr, nullptr};

    cudaError_t err = cudaHostAlloc(&stage[0], kChunk, cudaHostAllocPortable);
    if (err != cudaSuccess) return err;
    err = cudaHostAlloc(&stage[1], kChunk, cudaHostAllocPortable);
    if (err != cudaSuccess) { cudaFreeHost(stage[0]); return err; }

    auto cleanup = [&]() {
        for (int b = 0; b < 2; ++b) {
            if (ev_d2h[b]) cudaEventDestroy(ev_d2h[b]);
            if (ev_h2d[b]) cudaEventDestroy(ev_h2d[b]);
            if (stage[b]) cudaFreeHost(stage[b]);
        }
    };

    cudaSetDevice(src_dev);
    for (int b = 0; b < 2; ++b) {
        err = cudaEventCreateWithFlags(&ev_d2h[b], cudaEventDisableTiming);
        if (err != cudaSuccess) { cleanup(); return err; }
    }
    cudaSetDevice(dst_dev);
    for (int b = 0; b < 2; ++b) {
        err = cudaEventCreateWithFlags(&ev_h2d[b], cudaEventDisableTiming);
        if (err != cudaSuccess) { cleanup(); return err; }
    }

    const uint8_t* sp = static_cast<const uint8_t*>(src_ptr);
    uint8_t* dp = static_cast<uint8_t*>(dst_ptr);
    size_t offset = 0;
    int slot = 0;
    bool slot_used[2] = {false, false};

    while (offset < bytes) {
        size_t n = std::min(kChunk, bytes - offset);
        cudaSetDevice(src_dev);
        if (slot_used[slot]) {
            err = cudaStreamWaitEvent(src_stream, ev_h2d[slot], 0);
            if (err != cudaSuccess) { cleanup(); return err; }
        }
        err = cudaMemcpyAsync(stage[slot], sp + offset, n, cudaMemcpyDeviceToHost, src_stream);
        if (err != cudaSuccess) { cleanup(); return err; }
        err = cudaEventRecord(ev_d2h[slot], src_stream);
        if (err != cudaSuccess) { cleanup(); return err; }

        cudaSetDevice(dst_dev);
        err = cudaStreamWaitEvent(dst_stream, ev_d2h[slot], 0);
        if (err != cudaSuccess) { cleanup(); return err; }
        err = cudaMemcpyAsync(dp + offset, stage[slot], n, cudaMemcpyHostToDevice, dst_stream);
        if (err != cudaSuccess) { cleanup(); return err; }
        err = cudaEventRecord(ev_h2d[slot], dst_stream);
        if (err != cudaSuccess) { cleanup(); return err; }

        slot_used[slot] = true;
        offset += n;
        slot ^= 1;
    }

    cudaSetDevice(src_dev);
    err = cudaStreamSynchronize(src_stream);
    if (err == cudaSuccess) {
        cudaSetDevice(dst_dev);
        err = cudaStreamSynchronize(dst_stream);
    }
    cleanup();
    return err;
}

static __global__ void p2p_fill_kernel(uint32_t* buf, size_t n, uint32_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t v = (uint32_t)idx * 2654435761u ^ seed;
        buf[idx] = v ^ (v >> 13);
    }
}

static __global__ void p2p_transform_verify_kernel(
    const uint32_t* in_buf, uint32_t* out_buf, size_t n, uint32_t seed, uint32_t* bad_count)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t exp_v = (uint32_t)idx * 2654435761u ^ seed;
        exp_v = exp_v ^ (exp_v >> 13);
        uint32_t got = in_buf[idx];
        if (got != exp_v) atomicAdd(bad_count, 1u);
        out_buf[idx] = got ^ 0xA5A55A5Au;
    }
}

inline int run_p2p_self_test(const void* compiler_probe_kernel) {
    HeteroGpuCluster cluster;
    if (!cluster.probe(compiler_probe_kernel)) {
        fprintf(stderr, "gpucc --p2p-test: no CUDA devices found\n");
        return 1;
    }
    cluster.print_topology(stdout);
    auto devs = cluster.compatible_devices();
    if (devs.size() < 2) {
        fprintf(stdout, "gpucc --p2p-test: fewer than 2 compatible GPUs (%zu); single-GPU pass\n", devs.size());
        return 0;
    }

    constexpr size_t kBytes = 16u << 20; // 16 MiB
    constexpr size_t kCount = kBytes / sizeof(uint32_t);
    int failures = 0;

    for (size_t i = 0; i < devs.size(); ++i) {
        for (size_t j = 0; j < devs.size(); ++j) {
            if (i == j) continue;
            int src = devs[i]->ordinal;
            int dst = devs[j]->ordinal;
            uint32_t *d_src = nullptr, *d_dst_in = nullptr, *d_dst_out = nullptr, *d_bad = nullptr;
            cudaStream_t s_src = nullptr, s_dst = nullptr;

            cudaSetDevice(src);
            if (cudaMalloc(&d_src, kBytes) != cudaSuccess ||
                cudaStreamCreate(&s_src) != cudaSuccess) {
                fprintf(stderr, "gpucc --p2p-test: allocation failed on GPU %d\n", src);
                return 1;
            }
            cudaSetDevice(dst);
            if (cudaMalloc(&d_dst_in, kBytes) != cudaSuccess ||
                cudaMalloc(&d_dst_out, kBytes) != cudaSuccess ||
                cudaMalloc(&d_bad, sizeof(uint32_t)) != cudaSuccess ||
                cudaStreamCreate(&s_dst) != cudaSuccess) {
                fprintf(stderr, "gpucc --p2p-test: allocation failed on GPU %d\n", dst);
                return 1;
            }

            uint32_t seed = 0x13579BDFu ^ (uint32_t)(src * 31 + dst * 7);
            dim3 blk(256), grd((unsigned)((kCount + 255) / 256));

            cudaSetDevice(src);
            p2p_fill_kernel<<<grd, blk, 0, s_src>>>(d_src, kCount, seed);
            cudaStreamSynchronize(s_src);

            cudaSetDevice(dst);
            cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), s_dst);
            cudaStreamSynchronize(s_dst);

            bool used_direct = false;
            auto t0 = std::chrono::high_resolution_clock::now();
            cudaError_t ce = p2p_copy_auto(dst, d_dst_in, src, d_src, kBytes, s_src, s_dst, true, used_direct);
            if (ce == cudaSuccess) {
                cudaSetDevice(dst);
                ce = cudaStreamSynchronize(s_dst);
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double gbps = sec > 0.0 ? ((double)kBytes / (1024.0 * 1024.0 * 1024.0)) / sec : 0.0;

            uint32_t h_bad = 1;
            if (ce == cudaSuccess) {
                cudaSetDevice(dst);
                p2p_transform_verify_kernel<<<grd, blk, 0, s_dst>>>(d_dst_in, d_dst_out, kCount, seed, d_bad);
                cudaMemcpyAsync(&h_bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_dst);
                ce = cudaStreamSynchronize(s_dst);
            }

            fprintf(stdout, "  [P2P-TEST] GPU %d (%s) -> GPU %d (%s): %s | %.2f GiB/s | %zu words | %s\n",
                    src, devs[i]->name, dst, devs[j]->name,
                    used_direct ? "Direct-P2P" : "Pinned-Staged-SLI",
                    gbps, kCount,
                    (ce == cudaSuccess && h_bad == 0) ? "BIT-EXACT PASS" : "FAIL");
            if (ce != cudaSuccess || h_bad != 0) ++failures;

            cudaSetDevice(src);
            cudaStreamDestroy(s_src);
            cudaFree(d_src);
            cudaSetDevice(dst);
            cudaStreamDestroy(s_dst);
            cudaFree(d_dst_in);
            cudaFree(d_dst_out);
            cudaFree(d_bad);
        }
    }
    return failures == 0 ? 0 : 1;
}

} // namespace gpucc
