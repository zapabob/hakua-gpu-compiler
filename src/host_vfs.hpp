#pragma once
#include "common.cuh"
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <fcntl.h>

#ifdef _WIN32
#include "platform_win32.hpp"
#define __builtin_ctz(x) _tzcnt_u32(x)
#define __builtin_ctzll(x) _tzcnt_u64(x)
#define GPUCC_STAT _stat64
#define GPUCC_FSTAT _fstat64
#else
#include <dirent.h>
#include <sys/stat.h>

#include <unistd.h>
#define GPUCC_STAT stat
#define GPUCC_FSTAT fstat
inline auto gpucc_mtime_sec(const struct stat& s) { return s.st_mtim.tv_sec; }
inline auto gpucc_mtime_nsec(const struct stat& s) { return s.st_mtim.tv_nsec; }
#endif
#include <algorithm>
#include <thread>
#include <atomic>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace fs = std::filesystem;

struct MultiPchPlan {
    std::vector<int32_t> anchor_fids;
    std::vector<std::vector<int32_t>> anchor_groups;
    std::vector<int32_t> synth_fids;
    std::vector<int8_t>  tu_pch_id;
};

// ============================================================
// Lightweight Reusable Host Thread Pool (zero per-level spawn overhead!)
// ============================================================
struct VfsThreadPool {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(size_t)> cur_fn;
    std::atomic<size_t> next_idx{0};
    size_t total_items = 0;
    size_t gen = 0;
    size_t active_workers = 0;
    bool stop = false;

    static unsigned default_threads() {
        unsigned n = std::thread::hardware_concurrency();
        if (n > 16) n = 16;
        if (n < 2) n = 2;
        return n;
    }

    explicit VfsThreadPool(unsigned nthr = default_threads()) {
        workers.reserve(nthr);
        for (unsigned t = 0; t < nthr; t++) {
            workers.emplace_back([this]() {
                size_t my_gen = 0;
                while (true) {
                    std::function<void(size_t)> fn;
                    size_t n = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = cur_fn;
                        n = total_items;
                    }
                    while (true) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n) break;
                        fn(i);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~VfsThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn, size_t min_par = 8) {
        if (n == 0) return;
        if (n < min_par || workers.size() <= 1) {
            for (size_t i = 0; i < n; i++) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_fn = fn;
            total_items = n;
            next_idx.store(0, std::memory_order_relaxed);
            active_workers = workers.size();
            gen++;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return active_workers == 0; });
        cur_fn = nullptr;
    }
};

inline VfsThreadPool& global_vfs_pool() {
    static VfsThreadPool* pool = new VfsThreadPool();
    return *pool;
}

// ============================================================
// Uninitialized-Alloc Raw Byte Buffer (avoids zero-fill before read/memcpy!)
// ============================================================
struct RawByteVec {
    std::unique_ptr<char[]> ptr;
    size_t sz = 0;
    size_t cap = 0;

    void alloc_uninit(size_t n) {
        if (n > cap) {
            size_t nc = (n + 63u) & ~size_t(63u);
            ptr.reset(new char[nc]);
            cap = nc;
        }
        sz = n;
    }
    char* data() { return ptr.get(); }
    const char* data() const { return ptr.get(); }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
};

struct VfsIncReq {
    bool is_quoted;
    bool is_next;
    bool pre_def;
    std::string rel;
};

// ============================================================
// 64-Way Sharded mtime+size+ino Validated File, Missing-Probe & Dir Cache (--daemon!)
// ============================================================
struct DaemonCachedFile {
    dev_t    st_dev = 0;
    ino_t    st_ino = 0;
    off_t    st_size = 0;
    time_t   mtime_sec = 0;
    long     mtime_nsec = 0;
    RawByteVec data; // len = rd + 2 (ends with '\n', '\0')
    uint32_t rd_len = 0;
    uint64_t g_hash = 0;
    std::string g_name;
    bool     guard_checked = false;
    std::vector<VfsIncReq> incs;
};

struct DaemonDirPreload {
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
    bool   too_large = false;
    std::vector<std::string> files;
};

struct DaemonMissingEntry {
    time_t dir_mtime_sec = 0;
    long   dir_mtime_nsec = 0;
    bool   dir_absent = false;
};

struct DaemonVfsCache {
    static constexpr size_t NUM_SHARDS = 64;
    struct FileShard {
        std::mutex mtx;
        std::unordered_map<std::string, std::shared_ptr<DaemonCachedFile>> map;
    };
    struct MissShard {
        std::mutex mtx;
        std::unordered_map<std::string, DaemonMissingEntry> map;
    };
    FileShard fshards[NUM_SHARDS];
    MissShard mshards[NUM_SHARDS];

    std::mutex dir_mtx;
    std::unordered_map<std::string, DaemonDirPreload> preload_dirs;

    // Persistent PINNED pre-faulted host staging buffer for zero-page-fault assembly + 24 GB/s H2D!
    char*  pinned_upload_ptr = nullptr;
    size_t pinned_upload_cap = 0;
    size_t pinned_upload_floor = 64ULL << 20;

    char* ensure_pinned_upload(size_t bytes) {
        if (bytes > pinned_upload_cap) {
            if (pinned_upload_ptr) cudaFreeHost(pinned_upload_ptr);
            size_t nc = bytes < pinned_upload_floor ? pinned_upload_floor
                : ((bytes + (bytes >> 2) + 4095u) & ~size_t(4095u));
            if (cudaMallocHost(&pinned_upload_ptr, nc) != cudaSuccess) {
                pinned_upload_ptr = nullptr;
                pinned_upload_cap = 0;
                return nullptr;
            }
            pinned_upload_cap = nc;
        }
        return pinned_upload_ptr;
    }

    ~DaemonVfsCache() {
        if (pinned_upload_ptr) { cudaFreeHost(pinned_upload_ptr); pinned_upload_ptr = nullptr; }
    }

    static inline size_t shard_of(const std::string& s) {
        return (size_t)(fnv1a_hash(s.data(), (uint32_t)s.size()) & (NUM_SHARDS - 1));
    }

    std::shared_ptr<DaemonCachedFile> find_file(const std::string& np) {
        auto& sh = fshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(np);
        return (it != sh.map.end()) ? it->second : nullptr;
    }
    void put_file(const std::string& np, std::shared_ptr<DaemonCachedFile> cf) {
        auto& sh = fshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map[np] = std::move(cf);
    }

    bool find_missing(const std::string& np, DaemonMissingEntry& out) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(np);
        if (it == sh.map.end()) return false;
        out = it->second;
        return true;
    }
    void put_missing(const std::string& np, const DaemonMissingEntry& e) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map[np] = e;
    }
    void erase_missing(const std::string& np) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map.erase(np);
    }
};

// Persistent single-slab GPU VFS allocation (reused across daemon compiles with ZERO cudaMalloc!)
struct PersistentVfsSlab {
    char*    d_base = nullptr;
    size_t   cap = 0;
    uint32_t gen = 0;

    char* ensure(size_t bytes) {
        size_t need = bytes + 1024;
        if (need > cap) {
            if (d_base) CUDA_CHECK(cudaFree(d_base));
            size_t alloc_sz = (need < 64ULL * 1024 * 1024) ? (64ULL * 1024 * 1024) : (need + (need >> 2));
            CUDA_CHECK(cudaMalloc(&d_base, alloc_sz));
            cap = alloc_sz;
        }
        gen++;
        return d_base + ((size_t)(gen & 15u) * 64u);
    }
    void release() {
        if (d_base) { cudaFree(d_base); d_base = nullptr; cap = 0; }
    }
};

// 100%-sound mtime+size+ino+dir-validated VRAM VFS + Pass0 + Multi-PCH Snapshot for --daemon!
struct VfsTrackedFile {
    std::string path;
    dev_t  st_dev = 0;
    ino_t  st_ino = 0;
    off_t  st_size = 0;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct VfsTrackedDir {
    std::string path;
    bool   exists = false;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct DaemonVfsSnapshot {
    bool valid = false;
    std::string req_key;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    GpuVfs cached_vfs{};
    std::vector<int32_t> cached_tu_fids;
    std::vector<uint64_t> cached_tu_weights;
    MultiPchPlan cached_pch_plan;
    uint64_t pch_sig_lo = 0;
    uint64_t pch_sig_hi = 0;

    void invalidate() {
        valid = false;
        req_key.clear();
        tracked_files.clear();
        tracked_dirs.clear();
        cached_tu_fids.clear();
        cached_tu_weights.clear();
        cached_pch_plan = {};
        memset(&cached_vfs, 0, sizeof(cached_vfs));
        pch_sig_lo = 0;
        pch_sig_hi = 0;
    }

    bool validate_disk_unchanged() const {
        if (!valid || !cached_vfs.d_data) return false;
        std::atomic<bool> ok{true};
        const size_t nf = tracked_files.size();
        const size_t nd = tracked_dirs.size();
        global_vfs_pool().parallel_for(nf + nd, [&](size_t idx) {
            if (!ok.load(std::memory_order_relaxed)) return;
            if (idx < nf) {
                const auto& tf = tracked_files[idx];
                struct GPUCC_STAT st{};
                if (::GPUCC_STAT(tf.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                    st.st_dev != tf.st_dev || st.st_ino != tf.st_ino ||
                    st.st_size != tf.st_size ||
                    gpucc_mtime_sec(st) != tf.mtime_sec || gpucc_mtime_nsec(st) != tf.mtime_nsec) {
                    ok.store(false, std::memory_order_relaxed);
                }
            } else {
                const auto& td = tracked_dirs[idx - nf];
                struct GPUCC_STAT st{};
                bool ex = (::GPUCC_STAT(td.path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
                if (ex != td.exists) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (ex && (gpucc_mtime_sec(st) != td.mtime_sec || gpucc_mtime_nsec(st) != td.mtime_nsec)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        }, 16);
        return ok.load(std::memory_order_relaxed);
    }
};

struct HostVfsBuilder {
    std::vector<std::string> inc_dirs;
    std::vector<int>         inc_dir_fds;
    std::string predefs;
    std::string cached_cwd;

    std::string paths_buf;
    std::vector<VfsFileEntry> files;
    // Deferred zero-copy file payloads assembled in parallel at end of build_host!
    struct FilePayload {
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec owned_bytes;
        std::string virt_bytes;
        std::vector<VfsIncReq> owned_incs;
        const char* ptr = nullptr;
        size_t len = 0;
        const std::vector<VfsIncReq>* incs_ptr = nullptr;
    };
    std::vector<FilePayload> payloads;
    uint32_t cur_data_off = 0;

    std::vector<std::vector<int32_t>> file_direct_incs;
    std::vector<std::vector<int32_t>> file_pre_def_incs;
    std::unordered_map<std::string, int32_t> path_to_id;
    std::unordered_set<std::string> missing_paths;
    std::unordered_map<std::string, int32_t> angle_inc_cache;

    // Per-run directory mtime cache (for 100%-sound negative probe caching in daemon mode!)
    struct DirStatInfo {
        bool exists = false;
        time_t mtime_sec = 0;
        long   mtime_nsec = 0;
    };
    static constexpr size_t DIR_SHARDS = 16;
    struct DirStatShard {
        std::mutex mtx;
        std::unordered_map<std::string, DirStatInfo> map;
    };
    DirStatShard dir_stat_shards[DIR_SHARDS];

    DirStatInfo get_dir_stat(const std::string& dir) {
        size_t s = (size_t)(fnv1a_hash(dir.data(), (uint32_t)dir.size()) & (DIR_SHARDS - 1));
        auto& sh = dir_stat_shards[s];
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            auto it = sh.map.find(dir);
            if (it != sh.map.end()) return it->second;
        }
        DirStatInfo info{};
        struct GPUCC_STAT st{};
        if (::GPUCC_STAT(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            info.exists = true;
            info.mtime_sec = gpucc_mtime_sec(st);
            info.mtime_nsec = gpucc_mtime_nsec(st);
        }
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            sh.map[dir] = info;
        }
        return info;
    }

    // Built in build_host(), uploaded in upload_to_gpu()
    std::vector<VfsLookupSlot> built_htab;
    uint32_t built_hash_cap = 0;
    std::vector<uint32_t> built_inc_off;
    std::vector<uint32_t> built_inc_len;
    std::vector<int32_t>  built_force_fids;

    // Contiguous packed upload buffer (either local owned or pointing to daemon_cache->reusable_upload_buf!)
    RawByteVec local_upload_buf;
    char*  upload_ptr = nullptr;
    size_t upload_total_bytes = 0;
    uint32_t raw_data_size = 0;
    size_t off_paths = 0, off_files = 0, off_hash = 0, off_inc_off = 0, off_inc_len = 0, off_predefs = 0;

    DaemonVfsCache* daemon_cache = nullptr;

    ~HostVfsBuilder() {
        close_inc_dir_fds();
    }

    void close_inc_dir_fds() {
        for (int fd : inc_dir_fds) {
            if (fd >= 0) ::close(fd);
        }
        inc_dir_fds.clear();
    }

    static std::string norm_path(const std::string& p) {
#ifdef _WIN32
        return fs::path(p).lexically_normal().generic_string();
#else

        if (p.find("/.") == std::string::npos && p.find("//") == std::string::npos &&
            (p.size() < 2 || p[0] != '.' || p[1] != '/')) {
            return p;
        }
        std::vector<std::string_view> parts;
        parts.reserve(16);
        bool abs = (!p.empty() && p[0] == '/');
        size_t i = 0, n = p.size();
        while (i < n) {
            while (i < n && p[i] == '/') i++;
            size_t j = i;
            while (j < n && p[j] != '/') j++;
            if (j > i) {
                std::string_view seg(p.data() + i, j - i);
                if (seg == ".") {
                } else if (seg == "..") {
                    if (!parts.empty() && parts.back() != "..") parts.pop_back();
                    else if (!abs) parts.push_back("..");
                } else {
                    parts.push_back(seg);
                }
            }
            i = j;
        }
        std::string res;
        res.reserve(p.size());
        if (abs) res.push_back('/');
        for (size_t k = 0; k < parts.size(); k++) {
            if (k > 0) res.push_back('/');
            res.append(parts[k].data(), parts[k].size());
        }
        if (res.empty()) res = abs ? "/" : ".";
        return res;
#endif

    }

    static std::string dirname_of(const std::string& p) {
        auto pos = p.find_last_of('/');
        if (pos == std::string::npos) return ".";
        if (pos == 0) return "/";
        return p.substr(0, pos);
    }

    std::string make_abs(const std::string& p) const {
#ifdef _WIN32
        return fs::absolute(p).lexically_normal().generic_string();
#else

        if (!p.empty() && p[0] == '/') return p;
        if (cached_cwd.empty()) return fs::absolute(p).string();
        std::string r;
        r.reserve(cached_cwd.size() + 1 + p.size());
        r.append(cached_cwd);
        if (r.back() != '/') r.push_back('/');
        r.append(p);
        return r;
#endif

    }

    // ============================================================
    // Fast Single-Pass AVX2 Scanner: '\r' -> ' ' AND extract #include/#define
    // ============================================================
    // A false result means the literal include graph alone cannot describe
    // all lookups. Keep collecting the edges needed by the normal loader.
    static bool scan_cr_and_includes_avx2(char* buf, size_t rd, std::vector<VfsIncReq>& reqs) {
        reqs.clear();
        bool literal = true;
        char* const base = buf;
        char* const end = buf + rd;
        bool seen_def = false;
        int  if_depth = 0;

        auto handle_hash = [&](const char* hp) {
            const char* b = hp;
            while (b > base && b[-1] != '\n') {
                char ch = b[-1];
                if (ch != ' ' && ch != '\t' && ch != '\r') {
                    // Inline issue numbers and stringification cannot start
                    // includes. A leading block comment can hide a directive
                    // from this scanner, so retain any possible include.
                    const char* after=hp+1;
                    while (after<end && (*after==' ' || *after=='\t' || *after=='\r')) ++after;
                    const char* start=b-1;
                    while (start>base && start[-1]!='\n') --start;
                    while (start<hp && (*start==' ' || *start=='\t')) ++start;
                    if (hp-start>=2 && start[0]=='/' && start[1]=='/') return;
                    if (after<end && (*after=='i' ||
                                      *after=='/' || *after=='\\' || *after=='\v' || *after=='\f'))
                        literal=false;
                    return;
                }
                b--;
            }
            const char* le = (const char*)memchr(hp, '\n', (size_t)(end - hp));
            if (!le) le = end;

            const char* p = hp + 1;
            while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            bool is_next = false;
            if (p + 12 <= le && memcmp(p, "include_next", 12) == 0 &&
                (p + 12 == le || p[12] == ' ' || p[12] == '\t' || p[12] == '\r' || p[12] == '<' || p[12] == '"')) {
                literal=false;
                is_next = true; p += 12;
            } else if (p + 7 <= le && memcmp(p, "include", 7) == 0 &&
                       (p + 7 == le || p[7] == ' ' || p[7] == '\t' || p[7] == '\r' || p[7] == '<' || p[7] == '"')) {
                p += 7;
            } else {
                // Unknown or spliced directives, comments between tokens
                // and indirect include probes need the full directory set.
                std::string_view line(p, size_t(le-p));
                auto word=line.substr(0,line.find_first_not_of("abcdefghijklmnopqrstuvwxyz"));
                if (word!="define" && word!="undef" && word!="pragma" && word!="if" &&
                    word!="ifdef" && word!="ifndef" && word!="else" && word!="endif" &&
                    word!="elif" && word!="error" && word!="warning" && word!="line")
                    literal=false;
                if (p + 6 <= le && memcmp(p, "define", 6) == 0 && (p + 6 == le || p[6] == ' ' || p[6] == '\t' || p[6] == '\r')) {
                    // `#define pr_fmt(...)` is Linux's printk prefix macro (only affects log prefix strings;
                    // TU redefines pr_fmt at its own epoch after PCH state, NEVER changes header ABI/types!)
                    const char* m = p + 6;
                    while (m < le && (*m == ' ' || *m == '\t' || *m == '\r')) m++;
                    bool is_pr_fmt = (m + 6 <= le && memcmp(m, "pr_fmt", 6) == 0 &&
                                      (m + 6 == le || m[6] == '(' || m[6] == ' ' || m[6] == '\t' || m[6] == '\r'));
                    if (!is_pr_fmt) seen_def = true;
                } else if (p + 5 <= le && memcmp(p, "undef", 5) == 0 && (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r')) {
                    seen_def = true;
                } else if ((p + 2 <= le && memcmp(p, "if", 2) == 0 && (p + 2 == le || p[2] == ' ' || p[2] == '\t' || p[2] == '\r' || p[2] == '(')) ||
                           (p + 5 <= le && memcmp(p, "ifdef", 5) == 0 && (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r')) ||
                           (p + 6 <= le && memcmp(p, "ifndef", 6) == 0 && (p + 6 == le || p[6] == ' ' || p[6] == '\t' || p[6] == '\r'))) {
                    if_depth++;
                } else if (p + 5 <= le && memcmp(p, "endif", 5) == 0 &&
                           (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r' || p[5] == '/')) {
                    if (if_depth > 0) if_depth--;
                }
                return;
            }
            while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            if (p >= le) { literal=false; return; }
            char open_ch = *p;
            char close_ch = (open_ch == '"') ? '"' : (open_ch == '<' ? '>' : 0);
            if (!close_ch) { literal=false; return; }
            p++;
            const char* ns = p;
            const char* ne = (const char*)memchr(p, close_ch, (size_t)(le - p));
            if (!ne || ne == ns) { literal=false; return; }
            reqs.push_back({open_ch == '"', is_next, (!seen_def && if_depth == 0), std::string(ns, (size_t)(ne - ns))});
        };

        size_t i = 0;
#if defined(__AVX2__)
        const __m256i v_cr   = _mm256_set1_epi8('\r');
        const __m256i v_hash = _mm256_set1_epi8('#');
        for (; i + 32 <= rd; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(base + i));
            uint32_t m_cr = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_cr));
            while (__builtin_expect(m_cr != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_cr);
                base[i + bit] = ' ';
                m_cr &= m_cr - 1;
            }
            uint32_t m_h = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_hash));
            while (__builtin_expect(m_h != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_h);
                handle_hash(base + i + bit);
                m_h &= m_h - 1;
            }
        }
#elif defined(__SSE2__)
        const __m128i v_cr   = _mm_set1_epi8('\r');
        const __m128i v_hash = _mm_set1_epi8('#');
        for (; i + 16 <= rd; i += 16) {
            __m128i v = _mm_loadu_si128((const __m128i*)(base + i));
            uint32_t m_cr = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_cr));
            while (__builtin_expect(m_cr != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_cr);
                base[i + bit] = ' ';
                m_cr &= m_cr - 1;
            }
            uint32_t m_h = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_hash));
            while (__builtin_expect(m_h != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_h);
                handle_hash(base + i + bit);
                m_h &= m_h - 1;
            }
        }
#endif
        for (; i < rd; i++) {
            if (base[i] == '\r') base[i] = ' ';
            else if (base[i] == '#') handle_hash(base + i);
        }
        if (!literal) return false;
        const std::string_view source(base,rd);
        // Pasting tokens in a macro body cannot create a directive. The
        // scanner already rejects any nonliteral operand of #include.
        // A literal feature probe followed by the corresponding include
        // needs no additional lookup. Other probes retain full preloading.
        for (size_t at=source.find("__has_include");at!=source.npos;
             at=source.find("__has_include",at+13)) {
            auto probe=source.substr(at+13);
            if (probe.size()<4 || probe[0]!='(' || (probe[1]!='"' && probe[1]!='<')) return false;
            const bool quoted=probe[1]=='"';
            size_t close=probe.find(quoted?'"':'>',2);
            if (close==probe.npos || close+1>=probe.size() || probe[close+1]!=')') return false;
            auto rel=probe.substr(2,close-2);
            if (std::none_of(reqs.begin(),reqs.end(),[&](const VfsIncReq& req) {
                return !req.is_next && req.is_quoted==quoted && req.rel==rel;
            })) return false;
        }
        return true;
    }

    static inline size_t find_interesting_in_line(const char* s, size_t pos, size_t len) {
#if defined(__AVX2__)
        const __m256i v_nl = _mm256_set1_epi8('\n');
        const __m256i v_dq = _mm256_set1_epi8('"');
        const __m256i v_sq = _mm256_set1_epi8('\'');
        const __m256i v_sl = _mm256_set1_epi8('/');
        while (pos + 32 <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(s + pos));
            __m256i m = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_sl)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_dq), _mm256_cmpeq_epi8(v, v_sq)));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
            if (mask) return pos + (size_t)__builtin_ctz(mask);
            pos += 32;
        }
#endif
        while (pos < len) {
            char c = s[pos];
            if (c == '\n' || c == '"' || c == '\'' || c == '/') return pos;
            pos++;
        }
        return len;
    }

    static void detect_include_guard(const char* s, size_t len, uint64_t& out_hash, std::string& out_name) {
        out_hash = 0;
        out_name.clear();
        size_t pos = 0;
        auto skip_ws_com = [&]() {
            while (pos < len) {
                if (is_space_ch((unsigned char)s[pos])) { pos++; continue; }
                if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                    const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                    pos = nl ? (size_t)(nl - s) : len;
                    continue;
                }
                if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                    pos += 2;
                    while (pos + 1 < len) {
                        const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                        if (!st) { pos = len; break; }
                        pos = (size_t)(st - s);
                        if (s[pos + 1] == '/') { pos += 2; break; }
                        pos++;
                    }
                    continue;
                }
                break;
            }
        };
        skip_ws_com();
        if (pos >= len || s[pos] != '#') return;
        pos++;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        if (pos + 6 >= len || memcmp(s + pos, "ifndef", 6) != 0 || (s[pos+6] != ' ' && s[pos+6] != '\t')) return;
        pos += 6;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        size_t gs = pos;
        while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
        size_t ge = pos;
        if (ge <= gs) return;
        std::string gname(s + gs, ge - gs);
        const char* nl0 = (const char*)memchr(s + pos, '\n', len - pos);
        pos = nl0 ? (size_t)(nl0 - s) : len;

        int depth = 1;
        size_t endif_end = 0;
        bool ok = true;
        while (pos < len && depth > 0) {
            while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n')) pos++;
            if (pos >= len) break;
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                pos += 2;
                while (pos + 1 < len) {
                    const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                    if (!st) { pos = len; break; }
                    pos = (size_t)(st - s);
                    if (s[pos + 1] == '/') { pos += 2; break; }
                    pos++;
                }
                continue;
            }
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                pos = nl ? (size_t)(nl - s) : len;
                continue;
            }
            if (s[pos] == '#') {
                pos++;
                while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
                size_t ks = pos;
                while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
                size_t kl = pos - ks;
                if ((kl == 2 && memcmp(s + ks, "if", 2) == 0) ||
                    (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0) ||
                    (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0)) {
                    depth++;
                } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                    depth--;
                    if (depth == 0) {
                        const char* nl = (const char*)memchr(s + pos, '\n', len - pos);
                        pos = nl ? (size_t)(nl - s) : len;
                        endif_end = pos;
                        break;
                    }
                } else if (depth == 1 &&
                           ((kl == 4 && memcmp(s + ks, "else", 4) == 0) ||
                            (kl == 4 && memcmp(s + ks, "elif", 4) == 0))) {
                    ok = false;
                    break;
                }
            }
            while (pos < len && s[pos] != '\n') {
                pos = find_interesting_in_line(s, pos, len);
                if (pos >= len || s[pos] == '\n') break;
                if (s[pos] == '"' || s[pos] == '\'') {
                    char q = s[pos++];
                    while (pos < len && s[pos] != q && s[pos] != '\n') {
                        if (s[pos] == '\\' && pos + 1 < len) pos += 2;
                        else pos++;
                    }
                    if (pos < len && s[pos] == q) pos++;
                } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                    pos += 2;
                    while (pos + 1 < len) {
                        const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                        if (!st) { pos = len; break; }
                        pos = (size_t)(st - s);
                        if (s[pos + 1] == '/') { pos += 2; break; }
                        pos++;
                    }
                } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                    const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                    pos = nl ? (size_t)(nl - s) : len;
                    break;
                } else {
                    pos++;
                }
            }
        }
        if (ok && depth == 0 && endif_end > 0) {
            pos = endif_end;
            skip_ws_com();
            if (pos >= len) {
                out_name = std::move(gname);
                out_hash = fnv1a_hash(out_name.c_str(), (uint32_t)out_name.size());
            }
        }
    }

    bool needs_preload = false;
    struct RawFileBuf {
        bool literal_includes = false;
        std::string np;
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec  data;
        uint32_t    rd_len = 0;
        uint64_t    g_hash = 0;
        std::string g_name;
        std::vector<VfsIncReq> incs;
        int32_t     inc_dir_id = -1;
        bool        ok = false;

        const char* bytes() const { return cached ? cached->data.data() : data.data(); }
        size_t      bytes_len() const { return cached ? cached->data.size() : data.size(); }
        uint32_t    raw_rd() const { return cached ? cached->rd_len : rd_len; }
        uint64_t    guard_hash() const { return cached ? cached->g_hash : g_hash; }
        const std::string& guard_name() const { return cached ? cached->g_name : g_name; }
    };

    RawFileBuf read_and_guard_file(
        const std::string& np, int32_t inc_dir_id, bool detect_guard,
        int dir_fd = -1, const char* rel_name = nullptr)
    {
        RawFileBuf rf;
        rf.np = np;
        rf.inc_dir_id = inc_dir_id;

        if (daemon_cache) {
            // Fast 100%-sound positive cache check FIRST (avoids wasted negative-map lookup on cache hits!)
            auto cf = daemon_cache->find_file(np);
            if (cf) {
                struct GPUCC_STAT st{};

#ifdef _WIN32
                int sr = ::_stat64(np.c_str(), &st);
#else
                int sr = (dir_fd >= 0 && rel_name) ? ::fstatat(dir_fd, rel_name, &st, 0) : ::GPUCC_STAT(np.c_str(), &st);
#endif

                if (sr == 0 && S_ISREG(st.st_mode) &&
                    st.st_dev == cf->st_dev && st.st_ino == cf->st_ino &&
                    st.st_size == cf->st_size &&
                    gpucc_mtime_sec(st) == cf->mtime_sec && gpucc_mtime_nsec(st) == cf->mtime_nsec)
                {
                    if (!detect_guard || cf->guard_checked) {
                        rf.cached = std::move(cf);
                        rf.ok = true;
                        return rf;
                    }
                }
            } else {
                // Fast 100%-sound negative cache check (validated by parent directory mtime!)
                DaemonMissingEntry me{};
                if (daemon_cache->find_missing(np, me)) {
                    DirStatInfo dsi = get_dir_stat(dirname_of(np));
                    if (me.dir_absent && !dsi.exists) return rf;
                    if (!me.dir_absent && dsi.exists &&
                        dsi.mtime_sec == me.dir_mtime_sec && dsi.mtime_nsec == me.dir_mtime_nsec) {
                        return rf;
                    }
                    daemon_cache->erase_missing(np);
                }
            }
        }

        int fd = (dir_fd >= 0 && rel_name) ? ::openat(dir_fd, rel_name, O_RDONLY) : ::open(np.c_str(), O_RDONLY);
        if (fd < 0) {
            if (daemon_cache) {
                DirStatInfo dsi = get_dir_stat(dirname_of(np));
                DaemonMissingEntry me{dsi.mtime_sec, dsi.mtime_nsec, !dsi.exists};
                daemon_cache->put_missing(np, me);
            }
            return rf;
        }
        struct GPUCC_STAT st{};
        if (::GPUCC_FSTAT(fd, &st) != 0 || !S_ISREG(st.st_mode)) { ::close(fd); return rf; }
        size_t sz = (size_t)st.st_size;

        RawByteVec buf;
        buf.alloc_uninit(sz + 2);
        size_t rd = 0;
        while (rd < sz) {
            ssize_t n = ::read(fd, buf.data() + rd, sz - rd);
            if (n <= 0) break;
            rd += (size_t)n;
        }
        ::close(fd);
#ifdef _WIN32
        if (rd != sz) {
            fprintf(stderr, "gpucc: short read: %s\n", np.c_str());
            return rf;
        }
        // Replacing CR with a space would break backslash-newline splicing.
        size_t dst = 0;
        for (size_t i = 0; i < rd; ++i) {
            if (buf.data()[i] == '\r' && i + 1 < rd && buf.data()[i+1] == '\n') continue;
            buf.data()[dst++] = buf.data()[i];
        }
        rd = dst;
#endif
        buf.sz = rd + 2;
        buf.data()[rd] = '\n';
        buf.data()[rd + 1] = '\0';

        std::vector<VfsIncReq> incs;
        rf.literal_includes=scan_cr_and_includes_avx2(buf.data(), rd, incs);

        uint64_t g_hash = 0;
        std::string g_name;
        if (detect_guard) {
            detect_include_guard(buf.data(), rd, g_hash, g_name);
        }

        if (daemon_cache) {
            auto cf = std::make_shared<DaemonCachedFile>();
            cf->st_dev = st.st_dev;
            cf->st_ino = st.st_ino;
            cf->st_size = st.st_size;
            cf->mtime_sec = gpucc_mtime_sec(st);
            cf->mtime_nsec = gpucc_mtime_nsec(st);
            cf->data = std::move(buf);
            cf->rd_len = (uint32_t)rd;
            cf->g_hash = g_hash;
            cf->g_name = std::move(g_name);
            cf->guard_checked = detect_guard;
            cf->incs = std::move(incs);
            daemon_cache->put_file(np, cf);
            rf.cached = std::move(cf);
        } else {
            rf.data = std::move(buf);
            rf.rd_len = (uint32_t)rd;
            rf.g_hash = g_hash;
            rf.g_name = std::move(g_name);
            rf.incs = std::move(incs);
        }
        rf.ok = true;
        return rf;
    }

    int32_t commit_raw_file(RawFileBuf& rf, std::queue<int32_t>& bfs) {
        auto it = path_to_id.find(rf.np);
        if (it != path_to_id.end()) return it->second;
        if (!rf.ok) { missing_paths.insert(rf.np); return -1; }
        if (!rf.literal_includes && !needs_preload) {
            if (getenv("GPUCC_TRACE")) fprintf(stderr,"[TRACE-VFS] preload required by %s\n",rf.np.c_str());
            needs_preload=true;
        }

        uint32_t data_off = cur_data_off;
        size_t blen = rf.bytes_len();
        cur_data_off += (uint32_t)blen;
        uint32_t rd = rf.raw_rd();

        std::string dir = dirname_of(rf.np);
        uint32_t p_off = (uint32_t)paths_buf.size();
        paths_buf.append(rf.np);
        paths_buf.push_back('\0');
        uint32_t d_off = (uint32_t)paths_buf.size();
        paths_buf.append(dir);
        paths_buf.push_back('\0');

        uint64_t gh = rf.guard_hash();
        const std::string& gn = rf.guard_name();
        uint32_t g_off = 0, g_len = 0;
        if (gh != 0 && !gn.empty()) {
            g_off = (uint32_t)paths_buf.size();
            g_len = (uint32_t)gn.size();
            paths_buf.append(gn);
            paths_buf.push_back('\0');
        }

        VfsFileEntry e{};
        e.path_off = p_off;
        e.path_len = (uint32_t)rf.np.size();
        e.dir_off  = d_off;
        e.dir_len  = (uint32_t)dir.size();
        e.data_off = data_off;
        e.data_len = rd + 1;
        e.path_hash = fnv1a_hash(rf.np.c_str(), (uint32_t)rf.np.size());
        e.include_dir_id = rf.inc_dir_id;
        e.guard_hash = gh;
        e.guard_off  = g_off;
        e.guard_len  = g_len;

        int32_t id = (int32_t)files.size();
        files.push_back(e);

        FilePayload pl;
        if (rf.cached) {
            pl.cached = std::move(rf.cached);
            pl.ptr = pl.cached->data.data();
            pl.len = pl.cached->data.size();
            pl.incs_ptr = &pl.cached->incs;
        } else {
            pl.owned_bytes = std::move(rf.data);
            pl.owned_incs  = std::move(rf.incs);
            pl.ptr = pl.owned_bytes.data();
            pl.len = pl.owned_bytes.size();
            pl.incs_ptr = nullptr; // use pl.owned_incs
        }
        payloads.push_back(std::move(pl));

        file_direct_incs.emplace_back();
        file_pre_def_incs.emplace_back();
        path_to_id[rf.np] = id;
        bfs.push(id);
        return id;
    }

    const std::vector<VfsIncReq>& get_file_incs(int32_t fid) const {
        const auto& pl = payloads[fid];
        return pl.incs_ptr ? *pl.incs_ptr : pl.owned_incs;
    }

    int32_t load_file(const std::string& raw_path, int32_t inc_dir_id, std::queue<int32_t>& bfs, bool is_root_tu = false) {
        std::string np = norm_path(raw_path);
        auto it = path_to_id.find(np);
        if (it != path_to_id.end()) return it->second;
        if (missing_paths.count(np)) return -1;
        RawFileBuf rf = read_and_guard_file(np, inc_dir_id, !is_root_tu);
        return commit_raw_file(rf, bfs);
    }

    std::vector<int32_t> load_files_parallel(
        const std::vector<std::pair<std::string, int32_t>>& raw_items,
        bool is_root_tu,
        std::queue<int32_t>& bfs)
    {
        size_t n = raw_items.size();
        std::vector<int32_t> out_ids(n, -1);
        std::vector<std::string> nps(n);
        std::vector<size_t> to_load_idx;
        std::unordered_map<std::string, size_t> seen_batch;
        seen_batch.reserve(n);
        for (size_t i = 0; i < n; i++) {
            nps[i] = norm_path(raw_items[i].first);
            auto it = path_to_id.find(nps[i]);
            if (it != path_to_id.end()) { out_ids[i] = it->second; continue; }
            if (missing_paths.count(nps[i])) continue;
            if (seen_batch.emplace(nps[i], to_load_idx.size()).second) {
                to_load_idx.push_back(i);
            }
        }
        size_t m = to_load_idx.size();
        if (m == 0) return out_ids;
        std::vector<RawFileBuf> bufs(m);
        global_vfs_pool().parallel_for(m, [&](size_t k) {
            size_t idx = to_load_idx[k];
            bufs[k] = read_and_guard_file(nps[idx], raw_items[idx].second, !is_root_tu);
        }, 4);
        for (size_t k = 0; k < m; k++) commit_raw_file(bufs[k], bfs);
        for (size_t i = 0; i < n; i++) {
            if (out_ids[i] < 0) {
                auto it = path_to_id.find(nps[i]);
                if (it != path_to_id.end()) out_ids[i] = it->second;
            }
        }
        return out_ids;
    }

    int32_t add_virtual_file(const std::string& vpath, const std::string& content) {
        std::string vbuf = content;
        if (vbuf.empty() || vbuf.back() != '\n') vbuf.push_back('\n');
        uint32_t data_len = (uint32_t)vbuf.size();
        vbuf.push_back('\0');
        uint32_t data_off = cur_data_off;
        cur_data_off += (uint32_t)vbuf.size();

        std::string dir = dirname_of(vpath);
        uint32_t p_off = (uint32_t)paths_buf.size();
        paths_buf.append(vpath); paths_buf.push_back('\0');
        uint32_t d_off = (uint32_t)paths_buf.size();
        paths_buf.append(dir); paths_buf.push_back('\0');
        VfsFileEntry e{};
        e.path_off = p_off; e.path_len = (uint32_t)vpath.size();
        e.dir_off = d_off;  e.dir_len = (uint32_t)dir.size();
        e.data_off = data_off; e.data_len = data_len;
        e.path_hash = fnv1a_hash(vpath.c_str(), (uint32_t)vpath.size());
        e.include_dir_id = -1;
        int32_t id = (int32_t)files.size();
        files.push_back(e);

        FilePayload pl;
        pl.virt_bytes = std::move(vbuf);
        pl.ptr = nullptr; // resolved from virt_bytes during assembly
        pl.len = pl.virt_bytes.size();
        payloads.push_back(std::move(pl));

        file_direct_incs.emplace_back();
        file_pre_def_incs.emplace_back();
        path_to_id[vpath] = id;
        return id;
    }

    void process_bfs_level(const std::vector<int32_t>& level, std::queue<int32_t>& bfs) {
        size_t L = level.size();
        if (L == 0) return;

        struct LookupJob {
            bool is_quoted;
            bool is_next;
            int32_t inc_dir_id;
            std::string cur_dir;
            std::string rel;
        };
        std::vector<LookupJob> jobs;
        std::unordered_map<std::string, size_t> job_dedup;
        job_dedup.reserve(L * 4 + 64);
        std::vector<std::vector<int64_t>> req_ref(L);

        for (size_t i = 0; i < L; i++) {
            int32_t fid = level[i];
            const VfsFileEntry& f = files[fid];
            std::string cur_dir(paths_buf.c_str() + f.dir_off, f.dir_len);
            const auto& rq_vec = get_file_incs(fid);
            req_ref[i].resize(rq_vec.size(), -1);
            for (size_t r = 0; r < rq_vec.size(); r++) {
                const auto& rq = rq_vec[r];
                if (!rq.is_quoted && !rq.is_next) {
                    auto ait = angle_inc_cache.find(rq.rel);
                    if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
                } else if (rq.is_quoted && !rq.is_next) {
                    std::string qcand = norm_path(cur_dir + "/" + rq.rel);
                    auto pit = path_to_id.find(qcand);
                    if (pit != path_to_id.end()) { req_ref[i][r] = pit->second; continue; }
                    if (missing_paths.count(qcand)) {
                        auto ait = angle_inc_cache.find(rq.rel);
                        if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
                    }
                }
                std::string key;
                if (!rq.is_quoted && !rq.is_next) {
                    key.reserve(2 + rq.rel.size());
                    key.append("A\1", 2); key.append(rq.rel);
                } else if (rq.is_quoted && !rq.is_next) {
                    key.reserve(3 + cur_dir.size() + rq.rel.size());
                    key.append("Q\1", 2); key.append(cur_dir); key.push_back('\1'); key.append(rq.rel);
                } else {
                    key = "N\1" + std::to_string(f.include_dir_id) + "\1" + rq.rel;
                }
                auto [jit, ins] = job_dedup.emplace(std::move(key), jobs.size());
                if (ins) jobs.push_back({rq.is_quoted, rq.is_next, f.include_dir_id, rq.is_quoted ? cur_dir : std::string(), rq.rel});
                req_ref[i][r] = -2 - (int64_t)jit->second;
            }
        }

        size_t nj = jobs.size();
        struct LookupRes {
            int32_t existing_fid = -1;
            RawFileBuf rf;
            bool used_angle_fallback = false;
            std::string missed_quoted;
        };
        std::vector<LookupRes> jres(nj);

        auto probe_inc_dir = [&](int k, const std::string& rel, LookupRes& out) -> bool {
            std::string np = norm_path(inc_dirs[k] + "/" + rel);
            auto pit = path_to_id.find(np);
            if (pit != path_to_id.end()) { out.existing_fid = pit->second; return true; }
            if (missing_paths.count(np)) return false;
            int dfd = (k < (int)inc_dir_fds.size()) ? inc_dir_fds[k] : -1;
            bool simple_rel = (dfd >= 0 && !rel.empty() && rel[0] != '/');
            RawFileBuf rf = read_and_guard_file(np, k, true,
                                                simple_rel ? dfd : -1,
                                                simple_rel ? rel.c_str() : nullptr);
            if (rf.ok) { out.rf = std::move(rf); return true; }
            return false;
        };

        auto run_job = [&](size_t j) {
            const auto& jb = jobs[j];
            auto& out = jres[j];
            if (jb.is_quoted && !jb.is_next) {
                std::string qnp = norm_path(jb.cur_dir + "/" + jb.rel);
                auto pit = path_to_id.find(qnp);
                if (pit != path_to_id.end()) { out.existing_fid = pit->second; return; }
                if (!missing_paths.count(qnp)) {
                    RawFileBuf rf = read_and_guard_file(qnp, jb.inc_dir_id, true);
                    if (rf.ok) { out.rf = std::move(rf); return; }
                    out.missed_quoted = std::move(qnp);
                }
            }
            if (!jb.is_next) {
                out.used_angle_fallback = true;
                auto ait = angle_inc_cache.find(jb.rel);
                if (ait != angle_inc_cache.end()) { out.existing_fid = ait->second; return; }
                for (int k = 0; k < (int)inc_dirs.size(); k++) {
                    if (probe_inc_dir(k, jb.rel, out)) return;
                }
            } else {
                int start_idx = jb.inc_dir_id + 1;
                for (int k = start_idx; k < (int)inc_dirs.size(); k++) {
                    if (probe_inc_dir(k, jb.rel, out)) return;
                }
            }
        };

        global_vfs_pool().parallel_for(nj, run_job, 4);

        // Deterministic single-threaded commit
        std::vector<int32_t> job_fid(nj, -1);
        for (size_t j = 0; j < nj; j++) {
            auto& res = jres[j];
            if (!res.missed_quoted.empty()) missing_paths.insert(res.missed_quoted);
            int32_t fid = res.existing_fid;
            if (fid < 0 && res.rf.ok) {
                fid = commit_raw_file(res.rf, bfs);
            }
            job_fid[j] = fid;
            if (res.used_angle_fallback) {
                angle_inc_cache.emplace(jobs[j].rel, fid);
            }
        }

        for (size_t i = 0; i < L; i++) {
            int32_t fid = level[i];
            const auto& rq_vec = get_file_incs(fid);
            std::vector<int32_t> resolved_all, resolved_pre;
            resolved_all.reserve(rq_vec.size());
            resolved_pre.reserve(rq_vec.size());
            for (size_t r = 0; r < rq_vec.size(); r++) {
                int64_t ref = req_ref[i][r];
                int32_t target = (ref <= -2) ? job_fid[(size_t)(-2 - ref)] : (int32_t)ref;
                if (target >= 0) {
                    resolved_all.push_back(target);
                    if (rq_vec[r].pre_def) resolved_pre.push_back(target);
                }
            }
            file_direct_incs[fid] = std::move(resolved_all);
            file_pre_def_incs[fid] = std::move(resolved_pre);
        }
    }

    // Ultra-Fast Parallel Memoized Strict-Subset Subsystem-Aware Composite Multi-PCH Discovery (<3ms!)
    void plan_multi_pch(
        const std::vector<int32_t>& tu_fids,
        const std::vector<int32_t>& force_fids,
        uint32_t max_pchs,
        MultiPchPlan& plan)
    {
        plan.anchor_fids.clear();
        plan.anchor_groups.clear();
        plan.synth_fids.clear();
        plan.tu_pch_id.assign(tu_fids.size(), -1);
        if (max_pchs == 0 || tu_fids.size() < 16 || files.empty()) return;

        const uint32_t nf = (uint32_t)files.size();
        const uint32_t W = (nf + 63u) / 64u;
        auto compute_closure = [&](const std::vector<int32_t>& roots, uint64_t* out_bs) {
            memset(out_bs, 0, sizeof(uint64_t) * W);
            std::vector<int32_t> stk = roots;
            while (!stk.empty()) {
                int32_t u = stk.back(); stk.pop_back();
                if (u < 0 || (uint32_t)u >= nf) continue;
                uint64_t mask = 1ULL << ((uint32_t)u & 63u);
                if (out_bs[(uint32_t)u >> 6] & mask) continue;
                out_bs[(uint32_t)u >> 6] |= mask;
                for (int32_t v : file_direct_incs[u]) {
                    if (v >= 0 && (uint32_t)v < nf && !(out_bs[(uint32_t)v >> 6] & (1ULL << ((uint32_t)v & 63u))))
                        stk.push_back(v);
                }
            }
        };

        std::vector<uint64_t> forced_bs(W, 0);
        compute_closure(force_fids, forced_bs.data());

        const uint32_t nt = (uint32_t)tu_fids.size();
        std::vector<uint32_t> direct_freq(nf, 0);
        std::vector<uint64_t> direct_pos_sum(nf, 0);
        std::vector<int32_t> uniq_hdr_slot(nf, -1);
        std::vector<int32_t> uniq_hdrs;
        uniq_hdrs.reserve(1024);
        for (uint32_t t = 0; t < nt; t++) {
            int32_t tfid = tu_fids[t];
            const auto& pin = file_pre_def_incs[tfid];
            for (size_t pos = 0; pos < pin.size(); pos++) {
                int32_t h = pin[pos];
                if (h >= 0 && (uint32_t)h < nf) {
                    direct_pos_sum[h] += (uint64_t)pos;
                    if (direct_freq[h]++ == 0) {
                        uniq_hdr_slot[h] = (int32_t)uniq_hdrs.size();
                        uniq_hdrs.push_back(h);
                    }
                }
            }
        }

        const size_t nh = uniq_hdrs.size();
        std::vector<uint64_t> hdr_closures(nh * W, 0);
        global_vfs_pool().parallel_for(nh, [&](size_t idx) {
            int32_t h = uniq_hdrs[idx];
            uint64_t* bs = hdr_closures.data() + idx * W;
            compute_closure({h}, bs);
            for (uint32_t w = 0; w < W; w++) bs[w] &= ~forced_bs[w];
        }, 8);

        std::vector<uint64_t> tu_pre_bs((size_t)nt * W, 0);
        global_vfs_pool().parallel_for(nt, [&](size_t t) {
            int32_t tfid = tu_fids[t];
            uint64_t* dst = tu_pre_bs.data() + t * W;
            for (int32_t h : file_pre_def_incs[tfid]) {
                if (h >= 0 && (uint32_t)h < nf) {
                    int32_t sl = uniq_hdr_slot[h];
                    if (sl >= 0) {
                        const uint64_t* src = hdr_closures.data() + (size_t)sl * W;
                        for (uint32_t w = 0; w < W; w++) dst[w] |= src[w];
                    }
                }
            }
        }, 64);

        auto bitset_bytes = [&](const uint64_t* bs) -> uint64_t {
            uint64_t cb = 0;
            for (uint32_t w = 0; w < W; w++) {
                uint64_t bits = bs[w];
                while (bits) {
                    uint32_t b = (uint32_t)__builtin_ctzll(bits);
                    uint32_t fid = (w << 6) + b;
                    if (fid < nf) cb += files[fid].data_len;
                    bits &= bits - 1;
                }
            }
            return cb;
        };
        auto delta_bytes = [&](const uint64_t* add_bs, const uint64_t* cur_bs) -> uint64_t {
            uint64_t cb = 0;
            for (uint32_t w = 0; w < W; w++) {
                uint64_t bits = add_bs[w] & ~cur_bs[w];
                while (bits) {
                    uint32_t b = (uint32_t)__builtin_ctzll(bits);
                    uint32_t fid = (w << 6) + b;
                    if (fid < nf) cb += files[fid].data_len;
                    bits &= bits - 1;
                }
            }
            return cb;
        };
        auto is_subset = [W](const uint64_t* sub, const uint64_t* sup) -> bool {
            for (uint32_t w = 0; w < W; w++) {
                if (sub[w] & ~sup[w]) return false;
            }
            return true;
        };

        // Candidate anchors: pure include-guarded, directly #included by >= min_df TUs, >= min_cb closure
        // NO artificial 64-cap! Deduplicate identical closure bitsets so subsystem headers (net/sock.h,
        // linux/netdevice.h, linux/pci.h, acpi/acpi.h, linux/blkdev.h, FFmpeg codec headers) are NEVER dropped!
        const uint32_t min_df = (nt >= 256) ? 4u : 3u;
        const uint64_t min_cb = (force_fids.empty() ? 24576ULL : 65536ULL);
        struct Cand { int32_t fid; uint64_t cbytes; uint64_t score; uint64_t bs_hash; double avg_pos; const uint64_t* bs; };
        std::vector<Cand> raw_cands;
        raw_cands.reserve(512);
        for (uint32_t h = 0; h < nf; h++) {
            if (direct_freq[h] < min_df) continue;
            if (forced_bs[h >> 6] & (1ULL << (h & 63u))) continue;
            if (files[h].guard_hash == 0) continue;
            int32_t sl = uniq_hdr_slot[h];
            if (sl < 0) continue;
            const uint64_t* bs = hdr_closures.data() + (size_t)sl * W;
            uint64_t cb = bitset_bytes(bs);
            if (cb < min_cb) continue;
            uint32_t hw = h >> 6;
            uint64_t hm = 1ULL << (h & 63u);
            uint32_t freq = 0;
            for (uint32_t t = 0; t < nt; t++) {
                if (tu_pre_bs[(size_t)t * W + hw] & hm) freq++;
            }
            if (freq < min_df) continue;
            uint64_t bsh = 14695981039346656037ULL;
            for (uint32_t w = 0; w < W; w++) { bsh ^= bs[w]; bsh *= 1099511628211ULL; }
            double apos = (double)direct_pos_sum[h] / (double)direct_freq[h];
            raw_cands.push_back({(int32_t)h, cb, (uint64_t)freq * cb, bsh, apos, bs});
        }
        std::sort(raw_cands.begin(), raw_cands.end(), [&](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            return direct_freq[a.fid] > direct_freq[b.fid];
        });
        // Deduplicate exact-identical closures (keep highest-direct_freq representative)
        std::vector<Cand> cands;
        cands.reserve(raw_cands.size());
        std::unordered_map<uint64_t, std::vector<size_t>> bs_buckets;
        bs_buckets.reserve(raw_cands.size() * 2 + 16);
        for (const auto& rc : raw_cands) {
            bool dup = false;
            auto it = bs_buckets.find(rc.bs_hash);
            if (it != bs_buckets.end()) {
                for (size_t prev : it->second) {
                    if (cands[prev].cbytes == rc.cbytes && memcmp(cands[prev].bs, rc.bs, sizeof(uint64_t) * W) == 0) {
                        dup = true;
                        break;
                    }
                }
            }
            if (!dup) {
                bs_buckets[rc.bs_hash].push_back(cands.size());
                cands.push_back(rc);
                if (cands.size() >= 512) break;
            }
        }

        const bool allow_composite = (getenv("GPUCC_NO_COMP_PCH") == nullptr);
        const uint64_t min_pch_gain = (nt >= 256) ? (2ULL * 1024 * 1024) : (1ULL * 1024 * 1024);

        std::vector<uint64_t> tu_saved(nt, 0);
        std::vector<bool> used_seed(cands.size(), false);
        std::vector<uint64_t> cand_gains(cands.size(), 0);
        std::vector<uint64_t> comp_bs(W, 0);

        // Track already-built PCH bitsets/bytes/groups so subsequent iterations can ALSO extend
        // any existing PCH[p] with a complementary subsystem header (e.g. security.h + module.h + pci.h,
        // or net/sock.h + net/tcp.h + module.h) even when single headers are smaller than tu_saved[t]!
        std::vector<std::vector<uint64_t>> pch_bs_list;
        std::vector<uint64_t>              pch_bytes_list;
        pch_bs_list.reserve(max_pchs);
        pch_bytes_list.reserve(max_pchs);

        for (uint32_t k = 0; k < max_pchs; k++) {
            // 1. Evaluate all single-header seeds in parallel
            global_vfs_pool().parallel_for(cands.size(), [&](size_t ci) {
                if (used_seed[ci]) { cand_gains[ci] = 0; return; }
                uint64_t gain = 0;
                uint64_t cb = cands[ci].cbytes;
                const uint64_t* cbs = cands[ci].bs;
                uint32_t aw = (uint32_t)cands[ci].fid >> 6;
                uint64_t am = 1ULL << ((uint32_t)cands[ci].fid & 63u);
                for (uint32_t t = 0; t < nt; t++) {
                    if (cb <= tu_saved[t]) continue;
                    const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                    if (!(tbs[aw] & am)) continue;
                    if (is_subset(cbs, tbs)) gain += (cb - tu_saved[t]);
                }
                cand_gains[ci] = gain;
            }, 8);

            int best_ci = -1;
            int best_base_p = -1;
            uint64_t best_gain = 0;
            for (size_t ci = 0; ci < cands.size(); ci++) {
                if (!used_seed[ci] && cand_gains[ci] > best_gain) {
                    best_gain = cand_gains[ci];
                    best_ci = (int)ci;
                }
            }

            // 2. Hierarchical Existing-PCH Extension: test PCH[p] U {cands[ci]} for every existing PCH p!
            if (allow_composite && !pch_bs_list.empty()) {
                const uint32_t np = (uint32_t)pch_bs_list.size();
                // Group TUs currently assigned to each existing PCH p
                std::vector<std::vector<uint32_t>> owners(np);
                for (uint32_t t = 0; t < nt; t++) {
                    int8_t pid = plan.tu_pch_id[t];
                    if (pid >= 0 && (uint32_t)pid < np) owners[(uint32_t)pid].push_back(t);
                }
                struct ExtTask { uint32_t p; size_t ci; };
                std::vector<ExtTask> tasks;
                tasks.reserve(np * 32);
                for (uint32_t p = 0; p < np; p++) {
                    if (owners[p].size() < 12 || plan.anchor_groups[p].size() >= 6) continue;
                    if (pch_bytes_list[p] >= (9ULL * 1024 * 1024)) continue; // keep well within P_SYMS/P_TYPES!
                    const uint64_t* pbs = pch_bs_list[p].data();
                    // Pick top 24 candidates that appear in >= 8 owner TUs and aren't already in pbs
                    std::vector<std::pair<uint32_t, size_t>> top_c;
                    top_c.reserve(64);
                    for (size_t ci = 0; ci < cands.size(); ci++) {
                        int32_t hf = cands[ci].fid;
                        uint32_t aw = (uint32_t)hf >> 6;
                        uint64_t am = 1ULL << ((uint32_t)hf & 63u);
                        if (pbs[aw] & am) continue;
                        uint32_t cnt = 0;
                        for (uint32_t t : owners[p]) {
                            if (tu_pre_bs[(size_t)t * W + aw] & am) cnt++;
                        }
                        if (cnt >= 8u) top_c.push_back({cnt, ci});
                    }
                    if (top_c.size() > 24) {
                        std::partial_sort(top_c.begin(), top_c.begin() + 24, top_c.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
                        top_c.resize(24);
                    }
                    for (const auto& tc : top_c) tasks.push_back({p, tc.second});
                }
                if (!tasks.empty()) {
                    std::vector<uint64_t> task_gains(tasks.size(), 0);
                    global_vfs_pool().parallel_for(tasks.size(), [&](size_t ti) {
                        uint32_t p = tasks[ti].p;
                        size_t ci  = tasks[ti].ci;
                        const uint64_t* pbs = pch_bs_list[p].data();
                        uint64_t add_b = delta_bytes(cands[ci].bs, pbs);
                        if (add_b < 65536ULL) return;
                        uint64_t ub = pch_bytes_list[p] + add_b;
                        if (ub > (10ULL * 1024 * 1024)) return;
                        uint32_t aw = (uint32_t)cands[ci].fid >> 6;
                        uint64_t am = 1ULL << ((uint32_t)cands[ci].fid & 63u);
                        const uint64_t* cbs = cands[ci].bs;
                        uint64_t g = 0;
                        uint32_t cnt = 0;
                        for (uint32_t t : owners[p]) {
                            if (ub <= tu_saved[t]) continue;
                            const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                            if (!(tbs[aw] & am)) continue;
                            if (is_subset(cbs, tbs)) {
                                g += (ub - tu_saved[t]);
                                cnt++;
                            }
                        }
                        if (cnt >= 8u) task_gains[ti] = g;
                    }, 8);
                    for (size_t ti = 0; ti < tasks.size(); ti++) {
                        if (task_gains[ti] > best_gain) {
                            best_gain   = task_gains[ti];
                            best_base_p = (int)tasks[ti].p;
                            best_ci     = (int)tasks[ti].ci;
                        }
                    }
                }
            }

            if (best_ci < 0 || best_gain < min_pch_gain) break;

            // Initialize composite PCH k (either from single seed OR from existing PCH[best_base_p] + best_ci!)
            std::vector<int32_t> comp_fids;
            uint64_t comp_bytes = 0;
            if (best_base_p >= 0) {
                comp_fids = plan.anchor_groups[(size_t)best_base_p];
                comp_fids.push_back(cands[best_ci].fid);
                memcpy(comp_bs.data(), pch_bs_list[(size_t)best_base_p].data(), sizeof(uint64_t) * W);
                uint64_t add_b = delta_bytes(cands[best_ci].bs, comp_bs.data());
                for (uint32_t w = 0; w < W; w++) comp_bs[w] |= cands[best_ci].bs[w];
                comp_bytes = pch_bytes_list[(size_t)best_base_p] + add_b;
            } else {
                comp_fids.push_back(cands[best_ci].fid);
                memcpy(comp_bs.data(), cands[best_ci].bs, sizeof(uint64_t) * W);
                comp_bytes = cands[best_ci].cbytes;
            }
            uint64_t comp_gain = best_gain;

            // Collect ALL TUs matching comp_bs with comp_bytes > tu_saved[t]
            std::vector<uint32_t> match_tus;
            match_tus.reserve(nt);
            for (uint32_t t = 0; t < nt; t++) {
                if (comp_bytes <= tu_saved[t]) continue;
                const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                bool ok = true;
                for (int32_t hf : comp_fids) {
                    if (!(tbs[(uint32_t)hf >> 6] & (1ULL << ((uint32_t)hf & 63u)))) { ok = false; break; }
                }
                if (ok && is_subset(comp_bs.data(), tbs)) match_tus.push_back(t);
            }
            // Recompute exact comp_gain across ALL matching TUs (extension may also benefit TUs outside owners[p]!)
            comp_gain = 0;
            for (uint32_t t : match_tus) comp_gain += (comp_bytes - tu_saved[t]);

            // Greedily augment with additional pure-guarded headers while strictly increasing total byte savings!
            if (allow_composite && match_tus.size() >= 8) {
                while (comp_fids.size() < 6 && comp_bytes < (9ULL * 1024 * 1024)) {
                    global_vfs_pool().parallel_for(cands.size(), [&](size_t ci) {
                        int32_t hf = cands[ci].fid;
                        uint32_t aw = (uint32_t)hf >> 6;
                        uint64_t am = 1ULL << ((uint32_t)hf & 63u);
                        if (comp_bs[aw] & am) { cand_gains[ci] = 0; return; }
                        uint64_t add_b = delta_bytes(cands[ci].bs, comp_bs.data());
                        if (add_b < 65536ULL) { cand_gains[ci] = 0; return; }
                        uint64_t ub = comp_bytes + add_b;
                        if (ub > (10ULL * 1024 * 1024)) { cand_gains[ci] = 0; return; }
                        uint64_t ug = 0;
                        uint32_t ucnt = 0;
                        const uint64_t* cbs = cands[ci].bs;
                        for (uint32_t t : match_tus) {
                            if (ub <= tu_saved[t]) continue;
                            const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                            if (!(tbs[aw] & am)) continue;
                            if (is_subset(cbs, tbs)) {
                                ug += (ub - tu_saved[t]);
                                ucnt++;
                            }
                        }
                        cand_gains[ci] = (ucnt >= 6u) ? ug : 0ULL;
                    }, 8);

                    int aug_ci = -1;
                    uint64_t aug_gain = comp_gain;
                    for (size_t ci = 0; ci < cands.size(); ci++) {
                        if (cand_gains[ci] > aug_gain) {
                            aug_gain = cand_gains[ci];
                            aug_ci = (int)ci;
                        }
                    }
                    if (aug_ci < 0 || aug_gain < comp_gain + (comp_gain >> 6) + 524288ULL) break;

                    int32_t hf = cands[aug_ci].fid;
                    uint64_t add_b = delta_bytes(cands[aug_ci].bs, comp_bs.data());
                    for (uint32_t w = 0; w < W; w++) comp_bs[w] |= cands[aug_ci].bs[w];
                    comp_bytes += add_b;
                    comp_gain = aug_gain;
                    comp_fids.push_back(hf);

                    std::vector<uint32_t> next_tus;
                    next_tus.reserve(match_tus.size());
                    uint32_t aw = (uint32_t)hf >> 6;
                    uint64_t am = 1ULL << ((uint32_t)hf & 63u);
                    const uint64_t* cbs = cands[aug_ci].bs;
                    for (uint32_t t : match_tus) {
                        const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                        if ((tbs[aw] & am) && is_subset(cbs, tbs)) next_tus.push_back(t);
                    }
                    match_tus.swap(next_tus);
                    if (match_tus.size() < 8) break;
                }
            }

            if (best_base_p < 0 && comp_fids.size() == 1) used_seed[best_ci] = true;

            if (comp_fids.size() > 1) {
                std::sort(comp_fids.begin(), comp_fids.end(), [&](int32_t a, int32_t b) {
                    double pa = direct_freq[a] ? ((double)direct_pos_sum[a] / (double)direct_freq[a]) : 1e9;
                    double pb = direct_freq[b] ? ((double)direct_pos_sum[b] / (double)direct_freq[b]) : 1e9;
                    return pa < pb;
                });
            }

            int8_t pid = (int8_t)plan.anchor_fids.size();
            plan.anchor_fids.push_back(comp_fids[0]);
            plan.anchor_groups.push_back(comp_fids);
            pch_bs_list.push_back(comp_bs);
            pch_bytes_list.push_back(comp_bytes);

            uint32_t cnt = 0;
            for (uint32_t t : match_tus) {
                if (comp_bytes <= tu_saved[t]) continue;
                tu_saved[t] = comp_bytes;
                plan.tu_pch_id[t] = pid;
                cnt++;
            }
            std::string vpath = "/__gpucc_pch_" + std::to_string((int)pid) + ".c";
            std::string vsrc;
            std::string trace_names;
            for (size_t hi = 0; hi < comp_fids.size(); hi++) {
                int32_t hf = comp_fids[hi];
                std::string apath(paths_buf.c_str() + files[hf].path_off, files[hf].path_len);
                vsrc += "#include \"" + apath + "\"\n";
                if (getenv("GPUCC_TRACE")) {
                    if (hi > 0) trace_names += " + ";
                    size_t sl = apath.rfind("/include/");
                    trace_names += (sl != std::string::npos) ? apath.substr(sl + 9) : apath;
                }
            }
            int32_t sfid = add_virtual_file(vpath, vsrc);
            plan.synth_fids.push_back(sfid);
            if (getenv("GPUCC_TRACE")) {
                fprintf(stderr, "[TRACE-PCH] PCH %2d: [%s] (%.0fKB -> +%.1fMB, %u TUs)\n",
                        (int)pid, trace_names.c_str(), comp_bytes / 1024.0, comp_gain / 1048576.0, cnt);
            }
        }
    }

    static bool scan_dir_headers_posix(const std::string& root, std::vector<std::string>& found, size_t limit) {
        std::vector<std::string> stack;
        stack.push_back(root);
        while (!stack.empty()) {
            std::string cur = std::move(stack.back());
            stack.pop_back();

#ifdef _WIN32
            WIN32_FIND_DATAA entry{};
            HANDLE h = FindFirstFileA((cur + "/*").c_str(), &entry);
            if (h == INVALID_HANDLE_VALUE) continue;
            do {
                if (entry.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
                std::string name(entry.cFileName);
                if (name == "." || name == "..") continue;
                if (entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                    stack.push_back(cur + "/" + name);
                else {
                    auto ext = fs::path(name).extension();
                    if (ext == ".h" || ext == ".def" || ext == ".inc")
                        found.push_back(cur + "/" + name);
                }
            } while (found.size() <= limit && FindNextFileA(h, &entry));
            FindClose(h);
            if (found.size() > limit) return false;
#else
            DIR* d = ::opendir(cur.c_str());
            if (!d) continue;
            struct dirent* de;
            while ((de = ::readdir(d)) != nullptr) {
                const char* nm = de->d_name;
                if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) continue;
                unsigned char dt = de->d_type;
                if (dt == DT_DIR) {
                    stack.push_back(cur + "/" + nm);
                } else if (dt == DT_REG || dt == DT_UNKNOWN || dt == DT_LNK) {
                    size_t nl = strlen(nm);
                    bool match = (nl >= 2 && nm[nl-2] == '.' && nm[nl-1] == 'h') ||
                                 (nl >= 4 && memcmp(nm + nl - 4, ".inc", 4) == 0) ||
                                 (nl >= 4 && memcmp(nm + nl - 4, ".def", 4) == 0);
                    if (match || dt == DT_UNKNOWN) {
                        std::string full = cur + "/" + nm;
                        if (dt == DT_UNKNOWN) {
                            struct GPUCC_STAT st{};
                            if (::GPUCC_STAT(full.c_str(), &st) != 0) continue;
                            if (S_ISDIR(st.st_mode)) { stack.push_back(std::move(full)); continue; }
                            if (!S_ISREG(st.st_mode) || !match) continue;
                        }
                        found.push_back(std::move(full));
                        if (found.size() > limit) { ::closedir(d); return false; }
                    }
                }
            }

            ::closedir(d);
#endif
        }
        return true;
    }

    void preload_project_headers(const std::vector<std::string>& dirs, int32_t base_inc_idx, std::queue<int32_t>& bfs) {
        size_t nd = dirs.size();
        if (nd == 0) return;
        std::vector<std::vector<std::string>> per_dir(nd);
        std::vector<bool> ok_dir(nd, false);

        global_vfs_pool().parallel_for(nd, [&](size_t idx) {
            const std::string& d = dirs[idx];
            if (daemon_cache) {
                struct GPUCC_STAT st{};
                if (::GPUCC_STAT(d.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return;
                {
                    std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                    auto it = daemon_cache->preload_dirs.find(d);
                    if (it != daemon_cache->preload_dirs.end() &&
                        it->second.mtime_sec == gpucc_mtime_sec(st) &&
                        it->second.mtime_nsec == gpucc_mtime_nsec(st)) {
                        ok_dir[idx] = !it->second.too_large;
                        if (ok_dir[idx]) per_dir[idx] = it->second.files;
                        return;
                    }
                }
                std::vector<std::string> found;
                found.reserve(64);
                bool under = scan_dir_headers_posix(d, found, 400);
                ok_dir[idx] = under;
                {
                    std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                    DaemonDirPreload dp;
                    dp.mtime_sec = gpucc_mtime_sec(st);
                    dp.mtime_nsec = gpucc_mtime_nsec(st);
                    dp.too_large = !under;
                    if (under) dp.files = found;
                    daemon_cache->preload_dirs[d] = std::move(dp);
                }
                if (under) per_dir[idx] = std::move(found);
            } else {
                std::vector<std::string> found;
                found.reserve(64);
                if (scan_dir_headers_posix(d, found, 400)) {
                    ok_dir[idx] = true;
                    per_dir[idx] = std::move(found);
                }
            }
        }, 2);

        std::vector<std::pair<std::string, int32_t>> batch;
        for (size_t idx = 0; idx < nd; idx++) {
            if (!ok_dir[idx]) continue;
            int32_t id = (base_inc_idx >= 0) ? (int32_t)(base_inc_idx + idx) : -1;
            for (auto& p : per_dir[idx]) batch.emplace_back(std::move(p), id);
        }
        if (!batch.empty()) {
            load_files_parallel(batch, false, bfs);
        }
    }

    // ============================================================
    // Phase 0A (100% Pure CPU/Disk — ZERO CUDA calls!)
    // ============================================================
    std::vector<int32_t> build_host(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0,
        bool is_c11 = false,
        MultiPchPlan* out_pch_plan = nullptr,
        uint32_t max_pchs = 0,
        DaemonVfsCache* dcache = nullptr, bool literal_only = false)
    {
        daemon_cache = dcache;
        close_inc_dir_fds();
        cur_data_off = 0;
        payloads.clear();

        char cwdbuf[4096];
        if (::getcwd(cwdbuf, sizeof(cwdbuf))) cached_cwd = cwdbuf;
        else cached_cwd.clear();

        inc_dirs.clear();
        for (auto& d : user_inc_dirs) inc_dirs.push_back(norm_path(make_abs(d)));
        if (compile_flags & CF_TARGET_WIN64)
            inc_dirs.push_back(norm_path(builtin_inc_dir + "/win64"));
        inc_dirs.push_back(norm_path(builtin_inc_dir));
        if (!nostdinc && !(compile_flags & CF_TARGET_WIN64)) {
            inc_dirs.push_back("/usr/include/x86_64-linux-gnu");
            inc_dirs.push_back("/usr/include");
        }
        inc_dir_fds.resize(inc_dirs.size(), -1);
        for (size_t k = 0; k < inc_dirs.size(); k++) {

#ifdef _WIN32
            inc_dir_fds[k] = -1;
#else
            inc_dir_fds[k] = ::open(inc_dirs[k].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
#endif

        }

        bool is_kernel = (compile_flags & CF_KERNEL_MODEL) != 0;
        for (auto& d : cli_defines) {
            if (d == "__KERNEL__" || d.rfind("__KERNEL__=", 0) == 0) is_kernel = true;
        }

        std::string pd;
        pd.reserve(4096);
        pd += "#define __STDC__ 1\n";
        pd += is_kernel ? "#define __STDC_HOSTED__ 0\n" : "#define __STDC_HOSTED__ 1\n";
        pd += (is_c11 || is_kernel) ? "#define __STDC_VERSION__ 201112L\n" : "#define __STDC_VERSION__ 199901L\n";
        pd +=
            "#define __GPUCC__ 1\n"
            "#define __x86_64__ 1\n"
            "#define __x86_64 1\n"
            "#define __amd64__ 1\n"
            "#define __amd64 1\n";
        if (compile_flags & CF_TARGET_WIN64) pd +=
            "#define _WIN32 1\n#define _WIN64 1\n#define _M_X64 100\n"
            "#define __ORDER_LITTLE_ENDIAN__ 1234\n"
            "#define __ORDER_BIG_ENDIAN__ 4321\n"
            "#define __BYTE_ORDER__ 1234\n"
            "#define __FLOAT_WORD_ORDER__ 1234\n"
            "#define __SIZEOF_POINTER__ 8\n"
            "#define __SIZEOF_LONG__ 4\n"
            "#define __SIZEOF_LONG_LONG__ 8\n"
            "#define __SIZEOF_INT__ 4\n"
            "#define __SIZEOF_SHORT__ 2\n"
            "#define __SIZEOF_FLOAT__ 4\n"
            "#define __SIZEOF_DOUBLE__ 8\n"
            "#define __SIZEOF_LONG_DOUBLE__ 8\n"
            "#define __SIZEOF_INT128__ 16\n"
            "#define __SIZEOF_SIZE_T__ 8\n"
            "#define __SIZEOF_PTRDIFF_T__ 8\n"
            "#define __SIZEOF_WCHAR_T__ 2\n"
            "#define __CHAR_BIT__ 8\n"
            "#define __SCHAR_MAX__ 127\n"
            "#define __SHRT_MAX__ 32767\n"
            "#define __INT_MAX__ 2147483647\n"
            "#define __LONG_MAX__ 2147483647L\n"
            "#define __LONG_LONG_MAX__ 9223372036854775807LL\n"
            "#define __SIZE_TYPE__ unsigned long long\n"
            "#define __PTRDIFF_TYPE__ long long\n"
            "#define __WCHAR_TYPE__ unsigned short\n"
            "#define __WINT_TYPE__ unsigned int\n"
            "#define __INTMAX_TYPE__ long long\n"
            "#define __UINTMAX_TYPE__ unsigned long long\n"
            "#define __INTPTR_TYPE__ long long\n"
            "#define __UINTPTR_TYPE__ unsigned long long\n"
            "#define __INT8_TYPE__ signed char\n"
            "#define __INT16_TYPE__ short\n"
            "#define __INT32_TYPE__ int\n"
            "#define __INT64_TYPE__ long long\n"
            "#define __UINT8_TYPE__ unsigned char\n"
            "#define __UINT16_TYPE__ unsigned short\n"
            "#define __UINT32_TYPE__ unsigned int\n"
            "#define __UINT64_TYPE__ unsigned long long\n";
        else pd +=
            "#define __LP64__ 1\n"
            "#define _LP64 1\n"
            "#define __linux__ 1\n"
            "#define __linux 1\n"
            "#define linux 1\n"
            "#define __unix__ 1\n"
            "#define __unix 1\n"
            "#define unix 1\n"
            "#define __ELF__ 1\n"
            "#define __ORDER_LITTLE_ENDIAN__ 1234\n"
            "#define __ORDER_BIG_ENDIAN__ 4321\n"
            "#define __BYTE_ORDER__ 1234\n"
            "#define __FLOAT_WORD_ORDER__ 1234\n"
            "#define __SIZEOF_POINTER__ 8\n"
            "#define __SIZEOF_LONG__ 8\n"
            "#define __SIZEOF_LONG_LONG__ 8\n"
            "#define __SIZEOF_INT__ 4\n"
            "#define __SIZEOF_SHORT__ 2\n"
            "#define __SIZEOF_FLOAT__ 4\n"
            "#define __SIZEOF_DOUBLE__ 8\n"
            "#define __SIZEOF_LONG_DOUBLE__ 16\n"
            "#define __SIZEOF_INT128__ 16\n"
            "#define __SIZEOF_SIZE_T__ 8\n"
            "#define __SIZEOF_PTRDIFF_T__ 8\n"
            "#define __SIZEOF_WCHAR_T__ 4\n"
            "#define __CHAR_BIT__ 8\n"
            "#define __SCHAR_MAX__ 127\n"
            "#define __SHRT_MAX__ 32767\n"
            "#define __INT_MAX__ 2147483647\n"
            "#define __LONG_MAX__ 9223372036854775807L\n"
            "#define __LONG_LONG_MAX__ 9223372036854775807LL\n"
            "#define __SIZE_TYPE__ unsigned long\n"
            "#define __PTRDIFF_TYPE__ long\n"
            "#define __WCHAR_TYPE__ int\n"
            "#define __WINT_TYPE__ unsigned int\n"
            "#define __INTMAX_TYPE__ long\n"
            "#define __UINTMAX_TYPE__ unsigned long\n"
            "#define __INTPTR_TYPE__ long\n"
            "#define __UINTPTR_TYPE__ unsigned long\n"
            "#define __INT8_TYPE__ signed char\n"
            "#define __INT16_TYPE__ short\n"
            "#define __INT32_TYPE__ int\n"
            "#define __INT64_TYPE__ long\n"
            "#define __UINT8_TYPE__ unsigned char\n"
            "#define __UINT16_TYPE__ unsigned short\n"
            "#define __UINT32_TYPE__ unsigned int\n"
            "#define __UINT64_TYPE__ unsigned long\n";
        pd +=
            "#define __DATE__ \"Dec 26 2026\"\n"
            "#define __TIME__ \"00:00:00\"\n"
            "#define _Pragma(x)\n"
            "#define static_assert _Static_assert\n";
        if (compile_flags & CF_UNSIGNED_CHAR) {
            pd += "#define __CHAR_UNSIGNED__ 1\n";
        }
        if (is_kernel) {
            pd += "#define __GNUC__ 13\n"
                  "#define __GNUC_MINOR__ 3\n"
                  "#define __GNUC_PATCHLEVEL__ 0\n"
                  "#define __GNUC_STDC_INLINE__ 1\n"
                  "#define __GCC_ASM_FLAG_OUTPUTS__ 1\n"
                  "#define __NO_INLINE__ 1\n";
        }
        for (auto& def : cli_defines) {
            auto eq = def.find('=');
            pd += "#define ";
            if (eq == std::string::npos) {
                pd += def; pd += " 1\n";
            } else {
                pd.append(def.data(), eq); pd.push_back(' ');
                pd.append(def.data() + eq + 1, def.size() - eq - 1); pd.push_back('\n');
            }
        }
        // The device indexes one slot per line, including built-in definitions.
        if (std::count(pd.begin(), pd.end(), '\n') > GPUCC_MAX_PREDEFS) {
            fprintf(stderr, "gpucc: too many predefined macro lines (limit %u including built-ins)\n",
                    GPUCC_MAX_PREDEFS);
            return {};
        }
        predefs = std::move(pd);

        paths_buf.reserve(tu_paths.size() >= 256 ? (1024 * 1024) : (128 * 1024));
        files.reserve(tu_paths.size() + 512);
        payloads.reserve(tu_paths.size() + 512);
        path_to_id.reserve(tu_paths.size() * 2 + 1024);
        missing_paths.reserve(1024);
        angle_inc_cache.reserve(1024);

        std::queue<int32_t> bfs;
        std::vector<std::pair<std::string, int32_t>> tu_batch;
        tu_batch.reserve(tu_paths.size());
        for (auto& p : tu_paths) tu_batch.emplace_back(make_abs(p), -1);
        std::vector<int32_t> tu_file_ids = load_files_parallel(tu_batch, true, bfs);
        for (size_t i = 0; i < tu_file_ids.size(); i++) {
            if (tu_file_ids[i] < 0) {
                fprintf(stderr, "gpucc: cannot open input file: %s\n", tu_paths[i].c_str());
                return {};
            }
        }

        built_force_fids.clear();
        for (auto& fi : force_includes) {
            int32_t fid = load_file(make_abs(fi), -1, bfs);
            if (fid < 0) {
                for (int k = 0; k < (int)inc_dirs.size(); k++) {
                    fid = load_file(inc_dirs[k] + "/" + fi, k, bfs);
                    if (fid >= 0) break;
                }
            }
            if (fid >= 0) built_force_fids.push_back(fid);
        }

        if (literal_only && (needs_preload || predefs.find("__has_include")!=std::string::npos))
            literal_only=false;
        if (!literal_only) {
            std::vector<std::string> preload_list(inc_dirs.begin(),inc_dirs.begin()+user_inc_dirs.size()+1);
            preload_project_headers(preload_list, 0, bfs);
        }

        while (!bfs.empty()) {
            std::vector<int32_t> level;
            level.reserve(bfs.size());
            while (!bfs.empty()) {
                level.push_back(bfs.front());
                bfs.pop();
            }
            process_bfs_level(level, bfs);
            // A nested header may require the original include directory IDs.
            // Restart before building a PCH or publishing any upload.
            if (literal_only && needs_preload) return {};
        }
        if (getenv("GPUCC_TRACE"))
            fprintf(stderr,"[TRACE-VFS] headers=%s files=%zu bytes=%u\n",
                    literal_only?"literal":"preload",files.size(),cur_data_off);

        close_inc_dir_fds();

        if (out_pch_plan && max_pchs > 0) {
            plan_multi_pch(tu_file_ids, built_force_fids, max_pchs, *out_pch_plan);
        }

        // Build open-addressing hash table
        uint32_t cap = 64;
        while (cap < files.size() * 4) cap <<= 1;
        built_hash_cap = cap;
        built_htab.assign(cap, VfsLookupSlot{0, 0, 0, -1});
        for (uint32_t i = 0; i < files.size(); i++) {
            uint64_t h = files[i].path_hash;
            uint32_t slot = (uint32_t)(h & (cap - 1));
            while (built_htab[slot].file_id != -1) slot = (slot + 1) & (cap - 1);
            built_htab[slot].key_hash = h;
            built_htab[slot].key_off  = files[i].path_off;
            built_htab[slot].key_len  = files[i].path_len;
            built_htab[slot].file_id  = (int32_t)i;
        }

        built_inc_off.resize(inc_dirs.size());
        built_inc_len.resize(inc_dirs.size());
        for (size_t i = 0; i < inc_dirs.size(); i++) {
            built_inc_off[i] = (uint32_t)paths_buf.size();
            built_inc_len[i] = (uint32_t)inc_dirs[i].size();
            paths_buf.append(inc_dirs[i]);
            paths_buf.push_back('\0');
        }

        // Parallel zero-page-fault assembly into ONE contiguous upload buffer!
        auto al64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
        raw_data_size = cur_data_off;
        size_t pos = al64((size_t)raw_data_size + 16);
        off_paths   = pos; pos += al64(paths_buf.size() + 16);
        off_files   = pos; pos += al64(sizeof(VfsFileEntry) * files.size());
        off_hash    = pos; pos += al64(sizeof(VfsLookupSlot) * cap);
        off_inc_off = pos; pos += al64(sizeof(uint32_t) * inc_dirs.size());
        off_inc_len = pos; pos += al64(sizeof(uint32_t) * inc_dirs.size());
        off_predefs = pos; pos += al64(predefs.size() + 16);

        char* up = daemon_cache ? daemon_cache->ensure_pinned_upload(pos) : nullptr;
        if (up) {
            upload_ptr = up;
        } else {
            local_upload_buf.alloc_uninit(pos);
            upload_ptr = local_upload_buf.data();
        }
        upload_total_bytes = pos;

        // Parallel memcpy of all file bytes into contiguous upload slab (45MB in ~1ms!)
        size_t nf = files.size();
        global_vfs_pool().parallel_for(nf, [&](size_t i) {
            const auto& pl = payloads[i];
            const char* src = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            if (src && pl.len > 0) {
                memcpy(upload_ptr + files[i].data_off, src, pl.len);
            }
        }, 16);
        memset(upload_ptr + raw_data_size, 0, off_paths - raw_data_size);
        memcpy(upload_ptr + off_paths,   paths_buf.data(),     paths_buf.size());
        memset(upload_ptr + off_paths + paths_buf.size(), 0, 16);
        memcpy(upload_ptr + off_files,   files.data(),         sizeof(VfsFileEntry) * files.size());
        memcpy(upload_ptr + off_hash,    built_htab.data(),    sizeof(VfsLookupSlot) * cap);
        memcpy(upload_ptr + off_inc_off, built_inc_off.data(), sizeof(uint32_t) * inc_dirs.size());
        memcpy(upload_ptr + off_inc_len, built_inc_len.data(), sizeof(uint32_t) * inc_dirs.size());
        memcpy(upload_ptr + off_predefs, predefs.data(),       predefs.size());
        memset(upload_ptr + off_predefs + predefs.size(), 0, 16);

        return tu_file_ids;
    }

    // ============================================================
    // Phase 0B: Single-Slab Bulk H2D Upload (1 cudaMalloc + 1 cudaMemcpy!)
    // ============================================================
    // Compare only populated regions. Alignment gaps in the packed slab are
    // unspecified. Matching dimensions imply identical region offsets.
    bool same_upload(const GpuVfs& old, const RawByteVec& bytes) const {
        if (!old.d_data || !bytes.data() || bytes.size()!=upload_total_bytes ||
            old.data_size!=raw_data_size || old.paths_size!=paths_buf.size() ||
            old.num_files!=files.size() || old.hash_cap!=built_hash_cap ||
            old.num_inc_dirs!=inc_dirs.size() || old.predefs_len!=predefs.size() ||
            old.num_force_inc!=built_force_fids.size()) return false;
        for (uint32_t i=0;i<old.num_force_inc;++i)
            if (old.force_inc_fids[i]!=built_force_fids[i]) return false;
        auto same=[&](size_t offset, size_t length) {
            return memcmp(bytes.data()+offset,upload_ptr+offset,length)==0;
        };
        if (!same(0,raw_data_size) || !same(off_paths,paths_buf.size()) ||
            !same(off_inc_off,inc_dirs.size()*sizeof(uint32_t)) ||
            !same(off_inc_len,inc_dirs.size()*sizeof(uint32_t)) ||
            !same(off_predefs,predefs.size())) return false;
        // The ABI inserts padding before guard_hash and after file_id.
        // The lookup table is built solely from the ordered file entries.
        for (size_t i=0;i<files.size();++i) {
            const size_t pos=off_files+i*sizeof(VfsFileEntry);
            constexpr auto guard=offsetof(VfsFileEntry,guard_hash);
            if (!same(pos,offsetof(VfsFileEntry,include_dir_id)+sizeof(int32_t)) ||
                !same(pos+guard,sizeof(VfsFileEntry)-guard)) return false;
        }
        return true;
    }

    void upload_to_gpu(GpuVfs& out_vfs, PersistentVfsSlab* slab = nullptr) {
        memset(&out_vfs, 0, sizeof(out_vfs));
        out_vfs.data_size    = raw_data_size;
        out_vfs.paths_size   = (uint32_t)paths_buf.size();
        out_vfs.num_files    = (uint32_t)files.size();
        out_vfs.hash_cap     = built_hash_cap;
        out_vfs.num_inc_dirs = (uint32_t)inc_dirs.size();
        out_vfs.predefs_len  = (uint32_t)predefs.size();

        char* d_slab = nullptr;
        if (slab) {
            d_slab = slab->ensure(upload_total_bytes);
        } else {
            CUDA_CHECK(cudaMalloc(&d_slab, upload_total_bytes));
        }
        CUDA_CHECK(cudaMemcpy(d_slab, upload_ptr, upload_total_bytes, cudaMemcpyHostToDevice));

        out_vfs.d_data    = d_slab;
        out_vfs.d_paths   = d_slab + off_paths;
        out_vfs.d_files   = (VfsFileEntry*)(d_slab + off_files);
        out_vfs.d_hash    = (VfsLookupSlot*)(d_slab + off_hash);
        out_vfs.d_inc_off = (uint32_t*)(d_slab + off_inc_off);
        out_vfs.d_inc_len = (uint32_t*)(d_slab + off_inc_len);
        out_vfs.d_predefs = d_slab + off_predefs;
        out_vfs.d_keys    = out_vfs.d_paths;
        out_vfs.num_force_inc = (uint32_t)(built_force_fids.size() < 8 ? built_force_fids.size() : 8);
        for (uint32_t k = 0; k < out_vfs.num_force_inc; k++) out_vfs.force_inc_fids[k] = built_force_fids[k];
    }

    std::vector<int32_t> build_and_upload(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        GpuVfs& out_vfs,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0,
        bool is_c11 = false,
        MultiPchPlan* out_pch_plan = nullptr,
        uint32_t max_pchs = 0)
    {
        auto fids = build_host(tu_paths, user_inc_dirs, builtin_inc_dir, cli_defines,
                               force_includes, nostdinc, compile_flags, is_c11,
                               out_pch_plan, max_pchs, nullptr);
        if (fids.empty() && !tu_paths.empty()) exit(1);
        upload_to_gpu(out_vfs, nullptr);
        return fids;
    }

    static void free_gpu(GpuVfs& v) {
        if (v.d_data) cudaFree(v.d_data);
        memset(&v, 0, sizeof(v));
    }

    // Fast parallel CPU-tail weight estimation for multi-wave Tail-Wave Scheduling (<1ms over 1,648 TUs!)
    // Heaviest / top-level-asm / inline-asm TUs get high weight (scheduled into Waves 0..W-2, hidden behind GPU),
    // while smallest pure-GPU TUs get lowest weight (scheduled into the final wave for minimal unhidden tail!).
    void compute_tu_tail_weights(const std::vector<int32_t>& tu_fids, std::vector<uint64_t>& out_w) const {
        const size_t n = tu_fids.size();
        out_w.assign(n, 0);
        global_vfs_pool().parallel_for(n, [&](size_t i) {
            int32_t fid = tu_fids[i];
            if (fid < 0 || (size_t)fid >= payloads.size()) return;
            const auto& pl = payloads[(size_t)fid];
            const char* ptr = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            size_t len = pl.len;
            uint64_t w = (uint64_t)len;
            if (ptr && len > 0) {
                auto has = [&](const char* needle, size_t nlen) -> bool {
                    return std::string_view(ptr, len).find(std::string_view(needle, nlen)) != std::string_view::npos;
                };
                if (has("STATIC_CALL", 11) || has("PCI_FIXUP", 9) || has("console_initcall", 16) ||
                    has("SYSCALL_DEFINE", 14) || has("asm(\"", 5) || has("asm (\"", 6) ||
                    has("__asm__(\"", 9) || has("__asm__ (\"", 10) || has("__asm(\"", 7)) {
                    w += 100000000ULL;
                } else if (has("asm", 3) || has("BUG", 3) || has("WARN", 4) ||
                           has("static_branch", 13) || has("static_key", 10) || has("cpu_has", 7) ||
                           has("ALTERNATIVE", 11) || has("set_bit", 7) || has("clear_bit", 9) ||
                           has("change_bit", 10) || has("test_and_", 9) || has("cmpxchg", 7) ||
                           has("xchg", 4) || has("atomic_", 7) || has("spin_", 5) ||
                           has("local_irq", 9) || has("get_user", 8) || has("put_user", 8) ||
                           has("copy_from_user", 14) || has("copy_to_user", 12) ||
                           has("per_cpu", 7) || has("this_cpu", 8) ||
                           has("rdmsr", 5) || has("wrmsr", 5) || has("cpuid", 5) || has("rdtsc", 5) ||
                           has("barrier(", 8) || has("smp_mb", 6) || has("inb(", 4) || has("outb(", 5) ||
                           has("inw(", 4) || has("outw(", 5) || has("inl(", 4) || has("outl(", 5)) {
                    w += 10000000ULL;
                }
            }
            out_w[i] = w;
        }, 32);
    }

    // Collect 100%-sound tracked file/dir metadata AND compute 128-bit PCH content+mtime signature!
    bool collect_tracking_and_pch_sig(
        const std::string& env_key,
        const MultiPchPlan& plan,
        std::vector<VfsTrackedFile>& out_files,
        std::vector<VfsTrackedDir>& out_dirs,
        uint64_t& out_pch_sig_lo,
        uint64_t& out_pch_sig_hi)
    {
        out_files.clear();
        out_dirs.clear();
        out_pch_sig_lo = 0;
        out_pch_sig_hi = 0;

        std::unordered_set<std::string> dir_set;
        dir_set.reserve(inc_dirs.size() + 256);
        for (const auto& d : inc_dirs) dir_set.insert(d);
        for (size_t s = 0; s < DIR_SHARDS; s++) {
            for (const auto& kv : dir_stat_shards[s].map) dir_set.insert(kv.first);
        }

        const size_t nf = files.size();
        out_files.reserve(nf);
        for (size_t i = 0; i < nf; i++) {
            const auto& pl = payloads[i];
            if (!pl.virt_bytes.empty()) continue; // synthetic virtual file (e.g. /__gpucc_pch_0.c)
            if (!pl.cached) return false;         // only snapshot when backed by DaemonCachedFile stats
            VfsTrackedFile tf;
            tf.path.assign(paths_buf.data() + files[i].path_off, files[i].path_len);
            tf.st_dev     = pl.cached->st_dev;
            tf.st_ino     = pl.cached->st_ino;
            tf.st_size    = pl.cached->st_size;
            tf.mtime_sec  = pl.cached->mtime_sec;
            tf.mtime_nsec = pl.cached->mtime_nsec;
            dir_set.insert(dirname_of(tf.path));
            out_files.push_back(std::move(tf));
        }

        out_dirs.reserve(dir_set.size());
        for (const auto& d : dir_set) {
            DirStatInfo dsi = get_dir_stat(d);
            out_dirs.push_back({d, dsi.exists, dsi.mtime_sec, dsi.mtime_nsec});
        }
        std::sort(out_dirs.begin(), out_dirs.end(), [](const VfsTrackedDir& a, const VfsTrackedDir& b) {
            return a.path < b.path;
        });

        // Compute 128-bit PCH signature over (env_key, inc_dirs stats, and each PCH's transitive header closure!)
        uint64_t h1 = 14695981039346656037ULL;
        uint64_t h2 = 0x9e3779b97f4a7c15ULL;
        auto mix_bytes = [&](const void* p, size_t n) {
            const uint8_t* b = (const uint8_t*)p;
            for (size_t i = 0; i < n; i++) {
                h1 ^= b[i]; h1 *= 1099511628211ULL;
                h2 = (h2 ^ ((uint64_t)b[i] + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2))) * 0xbf58476d1ce4e5b9ULL;
            }
        };
        auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
        auto mix_str = [&](const std::string& s) { mix_u64((uint64_t)s.size()); mix_bytes(s.data(), s.size()); };

        mix_str(env_key);
        mix_str(predefs);
        // Include inc_dirs directory mtimes so adding a shadowing header invalidates PCH too!
        mix_u64((uint64_t)inc_dirs.size());
        for (const auto& d : inc_dirs) {
            DirStatInfo dsi = get_dir_stat(d);
            mix_str(d);
            mix_u64(dsi.exists ? 1ULL : 0ULL);
            mix_u64((uint64_t)dsi.mtime_sec);
            mix_u64((uint64_t)dsi.mtime_nsec);
        }

        const uint32_t K = (uint32_t)plan.anchor_fids.size();
        mix_u64(K);
        std::vector<uint8_t> vis(nf, 0);
        std::vector<int32_t> stk;
        std::vector<int32_t> closure;
        for (uint32_t k = 0; k < K; k++) {
            std::fill(vis.begin(), vis.end(), 0);
            stk.clear();
            closure.clear();
            for (int32_t ff : built_force_fids) stk.push_back(ff);
            if (k < plan.anchor_groups.size() && !plan.anchor_groups[k].empty()) {
                mix_u64((uint64_t)plan.anchor_groups[k].size());
                for (int32_t af : plan.anchor_groups[k]) {
                    stk.push_back(af);
                    std::string ap(paths_buf.data() + files[af].path_off, files[af].path_len);
                    mix_str(ap);
                }
            } else {
                stk.push_back(plan.anchor_fids[k]);
                std::string ap(paths_buf.data() + files[plan.anchor_fids[k]].path_off, files[plan.anchor_fids[k]].path_len);
                mix_str(ap);
            }
            while (!stk.empty()) {
                int32_t u = stk.back(); stk.pop_back();
                if (u < 0 || (size_t)u >= nf || vis[u]) continue;
                vis[u] = 1;
                closure.push_back(u);
                for (int32_t v : file_direct_incs[u]) {
                    if (v >= 0 && (size_t)v < nf && !vis[v]) stk.push_back(v);
                }
            }
            // Sort closure by path for 100% determinism across different .c file subsets!
            std::sort(closure.begin(), closure.end(), [&](int32_t a, int32_t b) {
                std::string_view sa(paths_buf.data() + files[a].path_off, files[a].path_len);
                std::string_view sb(paths_buf.data() + files[b].path_off, files[b].path_len);
                return sa < sb;
            });
            mix_u64((uint64_t)closure.size());
            for (int32_t fid : closure) {
                std::string fp(paths_buf.data() + files[fid].path_off, files[fid].path_len);
                mix_str(fp);
                if (payloads[fid].cached) {
                    const auto& cf = *payloads[fid].cached;
                    mix_u64((uint64_t)cf.st_dev);
                    mix_u64((uint64_t)cf.st_ino);
                    mix_u64((uint64_t)cf.st_size);
                    mix_u64((uint64_t)cf.mtime_sec);
                    mix_u64((uint64_t)cf.mtime_nsec);
                } else {
                    mix_u64(files[fid].data_len);
                }
            }
        }
        out_pch_sig_lo = h1;
        out_pch_sig_hi = h2;
        return true;
    }
};
