#include "device_choice.hpp"
#include "gpu_p2p.hpp"
#include "compiler_api.hpp"
#include "ptx_api.hpp"
#include "cpp_api.hpp"
#include "host_vfs.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <mutex>
#include <fcntl.h>

#ifdef _WIN32

#else
#include <unistd.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>

#endif
#include <errno.h>

static std::string resolve_builtin_inc() {
    if (const char* env_inc = getenv("GPUCC_INCLUDE_DIR")) {
        if (env_inc[0] && std::filesystem::is_directory(env_inc)) return env_inc;
    }
    char exe[4096];

#ifdef _WIN32
    DWORD n = GetModuleFileNameA(nullptr, exe, sizeof(exe));
    if (n == sizeof(exe)) n = 0;
#else
    ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);

#endif
    if (n > 0) {
        exe[n] = '\0';
        std::filesystem::path dir = std::filesystem::path(exe).parent_path();
        std::error_code ec;
        // Multi-config generators put the executable one level below the build root.
        for (const auto& base : {dir, dir.parent_path()}) {
            auto staged = base / "gpucc-include";
            if (std::filesystem::is_regular_file(staged / "stddef.h", ec))
                return staged.string();
        }
        if (std::filesystem::is_directory(dir / ".." / "include", ec)) {
            return std::filesystem::weakly_canonical(dir / ".." / "include", ec).string();
        }
        if (std::filesystem::is_directory(dir / "include", ec)) {
            return (dir / "include").string();
        }
    }
    return "include";
}

struct CliOpts {
    std::vector<std::string> inputs;
    std::vector<std::string> link_inputs;
    std::vector<std::string> link_flags;
    std::vector<std::string> inc_dirs;
    std::vector<std::string> defines;
    std::vector<std::string> force_includes;
    std::string out_file;
    std::string out_dir;
    std::string emit_archive;
    std::string builtin_inc = resolve_builtin_inc();
    GpuArchMode arch = ARCH_D_IR_PIPELINE;
    uint32_t batch_size = 96;
    int ptx_sm = 0;
    bool emit_host = false, device_only = false;
    PtxEntries entries{};
    std::vector<PtxEntries> unit_entries;
    bool cpp = false;
    bool host_cpp = false;
    bool msvc_free_functions = false;
    std::string cpp_std = "c++20";
    bool profile = false;
    bool compile_only = false;
    bool nostdinc = false;
    bool is_c11 = false;
    bool show_help = false;
    uint32_t compile_flags = CF_NONE;
};

static inline std::string fast_stem(const std::string& p) {
    size_t slash = p.find_last_of("/\\");
    size_t start = (slash == std::string::npos) ? 0 : (slash + 1);
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && dot > start) {
        return p.substr(start, dot - start);
    }
    return p.substr(start);
}

#ifdef _WIN32
static constexpr const char* object_suffix = ".obj";
#else
static constexpr const char* object_suffix = ".o";
#endif

static inline void make_obj_names(
    const std::string& src, const std::string& out_dir,
    uint32_t idx, bool has_dup_stem,
    std::string& out_full, std::string& out_rel)
{
    std::string stem = fast_stem(src);
    if (has_dup_stem) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%04u_", idx);
        out_rel = std::string(buf) + stem + object_suffix;
    } else {
        out_rel = stem + object_suffix;
    }
    if (!out_dir.empty()) {
        out_full.reserve(out_dir.size() + 1 + out_rel.size());
        out_full = out_dir;
        if (out_full.back() != '/') out_full.push_back('/');
        out_full.append(out_rel);
    } else {
        size_t slash = src.find_last_of('/');
        size_t dot = src.find_last_of('.');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
            out_full = src.substr(0, dot) + object_suffix;
        } else {
            out_full = src + object_suffix;
        }
    }
}

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: gpucc [options] file1.c [file2.c ...] [@filelist.txt]\n"
        "\n"
        "Common options:\n"
        "  --cxx-backend=host     Use installed C++ toolchain and vendor STL (-std=c++17/20/23)\n"
        "  --msvc-free-functions  Decorate supported external GPU C++ free functions for Win64\n"
        "  .cpp, .cc, .cxx        Experimental C++ subset, one translation unit (Arch D)\n"
        "  --emit-host            Emit C++17 Driver API wrappers with embedded PTX (.launch.hpp)\n"
        "  --device-helper=NAME   Inline a selected device function in named kernels\n"
        "  --device-entry=NAME    Extract a kernel from .cu, .cuh, .hip.h or .hip.cpp (repeatable)\n"
        "  --external-math        Use external GPU math functions for device code\n"
        "  --fp-literals=nvcc     with --fp-strict, round decimal float via double\n"
        "  --fp-strict            PTX round-to-nearest, no contraction or approximate math\n"
        "  --fp-contract=fast     Allow PTX fused multiply-accumulate for += products\n"
        "  --device-only          Emit PTX from device definitions, skipping host code\n"
        "  --ptx, -ptx            Emit device PTX for one .cu file (automatic for .cu)\n"
        "  -arch=sm_86|sm_120     Select PTX target (default sm_86)\n"
        "  -o <file>              Output executable (or object file with -c)\n"

#ifdef _WIN32
        "  --target=win64         Microsoft x64 ABI and AMD64 COFF (default)\n"
        "  -c                     Compile to .obj without linking\n"
        "  --outdir <dir>         Write object files into <dir>\n"
#else
        "  -c                     Compile to .o object file(s) without linking\n"
        "  --outdir <dir>         Write compiled .o files into <dir>\n"
        "  --emit-archive <a.a>   Write compiled objects directly to a GNU ar archive\n"

#endif
        "  -I<dir>, -isystem <d>  Add header search path\n"
        "  -D<name[=val]>         Define preprocessor macro\n"
        "  -include <header>      Force-include header before compilation\n"

#ifdef _WIN32
        "  --no-daemon            Compile directly (ignore GPUCC_DAEMON)\n"
        "  --daemon               Run persistent GPU compiler daemon (Named Pipe)\n"
        "  --client               Compile via resident daemon (or set GPUCC_DAEMON=1)\n"
        "  --daemon-stop          Stop running daemon\n"
        "  --daemon-sock <name>   Custom Named Pipe name for daemon\n"
#else
        "  -l<lib>, -L<dir>       Pass library / search path to linker\n"

#endif
        "  --profile              Print per-stage GPU pipeline timings\n"
        "  --next                 Start another GPU object/PTX job in this process\n"
        "  --next-unit            Separate CUDA inputs with different entry lists in one --outdir batch\n"
        "  --per-unit-math        Reset CUDA math options at each --next-unit (place before first separator)\n"
        "  --multi-gpu, --sli     Distribute multi-file / --next jobs across all compatible GPUs (heterogeneous SLI)\n"
        "  --full-cores           Unlock full software CUDA warp/lane density (up to 32 lanes/warp, 2/3 VRAM pool)\n"
        "  --p2p-info             Print heterogeneous GPU SLI topology and CUDA P2P matrix\n"
        "  --p2p-test             Run live cross-GPU P2P / pinned-staged SLI transfer & kernel verification\n"
        "  -h, --help             Show this help message\n"
        "\n"

#ifdef _WIN32
        "  --arch=D               Windows IR backend\n"
#else
        "Advanced & daemon options:\n"
        "  --arch=A|B|C|D         Select GPU backend architecture (default: D)\n"
        "  --batch-size <N>       Max translation units per GPU wave (default: 96)\n"
        "  --daemon               Run persistent GPU compiler daemon\n"
        "  --client               Compile via resident daemon (or set GPUCC_DAEMON=1)\n"
        "  --daemon-stop          Stop running daemon\n"
        "  --daemon-sock <path>   Custom Unix socket path for daemon\n"

#endif
    );
}

static bool has_suffix(const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static bool parse_cli_opts(int argc, char** argv, CliOpts& opt) {
    bool perUnitMath=false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
#ifdef _WIN32
        if (a == "--target=win64" || a == "--no-daemon") continue;
        if (a.rfind("--target=", 0) == 0) return false;
        if (!a.empty() && a[0] != '-') std::replace(a.begin(), a.end(), '\\', '/');
#endif
#ifdef _WIN32
        if (a=="--msvc-free-functions") { opt.msvc_free_functions=true; continue; }
#endif
        if (a.rfind("--cxx-backend=",0)==0) {
            if (a!="--cxx-backend=host" && a!="--cxx-backend=gpu") return false;
            opt.host_cpp=a=="--cxx-backend=host";
            continue;
        }
        if (a.rfind("-std=c++",0)==0) {
            opt.cpp_std=a.substr(5);
            continue;
        }
        if (a=="--fp-literals=nvcc") { opt.entries.nvccLiterals=true; continue; }
        if (a=="--fp-strict") { opt.entries.strict=true; continue; }
        if (a=="--fp-contract=fast") { opt.entries.contract=true; continue; }
        if (a=="--external-math") { opt.entries.externalMath=true; continue; }
        if (a=="--per-unit-math") {
            if (!opt.unit_entries.empty()) {
                fprintf(stderr,"gpucc: --per-unit-math must precede the first --next-unit\n");
                return false;
            }
            perUnitMath=true;
            continue;
        }
        if (a=="--next-unit") {
            if (!opt.device_only || opt.inputs.size()!=opt.unit_entries.size()+1) {
                fprintf(stderr,"gpucc: --next-unit requires one device input per unit\n");
                return false;
            }
            opt.unit_entries.push_back(opt.entries);
            if (perUnitMath) opt.entries={};
            else opt.entries.count=opt.entries.helperMask=0;
            opt.device_only=false;
            continue;
        }
        if (a.rfind("--device-entry=",0)==0 || a.rfind("--device-helper=",0)==0) {
            bool helper=a.rfind("--device-helper=",0)==0;
            std::string id=a.substr(helper?16:15);
            if (id.empty() || id.size()>=sizeof(opt.entries.names[0]) || opt.entries.count>=PtxEntries::Capacity ||
                id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")!=std::string::npos) {
                fprintf(stderr,"gpucc: invalid device entry name or too many entries\n");
                return false;
            }
            for (unsigned j=0;j<opt.entries.count;++j)
                if (id==opt.entries.names[j]) { fprintf(stderr,"gpucc: duplicate device entry\n"); return false; }
            if (helper) opt.entries.helperMask |= 1ull<<opt.entries.count;
            memcpy(opt.entries.names[opt.entries.count++],id.c_str(),id.size()+1);
            opt.device_only=true;
            if (!opt.ptx_sm) opt.ptx_sm=86;
            continue;
        }
        if (a == "--ptx" || a == "-ptx" || a == "--emit-host" || a == "--device-only") {
            if (a == "--device-only") opt.device_only = true;
            if (a == "--emit-host") opt.emit_host = true;
            if (!opt.ptx_sm) opt.ptx_sm = 86;
            continue;
        }
        if (a == "-arch" || a == "--gpu-architecture") {
            if (i+1 == argc) return false;
            a += "=";
            a += argv[++i];
        }
        if (a.rfind("-arch=", 0) == 0 || a.rfind("--gpu-architecture=", 0) == 0 ||
            a.rfind("--arch=sm_", 0) == 0) {
            const auto target = a.substr(a.find('=') + 1);
            if (target != "sm_86" && target != "sm_120") {
                fprintf(stderr, "gpucc: unsupported PTX architecture %s\n", target.c_str());
                return false;
            }
            opt.ptx_sm = target == "sm_86" ? 86 : 120;
            continue;
        }
        if (a == "-h" || a == "--help") { opt.show_help = true; return false; }
        if (a == "--client" || a == "--daemon" || a == "--daemon-stop" ||
            a == "--multi-gpu" || a == "--sli" || a == "--full-cores") continue;
        if (a == "--daemon-sock" && i + 1 < argc) { i++; continue; }
        if (a == "-c") { opt.compile_only = true; }
        else if (a == "-nostdinc") { opt.nostdinc = true; }
        else if (a == "-o" && i + 1 < argc) { opt.out_file = argv[++i]; }
        else if (a == "--outdir" && i + 1 < argc) { opt.out_dir = argv[++i]; }
        else if (a == "--emit-archive" && i + 1 < argc) { opt.emit_archive = argv[++i]; }
        else if (a == "--batch-size" && i + 1 < argc) { opt.batch_size = (uint32_t)atoi(argv[++i]); if (opt.batch_size < 1) opt.batch_size = 1; }
        else if (a == "--profile") { opt.profile = true; }
        else if (a == "--arch=A" || a == "--arch=a") { opt.arch = ARCH_A_TU_THREAD; }
        else if (a == "--arch=B" || a == "--arch=b") { opt.arch = ARCH_B_TU_WARP; }
        else if (a == "--arch=C" || a == "--arch=c") { opt.arch = ARCH_C_FUNC_DIRECT; }
        else if (a == "--arch=D" || a == "--arch=d") { opt.arch = ARCH_D_IR_PIPELINE; }
        else if (a == "-I" && i + 1 < argc) { opt.inc_dirs.push_back(argv[++i]); }
        else if (a.rfind("-I", 0) == 0) { opt.inc_dirs.push_back(a.substr(2)); }
        else if (a == "-isystem" && i + 1 < argc) { opt.inc_dirs.push_back(argv[++i]); }
        else if (a == "-D" && i + 1 < argc) { opt.defines.push_back(argv[++i]); }
        else if (a.rfind("-D", 0) == 0) { opt.defines.push_back(a.substr(2)); }
        else if ((a == "-include" || a == "-imacros") && i + 1 < argc) { opt.force_includes.push_back(argv[++i]); }
        else if (a == "-mcmodel=kernel" || a == "-fno-PIE" || a == "-fno-pie") { opt.compile_flags |= CF_KERNEL_MODEL; }
        else if (a == "-mno-sse" || a == "-mno-sse2") { opt.compile_flags |= CF_NO_SSE; }
        else if (a == "-funsigned-char") { opt.compile_flags |= CF_UNSIGNED_CHAR; }
        else if (a == "-fsigned-char") { opt.compile_flags &= ~CF_UNSIGNED_CHAR; }
        else if (a == "-std=gnu11" || a == "-std=c11" || a == "-std=gnu17" || a == "-std=c17") { opt.is_c11 = true; }
        else if ((a == "-l" || a == "-L") && i + 1 < argc) { opt.link_flags.push_back(a + argv[++i]); }
        else if (a.rfind("-l", 0) == 0 || a.rfind("-L", 0) == 0 || a.rfind("-Wl,", 0) == 0 ||
                 a == "-pthread" || a == "-static" || a == "-shared" || a == "-rdynamic") {
            opt.link_flags.push_back(a);
        }
        else if ((a == "-MF" || a == "-MT" || a == "-MQ" || a == "-x") && i + 1 < argc) { i++; }
        else if (a.size() > 1 && a[0] == '@') {
            std::ifstream ifs(a.substr(1));
            std::string line;
            while (std::getline(ifs, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) opt.inputs.push_back(line);
            }
        } else if (a[0] == '-') {
            // Accept standard GCC/Clang flags cleanly
        } else if (has_suffix(a, ".obj") || has_suffix(a, ".lib") || has_suffix(a, ".o") || has_suffix(a, ".a") || has_suffix(a, ".so")) {
            opt.link_inputs.push_back(a);
        } else {
            opt.inputs.push_back(a);
        }
    }
    for (const auto& input : opt.inputs)
        if (has_suffix(input, ".cu") && !opt.ptx_sm) opt.ptx_sm = 86;
    if (perUnitMath && opt.unit_entries.empty()) {
        fprintf(stderr,"gpucc: --per-unit-math requires --next-unit\n");
        return false;
    }
    if (!opt.unit_entries.empty()) {
        if (!opt.device_only || opt.inputs.size()!=opt.unit_entries.size()+1 ||
            opt.out_dir.empty() || !opt.out_file.empty() || opt.emit_host) {
            fprintf(stderr,"gpucc: --next-unit requires --outdir and one device input per unit\n");
            return false;
        }
        opt.unit_entries.push_back(opt.entries);
        // Global options may appear after any input, including the final one.
        if (!perUnitMath) for (auto& unit:opt.unit_entries) {
            unit.strict=opt.entries.strict;
            unit.externalMath=opt.entries.externalMath;
            unit.nvccLiterals=opt.entries.nvccLiterals;
            unit.contract=opt.entries.contract;
        }
    }
    auto named_input=[&](size_t i) {
        return opt.unit_entries.empty()?opt.entries.count:opt.unit_entries[i].count;
    };
    for (size_t i=0;i<opt.inputs.size();++i) {
        const auto& input=opt.inputs[i];
        if ((has_suffix(input,".cpp") || has_suffix(input,".cc") || has_suffix(input,".cxx")) &&
            !(named_input(i) && has_suffix(input,".hip.cpp"))) opt.cpp=true;
    }
    for (size_t i=0;i<(perUnitMath?opt.unit_entries.size():1);++i) {
        const auto& math=perUnitMath?opt.unit_entries[i]:opt.entries;
        if (math.contract && (!opt.ptx_sm || math.strict)) {
            fprintf(stderr,"gpucc: --fp-contract=fast requires CUDA input without --fp-strict\n");
            return false;
        }
        if (math.nvccLiterals && !math.strict) {
            fprintf(stderr,"gpucc: --fp-literals=nvcc requires --fp-strict\n");
            return false;
        }
        if (math.strict && (!opt.ptx_sm || math.externalMath)) {
            fprintf(stderr,"gpucc: --fp-strict requires CUDA input without --external-math\n");
            return false;
        }
    }
    if (opt.entries.externalMath && !opt.entries.count && !opt.device_only) {
        fprintf(stderr,"gpucc: --external-math requires --device-entry or --device-only\n");
        return false;
    }
    if (opt.msvc_free_functions && (!opt.cpp || opt.host_cpp)) {
        fprintf(stderr,"gpucc: --msvc-free-functions requires GPU C++ input\n");
        return false;
    }
    if (opt.host_cpp && !opt.cpp) {
        fprintf(stderr,"gpucc: host C++ backend requires a C++ source\n");
        return false;
    }
    if (opt.cpp) {
        bool batch=!opt.host_cpp && !opt.out_dir.empty() && opt.out_file.empty() && opt.compile_only;
        for (const auto& input:opt.inputs)
            if (!has_suffix(input,".cpp") && !has_suffix(input,".cc") && !has_suffix(input,".cxx")) batch=false;
        if ((opt.inputs.size()!=1 && !batch) || opt.ptx_sm || opt.arch!=ARCH_D_IR_PIPELINE) {
            fprintf(stderr,"gpucc: C++ requires Arch D and one source or -c --outdir with GPU C++ sources\n");
            return false;
        }
        std::error_code ec;
        if (!opt.out_file.empty() && std::filesystem::equivalent(opt.inputs.front(),opt.out_file,ec)) {
            fprintf(stderr,"gpucc: C++ output would overwrite input\n");
            return false;
        }
        if (opt.host_cpp) return true;
        if (!opt.nostdinc) opt.inc_dirs.push_back(opt.builtin_inc+"/cpp");
        opt.defines.push_back("__cplusplus=201703L");
    }
    if (opt.ptx_sm) {
        if (opt.entries.externalMath && opt.emit_host) {
            fprintf(stderr,"gpucc: --external-math conflicts with --emit-host (requires device linking)\n");
            return false;
        }
        bool batch=!opt.out_dir.empty() && opt.out_file.empty() && !opt.emit_host;
        bool cudaOnly=!opt.inputs.empty();
        for (size_t i=0;i<opt.inputs.size();++i) {
            const auto& input=opt.inputs[i];
            bool named=named_input(i) && (has_suffix(input,".hip.cpp") ||
                has_suffix(input,".hip.h") || has_suffix(input,".cuh"));
            cudaOnly &= has_suffix(input,".cu") || named;
        }
        if (!cudaOnly || (!batch && (opt.inputs.size()!=1 || !opt.out_dir.empty())) ||
            !opt.emit_archive.empty() || !opt.link_inputs.empty() ||
            !opt.link_flags.empty() || opt.arch != ARCH_D_IR_PIPELINE) {
            fprintf(stderr, "gpucc: PTX requires CUDA input (.cu or named extraction from .cuh, .hip.h or .hip.cpp), with --outdir for batches\n");
            return false;
        }
        opt.compile_only = true;
        if (!batch && opt.out_file.empty())
            opt.out_file = std::filesystem::path(opt.inputs.front()).replace_extension(opt.emit_host ? ".launch.hpp" : ".ptx").string();
        std::error_code ec;
        if (std::filesystem::equivalent(opt.inputs.front(), opt.out_file, ec)) {
            fprintf(stderr, "gpucc: PTX output would overwrite the input\n");
            return false;
        }
        opt.defines.push_back("__CUDACC__=1");
        opt.defines.push_back("__CUDA_ARCH__=" + std::to_string(opt.ptx_sm * 10));
    }
    // Bound per-wave arenas and PTX scratch independently of the C pipeline.
    if (opt.cpp || opt.ptx_sm) opt.batch_size=std::min(opt.batch_size,96u);
    return !opt.inputs.empty();
}

// ============================================================
// Persistent GPU + Host State for Resident Daemon Mode
// ============================================================
// Probe the actual fat binary before considering a card for compilation.
static __global__ void compiler_image_probe() {}

static int init_compiler_device() {
    int selected = 0;
    const char* policy = getenv("GPUCC_DEVICE_POLICY");
    if (policy && strcmp(policy, "headroom") == 0 && !getenv("CUDA_VISIBLE_DEVICES")) {
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        bool found = false;
        int64_t best = 0;
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp p{};
            cudaFuncAttributes attr{};
            size_t available = 0, total = 0;
            cudaError_t err = cudaGetDeviceProperties(&p, i);
            if (err == cudaSuccess) err = cudaSetDevice(i);
            if (err == cudaSuccess) err = cudaFuncGetAttributes(&attr, compiler_image_probe);
            if (err == cudaSuccess) err = cudaMemGetInfo(&available, &total);
            if (err != cudaSuccess) {
                fprintf(stderr, "gpucc: skipping GPU %d: %s\n", i, cudaGetErrorString(err));
                cudaGetLastError();
                continue;
            }
            auto score = gpucc::headroom(available, p.multiProcessorCount, p.maxThreadsPerMultiProcessor);
            fprintf(stderr, "gpucc: GPU %d (%s) free=%zu MiB estimated_headroom=%lld MiB\n",
                    i, p.name, available >> 20, (long long)(score / 1048576));
            if (!found || score > best) {
                selected = i;
                best = score;
                found = true;
            }
        }
        if (!found) {
            fprintf(stderr, "gpucc: no usable CUDA compiler device\n");
            exit(1);
        }
        fprintf(stderr, "gpucc: selected compiler GPU %d\n", selected);
    }
    CUDA_CHECK(cudaSetDevice(selected));
    if (getenv("GPUCC_TRACE")) {
        // Visible ordinals can be remapped independently of the PTX target.
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, selected));
        fprintf(stderr, "gpucc: compiler GPU %d (%s) sm_%d%d SMs=%d\n",
                selected, props.name, props.major, props.minor, props.multiProcessorCount);
    }
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, gpucc::stack_bytes));
    (void)gpu_dev_info();
    return selected;
}

static size_t output_slot_limit() {
    return (gpu_dev_info().vram_bytes >= (20ULL << 30) ? 160ULL : 64ULL) << 20;
}

static size_t output_slot_bytes(size_t inputs, size_t batch) {
    if (inputs < 32) return 8ULL << 20;
    return std::min(output_slot_limit(),
                    std::max<size_t>(16ULL << 20, std::min(inputs, batch) * 240ULL * 1024));
}

struct DaemonState {
    RawByteVec previous_upload;
    DaemonVfsCache    vfs_cache;
    PersistentVfsSlab vfs_slab;
    DaemonVfsSnapshot vfs_snap;
    GpuPchContext     cached_pch;
    uint64_t          cached_pch_sig_lo = 0;
    uint64_t          cached_pch_sig_hi = 0;
    bool              cached_pch_valid = false;
    TokenStreamSoA    ts{};
    TuDesc*           d_tus = nullptr;
    size_t            d_tus_cap = 0;
    int8_t*           d_tu_pch_id = nullptr;
    size_t            d_pch_id_cap = 0;
    uint8_t*          h_pinned[2] = {nullptr, nullptr};
    size_t            h_pinned_cap = 0;
    size_t            last_big_tus = 0;

    void invalidate_vram_caches() {
        previous_upload={};
        vfs_snap.invalidate();
        if (cached_pch_valid) {
            gpu_release_multi_pch(cached_pch);
            cached_pch_valid = false;
            cached_pch_sig_lo = 0;
            cached_pch_sig_hi = 0;
        }
    }

    void init_once(const std::vector<CliOpts>* sequence = nullptr) {
        init_compiler_device();
        int slots = 0;
        if (sequence) {
            // PTX owns its output. Only overlapping object writers need two slots.
            for (const auto& job : *sequence) {
                if (job.ptx_sm) continue;
                slots = std::max(slots, job.inputs.size() > job.batch_size ? 2 : 1);
                h_pinned_cap = std::max(h_pinned_cap, output_slot_bytes(job.inputs.size(), job.batch_size));
            }
            vfs_cache.pinned_upload_floor = 1ULL << 20;
        } else {
            slots = 2;
            h_pinned_cap = output_slot_limit();
            vfs_cache.ensure_pinned_upload(64ULL << 20);
        }
        for (int i = 0; i < slots; ++i)
            CUDA_CHECK(cudaMallocHost(&h_pinned[i], h_pinned_cap));
        if (getenv("GPUCC_TRACE"))
            fprintf(stderr, "[TRACE-STAGING] slots=%d slot_bytes=%zu\n", slots, h_pinned_cap);
        // Pre-warm host VFS thread pool
        global_vfs_pool().parallel_for(16, [](size_t){}, 1);
    }

    void release_big_gpu_pools_if_low_vram(size_t num_tus) {
        if (num_tus < 256 && last_big_tus < 256) return;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
        // Keep VRAM pools 100% hot across repeated runs of the same project!
        // Only release pools if switching between different giant projects (or critically low VRAM < 512 MiB).
        bool same_giant = (num_tus >= 256 && num_tus == last_big_tus);
        bool switching_giant = (num_tus >= 256 && last_big_tus >= 256 && num_tus != last_big_tus && free_b < (12ULL << 30));
        bool critical_low = (!same_giant && num_tus >= 256 && free_b < (4ULL << 30)) ||
                            (!same_giant && free_b < (512ULL << 20)) ||
                            (free_b < (64ULL << 20));
        if (switching_giant || critical_low) {
            if (ts.d_src) cudaFree(ts.d_src);
            if (ts.d_kind) {
                cudaFree(ts.d_kind); cudaFree(ts.d_off); cudaFree(ts.d_len); cudaFree(ts.d_val);
                cudaFree(ts.d_flags); cudaFree(ts.d_match); cudaFree(ts.d_depth);
                if (ts.d_line) cudaFree(ts.d_line);
            }
            ts = {}; // zero ALL pointers cleanly (never double-cudaFree!)
            invalidate_vram_caches();
            gpu_arch_d_release_pool();
            gpu_frontend_release_cache();
        }
        if (num_tus >= 256) last_big_tus = num_tus;
    }

    TuDesc* ensure_d_tus(size_t n) {
        if (n > d_tus_cap) {
            if (d_tus) CUDA_CHECK(cudaFree(d_tus));
            CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * n));
            d_tus_cap = n;
        }
        return d_tus;
    }

    int8_t* ensure_d_pch_id(size_t n) {
        if (n > d_pch_id_cap) {
            if (d_tu_pch_id) CUDA_CHECK(cudaFree(d_tu_pch_id));
            CUDA_CHECK(cudaMalloc(&d_tu_pch_id, n));
            d_pch_id_cap = n;
        }
        return d_tu_pch_id;
    }
};

struct WriteJob {
    const uint8_t* base_ptr = nullptr;
    std::vector<uint8_t> fallback_buf;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    OutputSink sink;
    bool append_archive = false;
    bool precreated = false;
};

static void write_all_parallel(const WriteJob& j, bool& err) {
    if (!j.sink.archive_path.empty()) {
        size_t n = j.tu_off.size();
        std::vector<const uint8_t*> ptrs(n);
        std::vector<size_t> sizes(n);
        for (size_t i = 0; i < n; i++) {
            ptrs[i] = j.base_ptr + j.tu_off[i];
            sizes[i] = j.tu_size[i];
        }
        if (!write_gnu_ar_archive(j.sink.archive_path, j.sink.rel_names, ptrs, sizes, j.append_archive)) {
            err = true;
        }
        return;
    }

    const bool fast_notrunc = (j.precreated && j.sink.dir_fd >= 0);
    auto write_one = [&](size_t i) -> bool {
        int fd = -1;
        if (fast_notrunc && i < j.sink.rel_names.size()) {
            fd = ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY, 0644);
        }
        if (fd < 0) {
            fd = (j.sink.dir_fd >= 0 && i < j.sink.rel_names.size())
                     ? ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                     : ::open(j.sink.paths[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        if (fd < 0) { fprintf(stderr, "gpucc: failed to write %s\n", j.sink.paths[i].c_str()); return false; }
        const uint8_t* p = j.base_ptr + j.tu_off[i];
        size_t sz = j.tu_size[i], done = 0;
        while (done < sz) {
            ssize_t w = ::write(fd, p + done, sz - done);
            if (w <= 0) { ::close(fd); return false; }
            done += (size_t)w;
        }
        ::close(fd);
        return true;
    };
    size_t n = j.sink.paths.size();
    if (n <= 2) {
        for (size_t i = 0; i < n; i++) if (!write_one(i)) { err = true; return; }
        return;
    }
    if (fast_notrunc || n < 64) {
        // Pre-created 0-byte files have ZERO O_CREAT/O_TRUNC inode lock contention ->
        // scale cleanly across all 16 pre-warmed threads in global_vfs_pool() (130ms -> ~14ms on 1,891 files!)
        std::atomic<bool> ok{true};
        global_vfs_pool().parallel_for(n, [&](size_t i) {
            if (!write_one(i)) ok.store(false, std::memory_order_relaxed);
        }, 2);
        if (!ok.load()) err = true;
        return;
    }
    // Un-precreated fallback: 4-6 threads avoids directory inode lock contention on overlayfs/ext4
    unsigned nthr = std::thread::hardware_concurrency();
    if (nthr > 6) nthr = 6;
    if (nthr < 2) nthr = 2;
    if (nthr > n) nthr = (unsigned)n;
    std::atomic<size_t> next_i{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> ths;
    ths.reserve(nthr);
    for (unsigned t = 0; t < nthr; t++) {
        ths.emplace_back([&]() {
            while (true) {
                size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                if (!write_one(i)) ok = false;
            }
        });
    }
    for (auto& th : ths) th.join();
    if (!ok.load()) err = true;
}

// ============================================================
// Core Compilation Driver (works identically in Cold-Start AND Daemon Mode!)
// ============================================================
static int run_compile(const CliOpts& opt, DaemonState* daemon) {
    int out_dir_fd = -1;
    if (!opt.out_dir.empty() && opt.emit_archive.empty()) {

#ifdef _WIN32
        std::error_code ec;
        std::filesystem::create_directories(opt.out_dir, ec);
        if (ec) { fprintf(stderr, "gpucc: %s\n", ec.message().c_str()); return 1; }
#else
        out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (out_dir_fd < 0) {
            std::error_code ec;
            std::filesystem::create_directories(opt.out_dir, ec);
            out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }
#endif

    }

    // Detect duplicate basenames across inputs (fast string scan — zero std::filesystem!)
    std::unordered_map<std::string, int> stem_counts;
    stem_counts.reserve(opt.inputs.size() * 2 + 16);
    for (const auto& p : opt.inputs) stem_counts[fast_stem(p)]++;

    // Cold-start overlap: start CUDA context init in background thread IN PARALLEL with HostVfsBuilder!
    std::thread cuda_init_thr;
    int compiler_device = 0;
    if (!daemon) {
        cuda_init_thr = std::thread([&compiler_device]() {
            compiler_device = init_compiler_device();
        });
    }

    auto wall_t0 = std::chrono::high_resolution_clock::now();
    CompileProfile tot{};
    tot.total_tus = (uint32_t)opt.inputs.size();

    // Phase 0A/0B: Host VFS Discovery + Single-Slab H2D Upload
    // In --daemon mode: 100%-sound Tier-1 VRAM Snapshot (mtime+size+ino+dir validated!) reuses
    // GpuVfs + Pass0 + Template + HeaderCache + Multi-PCH in VRAM in ~2ms (ZERO H2D, ZERO Pass0, ZERO PCH!)
    auto t0 = std::chrono::high_resolution_clock::now();
    std::unique_ptr<HostVfsBuilder> builder;
    GpuVfs vfs{};
    MultiPchPlan pch_plan;
    bool enable_pch = (!opt.cpp && !opt.ptx_sm && opt.arch == ARCH_D_IR_PIPELINE && opt.inputs.size() >= 16 && getenv("GPUCC_NO_PCH") == nullptr);
    uint32_t max_pchs = 0u;
    if (enable_pch) {
        bool high_vram = daemon ? (gpu_dev_info().vram_bytes >= (20ULL << 30)) : true;
        size_t n_in = opt.inputs.size();
        if (n_in >= 400)      max_pchs = high_vram ? 20u : 12u;
        else if (n_in >= 128) max_pchs = 8u;
        else                  max_pchs = 4u;
        if (const char* env_pchs = getenv("GPUCC_MAX_PCHS")) {
            int v = atoi(env_pchs);
            if (v >= 0 && v <= 32) max_pchs = (uint32_t)v;
        }
    }

    std::string env_key, req_key;
    if (daemon) {
        daemon->release_big_gpu_pools_if_low_vram(opt.inputs.size());
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        env_key.reserve(1024);
        env_key.append(cwd); env_key.push_back('\0');
        env_key.append(std::to_string(opt.compile_flags)); env_key.push_back('\0');
        env_key.push_back(opt.is_c11 ? '1' : '0');
        env_key.push_back(opt.nostdinc ? '1' : '0');
        env_key.push_back('\0');
        env_key.append(opt.builtin_inc); env_key.push_back('\0');
        for (const auto& s : opt.inc_dirs) { env_key.append("I:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.defines) { env_key.append("D:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.force_includes) { env_key.append("F:"); env_key.append(s); env_key.push_back('\0'); }

        req_key.reserve(env_key.size() + opt.inputs.size() * 64 + 64);
        req_key.append(env_key);
        req_key.push_back(enable_pch ? 'P' : 'N');
        req_key.push_back(getenv("GPUCC_NO_COMP_PCH") ? 'S' : 'C');
        req_key.append(std::to_string(max_pchs)); req_key.push_back('\0');
        for (const auto& s : opt.inputs) { req_key.append(s); req_key.push_back('\0'); }
    }

    std::vector<int32_t> all_tu_fids;
    std::vector<uint64_t> tu_tail_weights;
    bool vfs_tier1_hit = false;
    uint64_t cur_pch_sig_lo = 0, cur_pch_sig_hi = 0;
    bool have_tracking = false;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;

    // Windows CRT timestamps have second resolution. Resolve includes afresh
    // and validate bytes before reusing any GPU preprocessing state.
#ifdef _WIN32
    const bool compare_bytes = daemon != nullptr;
#else
    constexpr bool compare_bytes = false;
#endif
    if (daemon && !compare_bytes && daemon->vfs_snap.valid && daemon->vfs_snap.req_key == req_key &&
        daemon->vfs_snap.validate_disk_unchanged())
    {
        vfs_tier1_hit   = true;
        vfs             = daemon->vfs_snap.cached_vfs;
        all_tu_fids     = daemon->vfs_snap.cached_tu_fids;
        tu_tail_weights = daemon->vfs_snap.cached_tu_weights;
        pch_plan        = daemon->vfs_snap.cached_pch_plan;
        cur_pch_sig_lo  = daemon->vfs_snap.pch_sig_lo;
        cur_pch_sig_hi  = daemon->vfs_snap.pch_sig_hi;
        if (getenv("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-VFS] Daemon Tier-1 VRAM VFS+Pass0 cache HIT (%zu files, %zu dirs validated)\n",
                    daemon->vfs_snap.tracked_files.size(), daemon->vfs_snap.tracked_dirs.size());
            fflush(stderr);
        }
    } else {
        if (daemon && !compare_bytes) daemon->vfs_snap.invalidate();
        auto load_inputs=[&](bool literal_only) {
            builder=std::make_unique<HostVfsBuilder>();
            return builder->build_host(
                opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines,
                opt.force_includes, opt.nostdinc, opt.compile_flags, opt.is_c11,
                enable_pch ? &pch_plan : nullptr, max_pchs,
                daemon && !compare_bytes ? &daemon->vfs_cache : nullptr,literal_only);
        };
#ifdef _WIN32
        const bool literal_only=!getenv("GPUCC_PRELOAD_ALL") && !enable_pch;
#else
        constexpr bool literal_only=false;
#endif
        all_tu_fids=load_inputs(literal_only);
        if (literal_only && all_tu_fids.empty() && builder->needs_preload)
            all_tu_fids=load_inputs(false);
        auto& vfs_b=*builder;
        if (all_tu_fids.empty() && !opt.inputs.empty()) {
            if (cuda_init_thr.joinable()) cuda_init_thr.join();
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            return 1;
        }
        if (all_tu_fids.size() > opt.batch_size) {
            vfs_b.compute_tu_tail_weights(all_tu_fids, tu_tail_weights);
        }

        // Join background CUDA init thread right before H2D upload!
        if (cuda_init_thr.joinable()) {
            cuda_init_thr.join();
            // The current CUDA device is thread-local.
            CUDA_CHECK(cudaSetDevice(compiler_device));
            // Reset wall_t0 to post-CUDA-init (matches baseline wall definition; proc_wall captures true cold start!)
            wall_t0 = std::chrono::high_resolution_clock::now();
            t0 = wall_t0;
        }

        // Phase 0B: Single-Slab Bulk H2D Upload
        if (daemon && !compare_bytes) {
            gpu_frontend_invalidate_pp_cache();
            have_tracking = vfs_b.collect_tracking_and_pch_sig(
                env_key, pch_plan, tracked_files, tracked_dirs, cur_pch_sig_lo, cur_pch_sig_hi);
        }
        if (compare_bytes) {
            auto& snapshot=daemon->vfs_snap;
            if (snapshot.req_key==req_key && snapshot.cached_tu_fids==all_tu_fids &&
                vfs_b.same_upload(snapshot.cached_vfs,daemon->previous_upload)) {
                vfs=snapshot.cached_vfs;
                if (getenv("GPUCC_TRACE"))
                    fprintf(stderr,"[TRACE-VFS] identical upload, reusing GPU VFS and Pass0\n");
            } else {
                gpu_frontend_invalidate_pp_cache();
                daemon->previous_upload={};
                vfs_b.upload_to_gpu(vfs,&daemon->vfs_slab);
                snapshot.req_key=req_key;
                snapshot.cached_tu_fids=all_tu_fids;
                snapshot.cached_vfs=vfs;
                daemon->previous_upload=std::move(vfs_b.local_upload_buf);
            }
        } else {
            vfs_b.upload_to_gpu(vfs, daemon ? &daemon->vfs_slab : nullptr);
        }
        if (daemon && have_tracking) {
            daemon->vfs_snap.req_key           = req_key;
            daemon->vfs_snap.tracked_files     = std::move(tracked_files);
            daemon->vfs_snap.tracked_dirs      = std::move(tracked_dirs);
            daemon->vfs_snap.cached_vfs        = vfs;
            daemon->vfs_snap.cached_tu_fids    = all_tu_fids;
            daemon->vfs_snap.cached_tu_weights = tu_tail_weights;
            daemon->vfs_snap.cached_pch_plan   = pch_plan;
            daemon->vfs_snap.pch_sig_lo        = cur_pch_sig_lo;
            daemon->vfs_snap.pch_sig_hi        = cur_pch_sig_hi;
            daemon->vfs_snap.valid             = true;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    tot.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint32_t total_tus = (uint32_t)all_tu_fids.size();
    uint32_t num_waves = (total_tus + opt.batch_size - 1) / opt.batch_size;
    const char* arch_name = opt.ptx_sm ? "PTX" : (opt.arch == ARCH_A_TU_THREAD) ? "A" :
                            (opt.arch == ARCH_B_TU_WARP)   ? "B" :
                            (opt.arch == ARCH_C_FUNC_DIRECT) ? "C" : "D";

    // Tail-Wave Scheduling (multi-wave builds):
    // Wave 0..W-2 CPU Mini-GAS+Disk runs hidden behind Wave 1..W-1 GPU; ONLY the final wave's CPU+Disk
    // adds to wall time! Place the lightest/purest TUs in the FINAL wave and interleave heavier/top_asm
    // TUs across Waves 0..W-2 (balanced VRAM & GPU load), preserving exact original `gidx` filenames!
    std::vector<uint32_t> wave_order(total_tus);
    for (uint32_t i = 0; i < total_tus; i++) wave_order[i] = i;
    if (num_waves > 1 && !getenv("GPUCC_NO_TAIL_SCHED") && tu_tail_weights.size() == total_tus) {
        std::vector<uint32_t> sorted_idx(total_tus);
        for (uint32_t i = 0; i < total_tus; i++) sorted_idx[i] = i;
        std::sort(sorted_idx.begin(), sorted_idx.end(), [&](uint32_t a, uint32_t b) {
            if (tu_tail_weights[a] != tu_tail_weights[b]) return tu_tail_weights[a] > tu_tail_weights[b];
            return a < b;
        });
        uint32_t early_waves = num_waves - 1;
        uint32_t early_cnt   = early_waves * opt.batch_size;
        uint32_t last_cnt    = total_tus - early_cnt;
        // Final wave gets the lightest/purest `last_cnt` TUs
        for (uint32_t i = 0; i < last_cnt; i++) {
            wave_order[early_cnt + i] = sorted_idx[early_cnt + i];
        }
        // Interleave heavier `early_cnt` TUs round-robin across Waves 0..early_waves-1
        std::vector<uint32_t> w_fill(early_waves, 0);
        for (uint32_t r = 0; r < early_cnt; r++) {
            uint32_t w = r % early_waves;
            wave_order[w * opt.batch_size + w_fill[w]++] = sorted_idx[r];
        }
    }

    // Precompute wave-ordered output paths & basenames (using original `orig_idx` for duplicate stems!)
    std::vector<std::string> all_out_paths(total_tus);
    std::vector<std::string> all_rel_names(total_tus);
    for (uint32_t pos = 0; pos < total_tus; pos++) {
        uint32_t orig_idx = wave_order[pos];
        bool dup = stem_counts[fast_stem(opt.inputs[orig_idx])] > 1;
        if (total_tus == 1 && !opt.out_file.empty()) {
            all_out_paths[pos] = opt.out_file;
            all_rel_names[pos] = fast_stem(opt.out_file) + object_suffix;
        } else {
            make_obj_names(opt.inputs[orig_idx], opt.out_dir, orig_idx, dup,
                           all_out_paths[pos], all_rel_names[pos]);
            if (opt.ptx_sm) {
                all_out_paths[pos]=std::filesystem::path(all_out_paths[pos]).replace_extension(".ptx").string();
                all_rel_names[pos]=std::filesystem::path(all_rel_names[pos]).replace_extension(".ptx").string();
            }
        }
    }

    // Background --outdir 0-byte Pre-Creator:
    // On overlayfs/ext4, O_CREAT+O_TRUNC for 1,891 files takes ~120ms serially on dir inode lock,
    // while O_WRONLY into already-created 0-byte files scales to 16 threads in ~14ms!
    // Pre-create all empty `.o` files on 4 CPU threads CONCURRENTLY with the GPU compile -> 0ms critical path!
    struct OutdirPrecreator {
        std::vector<std::thread> ths;
        std::unique_ptr<std::atomic<uint32_t>[]> wave_done;
        std::vector<uint32_t> wave_counts;
        bool active = false;

        void start(int dir_fd, const std::vector<std::string>& rel_names, uint32_t batch_size, uint32_t nwaves) {
            if (dir_fd < 0 || rel_names.size() < 32 || nwaves == 0) return;
            active = true;
            wave_done.reset(new std::atomic<uint32_t>[nwaves]);
            wave_counts.resize(nwaves, 0);
            for (uint32_t w = 0; w < nwaves; w++) {
                wave_done[w].store(0, std::memory_order_relaxed);
                uint32_t ws = w * batch_size;
                uint32_t wc = (ws + batch_size <= rel_names.size()) ? batch_size : ((uint32_t)rel_names.size() - ws);
                wave_counts[w] = wc;
            }
            const unsigned nthr = 4;
            ths.reserve(nthr);
            for (unsigned t = 0; t < nthr; t++) {
                ths.emplace_back([this, dir_fd, &rel_names, batch_size, nwaves, t, nthr]() {
                    for (uint32_t w = 0; w < nwaves; w++) {
                        uint32_t ws = w * batch_size;
                        uint32_t wc = wave_counts[w];
                        uint32_t mine = 0;
                        for (uint32_t i = t; i < wc; i += nthr) {
                            int fd = ::openat(dir_fd, rel_names[ws + i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                            if (fd >= 0) ::close(fd);
                            mine++;
                        }
                        if (mine > 0) wave_done[w].fetch_add(mine, std::memory_order_release);
                    }
                });
            }
        }
        bool wait_wave(uint32_t w) {
            if (!active || w >= wave_counts.size()) return false;
            uint32_t target = wave_counts[w];
            while (wave_done[w].load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
            return true;
        }
        void join_all() {
            for (auto& th : ths) if (th.joinable()) th.join();
            ths.clear();
            active = false;
        }
        ~OutdirPrecreator() { join_all(); }
    } precreator;
    if (!opt.out_dir.empty() && opt.emit_archive.empty() && out_dir_fd >= 0 && total_tus >= 32) {
        precreator.start(out_dir_fd, all_rel_names, opt.batch_size, num_waves);
    }

    // Fast D2H host buffers:
    // - In daemon mode: persistent cudaMallocHost buffers stay hot -> 0ms alloc, 24.9 GB/s PCIe Gen4 D2H!
    // - On cold start: allocate mmap + MADV_HUGEPAGE + parallel pre-fault on a pure-CPU background thread!
    //   ZERO CUDA driver calls -> ZERO CUDA mutex contention with PCH/Decl -> 13 GB/s D2H (8-9ms vs 80ms)!
    uint8_t* h_pinned[2] = {nullptr, nullptr};
    size_t   h_pinned_cap = 0;
    bool     h_pinned_is_mmap = false;
    bool     h_pinned_registered = false;
    std::thread bg_pin_thr;
    bool bg_pin_started = false;
    std::thread bg_reg_thr;
    bool bg_reg_started = false;
    auto launch_bg_pin = [&]() {
        if (daemon || opt.ptx_sm || bg_pin_started) return;
        bg_pin_started = true;
        h_pinned_cap = output_slot_bytes(total_tus, opt.batch_size);
        h_pinned_is_mmap = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_pin_thr = std::thread([&h_pinned, h_pinned_cap, n_slots]() {
            for (int s = 0; s < n_slots; s++) {

#ifdef _WIN32
                void* p = VirtualAlloc(nullptr, h_pinned_cap, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                if (p) {
#else
                void* p = ::mmap(nullptr, h_pinned_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    ::madvise(p, h_pinned_cap, MADV_HUGEPAGE);

#endif
                    // Pre-fault pages cleanly on background CPU threads (zero CUDA driver lock!)
                    uint8_t* bp = (uint8_t*)p;
                    size_t n_pages = (h_pinned_cap + 4095u) / 4096u;
                    global_vfs_pool().parallel_for(n_pages, [bp](size_t pg) {
                        bp[pg * 4096u] = 0;
                    }, 1024);
                    h_pinned[s] = bp;
                } else {
                    h_pinned[s] = nullptr;
                }
            }
        });
    };
    auto launch_bg_reg = [&]() {
        if (daemon || bg_reg_started || num_waves <= 1) return;
        launch_bg_pin();
        bg_reg_started = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_reg_thr = std::thread([&, n_slots]() {
            CUDA_CHECK(cudaSetDevice(compiler_device));
            if (bg_pin_thr.joinable()) bg_pin_thr.join();
            for (int s = 0; s < n_slots; s++) {
                if (h_pinned[s]) {
                    if (cudaHostRegister(h_pinned[s], h_pinned_cap, cudaHostRegisterDefault) == cudaSuccess) {
                        h_pinned_registered = true;
                    }
                }
            }
        });
    };
    if (daemon) {
        h_pinned[0] = daemon->h_pinned[0];
        h_pinned[1] = daemon->h_pinned[1];
        h_pinned_cap = daemon->h_pinned_cap;
    } else if (total_tus >= 16) {
        // Start pure-CPU THP pre-fault immediately (overlaps with PCH + PP -> 0ms critical path!)
        launch_bg_pin();
    }
    auto join_bg_pin = [&]() {
        if (bg_reg_thr.joinable()) bg_reg_thr.join();
        if (bg_pin_thr.joinable()) bg_pin_thr.join();
    };

    GpuPchContext local_pch_ctx;
    const GpuPchContext* active_pch = nullptr;
    bool frontend_failed = false;
    double pch_build_ms = 0.0;
    if (enable_pch && !pch_plan.synth_fids.empty()) {
        if (daemon && (vfs_tier1_hit || have_tracking)) {
            bool pch_sig_match = daemon->cached_pch_valid &&
                                 daemon->cached_pch.num_pchs == pch_plan.synth_fids.size() &&
                                 daemon->cached_pch_sig_lo == cur_pch_sig_lo &&
                                 daemon->cached_pch_sig_hi == cur_pch_sig_hi;
            if (vfs_tier1_hit && pch_sig_match) {
                // Tier-1 HIT: VFS + Pass0 + C.pch_states + GpuPchContext ALL hot in VRAM -> 0.00ms!
                active_pch = &daemon->cached_pch;
                pch_build_ms = 0.0;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-1 VRAM PCH cache HIT (%u PCHs, 0.00ms!)\n", active_pch->num_pchs);
                    fflush(stderr);
                }
            } else if (pch_sig_match) {
                // Tier-2 HIT (.c files edited, PCH headers unchanged!):
                // Reuse GpuPchContext (skip PCH Pass2/Lex/Idx/Decl!) and refresh Pass0 + PCH Pass1 states only!
                gpu_pp_refresh_pch_states(vfs, pch_plan.synth_fids, pch_build_ms);
                active_pch = &daemon->cached_pch;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-2 VRAM PCH cache HIT (%u PCHs, refresh=%.2fms!)\n",
                            active_pch->num_pchs, pch_build_ms);
                    fflush(stderr);
                }
            } else {
                if (daemon->cached_pch_valid) {
                    gpu_release_multi_pch(daemon->cached_pch);
                    daemon->cached_pch_valid = false;
                }
                frontend_failed = !gpu_build_multi_pch(vfs, pch_plan.synth_fids, opt.compile_flags, daemon->cached_pch, pch_build_ms);
                daemon->cached_pch_sig_lo = cur_pch_sig_lo;
                daemon->cached_pch_sig_hi = cur_pch_sig_hi;
                daemon->cached_pch_valid  = (daemon->cached_pch.num_pchs > 0);
                if (daemon->cached_pch_valid) active_pch = &daemon->cached_pch;
            }
        } else {
            frontend_failed = !gpu_build_multi_pch(vfs, pch_plan.synth_fids, opt.compile_flags, local_pch_ctx, pch_build_ms);
            if (local_pch_ctx.num_pchs > 0) active_pch = &local_pch_ctx;
        }
    }

    int8_t* d_tu_pch_id = nullptr;
    if (active_pch && active_pch->num_pchs > 0) {
        if (daemon) d_tu_pch_id = daemon->ensure_d_pch_id(opt.batch_size);
        else CUDA_CHECK(cudaMalloc(&d_tu_pch_id, opt.batch_size));
    }

    std::thread writer_thr;
    bool writer_err = false;
    double async_wait_ms = 0.0;

    TuDesc* d_tus = nullptr;
    if (daemon) d_tus = daemon->ensure_d_tus(opt.batch_size);
    else CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * opt.batch_size));

    TokenStreamSoA local_ts{};
    TokenStreamSoA& ts = daemon ? daemon->ts : local_ts;

    bool do_trace = (getenv("GPUCC_TRACE") != nullptr);
    for (uint32_t w = 0; !frontend_failed && w < num_waves; w++) {
        auto tw_s0 = std::chrono::high_resolution_clock::now();
        uint32_t w_start = w * opt.batch_size;
        uint32_t w_count = (w_start + opt.batch_size <= total_tus) ? opt.batch_size : (total_tus - w_start);
        int slot = (int)(w & 1);

        std::vector<TuDesc> h_tus(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            uint32_t orig_idx = wave_order[w_start + i];
            memset(&h_tus[i], 0, sizeof(TuDesc));
            h_tus[i].tu_id = i;
            h_tus[i].vfs_file_id = all_tu_fids[orig_idx];
        }
        CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
        if (d_tu_pch_id) {
            std::vector<int8_t> h_pch_ids(w_count);
            for (uint32_t i = 0; i < w_count; i++) h_pch_ids[i] = pch_plan.tu_pch_id[wave_order[w_start + i]];
            CUDA_CHECK(cudaMemcpy(d_tu_pch_id, h_pch_ids.data(), w_count, cudaMemcpyHostToDevice));
        }
        auto tw_s1 = std::chrono::high_resolution_clock::now();

        CompileProfile wp{};
        if (!gpu_run_frontend(vfs, d_tus, w_count, ts, wp, d_tu_pch_id) ||
            (opt.cpp && !gpu_lower_cpp(ts,d_tus,w_count,wp,opt.msvc_free_functions))) {
            frontend_failed=true;
            break;
        }
        const double cpp_lower_ms=wp.gpu_decl_pass_ms;
        auto tw_s2 = std::chrono::high_resolution_clock::now();

        CompiledObjResult obj_out;
        if (daemon) {
            obj_out.pinned_buf = h_pinned[slot];
            obj_out.pinned_cap = h_pinned_cap;
        } else {
            obj_out.start_bg_pin = [&]() { launch_bg_reg(); };
            obj_out.ensure_pinned_ready = [&, slot](uint8_t*& pbuf, size_t& pcap) {
                join_bg_pin();
                pbuf = h_pinned[slot];
                pcap = h_pinned[slot] ? h_pinned_cap : 0;
            };
            if (opt.arch != ARCH_D_IR_PIPELINE && num_waves > 1) {
                launch_bg_pin();
                join_bg_pin();
                obj_out.pinned_buf = h_pinned[slot];
                obj_out.pinned_cap = h_pinned[slot] ? h_pinned_cap : 0;
            }
        }

        if (opt.ptx_sm) {
            std::vector<PtxEntries> selections;
            if (!opt.unit_entries.empty()) {
                selections.reserve(w_count);
                for (unsigned i=0;i<w_count;++i)
                    selections.push_back(opt.unit_entries[wave_order[w_start+i]]);
            }
            if (!gpu_emit_ptx(ts, d_tus, w_count, opt.ptx_sm, opt.emit_host, opt.device_only, opt.entries,
                              selections.empty()?nullptr:selections.data(), obj_out, wp)) {
                frontend_failed = true;
                break;
            }
        } else switch (opt.arch) {

#ifdef _WIN32
            default: fprintf(stderr, "gpucc: unsupported Windows backend\n"); exit(1);
#else
            case ARCH_A_TU_THREAD:   gpu_run_backend_arch_a(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_B_TU_WARP:     gpu_run_backend_arch_b(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_C_FUNC_DIRECT: gpu_run_backend_arch_c(ts, d_tus, w_count, wp, obj_out); break;

#endif
            case ARCH_D_IR_PIPELINE: gpu_run_backend_arch_d(ts, d_tus, w_count, wp, obj_out, opt.compile_flags,
                                                            (active_pch && active_pch->num_pchs) ? active_pch : nullptr, d_tu_pch_id); break;
        }
        if (opt.cpp) wp.gpu_decl_pass_ms+=cpp_lower_ms;
        auto tw_s3 = std::chrono::high_resolution_clock::now();

        double this_join_ms = 0.0;
        if (writer_thr.joinable()) {
            auto twj0 = std::chrono::high_resolution_clock::now();
            writer_thr.join();
            auto twj1 = std::chrono::high_resolution_clock::now();
            this_join_ms = std::chrono::duration<double, std::milli>(twj1 - twj0).count();
            async_wait_ms += this_join_ms;
        }
        if (do_trace) {
            double h2d_ms = std::chrono::duration<double, std::milli>(tw_s1 - tw_s0).count();
            double fe_w   = std::chrono::duration<double, std::milli>(tw_s2 - tw_s1).count();
            double fe_g   = wp.gpu_preprocess_ms + wp.gpu_lex_dfa_ms + wp.gpu_lex_tok_ms + wp.gpu_struct_idx_ms;
            double be_w   = std::chrono::duration<double, std::milli>(tw_s3 - tw_s2).count();
            double be_g   = wp.gpu_decl_pass_ms + wp.gpu_func_sort_ms + wp.gpu_func_parse_ir_ms +
                            wp.gpu_ir_opt_regalloc_ms + wp.gpu_x86_lower_ms + wp.gpu_elf_build_ms + wp.d2h_ms;
            fprintf(stderr, "[TRACE-WAVE %u] tus=%u h2d=%.2fms | FE_wall=%.2f FE_gpu=%.2f (gap=%.2fms) | BE_wall=%.2f BE_gpu+d2h=%.2f (gap=%.2fms) | join=%.2fms\n",
                    w, w_count, h2d_ms, fe_w, fe_g, fe_w - fe_g, be_w, be_g, be_w - be_g, this_join_ms);
            fflush(stderr);
        }

        auto tw0 = std::chrono::high_resolution_clock::now();
        bool wave_precreated = precreator.wait_wave(w);
        OutputSink sink;
        sink.dir_fd = (total_tus == 1 && !opt.out_file.empty()) ? -1 : out_dir_fd;
        sink.archive_path = opt.emit_archive;
        sink.paths.resize(w_count);
        sink.rel_names.resize(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            sink.paths[i] = all_out_paths[w_start + i];
            sink.rel_names[i] = all_rel_names[w_start + i];
        }
        bool append_ar = (w > 0);

        if (obj_out.async_finalize_and_write) {
            auto fn = std::move(obj_out.async_finalize_and_write);
            if (num_waves > 1) {
                writer_thr = std::thread([fn = std::move(fn), sink = std::move(sink), append_ar, &writer_err]() {
                    if (!fn(sink, append_ar)) writer_err = true;
                });
            } else {
                if (!fn(sink, append_ar)) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        } else {
            WriteJob job;
            bool used_pinned = (obj_out.pinned_buf && obj_out.total_bytes > 0 && obj_out.total_bytes <= obj_out.pinned_cap && obj_out.elf_buf.empty());
            if (used_pinned) {
                job.base_ptr = obj_out.pinned_buf;
            } else {
                job.fallback_buf = std::move(obj_out.elf_buf);
                job.base_ptr = job.fallback_buf.data();
            }
            job.tu_off  = std::move(obj_out.tu_off);
            job.tu_size = std::move(obj_out.tu_size);
            job.sink    = std::move(sink);
            job.append_archive = append_ar;
            job.precreated = wave_precreated;

            if (num_waves > 1) {
                writer_thr = std::thread([j = std::move(job), &writer_err]() {
                    write_all_parallel(j, writer_err);
                });
            } else {
                bool e1 = false;
                write_all_parallel(job, e1);
                if (e1) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        }
        auto tw1 = std::chrono::high_resolution_clock::now();
        wp.host_write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        tot.gpu_preprocess_ms      += wp.gpu_preprocess_ms;
        tot.gpu_lex_dfa_ms         += wp.gpu_lex_dfa_ms;
        tot.gpu_lex_tok_ms         += wp.gpu_lex_tok_ms;
        tot.gpu_struct_idx_ms      += wp.gpu_struct_idx_ms;
        tot.gpu_decl_pass_ms       += wp.gpu_decl_pass_ms;
        tot.gpu_func_sort_ms       += wp.gpu_func_sort_ms;
        tot.gpu_func_parse_ir_ms   += wp.gpu_func_parse_ir_ms;
        tot.gpu_ir_opt_regalloc_ms += wp.gpu_ir_opt_regalloc_ms;
        tot.gpu_x86_lower_ms       += wp.gpu_x86_lower_ms;
        tot.gpu_elf_build_ms       += wp.gpu_elf_build_ms;
        tot.d2h_ms                 += wp.d2h_ms;
        tot.host_write_ms          += wp.host_write_ms;
        tot.total_funcs            += wp.total_funcs;
        tot.total_tokens           += wp.total_tokens;
        tot.total_pp_bytes         += wp.total_pp_bytes;
        tot.total_code_bytes       += wp.total_code_bytes;
    }

    if (writer_thr.joinable()) {
        auto tw0 = std::chrono::high_resolution_clock::now();
        writer_thr.join();
        auto tw1 = std::chrono::high_resolution_clock::now();
        async_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    precreator.join_all();
    if (out_dir_fd >= 0) ::close(out_dir_fd);
    tot.host_write_ms += async_wait_ms;
    if (writer_err) {
        join_bg_pin();
        return 1;
    }

    auto wall_t1 = std::chrono::high_resolution_clock::now();
    tot.total_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

    if (opt.profile && !frontend_failed) {
        double gpu_total = pch_build_ms + tot.gpu_preprocess_ms + tot.gpu_lex_dfa_ms + tot.gpu_lex_tok_ms +
                           tot.gpu_struct_idx_ms + tot.gpu_decl_pass_ms + tot.gpu_func_sort_ms +
                           tot.gpu_func_parse_ir_ms + tot.gpu_ir_opt_regalloc_ms +
                           tot.gpu_x86_lower_ms + tot.gpu_elf_build_ms;
        uint32_t npchs = active_pch ? active_pch->num_pchs : 0u;
        printf("[gpucc profile] Arch=%s TUs=%u Waves=%u Funcs=%u Tokens=%u PP=%.2fMB Code=%.1fKB%s%s\n",
               arch_name, tot.total_tus, num_waves, tot.total_funcs, tot.total_tokens,
               tot.total_pp_bytes / 1048576.0, tot.total_code_bytes / 1024.0,
               npchs ? " [Multi-PCH]" : "",
               daemon ? " [Daemon]" : "");
        if (opt.ptx_sm) {
            printf("  sm_%d | HostVFS+H2D=%.2fms | PP=%.2fms | Lex=%.2fms | Idx=%.2fms | PTX backend wall=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                   opt.ptx_sm, tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms + tot.gpu_lex_tok_ms,
                   tot.gpu_struct_idx_ms, tot.gpu_func_parse_ir_ms, tot.d2h_ms, tot.host_write_ms);
        } else if (opt.arch == ARCH_D_IR_PIPELINE) {
            if (npchs > 0) {
                printf("  HostVFS+H2D=%.2fms | PCH(%u)=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | Object=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                       tot.host_vfs_ms, npchs, pch_build_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                       tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                       tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
                       tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
            } else {
                printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | Object=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                       tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                       tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                       tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
                       tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
            }
        } else {
            printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | Codegen=%.2fms | Object=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                   tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                   tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                   tot.gpu_func_parse_ir_ms, tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
        }
        if (opt.ptx_sm) printf("  Wall_Total=%.2fms\n", tot.total_wall_ms);
        else printf("  GPU_Total=%.2fms | Wall_Total=%.2fms\n", gpu_total, tot.total_wall_ms);
    }

    fflush(stdout);
    fflush(stderr);

    if (daemon) {
        // Release any non-cached local PCH; keep daemon->cached_pch, vfs_snap, VRAM pools, TokenStreamSoA, pinned buffers hot!
        if (local_pch_ctx.num_pchs > 0) gpu_release_multi_pch(local_pch_ctx);
        return frontend_failed ? 1 : 0;
    }

    // Fast teardown on cold start (skips ~100-170ms of CUDA context/pool teardown & C++ static destructors!)
    if (!getenv("GPUCC_CLEAN_EXIT")) {
        _exit(frontend_failed ? 1 : 0);
    }

    join_bg_pin();
    if (local_ts.d_src) cudaFree(local_ts.d_src);
    if (local_ts.d_kind) {
        cudaFree(local_ts.d_kind); cudaFree(local_ts.d_off); cudaFree(local_ts.d_len); cudaFree(local_ts.d_val);
        cudaFree(local_ts.d_flags); cudaFree(local_ts.d_match); cudaFree(local_ts.d_depth); cudaFree(local_ts.d_line);
    }
    if (d_tu_pch_id) cudaFree(d_tu_pch_id);
    gpu_release_multi_pch(local_pch_ctx);
    cudaFree(d_tus);
    if (h_pinned[0]) { if (h_pinned_registered) cudaHostUnregister(h_pinned[0]); if (h_pinned_is_mmap) ::munmap(h_pinned[0], h_pinned_cap); else cudaFreeHost(h_pinned[0]); }
    if (h_pinned[1]) { if (h_pinned_registered) cudaHostUnregister(h_pinned[1]); if (h_pinned_is_mmap) ::munmap(h_pinned[1], h_pinned_cap); else cudaFreeHost(h_pinned[1]); }
    gpu_arch_d_release_pool();
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
    return frontend_failed ? 1 : 0;
}

// ============================================================
// Resident GPU Compiler Daemon & Ultra-Fast Unix-Socket Client
// Turns 400-570ms CUDA startup into <0.5ms IPC!
// ============================================================

static constexpr uint32_t DAEMON_MAGIC = 0x47505543u; // "GPUC"
static constexpr uint32_t DCMD_COMPILE = 1u;
static constexpr uint32_t DCMD_STOP    = 2u;

static void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    b.insert(b.end(), t, t + 4);
}
static void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u32(b, (uint32_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon);
static int run_sequence(int argc, char** argv, DaemonState* existing_daemon = nullptr);

#ifdef _WIN32
static std::string normalize_win_pipe_name(const std::string& raw) {
    if (raw.rfind("\\\\.\\pipe\\", 0) == 0) return raw;
    std::string safe;
    safe.reserve(raw.size());
    for (unsigned char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
            safe.push_back((char)c);
        } else {
            safe.push_back('_');
        }
    }
    if (safe.empty()) safe = "default";
    return std::string("\\\\.\\pipe\\") + safe;
}

static std::string default_daemon_sock() {
    if (const char* e = getenv("GPUCC_DAEMON_SOCK")) {
        if (e[0]) return normalize_win_pipe_name(e);
    }
    char user[256] = {};
    DWORD ulen = (DWORD)sizeof(user);
    if (!GetUserNameA(user, &ulen) || !user[0]) {
        snprintf(user, sizeof(user), "default");
    }
    return normalize_win_pipe_name(std::string("gpucc_daemon_") + user);
}

static bool write_all_handle(HANDLE h, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        DWORD chunk = (DWORD)((n - done) > (1u << 20) ? (1u << 20) : (n - done));
        DWORD written = 0;
        if (!WriteFile(h, p + done, chunk, &written, nullptr) || written == 0) return false;
        done += written;
    }
    return true;
}

static bool read_all_handle(HANDLE h, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        DWORD chunk = (DWORD)((n - done) > (1u << 20) ? (1u << 20) : (n - done));
        DWORD got = 0;
        if (!ReadFile(h, p + done, chunk, &got, nullptr) || got == 0) return false;
        done += got;
    }
    return true;
}

static bool read_u32_handle(HANDLE h, uint32_t& out) {
    uint8_t t[4];
    if (!read_all_handle(h, t, 4)) return false;
    out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return true;
}

static bool read_str_handle(HANDLE h, std::string& out) {
    uint32_t len = 0;
    if (!read_u32_handle(h, len) || len > (64u << 20)) return false;
    out.resize(len);
    if (len > 0 && !read_all_handle(h, &out[0], len)) return false;
    return true;
}

static HANDLE connect_daemon_pipe(const std::string& pipe_name) {
    for (int attempt = 0; attempt < 5; ++attempt) {
        HANDLE h = CreateFileA(
            pipe_name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
            OPEN_EXISTING, 0, nullptr);
        if (h != INVALID_HANDLE_VALUE) return h;
        DWORD err = GetLastError();
        if (err == ERROR_PIPE_BUSY) {
            if (!WaitNamedPipeA(pipe_name.c_str(), 5000)) return INVALID_HANDLE_VALUE;
            continue;
        }
        return INVALID_HANDLE_VALUE;
    }
    return INVALID_HANDLE_VALUE;
}

static const char* const WIN_DAEMON_ENV_KEYS[] = {
    "GPUCC_TRACE", "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH",
    "GPUCC_KEEP_ASM", "GPUCC_NO_INPROC_ASM", "GPUCC_NO_TAIL_SCHED", "GPUCC_DISK_THREADS",
    "GPUCC_PARSE_MAX_WORKERS", "GPUCC_PARSE_LPW", "GPUCC_INCLUDE_DIR", "GPUCC_FULL_CORES"
};

static int run_daemon_client(int argc, char** argv, const std::string& raw_sock, bool stop_cmd) {
    std::string pipe_name = normalize_win_pipe_name(raw_sock);
    HANDLE h = connect_daemon_pipe(pipe_name);
    if (h == INVALID_HANDLE_VALUE && !stop_cmd) {
        char exe_path[4096];
        DWORD el = GetModuleFileNameA(nullptr, exe_path, (DWORD)sizeof(exe_path));
        if (el > 0 && el < sizeof(exe_path)) {
            std::string cmdline = std::string("\"") + exe_path + "\" --daemon --daemon-sock \"" + pipe_name + "\"";
            std::string prev_daemon;
            bool had_daemon_env = false;
            if (const char* e = getenv("GPUCC_DAEMON")) { had_daemon_env = true; prev_daemon = e; }
            unsetenv("GPUCC_DAEMON");

            STARTUPINFOA si{};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi{};
            std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
            mutable_cmd.push_back('\0');
            BOOL ok = CreateProcessA(
                exe_path, mutable_cmd.data(), nullptr, nullptr, FALSE,
                DETACHED_PROCESS | CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
            if (had_daemon_env) setenv("GPUCC_DAEMON", prev_daemon.c_str(), 1);
            if (ok) {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                for (int tries = 0; tries < 1500; ++tries) {
                    Sleep(10);
                    h = connect_daemon_pipe(pipe_name);
                    if (h != INVALID_HANDLE_VALUE) break;
                }
            }
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (stop_cmd) return 0;
        fprintf(stderr, "gpucc --client: cannot connect to daemon at %s\n", pipe_name.c_str());
        return 1;
    }

    std::vector<uint8_t> req;
    req.reserve(1024);
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, stop_cmd ? DCMD_STOP : DCMD_COMPILE);

    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = _getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        write_str(req, cwd);

        std::vector<std::pair<std::string, std::string>> envs;
        for (const char* k : WIN_DAEMON_ENV_KEYS) {
            if (const char* v = getenv(k)) envs.emplace_back(k, v);
        }
        write_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { write_str(req, kv.first); write_str(req, kv.second); }

        write_u32(req, (uint32_t)argc);
        for (int i = 0; i < argc; i++) write_str(req, argv[i]);
    }

    if (!write_all_handle(h, req.data(), req.size())) {
        CloseHandle(h);
        return 1;
    }
    FlushFileBuffers(h);

    uint32_t rc_u = 1;
    std::string out_s, err_s;
    if (!read_u32_handle(h, rc_u) || !read_str_handle(h, out_s) || !read_str_handle(h, err_s)) {
        CloseHandle(h);
        return 1;
    }
    CloseHandle(h);
    if (!out_s.empty()) fwrite(out_s.data(), 1, out_s.size(), stdout);
    if (!err_s.empty()) fwrite(err_s.data(), 1, err_s.size(), stderr);
    fflush(stdout);
    fflush(stderr);
    return (int)(int32_t)rc_u;
}

static int run_daemon_server(const std::string& raw_sock) {
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
    std::string pipe_name = normalize_win_pipe_name(raw_sock);

    DaemonState daemon;
    daemon.init_once();

    HANDLE hPipe = CreateNamedPipeA(
        pipe_name.c_str(),
        PIPE_ACCESS_DUPLEX,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        1, 65536, 65536, 0, nullptr);
    if (hPipe == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "gpucc --daemon: CreateNamedPipeA(%s) failed (err=%lu)\n",
                pipe_name.c_str(), (unsigned long)GetLastError());
        return 1;
    }

    char tmp_dir[MAX_PATH] = {};
    char out_path[MAX_PATH] = {}, err_path[MAX_PATH] = {};
    if (!GetTempPathA(MAX_PATH, tmp_dir) ||
        !GetTempFileNameA(tmp_dir, "gpo", 0, out_path) ||
        !GetTempFileNameA(tmp_dir, "gpe", 0, err_path)) {
        fprintf(stderr, "gpucc --daemon: failed to create capture temp files\n");
        CloseHandle(hPipe);
        return 1;
    }
    int fd_out = _open(out_path, _O_RDWR | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
    int fd_err = _open(err_path, _O_RDWR | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
    int orig_out = _dup(1);
    int orig_err = _dup(2);
    if (fd_out < 0 || fd_err < 0 || orig_out < 0 || orig_err < 0) {
        fprintf(stderr, "gpucc --daemon: failed to open capture descriptors\n");
        if (fd_out >= 0) _close(fd_out);
        if (fd_err >= 0) _close(fd_err);
        if (orig_out >= 0) _close(orig_out);
        if (orig_err >= 0) _close(orig_err);
        DeleteFileA(out_path);
        DeleteFileA(err_path);
        CloseHandle(hPipe);
        return 1;
    }

    char base_cwd[4096] = {};
    _getcwd(base_cwd, sizeof(base_cwd));

    while (true) {
        BOOL connected = ConnectNamedPipe(hPipe, nullptr) ? TRUE : (GetLastError() == ERROR_PIPE_CONNECTED);
        if (!connected) break;

        uint32_t magic = 0, cmd = 0;
        if (!read_u32_handle(hPipe, magic) || magic != DAEMON_MAGIC || !read_u32_handle(hPipe, cmd)) {
            DisconnectNamedPipe(hPipe);
            continue;
        }
        if (cmd == DCMD_STOP) {
            std::vector<uint8_t> resp;
            write_u32(resp, 0);
            write_str(resp, "");
            write_str(resp, "");
            write_all_handle(hPipe, resp.data(), resp.size());
            FlushFileBuffers(hPipe);
            DisconnectNamedPipe(hPipe);
            break;
        }
        if (cmd != DCMD_COMPILE) {
            DisconnectNamedPipe(hPipe);
            continue;
        }

        std::string cwd;
        uint32_t nenv = 0, rargc = 0;
        if (!read_str_handle(hPipe, cwd) || !read_u32_handle(hPipe, nenv)) {
            DisconnectNamedPipe(hPipe);
            continue;
        }
        std::vector<std::pair<std::string, std::string>> envs(nenv);
        bool ok = true;
        for (uint32_t i = 0; i < nenv && ok; i++) {
            ok = read_str_handle(hPipe, envs[i].first) && read_str_handle(hPipe, envs[i].second);
        }
        if (ok) ok = read_u32_handle(hPipe, rargc);
        std::vector<std::string> args(rargc);
        for (uint32_t i = 0; i < rargc && ok; i++) ok = read_str_handle(hPipe, args[i]);
        if (!ok) {
            DisconnectNamedPipe(hPipe);
            continue;
        }

        for (const char* k : WIN_DAEMON_ENV_KEYS) unsetenv(k);
        for (const auto& kv : envs) setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (!cwd.empty()) { int cr = _chdir(cwd.c_str()); (void)cr; }

        _chsize_s(fd_out, 0); _lseek(fd_out, 0, SEEK_SET);
        _chsize_s(fd_err, 0); _lseek(fd_err, 0, SEEK_SET);
        fflush(stdout); fflush(stderr);
        _dup2(fd_out, 1);
        if (!getenv("GPUCC_DAEMON_DEBUG")) _dup2(fd_err, 2);

        std::vector<char*> cargv(rargc);
        bool has_next = false;
        for (uint32_t i = 0; i < rargc; i++) {
            cargv[i] = &args[i][0];
            if (i > 0 && args[i] == "--next") has_next = true;
        }

        int rc = 1;
        if (has_next) {
            rc = run_sequence((int)rargc, cargv.data(), &daemon);
        } else {
            CliOpts opt;
            opt.compile_flags |= CF_TARGET_WIN64;
            if (!parse_cli_opts((int)rargc, cargv.data(), opt)) {
                print_usage(opt.show_help ? stdout : stderr);
                rc = opt.show_help ? 0 : 1;
            } else if (opt.arch != ARCH_D_IR_PIPELINE || !opt.emit_archive.empty() || !opt.link_flags.empty()) {
                fprintf(stderr, "gpucc: Windows requires arch D and direct .obj/.lib link inputs\n");
                rc = 1;
            } else {
                rc = run_compile_and_link(opt, &daemon);
            }
        }

        fflush(stdout); fflush(stderr);
        _dup2(orig_out, 1);
        _dup2(orig_err, 2);
        if (base_cwd[0]) { int cr = _chdir(base_cwd); (void)cr; }

        auto read_capture = [](int fd) -> std::string {
            long sz = _lseek(fd, 0, SEEK_END);
            std::string s;
            if (sz > 0) {
                s.resize((size_t)sz);
                _lseek(fd, 0, SEEK_SET);
                size_t done = 0;
                while (done < (size_t)sz) {
                    int got = _read(fd, &s[done], (unsigned)((size_t)sz - done));
                    if (got <= 0) break;
                    done += (size_t)got;
                }
                s.resize(done);
            }
            return s;
        };
        std::string out_s = read_capture(fd_out);
        std::string err_s = read_capture(fd_err);

        std::vector<uint8_t> resp;
        resp.reserve(16 + out_s.size() + err_s.size());
        write_u32(resp, (uint32_t)(int32_t)rc);
        write_str(resp, out_s);
        write_str(resp, err_s);
        write_all_handle(hPipe, resp.data(), resp.size());
        FlushFileBuffers(hPipe);
        DisconnectNamedPipe(hPipe);
    }

    _close(fd_out); _close(fd_err);
    _close(orig_out); _close(orig_err);
    DeleteFileA(out_path);
    DeleteFileA(err_path);
    CloseHandle(hPipe);
    _exit(0);
}
#else
static std::string default_daemon_sock() {
    if (const char* e = getenv("GPUCC_DAEMON_SOCK")) {
        if (e[0]) return std::string(e);
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "/tmp/gpucc_daemon_%u.sock", (unsigned)getuid());
    return std::string(buf);
}

static bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static bool read_u32_fd(int fd, uint32_t& out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return false;
    out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return true;
}
static bool read_str_fd(int fd, std::string& out) {
    uint32_t len = 0;
    if (!read_u32_fd(fd, len) || len > (64u << 20)) return false;
    out.resize(len);
    if (len > 0 && !read_all_fd(fd, &out[0], len)) return false;
    return true;
}

static int connect_daemon_sock(const std::string& sock_path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) { ::close(fd); return -1; }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static int run_daemon_client(int argc, char** argv, const std::string& sock_path, bool stop_cmd) {
    int fd = connect_daemon_sock(sock_path);
    if (fd < 0 && !stop_cmd) {
        // Auto-spawn detached resident daemon in background!
        char exe_path[4096];
        ssize_t el = ::readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
        if (el > 0) {
            exe_path[el] = '\0';
            pid_t pid = ::fork();
            if (pid == 0) {
                ::setsid();
                int devnull = ::open("/dev/null", O_RDWR);
                if (devnull >= 0) {
                    ::dup2(devnull, STDIN_FILENO);
                    ::dup2(devnull, STDOUT_FILENO);
                    ::dup2(devnull, STDERR_FILENO);
                    if (devnull > 2) ::close(devnull);
                }
                ::unsetenv("GPUCC_DAEMON");
                char* dargv[] = { exe_path, (char*)"--daemon", (char*)"--daemon-sock", (char*)sock_path.c_str(), nullptr };
                ::execv(exe_path, dargv);
                _exit(127);
            }
            // Wait up to 10s for daemon socket to come up
            for (int tries = 0; tries < 2000; tries++) {
                usleep(5000);
                fd = connect_daemon_sock(sock_path);
                if (fd >= 0) break;
            }
        }
    }
    if (fd < 0) {
        if (stop_cmd) return 0; // already stopped
        fprintf(stderr, "gpucc --client: cannot connect to daemon at %s\n", sock_path.c_str());
        return 1;
    }

    std::vector<uint8_t> req;
    req.reserve(1024);
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, stop_cmd ? DCMD_STOP : DCMD_COMPILE);

    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        write_str(req, cwd);

        static const char* ENV_KEYS[] = {
            "GPUCC_TRACE", "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH",
            "GPUCC_KEEP_ASM", "GPUCC_NO_INPROC_ASM", "GPUCC_NO_TAIL_SCHED", "GPUCC_DISK_THREADS"
        };
        std::vector<std::pair<std::string, std::string>> envs;
        for (const char* k : ENV_KEYS) {
            if (const char* v = getenv(k)) envs.emplace_back(k, v);
        }
        write_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { write_str(req, kv.first); write_str(req, kv.second); }

        write_u32(req, (uint32_t)argc);
        for (int i = 0; i < argc; i++) write_str(req, argv[i]);
    }

    if (!write_all_fd(fd, req.data(), req.size())) {
        ::close(fd);
        return 1;
    }

    uint32_t rc_u = 1;
    std::string out_s, err_s;
    if (!read_u32_fd(fd, rc_u) || !read_str_fd(fd, out_s) || !read_str_fd(fd, err_s)) {
        ::close(fd);
        return 1;
    }
    ::close(fd);
    if (!out_s.empty()) write_all_fd(STDOUT_FILENO, out_s.data(), out_s.size());
    if (!err_s.empty()) write_all_fd(STDERR_FILENO, err_s.data(), err_s.size());
    _exit((int)(int32_t)rc_u);
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon);

static int run_daemon_server(const std::string& sock_path) {
    signal(SIGPIPE, SIG_IGN);
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    DaemonState daemon;
    daemon.init_once();

    ::unlink(sock_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { perror("gpucc --daemon socket"); return 1; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        fprintf(stderr, "gpucc --daemon: socket path too long\n");
        ::close(srv);
        return 1;
    }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("gpucc --daemon bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 64) != 0) {
        perror("gpucc --daemon listen");
        ::close(srv);
        return 1;
    }

    int orig_out = ::dup(STDOUT_FILENO);
    int orig_err = ::dup(STDERR_FILENO);
    int mf_out = (int)::syscall(SYS_memfd_create, "gpucc_out", 0);
    int mf_err = (int)::syscall(SYS_memfd_create, "gpucc_err", 0);

    static const char* ENV_KEYS[] = {
        "GPUCC_TRACE", "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH",
        "GPUCC_KEEP_ASM", "GPUCC_NO_INPROC_ASM", "GPUCC_NO_TAIL_SCHED", "GPUCC_DISK_THREADS"
    };

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        uint32_t magic = 0, cmd = 0;
        if (!read_u32_fd(cfd, magic) || magic != DAEMON_MAGIC || !read_u32_fd(cfd, cmd)) {
            ::close(cfd);
            continue;
        }
        if (cmd == DCMD_STOP) {
            std::vector<uint8_t> resp;
            write_u32(resp, 0);
            write_str(resp, "");
            write_str(resp, "");
            write_all_fd(cfd, resp.data(), resp.size());
            ::close(cfd);
            break;
        }
        if (cmd != DCMD_COMPILE) { ::close(cfd); continue; }

        std::string cwd;
        uint32_t nenv = 0, rargc = 0;
        if (!read_str_fd(cfd, cwd) || !read_u32_fd(cfd, nenv)) { ::close(cfd); continue; }
        std::vector<std::pair<std::string, std::string>> envs(nenv);
        bool ok = true;
        for (uint32_t i = 0; i < nenv && ok; i++) ok = read_str_fd(cfd, envs[i].first) && read_str_fd(cfd, envs[i].second);
        if (ok) ok = read_u32_fd(cfd, rargc);
        std::vector<std::string> args(rargc);
        for (uint32_t i = 0; i < rargc && ok; i++) ok = read_str_fd(cfd, args[i]);
        if (!ok) { ::close(cfd); continue; }

        // Apply client env & cwd
        for (const char* k : ENV_KEYS) ::unsetenv(k);
        for (const auto& kv : envs) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (!cwd.empty()) { int cr = ::chdir(cwd.c_str()); (void)cr; }

        // Capture stdout & stderr into persistent zero-deadlock in-RAM memfds (zero memfd_create per call!)
        if (::ftruncate(mf_out, 0) != 0) {}
        ::lseek(mf_out, 0, SEEK_SET);
        if (::ftruncate(mf_err, 0) != 0) {}
        ::lseek(mf_err, 0, SEEK_SET);
        fflush(stdout); fflush(stderr);
        ::dup2(mf_out, STDOUT_FILENO);
        if (!getenv("GPUCC_DAEMON_DEBUG")) ::dup2(mf_err, STDERR_FILENO);

        std::vector<char*> cargv(rargc);
        for (uint32_t i = 0; i < rargc; i++) cargv[i] = &args[i][0];
        CliOpts opt;
        int rc = 1;
        if (!parse_cli_opts((int)rargc, cargv.data(), opt)) {
            print_usage(opt.show_help ? stdout : stderr);
            rc = opt.show_help ? 0 : 1;
        } else {
            rc = run_compile_and_link(opt, &daemon);
        }

        fflush(stdout); fflush(stderr);
        ::dup2(orig_out, STDOUT_FILENO);
        ::dup2(orig_err, STDERR_FILENO);

        auto read_memfd = [](int mfd) -> std::string {
            off_t sz = ::lseek(mfd, 0, SEEK_END);
            std::string s;
            if (sz > 0) {
                s.resize((size_t)sz);
                ::lseek(mfd, 0, SEEK_SET);
                read_all_fd(mfd, &s[0], (size_t)sz);
            }
            return s;
        };
        std::string out_s = read_memfd(mf_out);
        std::string err_s = read_memfd(mf_err);

        std::vector<uint8_t> resp;
        resp.reserve(16 + out_s.size() + err_s.size());
        write_u32(resp, (uint32_t)(int32_t)rc);
        write_str(resp, out_s);
        write_str(resp, err_s);
        write_all_fd(cfd, resp.data(), resp.size());
        ::close(cfd);
    }

    ::close(srv);
    ::unlink(sock_path.c_str());
    _exit(0);
}


#endif
static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon) {
    bool auto_link = !opt.compile_only && opt.out_dir.empty() && opt.emit_archive.empty() &&
                     !has_suffix(opt.out_file, ".obj") && !has_suffix(opt.out_file, ".o");
    if (!auto_link) {
        return run_compile(opt, daemon);
    }

    static std::atomic<uint64_t> link_seq{0};

#ifdef _WIN32
    auto tmp = std::filesystem::temp_directory_path() /
        ("gpucc_link_" + std::to_string(_getpid()) + "_" + std::to_string(link_seq++));
    if (!std::filesystem::create_directory(tmp)) return 1;
    std::string tmp_dir = tmp.generic_string();
#else
    std::string tmp_dir = "/tmp/gpucc_link_" + std::to_string(::getpid()) + "_" +
                          std::to_string(link_seq.fetch_add(1, std::memory_order_relaxed));

#endif
    CliOpts comp_opt = opt;
    comp_opt.compile_only = true;
    comp_opt.out_file.clear();
    comp_opt.out_dir = tmp_dir;

    // Prevent run_compile from calling _exit(0) before we invoke the linker
    bool had_clean_exit = (getenv("GPUCC_CLEAN_EXIT") != nullptr);
    if (!daemon && !had_clean_exit) setenv("GPUCC_CLEAN_EXIT", "1", 1);
    int rc = run_compile(comp_opt, daemon);
    if (!daemon && !had_clean_exit) unsetenv("GPUCC_CLEAN_EXIT");

    if (rc == 0) {
        std::unordered_map<std::string, int> stem_counts;
        for (const auto& p : comp_opt.inputs) stem_counts[fast_stem(p)]++;
        std::vector<std::string> objs;
        objs.reserve(comp_opt.inputs.size());
        for (uint32_t i = 0; i < (uint32_t)comp_opt.inputs.size(); i++) {
            std::string full, rel;
            make_obj_names(comp_opt.inputs[i], tmp_dir, i, stem_counts[fast_stem(comp_opt.inputs[i])] > 1, full, rel);
            objs.push_back(std::move(full));
        }


#ifdef _WIN32
        std::vector<std::string> args = {"link.exe", "/nologo", "/subsystem:console",
            "/defaultlib:libcmt", "/defaultlib:legacy_stdio_definitions",
            "\"/out:" + (opt.out_file.empty() ? "a.exe" : opt.out_file) + "\""};
        for (auto& o : objs) args.push_back("\"" + o + "\"");
        for (auto& o : opt.link_inputs) args.push_back("\"" + o + "\"");
        std::vector<const char*> av;
        for (auto& a : args) av.push_back(a.c_str());
        av.push_back(nullptr);
        rc = (int)_spawnvp(_P_WAIT, "link.exe", av.data());
        if (rc < 0) perror("gpucc: link.exe");
#else
        std::string exe_out = opt.out_file.empty() ? "a.out" : opt.out_file;
        std::vector<std::string> args = { "cc" };
        for (const auto& o : objs) args.push_back(o);
        for (const auto& li : opt.link_inputs) args.push_back(li);
        args.push_back("-o");
        args.push_back(exe_out);
        for (const auto& lf : opt.link_flags) args.push_back(lf);

        std::vector<char*> argv_c;
        argv_c.reserve(args.size() + 1);
        for (auto& s : args) argv_c.push_back(&s[0]);
        argv_c.push_back(nullptr);

        pid_t pid = ::fork();
        if (pid == 0) {
            ::execvp("cc", argv_c.data());
            perror("gpucc: failed to invoke linker (cc)");
            _exit(127);
        } else if (pid > 0) {
            int status = 0;
            ::waitpid(pid, &status, 0);
            rc = (WIFEXITED(status)) ? WEXITSTATUS(status) : 1;
        } else {
            perror("gpucc: fork failed");
            rc = 1;
        }
#endif

    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    if (!daemon && !had_clean_exit) _exit(rc);
    return rc;
}

#include "host_cpp.hpp"

// ============================================================
// Heterogeneous Multi-GPU SLI Orchestrator (--multi-gpu / --sli)
// Isolates each GPU in its own worker process (CUDA_VISIBLE_DEVICES=<uuid>)
// so RTX 3080 (SM 86) and RTX 5060 Ti (SM 120) compile C/C++/CUDA concurrently
// with zero VRAM cache contention and weighted load balancing.
// ============================================================
static std::string quote_win_arg(const std::string& s) {
    bool need = s.empty() || s.find_first_of(" \t\"") != std::string::npos;
    if (!need) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

static int spawn_gpu_worker(const std::string& gpu_uuid, const std::vector<std::string>& args, bool detached = false) {
#ifdef _WIN32
    char exe_path[4096];
    DWORD el = GetModuleFileNameA(nullptr, exe_path, (DWORD)sizeof(exe_path));
    if (el == 0 || el >= sizeof(exe_path)) return 1;

    std::string cmdline = quote_win_arg(exe_path);
    for (size_t i = 1; i < args.size(); ++i) {
        cmdline.push_back(' ');
        cmdline += quote_win_arg(args[i]);
    }

    // Build thread-safe isolated environment block with CUDA_VISIBLE_DEVICES=<uuid>
    // and without GPUCC_MULTI_GPU to prevent recursive fan-out.
    std::vector<char> env_block;
    LPCH raw_env = GetEnvironmentStringsA();
    if (raw_env) {
        for (const char* p = raw_env; *p; p += strlen(p) + 1) {
            std::string entry(p);
            size_t eq = entry.find('=');
            std::string key = (eq == std::string::npos) ? entry : entry.substr(0, eq);
            std::string upper = key;
            for (char& c : upper) if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
            if (upper == "CUDA_VISIBLE_DEVICES" || upper == "GPUCC_MULTI_GPU" || upper == "GPUCC_DAEMON")
                continue;
            env_block.insert(env_block.end(), entry.begin(), entry.end());
            env_block.push_back('\0');
        }
        FreeEnvironmentStringsA(raw_env);
    }
    std::string vis = "CUDA_VISIBLE_DEVICES=" + gpu_uuid;
    env_block.insert(env_block.end(), vis.begin(), vis.end());
    env_block.push_back('\0');
    env_block.push_back('\0');

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');
    DWORD flags = detached ? (DETACHED_PROCESS | CREATE_NO_WINDOW) : 0;
    if (!CreateProcessA(exe_path, mutable_cmd.data(), nullptr, nullptr, detached ? FALSE : TRUE,
                        flags, env_block.data(), nullptr, &si, &pi)) {
        fprintf(stderr, "gpucc --multi-gpu: CreateProcessA failed (err=%lu)\n", (unsigned long)GetLastError());
        return 1;
    }
    if (detached) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 0;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int)exit_code;
#else
    char exe_path[4096];
    ssize_t el = ::readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (el <= 0) return 1;
    exe_path[el] = '\0';
    pid_t pid = ::fork();
    if (pid == 0) {
        if (detached) {
            ::setsid();
            int dn = ::open("/dev/null", O_RDWR);
            if (dn >= 0) { ::dup2(dn, 0); ::dup2(dn, 1); ::dup2(dn, 2); if (dn > 2) ::close(dn); }
        }
        ::setenv("CUDA_VISIBLE_DEVICES", gpu_uuid.c_str(), 1);
        ::unsetenv("GPUCC_MULTI_GPU");
        ::unsetenv("GPUCC_DAEMON");
        std::vector<char*> av;
        av.push_back(exe_path);
        for (size_t i = 1; i < args.size(); ++i) av.push_back(const_cast<char*>(args[i].c_str()));
        av.push_back(nullptr);
        ::execv(exe_path, av.data());
        _exit(127);
    }
    if (pid < 0) return 1;
    if (detached) return 0;
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
#endif
}

static int dispatch_gpu_daemon_worker(
    const std::string& gpu_uuid,
    const std::string& worker_sock,
    const std::vector<std::string>& args,
    bool stop_cmd)
{
#ifdef _WIN32
    std::string pipe_name = normalize_win_pipe_name(worker_sock);
    HANDLE h = connect_daemon_pipe(pipe_name);
    if (h == INVALID_HANDLE_VALUE && !stop_cmd) {
        std::vector<std::string> dargs = {args.empty() ? "gpucc" : args[0], "--daemon", "--daemon-sock", pipe_name};
        if (spawn_gpu_worker(gpu_uuid, dargs, true) == 0) {
            for (int tries = 0; tries < 1500; ++tries) {
                Sleep(10);
                h = connect_daemon_pipe(pipe_name);
                if (h != INVALID_HANDLE_VALUE) break;
            }
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (stop_cmd) return 0;
        fprintf(stderr, "gpucc --multi-gpu --client: cannot connect to worker daemon %s\n", pipe_name.c_str());
        return 1;
    }

    std::vector<uint8_t> req;
    req.reserve(1024);
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, stop_cmd ? DCMD_STOP : DCMD_COMPILE);
    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = _getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        write_str(req, cwd);
        std::vector<std::pair<std::string, std::string>> envs;
        for (const char* k : WIN_DAEMON_ENV_KEYS) {
            if (const char* v = getenv(k)) envs.emplace_back(k, v);
        }
        write_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { write_str(req, kv.first); write_str(req, kv.second); }
        write_u32(req, (uint32_t)args.size());
        for (const auto& a : args) write_str(req, a);
    }
    if (!write_all_handle(h, req.data(), req.size())) { CloseHandle(h); return 1; }
    FlushFileBuffers(h);
    uint32_t rc_u = 1;
    std::string out_s, err_s;
    if (!read_u32_handle(h, rc_u) || !read_str_handle(h, out_s) || !read_str_handle(h, err_s)) {
        CloseHandle(h);
        return 1;
    }
    CloseHandle(h);
    static std::mutex io_mu;
    if (!out_s.empty() || !err_s.empty()) {
        std::lock_guard<std::mutex> lk(io_mu);
        if (!out_s.empty()) fwrite(out_s.data(), 1, out_s.size(), stdout);
        if (!err_s.empty()) fwrite(err_s.data(), 1, err_s.size(), stderr);
        fflush(stdout); fflush(stderr);
    }
    return (int)(int32_t)rc_u;
#else
    (void)worker_sock;
    if (stop_cmd) return 0;
    return spawn_gpu_worker(gpu_uuid, args, false);
#endif
}

static int stop_multi_gpu_daemons(const std::string& base_sock) {
    gpucc::HeteroGpuCluster cluster;
    if (!cluster.probe_fast()) return 0;
    int rc = 0;
    for (const auto& d : cluster.devices) {
        std::string wsock = base_sock + "_gpu" + std::to_string(d.ordinal);
        int r = dispatch_gpu_daemon_worker(d.uuid_str, wsock, {}, true);
        if (r != 0) rc = r;
    }
    return rc;
}

static bool is_compilable_source_arg(const std::string& a) {
    if (a.empty() || a[0] == '-') return false;
    return has_suffix(a, ".c") || has_suffix(a, ".i") ||
           has_suffix(a, ".cpp") || has_suffix(a, ".cc") || has_suffix(a, ".cxx") ||
           has_suffix(a, ".cu") || has_suffix(a, ".cuh") ||
           has_suffix(a, ".hip.h") || has_suffix(a, ".hip.cpp");
}

static int run_multi_gpu_sli(int argc, char** argv, bool use_daemon, const std::string& base_sock) {
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
    gpucc::HeteroGpuCluster cluster;
    if (use_daemon) {
        if (!cluster.probe_fast()) return -1;
    } else {
        if (!cluster.probe((const void*)compiler_image_probe)) return -1;
    }
    auto devs = cluster.compatible_devices();
    if (devs.size() < 2) return -1; // fallback to single-GPU path

    bool trace = (getenv("GPUCC_TRACE") != nullptr);
    bool profile = false;
    bool has_next = false, has_next_unit = false, has_outdir = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--next")) has_next = true;
        else if (!strcmp(argv[i], "--next-unit")) has_next_unit = true;
        else if (!strcmp(argv[i], "--outdir")) has_outdir = true;
        else if (!strcmp(argv[i], "--profile")) profile = true;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<std::string>> gpu_cmds(devs.size());

    if (has_next) {
        // Split --next jobs across heterogeneous GPUs weighted by SLI throughput.
        std::vector<std::vector<std::string>> jobs;
        std::vector<std::string> cur;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--multi-gpu") || !strcmp(argv[i], "--sli") ||
                !strcmp(argv[i], "--client")) continue;
            if (!strcmp(argv[i], "--daemon-sock") && i + 1 < argc) { ++i; continue; }
            if (!strcmp(argv[i], "--next")) {
                if (!cur.empty()) { jobs.push_back(std::move(cur)); cur.clear(); }
                continue;
            }
            cur.push_back(argv[i]);
        }
        if (!cur.empty()) jobs.push_back(std::move(cur));
        if (jobs.size() < 2) return -1;

        std::vector<double> load(devs.size(), 0.0);
        for (const auto& job : jobs) {
            size_t best = 0;
            for (size_t g = 1; g < devs.size(); ++g) {
                if (load[g] / devs[g]->sli_weight < load[best] / devs[best]->sli_weight) best = g;
            }
            if (gpu_cmds[best].empty()) gpu_cmds[best].push_back(argv[0]);
            else gpu_cmds[best].push_back("--next");
            gpu_cmds[best].insert(gpu_cmds[best].end(), job.begin(), job.end());
            load[best] += 1.0;
        }
    } else if (has_outdir && !has_next_unit) {
        // Partition multi-file --outdir batch across heterogeneous GPUs by file size / SLI weight.
        std::vector<std::string> common_flags;
        std::vector<std::pair<uint64_t, std::string>> sources;
        common_flags.push_back(argv[0]);
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--multi-gpu" || a == "--sli" || a == "--client") continue;
            if (a == "--daemon-sock" && i + 1 < argc) { ++i; continue; }
            if (a == "-o" || a == "--outdir" || a == "-I" || a == "-isystem" ||
                a == "-D" || a == "-include" || a == "--batch-size") {
                common_flags.push_back(a);
                if (i + 1 < argc) common_flags.push_back(argv[++i]);
                continue;
            }
            if (is_compilable_source_arg(a)) {
                std::error_code ec;
                uint64_t sz = std::filesystem::file_size(a, ec);
                if (ec || sz == 0) sz = 1024;
                sources.emplace_back(sz, a);
            } else {
                common_flags.push_back(a);
            }
        }
        if (sources.size() < 2) return -1;
        // Sort largest files first (LPT scheduling) for balanced heterogeneous completion.
        std::sort(sources.begin(), sources.end(),
                  [](const auto& x, const auto& y) { return x.first > y.first; });
        std::vector<double> load(devs.size(), 0.0);
        for (const auto& s : sources) {
            size_t best = 0;
            for (size_t g = 1; g < devs.size(); ++g) {
                if (load[g] / devs[g]->sli_weight < load[best] / devs[best]->sli_weight) best = g;
            }
            if (gpu_cmds[best].empty()) gpu_cmds[best] = common_flags;
            gpu_cmds[best].push_back(s.second);
            load[best] += (double)s.first;
        }
    } else {
        return -1;
    }

    int active = 0;
    for (const auto& c : gpu_cmds) if (!c.empty()) ++active;
    if (active < 2) return -1;

    if (trace || profile) {
        fprintf(stderr, "[MULTI-GPU-SLI%s] Dispatching across %d %s GPUs:\n",
                use_daemon ? "-DAEMON" : "",
                active, cluster.is_heterogeneous ? "heterogeneous" : "homogeneous");
        for (size_t g = 0; g < devs.size(); ++g) {
            if (!gpu_cmds[g].empty()) {
                fprintf(stderr, "  [GPU %d] %s (sm_%d%d, SMs=%d, weight=%.1f) -> %zu args\n",
                        devs[g]->ordinal, devs[g]->name, devs[g]->major, devs[g]->minor,
                        devs[g]->sm_count, devs[g]->sli_weight, gpu_cmds[g].size());
            }
        }
    }

    std::vector<int> rcs(devs.size(), 0);
    std::vector<double> ms(devs.size(), 0.0);
    std::vector<std::thread> workers;
    for (size_t g = 0; g < devs.size(); ++g) {
        if (gpu_cmds[g].empty()) continue;
        workers.emplace_back([&, g]() {
            auto wt0 = std::chrono::high_resolution_clock::now();
            if (use_daemon) {
                std::string wsock = base_sock + "_gpu" + std::to_string(devs[g]->ordinal);
                rcs[g] = dispatch_gpu_daemon_worker(devs[g]->uuid_str, wsock, gpu_cmds[g], false);
            } else {
                rcs[g] = spawn_gpu_worker(devs[g]->uuid_str, gpu_cmds[g], false);
            }
            auto wt1 = std::chrono::high_resolution_clock::now();
            ms[g] = std::chrono::duration<double, std::milli>(wt1 - wt0).count();
        });
    }
    for (auto& w : workers) w.join();

    auto t1 = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    int final_rc = 0;
    for (size_t g = 0; g < devs.size(); ++g) {
        if (rcs[g] != 0) final_rc = rcs[g];
        if ((trace || profile) && !gpu_cmds[g].empty()) {
            fprintf(stderr, "  [GPU %d] %s finished in %.1f ms (rc=%d)\n",
                    devs[g]->ordinal, devs[g]->name, ms[g], rcs[g]);
        }
    }
    if (trace || profile) {
        fprintf(stderr, "[MULTI-GPU-SLI] Parallel wall time: %.1f ms (rc=%d)\n", wall_ms, final_rc);
    }
    return final_rc;
}

// One CUDA context for a sequence of independently configured GPU batches.
// Parse every group before opening outputs. Do not share flags or host
// linking state, and stop before running any job after a failed compile.
static int run_sequence(int argc, char** argv, DaemonState* existing_daemon) {
    std::vector<CliOpts> jobs;
    for (int start=1, end=1; end<=argc; ++end) {
        if (end<argc && strcmp(argv[end],"--next")) continue;
        jobs.emplace_back();
        auto& opt=jobs.back();
#ifdef _WIN32
        opt.compile_flags |= CF_TARGET_WIN64;
#endif
        std::vector<char*> args{argv[0]};
        args.insert(args.end(),argv+start,argv+end);
        args.push_back(nullptr);
        if (start==end || !parse_cli_opts(int(args.size()-1),args.data(),opt) ||
            opt.host_cpp || opt.arch!=ARCH_D_IR_PIPELINE ||
            !opt.emit_archive.empty() || !opt.link_inputs.empty() || !opt.link_flags.empty() ||
            (!opt.ptx_sm && !opt.compile_only)) {
            fprintf(stderr,"gpucc: invalid --next job %zu (use -c for C/C++ or supply CUDA sources)\n",jobs.size());
            return 1;
        }
        start=end+1;
    }
    DaemonState local_state;
    DaemonState* state = existing_daemon;
    if (!state) {
        local_state.init_once(&jobs);
        state = &local_state;
    }
    for (size_t i=0;i<jobs.size();++i) {
        int rc=run_compile(jobs[i],state);
        if (rc) {
            fprintf(stderr,"gpucc: --next job %zu failed\n",i+1);
            return rc;
        }
    }
    return 0;
}

int main(int argc, char** argv) {

#ifdef _WIN32
    _set_fmode(_O_BINARY);
#endif
    // Check daemon / client / stop mode BEFORE any CUDA initialization (client takes <0.5ms!)
    bool is_daemon = false, is_client = false, is_stop = false, no_daemon = false;
    bool p2p_info = false, p2p_test = false, multi_gpu = false;
    std::string sock_path = default_daemon_sock();
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--daemon") is_daemon = true;
        else if (a == "--client") is_client = true;
        else if (a == "--daemon-stop") is_stop = true;
        else if (a == "--no-daemon") no_daemon = true;
        else if (a == "--p2p-info") p2p_info = true;
        else if (a == "--p2p-test") p2p_test = true;
        else if (a == "--multi-gpu" || a == "--sli") multi_gpu = true;
        else if (a == "--full-cores") setenv("GPUCC_FULL_CORES", "1", 1);
        else if (a == "--daemon-sock" && i + 1 < argc) sock_path = argv[++i];
    }
    if (!multi_gpu) {
        const char* env_mg = getenv("GPUCC_MULTI_GPU");
        if (env_mg && env_mg[0] && env_mg[0] != '0') multi_gpu = true;
    }
    if (p2p_info) {
        setenv("CUDA_MODULE_LOADING", "LAZY", 0);
        gpucc::HeteroGpuCluster cluster;
        if (!cluster.probe((const void*)compiler_image_probe)) {
            fprintf(stderr, "gpucc --p2p-info: no CUDA devices found\n");
            return 1;
        }
        cluster.print_topology(stdout);
        return 0;
    }
    if (p2p_test) {
        setenv("CUDA_MODULE_LOADING", "LAZY", 0);
        return gpucc::run_p2p_self_test((const void*)compiler_image_probe);
    }
    if (!no_daemon && !is_daemon && !is_stop && !is_client) {
        const char* env_d = getenv("GPUCC_DAEMON");
        if (env_d && env_d[0] && env_d[0] != '0') is_client = true;
    }
    if (no_daemon) is_client = false;
    if (multi_gpu && is_stop) {
        return stop_multi_gpu_daemons(sock_path);
    }
    if (multi_gpu && !is_daemon && !is_stop) {
        int mrc = run_multi_gpu_sli(argc, argv, is_client, sock_path);
        if (mrc >= 0) {
            fflush(nullptr);
            _exit(mrc);
        }
    }

    if (is_stop)   return run_daemon_client(argc, argv, sock_path, true);
    for (int i=1;i<argc;++i) if (!strcmp(argv[i],"--cxx-backend=host")) is_client=false;
    if (is_client) return run_daemon_client(argc, argv, sock_path, false);
    if (is_daemon) return run_daemon_server(sock_path);
    // Enable lazy CUDA module loading BEFORE first CUDA runtime call!
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    for (int i=1;i<argc;++i) {
        if (!strcmp(argv[i],"--next")) {
            int rc=run_sequence(argc,argv);
            fflush(nullptr);
            _exit(rc);
        }
    }

    CliOpts opt;
#ifdef _WIN32
    opt.compile_flags |= CF_TARGET_WIN64;
#endif
    if (!parse_cli_opts(argc, argv, opt)) {
        print_usage(opt.show_help ? stdout : stderr);
        return opt.show_help ? 0 : 1;
    }

#ifdef _WIN32
    if (opt.arch != ARCH_D_IR_PIPELINE || !opt.emit_archive.empty() || !opt.link_flags.empty()) {
        fprintf(stderr, "gpucc: Windows requires arch D and direct .obj/.lib link inputs\n");
        return 1;
    }
#endif
    if (opt.host_cpp) return host_cpp::compile(opt);
    return run_compile_and_link(opt, nullptr);
}
