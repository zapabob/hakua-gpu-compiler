// Embedded inside the generated group namespace. Library handles are independent
// of device selection. Resolve the context-specific function on each launch.
inline void checked(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* reason = nullptr;
    cuGetErrorString(result, &reason);
    std::fprintf(stderr, "GPUCC PTX launch: %s\n", reason ? reason : "CUDA driver error");
    std::exit(1);
}

inline CUkernel resolve(const char* name) {
    static const CUlibrary library = [] {
        CUlibrary lib;
        checked(cuLibraryLoadData(&lib, R"gpucc(@MODULE@)gpucc",
                                  nullptr, nullptr, 0, nullptr, nullptr, 0));
        return lib;
    }();
    CUkernel kernel;
    checked(cuLibraryGetKernel(&kernel, library, name));
    return kernel;
}

inline void launch(CUkernel kernel, dim3 grid, dim3 block, unsigned bytes,
                   cudaStream_t stream, void** args) {
    CUfunction fn;
    checked(cuKernelGetFunction(&fn, kernel));
    checked(cuLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                           bytes, stream, args, nullptr));
}
