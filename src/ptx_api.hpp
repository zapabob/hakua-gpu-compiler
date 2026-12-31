#pragma once
#include "compiler_api.hpp"

struct PtxEntries {
    static constexpr unsigned Capacity=64;
    unsigned long long helperMask;
    unsigned count;
    bool externalMath;
    bool strict;
    bool nvccLiterals;
    bool contract;
    char names[Capacity][96];
};

// One wave of preprocessed CUDA translation units, optional self-contained C++ launch header.
bool gpu_emit_ptx(const TokenStreamSoA& ts, const TuDesc* tus, unsigned count, int sm, bool emitHost, bool deviceOnly, const PtxEntries& entries, const PtxEntries* selections, CompiledObjResult& output, CompileProfile& profile);
