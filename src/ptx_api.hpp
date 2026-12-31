#pragma once
#include "compiler_api.hpp"

struct PtxEntries {
    unsigned count, helperMask;
    bool externalMath;
    bool strict;
    bool nvccLiterals;
    bool contract;
    char names[16][96];
};

// One wave of preprocessed CUDA translation units, optional self-contained C++ launch header.
bool gpu_emit_ptx(const TokenStreamSoA& ts, const TuDesc* tus, unsigned count, int sm, bool emitHost, bool deviceOnly, const PtxEntries& entries, const PtxEntries* selections, CompiledObjResult& output, CompileProfile& profile);
