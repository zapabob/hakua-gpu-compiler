#pragma once
#include "compiler_api.hpp"

bool gpu_lower_cpp(TokenStreamSoA& ts, TuDesc* tu, unsigned count, CompileProfile& profile, bool msvcFreeFunctions);
bool gpu_reindex_cpp(TokenStreamSoA& ts, TuDesc* tu, unsigned count, CompileProfile& profile);
