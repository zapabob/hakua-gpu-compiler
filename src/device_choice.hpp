#pragma once
#include <cstdint>

namespace gpucc {
constexpr int stack_bytes = 48 * 1024;

// Signed so devices with a predicted shortfall can still be ranked.
constexpr std::int64_t headroom(std::int64_t available, int sms, int threads_per_sm) {
    return available - std::int64_t(stack_bytes) * sms * threads_per_sm;
}
}
