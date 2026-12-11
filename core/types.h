#pragma once

#include <cstdint>

namespace tinyaiss {

// metric types supported
enum class MetricType : uint32_t {
    L2 = 0,
    COSINE = 1,
};

// index types
enum class IndexType : uint32_t {
    FLAT = 0,
    IVF = 1,
};

// limits shared by create_index() and load(), so that every index the api
// can create can also be saved and loaded again
constexpr uint32_t MAX_DIMENSION = 65536;
constexpr uint32_t MAX_NLIST     = 1000000;

} // namespace tinyaiss
