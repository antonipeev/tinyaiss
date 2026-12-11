#pragma once

#include <cstdint>
#include "../core/types.h"

namespace tinyaiss {

// row-major results: entry j of query q is at [q * k + j], nearest first.
// slots without a result hold id -1 and distance FLT_MAX.
// L2 distances are squared euclidean; COSINE distances are -cosine_similarity
// (in [-1, 1], so the most similar vector has the smallest distance).
struct SearchResult {
    float* distances;     // [nq × k], caller owns
    int64_t* ids;         // [nq × k], caller owns
};

struct IVFConfig {
    uint32_t nlist  = 256;
    uint32_t nprobe = 8;
};

// opaque handle
struct Index;

// threading: no call is internally parallel. concurrent search() calls on the
// same index are safe; any other call concurrent with anything else on the
// same index is not.

// --- lifecycle ---
// create new index object in memory and return pointer to it.
// returns nullptr for an unknown type or metric, dim outside [1, MAX_DIMENSION],
// or (ivf) nlist outside [1, MAX_NLIST]. ivf nprobe is clamped to [1, nlist].
Index* create_index(IndexType type, uint32_t dim, MetricType metric,
                    IVFConfig ivf_config = {});
void   destroy_index(Index* index);

// --- core operations ---
// train: required for ivf before add(). no-op (returns true) for flat.
// data: row-major float array, n vectors of dimension dim.
// ivf returns false (index unchanged) if n < nlist, the index already holds
// vectors, or data is null.
bool train(Index* index, const float* data, uint64_t n);

// add: insert vectors. ids may be nullptr for sequential ids (insertion position).
// returns false (index unchanged) for an untrained ivf index, null data,
// more than UINT32_MAX vectors in total, or allocation failure.
bool add(Index* index, const float* data, const int64_t* ids, uint64_t n);

// search: find k nearest neighbors for nq query vectors.
// allocates result arrays internally; caller must free via free_result().
// k == 0 or nq == 0 returns null arrays (still safe to free_result()).
// a null index or null queries returns all-sentinel results.
SearchResult search(const Index* index, const float* queries,
                    uint64_t nq, uint32_t k);

void free_result(SearchResult result);

// --- persistence ---
// save returns false if the file can't be written or an ivf index is untrained.
// load returns nullptr for a missing, corrupt, truncated or unsupported file.
bool   save(const Index* index, const char* path);
Index* load(const char* path);

// --- accessors (null handle: 0 / L2 / FLAT) ---
uint64_t    ntotal(const Index* index);
uint32_t    dimension(const Index* index);
MetricType  metric(const Index* index);
IndexType   index_type(const Index* index);

// --- ivf-specific ---
// nprobe is clamped to [1, nlist]; ignored for flat (get_nprobe returns 0).
void     set_nprobe(Index* index, uint32_t nprobe);
uint32_t get_nprobe(const Index* index);

} // namespace tinyaiss
