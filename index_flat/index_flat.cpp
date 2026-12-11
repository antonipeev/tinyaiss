#include "index_flat.h"
#include "../search/topk.h"
#include <cstring>
#include <cmath>
#include <utility>
#include <limits>
#include <new>

namespace tinyaiss {

// select distance kernel based on metric
static DistanceKernel select_kernel(MetricType metric) {
    switch (metric) {
        case MetricType::L2:
            return { distance_l2, distance_l2_batch };
        case MetricType::COSINE:
            return { distance_ip, distance_ip_batch };
        default:
            return { distance_l2, distance_l2_batch };
    }
}

IndexFlat::IndexFlat(uint32_t dim_, MetricType metric_)
    : ids(nullptr), dim(dim_), ntotal(0), metric(metric_),
      kernel(select_kernel(metric_)) {
}

IndexFlat::~IndexFlat() {
    delete[] ids;
}

bool IndexFlat::add(const float* data, const int64_t* ids_in, uint64_t n) {
    if (n == 0) {
        return true;  // nothing to add
    }

    uint32_t old_ntotal = ntotal;

    // validate that we won't overflow uint32_t
    if (n > UINT32_MAX || old_ntotal > UINT32_MAX - n) {
        return false;
    }

    uint32_t new_ntotal = old_ntotal + static_cast<uint32_t>(n);

    // allocate everything before touching the index, so a failure leaves it unchanged
    AlignedMatrix new_vectors;
    if (!new_vectors.allocate(new_ntotal, dim)) {
        return false;
    }

    // an id array is needed if this call brings custom ids or one already exists
    int64_t* new_ids = nullptr;
    if (ids_in || ids) {
        new_ids = new (std::nothrow) int64_t[new_ntotal];
        if (!new_ids) {
            return false;
        }
    }

    // copy old vectors
    if (old_ntotal > 0) {
        std::memcpy(new_vectors.data, vectors.data, vectors.bytes());
    }

    // copy new vectors
    for (uint64_t i = 0; i < n; i++) {
        const float* src = data + i * dim;
        float* dst = new_vectors.row(old_ntotal + static_cast<uint32_t>(i));

        std::memcpy(dst, src, dim * sizeof(float));

        // normalize if cosine metric
        if (metric == MetricType::COSINE) {
            normalize_vector(dst, dim);
        }
    }

    // fill the id array: old rows first, then the new ones
    if (new_ids) {
        if (ids) {
            std::memcpy(new_ids, ids, old_ntotal * sizeof(int64_t));
        } else {
            // switching from sequential to custom ids: materialize the
            // sequential ids the old rows already had
            for (uint32_t i = 0; i < old_ntotal; i++) {
                new_ids[i] = static_cast<int64_t>(i);
            }
        }
        for (uint64_t i = 0; i < n; i++) {
            new_ids[old_ntotal + i] = ids_in ? ids_in[i]
                                             : static_cast<int64_t>(old_ntotal + i);
        }
        delete[] ids;
        ids = new_ids;
    }

    vectors = std::move(new_vectors);
    ntotal = new_ntotal;
    return true;
}

void IndexFlat::search(const float* queries, uint64_t nq, uint32_t k,
                       float* out_distances, int64_t* out_ids) const {
    if (ntotal == 0) {
        // initialize output with sentinel values
        for (uint64_t i = 0; i < nq * k; i++) {
            out_distances[i] = std::numeric_limits<float>::max();
            out_ids[i] = -1;
        }
        return;
    }

    // allocate normalized queries if cosine metric
    const float* query_data = queries;
    float* normalized_queries = nullptr;

    if (metric == MetricType::COSINE) {
        normalized_queries = new float[nq * dim];
        for (uint64_t i = 0; i < nq; i++) {
            std::memcpy(normalized_queries + i * dim, queries + i * dim, dim * sizeof(float));
            normalize_vector(normalized_queries + i * dim, dim);
        }
        query_data = normalized_queries;
    }

    TopKHeap heap(k);

    for (uint64_t i = 0; i < nq; i++) {
        const float* query = query_data + i * dim;
        heap.reset();

        for (uint32_t j = 0; j < ntotal; j++) {
            float d = kernel.single(query, vectors.row(j), dim);

            // for cosine similarity, negate distance (we want max, heap is min)
            if (metric == MetricType::COSINE) {
                d = -d;
            }

            heap.push_if_smaller(d, get_id(j));
        }

        heap.dump_sorted(out_distances + i * k, out_ids + i * k);
    }

    delete[] normalized_queries;
}

} // namespace tinyaiss
