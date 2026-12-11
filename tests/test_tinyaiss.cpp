// Requirement-based tests for tinyaiss.
//
// Every test name starts with the business-requirement ID it verifies
// (BR_001_... BR_015_...). A trailing __<ID> names the audit finding a
// regression test guards (e.g. __B1). Run all tests with no argument, or only
// those whose name starts with argv[1] (CTest registers one entry per BR-ID).
//
// No test framework on purpose: the project promises zero dependencies.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "api/tinyAISS.h"
#include "index_ivf/index_ivf.h"
#include "io/serialization.h"
#include "math/distance.h"
#include "math/platform.h"
#include "search/topk.h"

using namespace tinyaiss;

// ---------------------------------------------------------------- harness ---

namespace {

struct TestCase {
    std::string name;
    void (*fn)();
};

std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

int g_failures = 0;

void fail(const char* file, int line, const std::string& msg) {
    ++g_failures;
    std::printf("    %s:%d: %s\n", file, line, msg.c_str());
}

} // namespace

namespace tinyaiss {
std::ostream& operator<<(std::ostream& os, MetricType m) {
    return os << (m == MetricType::L2 ? "L2" : m == MetricType::COSINE ? "COSINE" : "?");
}
std::ostream& operator<<(std::ostream& os, IndexType t) {
    return os << (t == IndexType::FLAT ? "FLAT" : t == IndexType::IVF ? "IVF" : "?");
}
} // namespace tinyaiss

#define TEST(name)                                          \
    static void name();                                     \
    static Registrar registrar_##name(#name, &name);        \
    static void name()

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) fail(__FILE__, __LINE__, "CHECK(" #cond ")");        \
    } while (0)

#define REQUIRE(cond)                                                     \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fail(__FILE__, __LINE__, "REQUIRE(" #cond ")");               \
            return;                                                       \
        }                                                                 \
    } while (0)

#define CHECK_EQ(a, b)                                                    \
    do {                                                                  \
        auto va_ = (a);                                                   \
        auto vb_ = (b);                                                   \
        if (!(va_ == vb_)) {                                              \
            std::ostringstream os_;                                       \
            os_ << "CHECK_EQ(" #a ", " #b "): " << va_ << " != " << vb_;  \
            fail(__FILE__, __LINE__, os_.str());                          \
        }                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                             \
    do {                                                                  \
        double va_ = (a);                                                 \
        double vb_ = (b);                                                 \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                           \
            std::ostringstream os_;                                       \
            os_ << "CHECK_NEAR(" #a ", " #b "): " << va_ << " vs " << vb_ \
                << " (tol " << (tol) << ")";                              \
            fail(__FILE__, __LINE__, os_.str());                          \
        }                                                                 \
    } while (0)

// ---------------------------------------------------------------- helpers ---

namespace {

const float FMAX = std::numeric_limits<float>::max();

using IndexHandle = std::unique_ptr<Index, void (*)(Index*)>;
IndexHandle hold(Index* p) { return IndexHandle(p, &destroy_index); }

// owns a SearchResult and remembers its shape
struct Result {
    SearchResult r;
    uint64_t nq;
    uint32_t k;
    Result(const Index* index, const float* q, uint64_t nq_, uint32_t k_)
        : r(search(index, q, nq_, k_)), nq(nq_), k(k_) {}
    ~Result() { free_result(r); }
    Result(const Result&) = delete;
    Result& operator=(const Result&) = delete;
    int64_t id(uint64_t q, uint32_t j) const { return r.ids[q * k + j]; }
    float dist(uint64_t q, uint32_t j) const { return r.distances[q * k + j]; }
};

// file in the working directory, removed when the test ends
struct TempFile {
    std::string path;
    explicit TempFile(const char* tag) : path(std::string("tinyaiss_test_") + tag + ".bin") {}
    ~TempFile() { std::remove(path.c_str()); }
    const char* c_str() const { return path.c_str(); }
};

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void put_u32(std::vector<uint8_t>& b, size_t off, uint32_t v) { std::memcpy(b.data() + off, &v, 4); }
void put_u64(std::vector<uint8_t>& b, size_t off, uint64_t v) { std::memcpy(b.data() + off, &v, 8); }
uint32_t get_u32(const std::vector<uint8_t>& b, size_t off) { uint32_t v; std::memcpy(&v, b.data() + off, 4); return v; }

// header field offsets (see FileHeader in io/serialization.cpp)
enum : size_t { H_MAGIC = 0, H_VERSION = 4, H_TYPE = 8, H_METRIC = 12, H_DIM = 16,
                H_STRIDE = 20, H_NTOTAL = 24, H_NLIST = 32, H_NPROBE = 36, H_FLAGS = 40,
                H_SIZE = 64 };

std::vector<float> random_data(uint64_t n, uint32_t dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> v(n * dim);
    for (auto& x : v) x = g(rng);
    return v;
}

// n points around nclusters centers (row i belongs to cluster i % nclusters)
std::vector<float> clustered_data(uint64_t n, uint32_t dim, uint32_t nclusters,
                                  uint32_t seed, bool unit) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> centers(static_cast<size_t>(nclusters) * dim);
    for (auto& c : centers) c = g(rng) * 10.f;
    std::vector<float> out(n * dim);
    for (uint64_t i = 0; i < n; i++) {
        const float* c = centers.data() + (i % nclusters) * dim;
        float* row = out.data() + i * dim;
        double norm = 0;
        for (uint32_t d = 0; d < dim; d++) {
            row[d] = c[d] + g(rng);
            norm += double(row[d]) * row[d];
        }
        if (unit) {
            for (uint32_t d = 0; d < dim; d++) row[d] = float(row[d] / std::sqrt(norm));
        }
    }
    return out;
}

double ref_distance(const float* a, const float* b, uint32_t dim, MetricType m) {
    if (m == MetricType::L2) {
        double s = 0;
        for (uint32_t i = 0; i < dim; i++) s += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        return s;
    }
    double dot = 0, na = 0, nb = 0;
    for (uint32_t i = 0; i < dim; i++) {
        dot += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
    }
    if (na <= 0 || nb <= 0) return 0.0;
    return -dot / (std::sqrt(na) * std::sqrt(nb));
}

struct Hit {
    double dist;
    int64_t id;
};

std::vector<Hit> brute_force(const float* data, uint64_t n, uint32_t dim, const float* q,
                             MetricType m, uint32_t k, const int64_t* ids = nullptr) {
    std::vector<Hit> all(n);
    for (uint64_t i = 0; i < n; i++) {
        all[i] = {ref_distance(q, data + i * dim, dim, m), ids ? ids[i] : int64_t(i)};
    }
    std::sort(all.begin(), all.end(), [](const Hit& a, const Hit& b) { return a.dist < b.dist; });
    all.resize(std::min<uint64_t>(k, n));
    return all;
}

// row q of r must contain the reference neighbors (as a set) with matching
// distances, followed by sentinels
void check_row_matches(const Result& r, uint64_t q, const std::vector<Hit>& ref, double tol) {
    std::set<int64_t> want, got;
    for (uint32_t j = 0; j < r.k; j++) {
        if (j < ref.size()) {
            want.insert(ref[j].id);
            got.insert(r.id(q, j));
            CHECK_NEAR(r.dist(q, j), ref[j].dist, tol * std::max(1.0, std::fabs(ref[j].dist)));
        } else {
            CHECK_EQ(r.id(q, j), int64_t(-1));
            CHECK_EQ(r.dist(q, j), FMAX);
        }
    }
    CHECK(want == got);
}

bool row_ascending(const Result& r, uint64_t q) {
    for (uint32_t j = 1; j < r.k; j++) {
        if (r.dist(q, j) < r.dist(q, j - 1)) return false;
    }
    return true;
}

double recall_at_k(const Index* approx, const Index* exact, const float* q, uint64_t nq, uint32_t k) {
    Result a(approx, q, nq, k), e(exact, q, nq, k);
    uint64_t hit = 0;
    for (uint64_t i = 0; i < nq; i++) {
        std::set<int64_t> truth(e.r.ids + i * k, e.r.ids + (i + 1) * k);
        for (uint32_t j = 0; j < k; j++) hit += truth.count(a.id(i, j));
    }
    return double(hit) / double(nq * k);
}

// BR-009: packed layout, unique ids, and every vector in its nearest list
void check_ivf_lists(const IndexIVF& ivf) {
    const InvertedLists& L = ivf.lists;
    REQUIRE(L.list_offsets != nullptr && L.list_sizes != nullptr);
    CHECK_EQ(L.list_offsets[0], 0u);
    uint64_t sum = 0;
    for (uint32_t c = 0; c < ivf.nlist; c++) {
        CHECK_EQ(L.list_offsets[c + 1], L.list_offsets[c] + L.list_sizes[c]);
        sum += L.list_sizes[c];
    }
    CHECK_EQ(sum, uint64_t(ivf.ntotal));

    std::set<int64_t> seen;
    uint32_t misplaced = 0;
    for (uint32_t c = 0; c < ivf.nlist; c++) {
        for (uint32_t j = 0; j < L.list_sizes[c]; j++) {
            const float* v = L.list_vectors(c) + size_t(j) * L.dim_stride;
            CHECK(seen.insert(L.list_ids(c)[j]).second);
            // nearest centroid under the index metric (cosine: largest inner product)
            double own = 0, best = 0;
            for (uint32_t cc = 0; cc < ivf.nlist; cc++) {
                double d = 0;
                const float* cent = ivf.centroids.row(cc);
                for (uint32_t i = 0; i < ivf.dim; i++) {
                    d += ivf.metric == MetricType::L2 ? (double(v[i]) - cent[i]) * (double(v[i]) - cent[i])
                                                      : -double(v[i]) * cent[i];
                }
                if (cc == 0 || d < best) best = d;
                if (cc == c) own = d;
            }
            if (own > best + 1e-4 * std::max(1.0, std::fabs(best))) misplaced++;
        }
    }
    CHECK_EQ(misplaced, 0u);
}

} // namespace

// ================================================================ BR-001 ===
// Index creation

TEST(BR_001_create_reports_requested_parameters) {
    auto flat = hold(create_index(IndexType::FLAT, 7, MetricType::COSINE));
    REQUIRE(flat);
    CHECK_EQ(index_type(flat.get()), IndexType::FLAT);
    CHECK_EQ(dimension(flat.get()), 7u);
    CHECK_EQ(metric(flat.get()), MetricType::COSINE);
    CHECK_EQ(ntotal(flat.get()), uint64_t(0));

    IVFConfig cfg;
    cfg.nlist = 32;
    cfg.nprobe = 4;
    auto ivf = hold(create_index(IndexType::IVF, 16, MetricType::L2, cfg));
    REQUIRE(ivf);
    CHECK_EQ(index_type(ivf.get()), IndexType::IVF);
    CHECK_EQ(dimension(ivf.get()), 16u);
    CHECK_EQ(metric(ivf.get()), MetricType::L2);
    CHECK_EQ(get_nprobe(ivf.get()), 4u);
}

TEST(BR_001_ivf_config_defaults) {
    IVFConfig cfg;
    CHECK_EQ(cfg.nlist, 256u);
    CHECK_EQ(cfg.nprobe, 8u);
    auto ivf = hold(create_index(IndexType::IVF, 8, MetricType::L2));
    REQUIRE(ivf);
    CHECK_EQ(get_nprobe(ivf.get()), 8u);
}

TEST(BR_001_boundary_dimensions_accepted) {
    CHECK(hold(create_index(IndexType::FLAT, 1, MetricType::L2)) != nullptr);
    CHECK(hold(create_index(IndexType::FLAT, MAX_DIMENSION, MetricType::L2)) != nullptr);
    IVFConfig cfg;
    cfg.nlist = 1;
    CHECK(hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg)) != nullptr);
    cfg.nlist = MAX_NLIST;
    CHECK(hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg)) != nullptr);
}

TEST(BR_001_invalid_parameters_return_null__S6_B8) {
    CHECK(create_index(IndexType::FLAT, 0, MetricType::L2) == nullptr);
    CHECK(create_index(IndexType::FLAT, MAX_DIMENSION + 1, MetricType::L2) == nullptr);
    CHECK(create_index(static_cast<IndexType>(7), 8, MetricType::L2) == nullptr);
    CHECK(create_index(IndexType::FLAT, 8, static_cast<MetricType>(9)) == nullptr);
    IVFConfig cfg;
    cfg.nlist = 0;
    CHECK(create_index(IndexType::IVF, 8, MetricType::L2, cfg) == nullptr);
    cfg.nlist = MAX_NLIST + 1;
    CHECK(create_index(IndexType::IVF, 8, MetricType::L2, cfg) == nullptr);
}

// ================================================================ BR-002 ===
// Lifecycle and ownership (leaks are checked outside this binary)

TEST(BR_002_destroy_and_free_accept_empty_values) {
    destroy_index(nullptr);
    free_result(SearchResult{nullptr, nullptr});
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    REQUIRE(idx);
    float q[4] = {};
    SearchResult r = search(idx.get(), q, 1, 0);
    free_result(r);  // empty result must be releasable
    CHECK(true);
}

TEST(BR_002_full_lifecycle_releases_everything) {
    // exercised under ASan / `leaks`: create, train, add, search, save, load, destroy
    auto data = random_data(64, 12, 1);
    IVFConfig cfg;
    cfg.nlist = 4;
    auto ivf = hold(create_index(IndexType::IVF, 12, MetricType::COSINE, cfg));
    REQUIRE(ivf);
    CHECK(train(ivf.get(), data.data(), 64));
    CHECK(add(ivf.get(), data.data(), nullptr, 64));
    Result r(ivf.get(), data.data(), 3, 5);
    TempFile f("br002");
    CHECK(save(ivf.get(), f.c_str()));
    auto loaded = hold(load(f.c_str()));
    CHECK(loaded != nullptr);
}

// ================================================================ BR-003 ===
// Adding vectors and ID assignment

TEST(BR_003_sequential_ids_continue_across_adds) {
    const uint32_t dim = 6;
    auto data = random_data(8, dim, 2);
    for (IndexType type : {IndexType::FLAT, IndexType::IVF}) {
        IVFConfig cfg;
        cfg.nlist = 2;
        auto idx = hold(create_index(type, dim, MetricType::L2, cfg));
        REQUIRE(idx);
        if (type == IndexType::IVF) {
            CHECK(train(idx.get(), data.data(), 8));
            set_nprobe(idx.get(), 2);
        }
        CHECK(add(idx.get(), data.data(), nullptr, 5));
        CHECK(add(idx.get(), data.data() + 5 * dim, nullptr, 3));
        CHECK_EQ(ntotal(idx.get()), uint64_t(8));
        Result r(idx.get(), data.data(), 8, 1);
        for (uint64_t i = 0; i < 8; i++) CHECK_EQ(r.id(i, 0), int64_t(i));
    }
}

TEST(BR_003_custom_ids_returned) {
    const uint32_t dim = 4;
    auto data = random_data(5, dim, 3);
    int64_t ids[5] = {1000, -7, 3000, 4000, INT64_MAX};
    auto idx = hold(create_index(IndexType::FLAT, dim, MetricType::L2));
    REQUIRE(add(idx.get(), data.data(), ids, 5));
    Result r(idx.get(), data.data(), 5, 1);
    for (uint64_t i = 0; i < 5; i++) CHECK_EQ(r.id(i, 0), ids[i]);
}

TEST(BR_003_sequential_then_custom_keeps_old_ids__B3) {
    const uint32_t dim = 1;
    float a[] = {0, 1, 2, 3, 4}, b[] = {5, 6, 7};
    int64_t ids[] = {100, 101, 102};
    auto idx = hold(create_index(IndexType::FLAT, dim, MetricType::L2));
    REQUIRE(add(idx.get(), a, nullptr, 5));
    REQUIRE(add(idx.get(), b, ids, 3));
    float q = 0.f;
    Result r(idx.get(), &q, 1, 8);
    const int64_t want[] = {0, 1, 2, 3, 4, 100, 101, 102};
    for (uint32_t j = 0; j < 8; j++) CHECK_EQ(r.id(0, j), want[j]);
}

TEST(BR_003_custom_then_sequential_uses_positions) {
    float a[] = {0, 1, 2}, b[] = {3, 4};
    int64_t ids[] = {100, 101, 102};
    auto idx = hold(create_index(IndexType::FLAT, 1, MetricType::L2));
    REQUIRE(add(idx.get(), a, ids, 3));
    REQUIRE(add(idx.get(), b, nullptr, 2));
    float q = 0.f;
    Result r(idx.get(), &q, 1, 5);
    const int64_t want[] = {100, 101, 102, 3, 4};
    for (uint32_t j = 0; j < 5; j++) CHECK_EQ(r.id(0, j), want[j]);
}

TEST(BR_003_add_zero_vectors_is_a_noop) {
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    int64_t id = 5;
    CHECK(add(idx.get(), nullptr, nullptr, 0));
    CHECK(add(idx.get(), nullptr, &id, 0));
    CHECK_EQ(ntotal(idx.get()), uint64_t(0));
}

TEST(BR_003_caller_buffers_unchanged) {
    const uint32_t dim = 5;
    auto data = random_data(20, dim, 4);
    auto copy = data;
    std::vector<int64_t> ids(20);
    for (int i = 0; i < 20; i++) ids[i] = 50 + i;
    auto ids_copy = ids;
    for (IndexType type : {IndexType::FLAT, IndexType::IVF}) {
        IVFConfig cfg;
        cfg.nlist = 2;
        auto idx = hold(create_index(type, dim, MetricType::COSINE, cfg));
        if (type == IndexType::IVF) CHECK(train(idx.get(), data.data(), 20));
        CHECK(add(idx.get(), data.data(), ids.data(), 20));
        Result r(idx.get(), data.data(), 20, 3);
    }
    CHECK(data == copy);
    CHECK(ids == ids_copy);
}

// ================================================================ BR-004 ===
// Exact search (FLAT)

TEST(BR_004_flat_l2_matches_brute_force) {
    const uint32_t dim = 37, n = 500, nq = 20, k = 10;  // dim not a multiple of 4/8/16
    auto data = random_data(n, dim, 5);
    auto queries = random_data(nq, dim, 6);
    auto idx = hold(create_index(IndexType::FLAT, dim, MetricType::L2));
    REQUIRE(add(idx.get(), data.data(), nullptr, n));
    Result r(idx.get(), queries.data(), nq, k);
    for (uint64_t q = 0; q < nq; q++) {
        check_row_matches(r, q, brute_force(data.data(), n, dim, queries.data() + q * dim, MetricType::L2, k), 1e-4);
        CHECK(row_ascending(r, q));
    }
}

TEST(BR_004_l2_distance_is_squared_euclidean) {
    float data[] = {0, 0, 3, 4};
    auto idx = hold(create_index(IndexType::FLAT, 2, MetricType::L2));
    REQUIRE(add(idx.get(), data, nullptr, 2));
    float q[] = {0, 0};
    Result r(idx.get(), q, 1, 2);
    CHECK_EQ(r.dist(0, 0), 0.f);
    CHECK_NEAR(r.dist(0, 1), 25.0, 1e-5);
}

// ================================================================ BR-005 ===
// Result layout, padding, k/nq boundaries

TEST(BR_005_fewer_than_k_results_sorted_then_padded__B1) {
    float data[] = {1.f, 3.f, 2.f};  // squared distances to 0: 1, 9, 4
    auto idx = hold(create_index(IndexType::FLAT, 1, MetricType::L2));
    REQUIRE(add(idx.get(), data, nullptr, 3));
    float q = 0.f;
    Result r(idx.get(), &q, 1, 5);
    CHECK_EQ(r.dist(0, 0), 1.f); CHECK_EQ(r.id(0, 0), int64_t(0));
    CHECK_EQ(r.dist(0, 1), 4.f); CHECK_EQ(r.id(0, 1), int64_t(2));
    CHECK_EQ(r.dist(0, 2), 9.f); CHECK_EQ(r.id(0, 2), int64_t(1));
    for (uint32_t j = 3; j < 5; j++) {
        CHECK_EQ(r.id(0, j), int64_t(-1));
        CHECK_EQ(r.dist(0, j), FMAX);
    }
}

TEST(BR_005_topk_heap_sorted_at_every_fill_level__B1) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(0.f, 100.f);
    for (uint32_t cap : {1u, 2u, 3u, 5u, 8u, 16u}) {
        TopKHeap heap(cap);
        for (uint32_t fill = 0; fill <= cap + 3; fill++) {
            for (int trial = 0; trial < 20; trial++) {
                heap.reset();
                std::vector<float> pushed;
                for (uint32_t i = 0; i < fill; i++) {
                    float d = u(rng);
                    pushed.push_back(d);
                    heap.push_if_smaller(d, int64_t(i));
                }
                std::sort(pushed.begin(), pushed.end());
                std::vector<float> dist(cap);
                std::vector<int64_t> ids(cap);
                heap.dump_sorted(dist.data(), ids.data());
                for (uint32_t j = 0; j < cap; j++) {
                    if (j < pushed.size()) CHECK_EQ(dist[j], pushed[j]);
                    else { CHECK_EQ(dist[j], FMAX); CHECK_EQ(ids[j], int64_t(-1)); }
                }
            }
        }
    }
}

TEST(BR_005_ivf_partial_lists_sorted__B1) {
    const uint32_t dim = 8, n = 40, nlist = 8, k = 10;
    auto data = clustered_data(n, dim, nlist, 8, false);
    IVFConfig cfg;
    cfg.nlist = nlist;
    cfg.nprobe = 1;  // ~5 vectors per list < k
    auto idx = hold(create_index(IndexType::IVF, dim, MetricType::L2, cfg));
    REQUIRE(train(idx.get(), data.data(), n));
    REQUIRE(add(idx.get(), data.data(), nullptr, n));
    Result r(idx.get(), data.data(), n, k);
    uint32_t padded_rows = 0;
    for (uint64_t q = 0; q < n; q++) {
        CHECK(row_ascending(r, q));
        CHECK_EQ(r.id(q, 0), int64_t(q));  // each query's nearest is itself
        if (r.id(q, k - 1) == -1) padded_rows++;
    }
    CHECK(padded_rows > 0);  // the partially filled heap path was exercised
}

TEST(BR_005_k_zero_returns_empty_result__B2) {
    auto data = random_data(10, 4, 9);
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    REQUIRE(add(idx.get(), data.data(), nullptr, 10));
    SearchResult r = search(idx.get(), data.data(), 3, 0);
    CHECK(r.distances == nullptr);
    CHECK(r.ids == nullptr);
    free_result(r);

    TopKHeap heap(0);  // must not touch slot 0
    heap.push_if_smaller(1.f, 1);
    heap.dump_sorted(nullptr, nullptr);
}

TEST(BR_005_nq_zero_returns_empty_result) {
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    SearchResult r = search(idx.get(), nullptr, 0, 5);
    CHECK(r.distances == nullptr);
    CHECK(r.ids == nullptr);
    free_result(r);
}

TEST(BR_005_empty_or_untrained_index_returns_sentinels) {
    float q[4] = {1, 2, 3, 4};
    IVFConfig cfg;
    cfg.nlist = 2;
    auto flat = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    auto ivf = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    for (const Index* idx : {flat.get(), ivf.get()}) {
        Result r(idx, q, 1, 3);
        for (uint32_t j = 0; j < 3; j++) {
            CHECK_EQ(r.id(0, j), int64_t(-1));
            CHECK_EQ(r.dist(0, j), FMAX);
        }
    }
}

TEST(BR_005_results_are_row_major_per_query) {
    float data[] = {0, 10, 20};
    auto idx = hold(create_index(IndexType::FLAT, 1, MetricType::L2));
    REQUIRE(add(idx.get(), data, nullptr, 3));
    float q[] = {19, 1};  // query 0 is nearest id 2, query 1 nearest id 0
    Result r(idx.get(), q, 2, 2);
    CHECK_EQ(r.r.ids[0], int64_t(2));
    CHECK_EQ(r.r.ids[1], int64_t(1));
    CHECK_EQ(r.r.ids[2], int64_t(0));
    CHECK_EQ(r.r.ids[3], int64_t(1));
}

// ================================================================ BR-006 ===
// Cosine metric

TEST(BR_006_flat_cosine_matches_reference) {
    const uint32_t dim = 19, n = 300, nq = 10, k = 8;
    auto data = random_data(n, dim, 10);
    auto queries = random_data(nq, dim, 11);
    auto idx = hold(create_index(IndexType::FLAT, dim, MetricType::COSINE));
    REQUIRE(add(idx.get(), data.data(), nullptr, n));
    Result r(idx.get(), queries.data(), nq, k);
    for (uint64_t q = 0; q < nq; q++) {
        check_row_matches(r, q, brute_force(data.data(), n, dim, queries.data() + q * dim, MetricType::COSINE, k), 1e-4);
        for (uint32_t j = 0; j < k; j++) CHECK(r.dist(q, j) >= -1.0001f && r.dist(q, j) <= 1.0001f);
    }
}

TEST(BR_006_magnitude_does_not_affect_ranking) {
    float data[] = {0, 1, 0, 0, 100, 0, 3, 4, 0};  // rows 0 and 1 parallel, row 2 at cos 0.8
    auto idx = hold(create_index(IndexType::FLAT, 3, MetricType::COSINE));
    REQUIRE(add(idx.get(), data, nullptr, 3));
    float q[] = {0, 0.001f, 0};
    Result r(idx.get(), q, 1, 3);
    CHECK_NEAR(r.dist(0, 0), -1.0, 1e-5);
    CHECK_NEAR(r.dist(0, 1), -1.0, 1e-5);
    CHECK_NEAR(r.dist(0, 2), -0.8, 1e-5);
    CHECK_EQ(r.id(0, 2), int64_t(2));
}

TEST(BR_006_zero_vector_does_not_produce_nan) {
    float data[] = {0, 0, 0, 1, 2, 3};
    auto idx = hold(create_index(IndexType::FLAT, 3, MetricType::COSINE));
    REQUIRE(add(idx.get(), data, nullptr, 2));
    float q[] = {0, 0, 0};
    Result r(idx.get(), q, 1, 2);
    for (uint32_t j = 0; j < 2; j++) CHECK(!std::isnan(r.dist(0, j)));
}

TEST(BR_006_ivf_cosine_centroids_are_unit_length__B6) {
    const uint32_t dim = 32, nlist = 16, n = 2000;
    auto data = clustered_data(n, dim, nlist, 12, false);  // not pre-normalized
    IndexIVF ivf(dim, nlist, MetricType::COSINE);
    REQUIRE(ivf.train(data.data(), n));
    for (uint32_t c = 0; c < nlist; c++) {
        double s = 0;
        for (uint32_t d = 0; d < dim; d++) s += double(ivf.centroids.row(c)[d]) * ivf.centroids.row(c)[d];
        CHECK_NEAR(std::sqrt(s), 1.0, 1e-3);
    }
}

TEST(BR_006_ivf_cosine_vectors_in_most_similar_list__B6) {
    const uint32_t dim = 16, nlist = 8, n = 800;
    auto data = clustered_data(n, dim, nlist, 13, false);
    IndexIVF ivf(dim, nlist, MetricType::COSINE);
    REQUIRE(ivf.train(data.data(), n));
    REQUIRE(ivf.add(data.data(), nullptr, n));
    check_ivf_lists(ivf);
}

TEST(BR_006_ivf_cosine_recall_not_below_l2_control__B6) {
    // on unit vectors L2 and cosine rank identically, so cosine IVF should do as well as L2 IVF
    const uint32_t dim = 32, nlist = 16, n = 4000, k = 10, nq = 200;
    auto data = clustered_data(n, dim, nlist, 3, true);
    IVFConfig cfg;
    cfg.nlist = nlist;
    cfg.nprobe = 1;
    auto cos_ivf = hold(create_index(IndexType::IVF, dim, MetricType::COSINE, cfg));
    auto l2_ivf = hold(create_index(IndexType::IVF, dim, MetricType::L2, cfg));
    auto cos_flat = hold(create_index(IndexType::FLAT, dim, MetricType::COSINE));
    auto l2_flat = hold(create_index(IndexType::FLAT, dim, MetricType::L2));
    for (Index* x : {cos_ivf.get(), l2_ivf.get()}) REQUIRE(train(x, data.data(), n));
    for (Index* x : {cos_ivf.get(), l2_ivf.get(), cos_flat.get(), l2_flat.get()}) REQUIRE(add(x, data.data(), nullptr, n));
    double rc = recall_at_k(cos_ivf.get(), cos_flat.get(), data.data(), nq, k);
    double rl = recall_at_k(l2_ivf.get(), l2_flat.get(), data.data(), nq, k);
    std::printf("    recall@%u nprobe=1: cosine %.3f, L2 control %.3f\n", k, rc, rl);
    CHECK(rc >= rl - 0.005);
}

// ================================================================ BR-007 ===
// IVF training

TEST(BR_007_add_before_train_fails__S1) {
    IVFConfig cfg;
    cfg.nlist = 2;
    auto idx = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    auto data = random_data(10, 4, 14);
    CHECK(!add(idx.get(), data.data(), nullptr, 10));
    CHECK_EQ(ntotal(idx.get()), uint64_t(0));
}

TEST(BR_007_train_needs_at_least_nlist_vectors__S3_B8) {
    IVFConfig cfg;
    cfg.nlist = 8;
    auto idx = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    auto data = random_data(8, 4, 15);
    CHECK(!train(idx.get(), data.data(), 0));
    CHECK(!train(idx.get(), data.data(), 7));
    CHECK(!add(idx.get(), data.data(), nullptr, 8));  // still untrained
    CHECK(train(idx.get(), data.data(), 8));          // boundary: n == nlist
    CHECK(add(idx.get(), data.data(), nullptr, 8));
}

TEST(BR_007_training_is_deterministic) {
    const uint32_t dim = 12, n = 600;
    auto data = clustered_data(n, dim, 10, 16, false);
    for (MetricType m : {MetricType::L2, MetricType::COSINE}) {
        IndexIVF a(dim, 10, m), b(dim, 10, m);
        REQUIRE(a.train(data.data(), n));
        REQUIRE(b.train(data.data(), n));
        CHECK(std::memcmp(a.centroids.data, b.centroids.data, a.centroids.bytes()) == 0);
    }
}

TEST(BR_007_retrain_rejected_once_vectors_added__S2) {
    IVFConfig cfg;
    cfg.nlist = 4;
    auto idx = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    auto data = random_data(40, 4, 17);
    CHECK(train(idx.get(), data.data(), 40));
    CHECK(train(idx.get(), data.data(), 40));  // still empty: allowed
    CHECK(add(idx.get(), data.data(), nullptr, 40));
    CHECK(!train(idx.get(), data.data(), 40));
    // results unaffected by the rejected call
    Result r(idx.get(), data.data(), 1, 1);
    CHECK_EQ(r.id(0, 0), int64_t(0));
}

TEST(BR_007_flat_train_is_noop) {
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    auto data = random_data(3, 4, 18);
    CHECK(train(idx.get(), data.data(), 3));
    CHECK_EQ(ntotal(idx.get()), uint64_t(0));
}

// ================================================================ BR-008 ===
// IVF search and nprobe

TEST(BR_008_nprobe_clamped_to_valid_range__S4) {
    IVFConfig cfg;
    cfg.nlist = 16;
    cfg.nprobe = 8;
    auto idx = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    set_nprobe(idx.get(), 0);
    CHECK_EQ(get_nprobe(idx.get()), 1u);
    set_nprobe(idx.get(), 1000);
    CHECK_EQ(get_nprobe(idx.get()), 16u);
    set_nprobe(idx.get(), 5);
    CHECK_EQ(get_nprobe(idx.get()), 5u);
    cfg.nlist = 4;
    auto small = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    CHECK_EQ(get_nprobe(small.get()), 4u);
}

TEST(BR_008_full_probe_equals_flat) {
    const uint32_t dim = 20, n = 1000, nlist = 10, k = 7, nq = 25;
    auto data = clustered_data(n, dim, 25, 19, false);
    auto queries = random_data(nq, dim, 20);
    for (MetricType m : {MetricType::L2, MetricType::COSINE}) {
        IVFConfig cfg;
        cfg.nlist = nlist;
        cfg.nprobe = nlist;
        auto ivf = hold(create_index(IndexType::IVF, dim, m, cfg));
        auto flat = hold(create_index(IndexType::FLAT, dim, m));
        REQUIRE(train(ivf.get(), data.data(), n));
        REQUIRE(add(ivf.get(), data.data(), nullptr, n));
        REQUIRE(add(flat.get(), data.data(), nullptr, n));
        Result a(ivf.get(), queries.data(), nq, k), b(flat.get(), queries.data(), nq, k);
        for (uint64_t q = 0; q < nq; q++) {
            for (uint32_t j = 0; j < k; j++) {
                CHECK_EQ(a.id(q, j), b.id(q, j));
                CHECK_NEAR(a.dist(q, j), b.dist(q, j), 1e-4 * std::max(1.0, std::fabs(double(b.dist(q, j)))));
            }
        }
    }
}

TEST(BR_008_flat_ignores_nprobe) {
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    set_nprobe(idx.get(), 9);
    CHECK_EQ(get_nprobe(idx.get()), 0u);
}

TEST(BR_008_recall_on_clustered_data) {
    const uint32_t dim = 32, n = 4000, nlist = 16, k = 10;
    auto data = clustered_data(n, dim, nlist, 21, false);
    IVFConfig cfg;
    cfg.nlist = nlist;
    cfg.nprobe = 2;
    auto ivf = hold(create_index(IndexType::IVF, dim, MetricType::L2, cfg));
    auto flat = hold(create_index(IndexType::FLAT, dim, MetricType::L2));
    REQUIRE(train(ivf.get(), data.data(), n));
    REQUIRE(add(ivf.get(), data.data(), nullptr, n));
    REQUIRE(add(flat.get(), data.data(), nullptr, n));
    double rec = recall_at_k(ivf.get(), flat.get(), data.data(), 200, k);
    std::printf("    recall@%u nprobe=2: %.3f\n", k, rec);
    CHECK(rec >= 0.9);
}

// ================================================================ BR-009 ===
// IVF list integrity

TEST(BR_009_vectors_stored_once_in_nearest_list) {
    const uint32_t dim = 10, nlist = 6, n = 600;
    auto data = clustered_data(n, dim, 12, 22, false);
    IndexIVF ivf(dim, nlist, MetricType::L2);
    REQUIRE(ivf.train(data.data(), n));
    REQUIRE(ivf.add(data.data(), nullptr, n));
    check_ivf_lists(ivf);
}

TEST(BR_009_incremental_adds_preserve_vectors_and_ids) {
    const uint32_t dim = 9, nlist = 4;
    auto data = clustered_data(300, dim, 8, 23, false);
    IndexIVF ivf(dim, nlist, MetricType::L2);
    REQUIRE(ivf.train(data.data(), 300));
    std::vector<int64_t> ids(300);
    for (int i = 0; i < 300; i++) ids[i] = 7000 + i;
    REQUIRE(ivf.add(data.data(), ids.data(), 100));
    REQUIRE(ivf.add(data.data() + 100 * dim, ids.data() + 100, 150));
    REQUIRE(ivf.add(data.data() + 250 * dim, nullptr, 50));  // sequential: ntotal + i = 250..299
    CHECK_EQ(ivf.ntotal, 300u);
    check_ivf_lists(ivf);
    // every stored (id, vector) pair matches the input row it came from
    uint32_t mismatches = 0;
    for (uint32_t c = 0; c < nlist; c++) {
        for (uint32_t j = 0; j < ivf.lists.list_sizes[c]; j++) {
            int64_t id = ivf.lists.list_ids(c)[j];
            int64_t row = id >= 7000 ? id - 7000 : id;
            const float* v = ivf.lists.list_vectors(c) + size_t(j) * ivf.lists.dim_stride;
            if (row < 0 || row >= 300 || std::memcmp(v, data.data() + row * dim, dim * sizeof(float)) != 0) mismatches++;
        }
    }
    CHECK_EQ(mismatches, 0u);
}

// ================================================================ BR-010 ===
// Persistence round-trip

namespace {
void check_same_results(const Index* a, const Index* b, const float* q, uint64_t nq, uint32_t k) {
    Result ra(a, q, nq, k), rb(b, q, nq, k);
    for (uint64_t i = 0; i < nq * k; i++) {
        CHECK_EQ(ra.r.ids[i], rb.r.ids[i]);
        CHECK_EQ(ra.r.distances[i], rb.r.distances[i]);
    }
}
} // namespace

TEST(BR_010_flat_roundtrip_both_metrics) {
    const uint32_t dim = 21, n = 200;
    auto data = random_data(n, dim, 24);
    for (MetricType m : {MetricType::L2, MetricType::COSINE}) {
        auto idx = hold(create_index(IndexType::FLAT, dim, m));
        REQUIRE(add(idx.get(), data.data(), nullptr, n));
        TempFile f("br010_flat");
        REQUIRE(save(idx.get(), f.c_str()));
        auto loaded = hold(load(f.c_str()));
        REQUIRE(loaded);
        CHECK_EQ(index_type(loaded.get()), IndexType::FLAT);
        CHECK_EQ(metric(loaded.get()), m);
        CHECK_EQ(dimension(loaded.get()), dim);
        CHECK_EQ(ntotal(loaded.get()), uint64_t(n));
        check_same_results(idx.get(), loaded.get(), data.data(), 10, 5);
    }
}

TEST(BR_010_flat_roundtrip_custom_ids_including_minus_one__S5) {
    float data[] = {0, 1, 2};
    int64_t ids[] = {-1, 42, -1000};
    auto idx = hold(create_index(IndexType::FLAT, 1, MetricType::L2));
    REQUIRE(add(idx.get(), data, ids, 3));
    TempFile f("br010_minus1");
    REQUIRE(save(idx.get(), f.c_str()));
    auto loaded = hold(load(f.c_str()));
    REQUIRE(loaded);
    float q = 0.f;
    Result r(loaded.get(), &q, 1, 3);
    for (uint32_t j = 0; j < 3; j++) CHECK_EQ(r.id(0, j), ids[j]);
}

TEST(BR_010_flat_roundtrip_mixed_ids__B3) {
    float a[] = {0, 1}, b[] = {2};
    int64_t id = 99;
    auto idx = hold(create_index(IndexType::FLAT, 1, MetricType::L2));
    REQUIRE(add(idx.get(), a, nullptr, 2));
    REQUIRE(add(idx.get(), b, &id, 1));
    TempFile f("br010_mixed");
    REQUIRE(save(idx.get(), f.c_str()));
    auto loaded = hold(load(f.c_str()));
    REQUIRE(loaded);
    float q = 0.f;
    Result r(loaded.get(), &q, 1, 3);
    CHECK_EQ(r.id(0, 0), int64_t(0));
    CHECK_EQ(r.id(0, 1), int64_t(1));
    CHECK_EQ(r.id(0, 2), int64_t(99));
}

TEST(BR_010_empty_flat_roundtrip) {
    auto idx = hold(create_index(IndexType::FLAT, 3, MetricType::COSINE));
    TempFile f("br010_empty");
    REQUIRE(save(idx.get(), f.c_str()));
    auto loaded = hold(load(f.c_str()));
    REQUIRE(loaded);
    CHECK_EQ(ntotal(loaded.get()), uint64_t(0));
    float d[] = {1, 2, 3};
    CHECK(add(loaded.get(), d, nullptr, 1));
}

TEST(BR_010_ivf_roundtrip) {
    const uint32_t dim = 14, n = 500;
    auto data = clustered_data(n, dim, 10, 25, false);
    for (MetricType m : {MetricType::L2, MetricType::COSINE}) {
        IVFConfig cfg;
        cfg.nlist = 10;
        cfg.nprobe = 3;
        auto idx = hold(create_index(IndexType::IVF, dim, m, cfg));
        REQUIRE(train(idx.get(), data.data(), n));
        REQUIRE(add(idx.get(), data.data(), nullptr, n));
        TempFile f("br010_ivf");
        REQUIRE(save(idx.get(), f.c_str()));
        auto loaded = hold(load(f.c_str()));
        REQUIRE(loaded);
        CHECK_EQ(index_type(loaded.get()), IndexType::IVF);
        CHECK_EQ(metric(loaded.get()), m);
        CHECK_EQ(get_nprobe(loaded.get()), 3u);
        CHECK_EQ(ntotal(loaded.get()), uint64_t(n));
        check_same_results(idx.get(), loaded.get(), data.data(), 20, 8);
    }
}

TEST(BR_010_ivf_trained_but_empty_roundtrip__B4) {
    const uint32_t dim = 8;
    auto data = clustered_data(100, dim, 4, 26, false);
    IVFConfig cfg;
    cfg.nlist = 4;
    cfg.nprobe = 2;
    auto idx = hold(create_index(IndexType::IVF, dim, MetricType::L2, cfg));
    REQUIRE(train(idx.get(), data.data(), 100));
    TempFile f("br010_ivf_empty");
    REQUIRE(save(idx.get(), f.c_str()));
    auto loaded = hold(load(f.c_str()));
    REQUIRE(loaded);
    CHECK_EQ(ntotal(loaded.get()), uint64_t(0));
    CHECK(add(loaded.get(), data.data(), nullptr, 100));
    Result r(loaded.get(), data.data(), 1, 1);
    CHECK_EQ(r.id(0, 0), int64_t(0));
}

TEST(BR_010_save_failures_are_reported__B4_S1) {
    IVFConfig cfg;
    cfg.nlist = 4;
    auto untrained = hold(create_index(IndexType::IVF, 8, MetricType::L2, cfg));
    TempFile f("br010_untrained");
    CHECK(!save(untrained.get(), f.c_str()));
    auto flat = hold(create_index(IndexType::FLAT, 8, MetricType::L2));
    CHECK(!save(flat.get(), "no_such_directory_tinyaiss/x.bin"));
}

TEST(BR_010_any_nprobe_value_roundtrips__S4) {
    auto data = random_data(40, 4, 27);
    IVFConfig cfg;
    cfg.nlist = 4;
    auto idx = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    REQUIRE(train(idx.get(), data.data(), 40));
    for (uint32_t np : {0u, 70000u}) {
        set_nprobe(idx.get(), np);
        TempFile f("br010_nprobe");
        REQUIRE(save(idx.get(), f.c_str()));
        auto loaded = hold(load(f.c_str()));
        REQUIRE(loaded);
        CHECK_EQ(get_nprobe(loaded.get()), get_nprobe(idx.get()));
    }
}

TEST(BR_010_v010_flat_files_still_load) {
    // hand-built files in the 0.1.0 layout: flags == 0
    const uint32_t dim = 2, stride = 16, n = 2;
    for (bool with_ids : {false, true}) {
        std::vector<uint8_t> b(H_SIZE, 0);
        put_u32(b, H_MAGIC, MAGIC_NUMBER);
        put_u32(b, H_VERSION, FORMAT_VERSION);
        put_u32(b, H_TYPE, 0);
        put_u32(b, H_METRIC, 0);
        put_u32(b, H_DIM, dim);
        put_u32(b, H_STRIDE, stride);
        put_u64(b, H_NTOTAL, n);
        std::vector<float> rows(n * stride, 0.f);
        rows[0] = 1.f;          // row 0 = (1, 0)
        rows[stride + 1] = 1.f; // row 1 = (0, 1)
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(rows.data());
        b.insert(b.end(), rb, rb + rows.size() * sizeof(float));
        std::vector<int64_t> ids = with_ids ? std::vector<int64_t>{11, 22} : std::vector<int64_t>{-1};
        const uint8_t* ib = reinterpret_cast<const uint8_t*>(ids.data());
        b.insert(b.end(), ib, ib + ids.size() * sizeof(int64_t));
        TempFile f("br010_legacy_flat");
        write_file(f.path, b);
        auto loaded = hold(load(f.c_str()));
        REQUIRE(loaded);
        float q[] = {0, 1};
        Result r(loaded.get(), q, 1, 2);
        CHECK_EQ(r.id(0, 0), with_ids ? int64_t(22) : int64_t(1));
        CHECK_EQ(r.id(0, 1), with_ids ? int64_t(11) : int64_t(0));
    }
}

TEST(BR_010_v010_cosine_ivf_reassigned_on_load__B6) {
    // 0.1.0 wrote cosine IVF files whose vectors sat in the wrong lists; build
    // one by hand (flags == 0, every vector in list 0) and check the loader fixes it
    const uint32_t dim = 8, nlist = 4, n = 200;
    auto data = clustered_data(n, dim, nlist, 28, true);
    IndexIVF trained(dim, nlist, MetricType::COSINE);
    REQUIRE(trained.train(data.data(), n));
    const uint32_t stride = trained.centroids.col_stride;

    std::vector<uint8_t> b(H_SIZE, 0);
    put_u32(b, H_MAGIC, MAGIC_NUMBER);
    put_u32(b, H_VERSION, FORMAT_VERSION);
    put_u32(b, H_TYPE, 1);
    put_u32(b, H_METRIC, 1);
    put_u32(b, H_DIM, dim);
    put_u32(b, H_STRIDE, stride);
    put_u64(b, H_NTOTAL, n);
    put_u32(b, H_NLIST, nlist);
    put_u32(b, H_NPROBE, nlist);
    const uint8_t* cb = reinterpret_cast<const uint8_t*>(trained.centroids.data);
    b.insert(b.end(), cb, cb + trained.centroids.bytes());
    std::vector<uint32_t> offsets(nlist + 1, n), sizes(nlist, 0);
    offsets[0] = 0;
    sizes[0] = n;
    auto append = [&b](const void* p, size_t bytes) {
        const uint8_t* u = static_cast<const uint8_t*>(p);
        b.insert(b.end(), u, u + bytes);
    };
    append(offsets.data(), offsets.size() * 4);
    append(sizes.data(), sizes.size() * 4);
    std::vector<float> rows(size_t(n) * stride, 0.f);
    for (uint32_t i = 0; i < n; i++) std::memcpy(rows.data() + size_t(i) * stride, data.data() + size_t(i) * dim, dim * 4);
    append(rows.data(), rows.size() * 4);
    std::vector<int64_t> ids(n);
    for (uint32_t i = 0; i < n; i++) ids[i] = 500 + i;
    append(ids.data(), ids.size() * 8);

    TempFile f("br010_legacy_cos_ivf");
    write_file(f.path, b);
    std::unique_ptr<IndexIVF> loaded(load_index_ivf(f.c_str()));
    REQUIRE(loaded);
    CHECK_EQ(loaded->ntotal, n);
    check_ivf_lists(*loaded);
    CHECK(loaded->lists.list_sizes[0] < n);  // actually redistributed

    // and through the public API, a full probe equals exact search
    auto via_api = hold(load(f.c_str()));
    auto flat = hold(create_index(IndexType::FLAT, dim, MetricType::COSINE));
    REQUIRE(via_api);
    REQUIRE(add(flat.get(), data.data(), ids.data(), n));
    Result a(via_api.get(), data.data(), 10, 5), e(flat.get(), data.data(), 10, 5);
    for (uint64_t i = 0; i < 50; i++) CHECK_EQ(a.r.ids[i], e.r.ids[i]);
}

// ================================================================ BR-011 ===
// Load robustness

namespace {
std::vector<uint8_t> saved_flat_bytes(bool with_ids) {
    auto data = random_data(10, 4, 29);
    std::vector<int64_t> ids(10);
    for (int i = 0; i < 10; i++) ids[i] = 100 + i;
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    add(idx.get(), data.data(), with_ids ? ids.data() : nullptr, 10);
    TempFile f("br011_src_flat");
    save(idx.get(), f.c_str());
    return read_file(f.path);
}

std::vector<uint8_t> saved_ivf_bytes() {
    auto data = clustered_data(40, 4, 4, 30, false);
    IVFConfig cfg;
    cfg.nlist = 4;
    cfg.nprobe = 4;
    auto idx = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));
    train(idx.get(), data.data(), 40);
    add(idx.get(), data.data(), nullptr, 40);
    TempFile f("br011_src_ivf");
    save(idx.get(), f.c_str());
    return read_file(f.path);
}

bool loads(const std::vector<uint8_t>& bytes) {
    TempFile f("br011_probe");
    write_file(f.path, bytes);
    Index* idx = load(f.c_str());
    bool ok = idx != nullptr;
    if (idx) {
        // a loaded index must also be safe to use
        float q[4] = {0.5f, -1.f, 2.f, 0.f};
        Result r(idx, q, 1, 50);
        destroy_index(idx);
    }
    return ok;
}
} // namespace

TEST(BR_011_missing_file_and_null_path) {
    CHECK(load("no_such_file_tinyaiss.bin") == nullptr);
    CHECK(load(nullptr) == nullptr);
    CHECK(!loads({}));
    CHECK(!loads(std::vector<uint8_t>(10, 0)));
}

TEST(BR_011_valid_sources_load) {
    REQUIRE(loads(saved_flat_bytes(false)));
    REQUIRE(loads(saved_flat_bytes(true)));
    REQUIRE(loads(saved_ivf_bytes()));
}

TEST(BR_011_bad_identity_fields_rejected) {
    for (auto base : {saved_flat_bytes(true), saved_ivf_bytes()}) {
        auto b = base; put_u32(b, H_MAGIC, 0xDEADBEEF);  CHECK(!loads(b));
        b = base; put_u32(b, H_VERSION, 2);              CHECK(!loads(b));
        b = base; put_u32(b, H_TYPE, 2);                 CHECK(!loads(b));
        b = base; put_u32(b, H_METRIC, 2);               CHECK(!loads(b));
        b = base; put_u32(b, H_FLAGS, 1u << 7);          CHECK(!loads(b));
    }
}

TEST(BR_011_out_of_bounds_header_fields_rejected) {
    auto flat = saved_flat_bytes(true);
    auto b = flat; put_u32(b, H_DIM, 0);                     CHECK(!loads(b));
    b = flat; put_u32(b, H_DIM, MAX_DIMENSION + 1);          CHECK(!loads(b));
    b = flat; put_u32(b, H_STRIDE, 32);                      CHECK(!loads(b));
    b = flat; put_u64(b, H_NTOTAL, uint64_t(1) << 32);       CHECK(!loads(b));
    b = flat; put_u64(b, H_NTOTAL, 0xFFFFFFFFull);           CHECK(!loads(b));  // no huge allocation
    b = flat; put_u32(b, H_DIM, MAX_DIMENSION); put_u32(b, H_STRIDE, MAX_DIMENSION);
    CHECK(!loads(b));
    auto ivf = saved_ivf_bytes();
    b = ivf; put_u32(b, H_NLIST, 0);                         CHECK(!loads(b));
    b = ivf; put_u32(b, H_NLIST, MAX_NLIST + 1);             CHECK(!loads(b));
    b = ivf; put_u32(b, H_NLIST, MAX_NLIST);                 CHECK(!loads(b));  // file too short
    b = ivf; put_u32(b, H_NPROBE, 0);                        CHECK(!loads(b));
    b = ivf; put_u64(b, H_NTOTAL, 41);                       CHECK(!loads(b));
}

TEST(BR_011_truncated_files_rejected) {
    for (auto full : {saved_flat_bytes(false), saved_flat_bytes(true), saved_ivf_bytes()}) {
        uint32_t accepted = 0;
        for (size_t len = 0; len < full.size(); len++) {
            if (loads(std::vector<uint8_t>(full.begin(), full.begin() + long(len)))) accepted++;
        }
        CHECK_EQ(accepted, 0u);
    }
}

TEST(BR_011_inconsistent_ivf_list_metadata_rejected__B5) {
    const auto ivf = saved_ivf_bytes();
    const uint32_t nlist = 4, n = 40;
    const size_t offsets_at = H_SIZE + size_t(nlist) * 16 * 4;
    const size_t sizes_at = offsets_at + (nlist + 1) * 4;
    REQUIRE(get_u32(ivf, offsets_at + nlist * 4) == n);

    auto b = ivf; put_u32(b, sizes_at + (nlist - 1) * 4, n);       CHECK(!loads(b));  // list overruns storage
    b = ivf; put_u32(b, offsets_at + 4, 0xFFFFFFFFu);               CHECK(!loads(b));  // offset out of range
    b = ivf; put_u32(b, offsets_at, 1);                             CHECK(!loads(b));  // first list not at 0
    b = ivf; for (uint32_t c = 0; c < nlist; c++) put_u32(b, sizes_at + c * 4, 0);
    CHECK(!loads(b));                                                                    // sizes don't sum to ntotal
    b = ivf; put_u32(b, offsets_at + nlist * 4, n - 1);             CHECK(!loads(b));  // terminal offset wrong
    // swap two list sizes: offsets no longer a prefix sum
    b = ivf;
    uint32_t s0 = get_u32(b, sizes_at), s1 = get_u32(b, sizes_at + 4);
    if (s0 != s1) {
        put_u32(b, sizes_at, s1);
        put_u32(b, sizes_at + 4, s0);
        CHECK(!loads(b));
    }
}

// ================================================================ BR-012 ===
// Accessors

TEST(BR_012_null_handle_defaults) {
    CHECK_EQ(ntotal(nullptr), uint64_t(0));
    CHECK_EQ(dimension(nullptr), 0u);
    CHECK_EQ(metric(nullptr), MetricType::L2);
    CHECK_EQ(index_type(nullptr), IndexType::FLAT);
    CHECK_EQ(get_nprobe(nullptr), 0u);
    set_nprobe(nullptr, 3);
}

TEST(BR_012_ntotal_tracks_adds) {
    auto data = random_data(30, 3, 31);
    auto idx = hold(create_index(IndexType::FLAT, 3, MetricType::L2));
    for (uint64_t i = 1; i <= 3; i++) {
        REQUIRE(add(idx.get(), data.data(), nullptr, 10));
        CHECK_EQ(ntotal(idx.get()), 10 * i);
    }
}

// ================================================================ BR-013 ===
// Defensive API behavior

TEST(BR_013_null_arguments_fail_cleanly__S7) {
    auto data = random_data(20, 4, 32);
    IVFConfig cfg;
    cfg.nlist = 2;
    auto flat = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    auto ivf = hold(create_index(IndexType::IVF, 4, MetricType::L2, cfg));

    CHECK(!add(nullptr, data.data(), nullptr, 5));
    CHECK(!add(flat.get(), nullptr, nullptr, 5));
    CHECK(!train(nullptr, data.data(), 5));
    CHECK(!train(ivf.get(), nullptr, 5));
    CHECK(!save(nullptr, "x.bin"));
    CHECK(!save(flat.get(), nullptr));
    CHECK_EQ(ntotal(flat.get()), uint64_t(0));

    REQUIRE(add(flat.get(), data.data(), nullptr, 20));
    for (const Index* idx : {static_cast<const Index*>(nullptr), static_cast<const Index*>(flat.get())}) {
        Result r(idx, idx ? nullptr : data.data(), 2, 3);
        REQUIRE(r.r.ids != nullptr);
        for (uint32_t j = 0; j < 6; j++) {
            CHECK_EQ(r.r.ids[j], int64_t(-1));
            CHECK_EQ(r.r.distances[j], FMAX);
        }
    }
}

TEST(BR_013_oversized_result_request_returns_empty) {
    auto idx = hold(create_index(IndexType::FLAT, 4, MetricType::L2));
    float q[4] = {};
    SearchResult r = search(idx.get(), q, uint64_t(1) << 62, 16);
    CHECK(r.distances == nullptr);
    CHECK(r.ids == nullptr);
    free_result(r);
}

// ================================================================ BR-014 ===
// Portability and SIMD equivalence

TEST(BR_014_kernels_match_reference_on_unaligned_input__B7) {
    std::vector<float> buf_a = random_data(1, 96, 33), buf_b = random_data(1, 96, 34);
    uint32_t bad = 0;
    for (uint32_t dim = 1; dim <= 72; dim++) {
        for (uint32_t off : {0u, 1u, 2u, 3u, 5u, 7u}) {
            const float* a = buf_a.data() + off;          // deliberately not 32-byte aligned
            const float* b = buf_b.data() + (off + 3) % 8;
            double ref_l2 = 0, ref_ip = 0;
            for (uint32_t i = 0; i < dim; i++) {
                ref_l2 += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
                ref_ip += double(a[i]) * b[i];
            }
            double tol_l2 = 1e-4 * std::max(1.0, ref_l2), tol_ip = 1e-4 * std::max(1.0, std::fabs(ref_ip) + dim);
            if (std::fabs(distance_l2(a, b, dim) - ref_l2) > tol_l2) bad++;
            if (std::fabs(distance_ip(a, b, dim) - ref_ip) > tol_ip) bad++;
        }
    }
    CHECK_EQ(bad, 0u);
}

TEST(BR_014_batch_kernels_match_single) {
    const uint32_t dim = 13, stride = 16, n = 9;
    auto rows = random_data(n, stride, 35);
    auto q = random_data(1, dim + 1, 36);
    std::vector<float> l2(n), ip(n);
    distance_l2_batch(q.data() + 1, rows.data(), n, dim, stride, l2.data());
    distance_ip_batch(q.data() + 1, rows.data(), n, dim, stride, ip.data());
    for (uint32_t i = 0; i < n; i++) {
        CHECK_EQ(l2[i], distance_l2(q.data() + 1, rows.data() + i * stride, dim));
        CHECK_EQ(ip[i], distance_ip(q.data() + 1, rows.data() + i * stride, dim));
    }
}

// ================================================================ BR-015 ===
// Concurrency contract: concurrent const searches

TEST(BR_015_concurrent_searches_match_sequential) {
    const uint32_t dim = 16, n = 2000, nq = 50, k = 5;
    auto data = clustered_data(n, dim, 20, 37, false);
    IVFConfig cfg;
    cfg.nlist = 20;
    cfg.nprobe = 4;
    auto flat = hold(create_index(IndexType::FLAT, dim, MetricType::COSINE));
    auto ivf = hold(create_index(IndexType::IVF, dim, MetricType::L2, cfg));
    REQUIRE(add(flat.get(), data.data(), nullptr, n));
    REQUIRE(train(ivf.get(), data.data(), n));
    REQUIRE(add(ivf.get(), data.data(), nullptr, n));
    for (const Index* idx : {static_cast<const Index*>(flat.get()), static_cast<const Index*>(ivf.get())}) {
        Result seq(idx, data.data(), nq, k);
        std::vector<std::vector<int64_t>> got(4);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; t++) {
            threads.emplace_back([&, t] {
                for (int rep = 0; rep < 5; rep++) {
                    SearchResult r = search(idx, data.data(), nq, k);
                    got[t].assign(r.ids, r.ids + nq * k);
                    free_result(r);
                }
            });
        }
        for (auto& th : threads) th.join();
        std::vector<int64_t> want(seq.r.ids, seq.r.ids + nq * k);
        for (int t = 0; t < 4; t++) CHECK(got[t] == want);
    }
}

// ================================================================== main ===

int main(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
#if defined(TINYFAISS_USE_AVX2)
    const char* simd = "AVX2";
#elif defined(TINYFAISS_USE_NEON)
    const char* simd = "NEON";
#else
    const char* simd = "scalar";
#endif
    std::printf("tinyaiss tests (distance kernels: %s), filter '%s'\n", simd, filter.c_str());

    int run = 0, failed = 0;
    for (const TestCase& t : registry()) {
        if (t.name.compare(0, filter.size(), filter) != 0) continue;
        int before = g_failures;
        t.fn();
        ++run;
        bool ok = g_failures == before;
        if (!ok) ++failed;
        std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", t.name.c_str());
    }
    std::printf("%d tests, %d failed\n", run, failed);
    if (run == 0) {
        std::printf("no tests match '%s'\n", filter.c_str());
        return 1;
    }
    return failed == 0 ? 0 : 1;
}
