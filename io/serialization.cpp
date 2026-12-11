#include "serialization.h"
#include <fstream>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tinyaiss {

// header structure (64 bytes)
struct FileHeader {
    uint32_t magic;           // 0x00: magic number
    uint32_t version;         // 0x04: format version
    uint32_t index_type;      // 0x08: 0=flat, 1=ivf
    uint32_t metric_type;     // 0x0c: 0=l2, 1=cosine
    uint32_t dim;             // 0x10: original dimension
    uint32_t dim_stride;      // 0x14: padded dimension
    uint64_t ntotal;          // 0x18: total vectors
    uint32_t nlist;           // 0x20: number of lists (ivf only)
    uint32_t nprobe;          // 0x24: number of probes (ivf only)
    uint32_t flags;           // 0x28: FLAG_* bits (zero in files written by 0.1.0)
    uint8_t reserved[20];     // 0x2c: reserved for future use
};

static_assert(sizeof(FileHeader) == 64, "FileHeader must be 64 bytes");

// header flags. version 0.1.0 zero-initialized the reserved bytes, so its files
// read as flags == 0 and keep loading through the legacy paths below.
//
// FLAT: the id section is exactly ntotal ids. without this flag the legacy
// layout applies: a single -1 sentinel means sequential ids, anything else is
// the first of ntotal ids (so a custom first id of -1 was not representable).
static constexpr uint32_t FLAG_EXPLICIT_IDS = 1u << 0;
// IVF: cosine vectors were assigned to their most similar list. 0.1.0 assigned
// them to the least similar list; such files are re-assigned on load.
static constexpr uint32_t FLAG_COSINE_LISTS_BY_SIMILARITY = 1u << 1;
static constexpr uint32_t KNOWN_FLAGS = FLAG_EXPLICIT_IDS | FLAG_COSINE_LISTS_BY_SIMILARITY;

// validate header fields are within sane bounds
static bool validate_header_bounds(const FileHeader& header) {
    if (header.dim == 0 || header.dim > MAX_DIMENSION) return false;
    if (header.dim_stride != padded_dimension(header.dim)) return false;
    if (header.metric_type > 1) return false;
    if ((header.flags & ~KNOWN_FLAGS) != 0) return false;

    if (header.index_type == static_cast<uint32_t>(IndexType::IVF)) {
        if (header.nlist == 0 || header.nlist > MAX_NLIST) return false;
        if (header.nprobe == 0) return false;  // larger than nlist is clamped on load
    }

    // verify ntotal fits in uint32_t (internal storage type)
    if (header.ntotal > std::numeric_limits<uint32_t>::max()) return false;

    return true;
}

// validate file has enough remaining bytes for a read of expected_bytes
static bool validate_file_remaining(std::ifstream& file, uint64_t expected_bytes) {
    auto current_pos = file.tellg();
    if (current_pos == -1) return false;

    file.seekg(0, std::ios::end);
    auto end_pos = file.tellg();
    if (end_pos == -1) return false;

    file.seekg(current_pos);
    if (!file.good()) return false;

    return static_cast<uint64_t>(end_pos - current_pos) >= expected_bytes;
}

static bool read_bytes(std::ifstream& file, void* dst, uint64_t bytes) {
    if (bytes == 0) return true;
    file.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    return file.good();
}

// read and check the common part of the header
static bool read_header(std::ifstream& file, IndexType expected_type, FileHeader& header) {
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!file.good()) return false;

    if (header.magic != MAGIC_NUMBER || header.version != FORMAT_VERSION ||
        header.index_type != static_cast<uint32_t>(expected_type)) {
        return false;
    }

    // SEC-1: validate header fields are within sane bounds
    return validate_header_bounds(header);
}

bool save_index_flat(const IndexFlat& index, const char* path) {
    if (!path) return false;

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }

    const bool explicit_ids = index.ids != nullptr && index.ntotal > 0;

    // write header
    FileHeader header{};
    header.magic = MAGIC_NUMBER;
    header.version = FORMAT_VERSION;
    header.index_type = static_cast<uint32_t>(IndexType::FLAT);
    header.metric_type = static_cast<uint32_t>(index.metric);
    header.dim = index.dim;
    header.dim_stride = padded_dimension(index.dim);
    header.ntotal = index.ntotal;
    header.nlist = 0;
    header.nprobe = 0;
    header.flags = explicit_ids ? FLAG_EXPLICIT_IDS : 0;

    file.write(reinterpret_cast<const char*>(&header), sizeof(header));

    // write vectors
    size_t vector_bytes = index.vectors.bytes();
    if (vector_bytes > 0) {
        file.write(reinterpret_cast<const char*>(index.vectors.data), vector_bytes);
    }

    // write ids
    if (explicit_ids) {
        file.write(reinterpret_cast<const char*>(index.ids),
                  static_cast<std::streamsize>(index.ntotal) * sizeof(int64_t));
    } else {
        // write sentinel value to indicate sequential ids
        int64_t sentinel = -1;
        file.write(reinterpret_cast<const char*>(&sentinel), sizeof(int64_t));
    }

    file.close();
    return !file.fail();
}

IndexFlat* load_index_flat(const char* path) {
    if (!path) return nullptr;

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return nullptr;
    }

    FileHeader header;
    if (!read_header(file, IndexType::FLAT, header)) {
        return nullptr;
    }

    const bool explicit_ids = (header.flags & FLAG_EXPLICIT_IDS) != 0;
    if (explicit_ids && header.ntotal == 0) {
        return nullptr;
    }

    // SEC-3: check the file holds every section before allocating anything,
    // so a crafted header cannot trigger a huge allocation
    const uint64_t vector_bytes = header.ntotal * header.dim_stride * sizeof(float);
    const uint64_t id_bytes = explicit_ids ? header.ntotal * sizeof(int64_t)
                                           : sizeof(int64_t);
    if (vector_bytes > std::numeric_limits<size_t>::max() ||
        !validate_file_remaining(file, vector_bytes + id_bytes)) {
        return nullptr;
    }

    MetricType metric = static_cast<MetricType>(header.metric_type);
    std::unique_ptr<IndexFlat> index(new IndexFlat(header.dim, metric));

    // read vectors (allocate returns false on overflow or OOM)
    if (!index->vectors.allocate(static_cast<uint32_t>(header.ntotal), header.dim) ||
        !read_bytes(file, index->vectors.data, vector_bytes)) {
        return nullptr;
    }
    index->ntotal = static_cast<uint32_t>(header.ntotal);

    // read ids
    if (explicit_ids) {
        index->ids = new int64_t[index->ntotal];
        if (!read_bytes(file, index->ids, id_bytes)) {
            return nullptr;
        }
        return index.release();
    }

    // legacy layout: a -1 sentinel, or the first of ntotal ids
    int64_t first_id;
    if (!read_bytes(file, &first_id, sizeof(int64_t))) {
        return nullptr;
    }

    if (first_id != -1) {
        if (index->ntotal == 0) {
            return nullptr;
        }
        uint64_t remaining_id_bytes = static_cast<uint64_t>(index->ntotal - 1) * sizeof(int64_t);
        if (!validate_file_remaining(file, remaining_id_bytes)) {
            return nullptr;
        }
        index->ids = new int64_t[index->ntotal];
        index->ids[0] = first_id;
        if (!read_bytes(file, index->ids + 1, remaining_id_bytes)) {
            return nullptr;
        }
    }

    return index.release();
}

bool save_index_ivf(const IndexIVF& index, const char* path) {
    // an untrained index has no centroids, so there is nothing loadable to write
    if (!path || !index.is_trained) return false;

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }

    // write header
    FileHeader header{};
    header.magic = MAGIC_NUMBER;
    header.version = FORMAT_VERSION;
    header.index_type = static_cast<uint32_t>(IndexType::IVF);
    header.metric_type = static_cast<uint32_t>(index.metric);
    header.dim = index.dim;
    header.dim_stride = index.centroids.col_stride;
    header.ntotal = index.ntotal;
    header.nlist = index.nlist;
    header.nprobe = index.nprobe;
    header.flags = FLAG_COSINE_LISTS_BY_SIMILARITY;

    file.write(reinterpret_cast<const char*>(&header), sizeof(header));

    // write centroids
    file.write(reinterpret_cast<const char*>(index.centroids.data),
              index.centroids.bytes());

    // write list metadata. the list arrays are only allocated by the first
    // add(); before that every list is empty, so write zeros.
    if (index.lists.list_offsets && index.lists.list_sizes) {
        file.write(reinterpret_cast<const char*>(index.lists.list_offsets),
                  (static_cast<std::streamsize>(index.nlist) + 1) * sizeof(uint32_t));
        file.write(reinterpret_cast<const char*>(index.lists.list_sizes),
                  static_cast<std::streamsize>(index.nlist) * sizeof(uint32_t));
    } else {
        std::vector<uint32_t> zeros(static_cast<size_t>(index.nlist) + 1, 0);
        file.write(reinterpret_cast<const char*>(zeros.data()),
                  static_cast<std::streamsize>(zeros.size()) * sizeof(uint32_t));
        file.write(reinterpret_cast<const char*>(zeros.data()),
                  static_cast<std::streamsize>(index.nlist) * sizeof(uint32_t));
    }

    // write vectors
    if (index.ntotal > 0) {
        size_t vector_bytes = static_cast<size_t>(index.ntotal) *
                             index.lists.dim_stride * sizeof(float);
        file.write(reinterpret_cast<const char*>(index.lists.vectors),
                  vector_bytes);

        // write ids
        file.write(reinterpret_cast<const char*>(index.lists.ids),
                  static_cast<std::streamsize>(index.ntotal) * sizeof(int64_t));
    }

    file.close();
    return !file.fail();
}

// list i must start where list i-1 ends, and the lists must cover exactly
// ntotal vectors: search() and add() index the packed storage with these values
static bool validate_list_metadata(const InvertedLists& lists, uint32_t nlist, uint64_t ntotal) {
    if (lists.list_offsets[0] != 0) return false;
    for (uint32_t c = 0; c < nlist; c++) {
        uint64_t end = static_cast<uint64_t>(lists.list_offsets[c]) + lists.list_sizes[c];
        if (end > ntotal || lists.list_offsets[c + 1] != end) return false;
    }
    return lists.list_offsets[nlist] == ntotal;
}

IndexIVF* load_index_ivf(const char* path) {
    if (!path) return nullptr;

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return nullptr;
    }

    FileHeader header;
    if (!read_header(file, IndexType::IVF, header)) {
        return nullptr;
    }

    // SEC-3: check the file holds every section before allocating anything
    const uint64_t centroid_bytes = static_cast<uint64_t>(header.nlist) * header.dim_stride * sizeof(float);
    const uint64_t offsets_bytes = (static_cast<uint64_t>(header.nlist) + 1) * sizeof(uint32_t);
    const uint64_t sizes_bytes = static_cast<uint64_t>(header.nlist) * sizeof(uint32_t);
    const uint64_t vector_bytes = header.ntotal * header.dim_stride * sizeof(float);
    const uint64_t id_bytes = header.ntotal * sizeof(int64_t);
    if (vector_bytes > std::numeric_limits<size_t>::max() ||
        !validate_file_remaining(file, centroid_bytes + offsets_bytes + sizes_bytes +
                                       vector_bytes + id_bytes)) {
        return nullptr;
    }

    MetricType metric = static_cast<MetricType>(header.metric_type);
    std::unique_ptr<IndexIVF> index(new IndexIVF(header.dim, header.nlist, metric));

    // read centroids (allocate returns false on overflow or OOM)
    if (!index->centroids.allocate(header.nlist, header.dim) ||
        !read_bytes(file, index->centroids.data, centroid_bytes)) {
        return nullptr;
    }

    // read list metadata, vectors and ids
    if (!index->lists.allocate(header.nlist, header.dim, static_cast<uint32_t>(header.ntotal)) ||
        !read_bytes(file, index->lists.list_offsets, offsets_bytes) ||
        !read_bytes(file, index->lists.list_sizes, sizes_bytes) ||
        !validate_list_metadata(index->lists, header.nlist, header.ntotal) ||
        !read_bytes(file, index->lists.vectors, vector_bytes) ||
        !read_bytes(file, index->lists.ids, id_bytes)) {
        return nullptr;
    }

    index->is_trained = true;
    index->ntotal = static_cast<uint32_t>(header.ntotal);
    index->set_nprobe(header.nprobe);

    // files from 0.1.0 put each cosine vector in its least similar list, which
    // the corrected search would never probe: re-assign every vector
    if (metric == MetricType::COSINE && index->ntotal > 0 &&
        (header.flags & FLAG_COSINE_LISTS_BY_SIMILARITY) == 0) {
        const uint32_t n = index->ntotal;
        const uint32_t dim = index->dim;
        std::vector<float> rows(static_cast<size_t>(n) * dim);
        for (uint32_t i = 0; i < n; i++) {
            std::memcpy(rows.data() + static_cast<size_t>(i) * dim,
                        index->lists.vectors + static_cast<size_t>(i) * index->lists.dim_stride,
                        dim * sizeof(float));
        }
        std::vector<int64_t> ids(index->lists.ids, index->lists.ids + n);

        index->lists.free();
        index->ntotal = 0;
        if (!index->add(rows.data(), ids.data(), n)) {
            return nullptr;
        }
    }

    return index.release();
}

} // namespace tinyaiss
