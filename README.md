# tinyaiss

 A personal learning project inspired by [FAISS](https://github.com/facebookresearch/faiss).

## What's Included

- IndexFlat (brute-force exact search)
- IndexIVF (inverted file index with k-means clustering)
- L2 and cosine distance metrics
- Basic save/load functionality
- AVX2 (x86-64) and NEON (ARM) distance kernels, with a scalar fallback
- small codebase, zero dependencies

## Building

```bash
mkdir build && cd build
cmake ..
cmake --build .
ctest --output-on-failure
```

CMake options:

- `-DTINYAISS_ENABLE_AVX2=OFF`: skip the AVX2/FMA kernels, so the binary also runs on x86-64 CPUs without AVX2 (default `ON`)
- `-DTINYAISS_SANITIZE=ON`: build with AddressSanitizer and UndefinedBehaviorSanitizer (GCC/Clang)

## Usage

```cpp
#include "api/tinyAISS.h"

using namespace tinyaiss;

// Create index (nullptr if the parameters are invalid)
auto* index = create_index(IndexType::FLAT, dim, MetricType::L2);

// Add vectors (false if nothing was added)
if (!add(index, data, nullptr, n)) { /* handle error */ }

// Search
SearchResult result = search(index, query, 1, k);

// Cleanup
free_result(result);
destroy_index(index);
```

See `main.cpp` and `tests/example_usage.cpp` for complete examples.

## API

See `api/tinyAISS.h` for the complete API. Key functions:

- `create_index()`: create an IndexFlat or IndexIVF. Returns `nullptr` for an unknown type or metric, `dim` outside 1–65536, or `nlist` outside 1–1,000,000.
- `train()`: train an IVF index (required before adding vectors). Needs at least `nlist` training vectors, and fails on an index that already holds vectors.
- `add()`: add vectors with optional custom IDs. Without IDs, each vector's ID is its insertion position.
- `search()`: k-NN search.
- `save()`/`load()`: persistence.

`train()`, `add()` and `save()` return `false` when they did nothing (for example adding to an untrained IVF index, or an unwritable path). The index is left unchanged in that case.

### Search results

- Results are row-major: entry `j` of query `q` is at `ids[q * k + j]`, nearest first.
- Slots without a result (k larger than the number of candidates) hold ID `-1` and distance `FLT_MAX`.
- **L2** distances are squared Euclidean.
- **Cosine** distances are `-cosine_similarity`, in `[-1, 1]`, so the most similar vector has the smallest distance. Vectors are normalized internally; your buffers are not modified.
- `k == 0` or `nq == 0` returns null arrays; `free_result()` still accepts them.

### IVF

- `nprobe` (lists scanned per query) is clamped to `[1, nlist]`. `get_nprobe()` returns the value in effect.
- With `nprobe == nlist`, IVF returns the same results as a flat index.

## Limitations

- Single-threaded, CPU-only. Concurrent `search()` calls on one index are safe; anything else running concurrently on the same index is not.
- In-memory only (no mmap)
- Float32 vectors only, at most 2³²−1 vectors per index
- Saved files use the host's byte order and are not portable between little- and big-endian machines.

## License

MIT License - see [LICENSE](LICENSE).
