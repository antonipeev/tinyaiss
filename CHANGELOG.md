# Changelog

## [Unreleased]

### Fixed
- The library did not compile with Clang/libc++ (missing `<cstddef>` in `core/aligned_matrix.h`).
- Search results were out of order whenever fewer than `k` candidates were found (common with IVF and small `nprobe`).
- `search()` with `k == 0` wrote out of bounds.
- Flat index: adding vectors with custom IDs after adding vectors without them gave the earlier vectors garbage IDs.
- Saving an IVF index before the first `add()` crashed.
- Loading a corrupted IVF file could read and write out of bounds. List metadata is now validated, and file sizes are checked before anything is allocated.
- Cosine IVF: k-means and list selection treated similarity as distance, so vectors went to their least similar list and k-means++ sampled from a negative range. Training now uses spherical k-means. Cosine IVF files written by 0.1.0 are re-assigned to the correct lists when loaded.
- AVX2 kernels used aligned loads on caller buffers with no alignment guarantee, which crashes on x86-64.
- `nlist == 0`, or `train()` with no vectors, crashed.
- Offset arithmetic could overflow 32 bits on very large indexes.
- `set_nprobe(0)` made IVF search return nothing, and the saved file could not be loaded.
- Flat index: a custom ID of `-1` in the first position was lost on save/load.
- `verify_structure.sh` checked for files that no longer exist; `generate_solution.bat` failed on a clean checkout.

### Changed
- `train()`, `add()` and `save()` return `bool` instead of `void`. Existing calls still compile.
- `create_index()` returns `nullptr` for invalid parameters.
- IVF `train()` rejects fewer than `nlist` vectors and re-training an index that already holds vectors.
- `nprobe` is clamped to `[1, nlist]`.
- Null data, query or path arguments no longer crash.
- File format: a flags field now occupies 4 of the reserved header bytes. The format version is still 1, and 0.1.0 files still load.

### Added
- Requirement-based test suite (`tests/test_tinyaiss.cpp`), run with `ctest`.
- CMake options `TINYAISS_ENABLE_AVX2` and `TINYAISS_SANITIZE`.

## [0.1.0] - 2026-02-15

Initial implementation:
- IndexFlat (exact search)
- IndexIVF (approximate search with k-means)
- L2 and cosine distance metrics
- Save/load functionality
- 113 unit tests (not included in this repository)
