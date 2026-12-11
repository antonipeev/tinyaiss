#pragma once

#include "../index_flat/index_flat.h"
#include "../index_ivf/index_ivf.h"
#include <cstdint>

namespace tinyaiss {

// file format constants
constexpr uint32_t MAGIC_NUMBER = 0x54464149; // "tfai"
constexpr uint32_t FORMAT_VERSION = 1;

// file layout: 64-byte header, then raw host-endian arrays (not portable
// across endianness). files written by 0.1.0 still load.

// save indexflat to binary file; returns false if the file can't be written
bool save_index_flat(const IndexFlat& index, const char* path);

// load indexflat from binary file; nullptr if missing, corrupt or truncated
IndexFlat* load_index_flat(const char* path);

// save indexivf to binary file; returns false if the index is untrained or
// the file can't be written
bool save_index_ivf(const IndexIVF& index, const char* path);

// load indexivf from binary file; nullptr if missing, corrupt or truncated
IndexIVF* load_index_ivf(const char* path);

} // namespace tinyaiss
