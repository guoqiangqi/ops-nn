#ifndef KVARN_STORE_TILE_K_KERNEL_TILING_DATA_H_
#define KVARN_STORE_TILE_K_KERNEL_TILING_DATA_H_

#include <cstdint>

struct KvarnStoreTileKKernelTilingData {
    int32_t bits;
    int32_t sinkhorn_iters;
    int32_t tile_count;
    int32_t packed_group;
};

#endif
