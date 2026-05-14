#ifndef __MASKED_SCATTER_TILING_DATA_H__
#define __MASKED_SCATTER_TILING_DATA_H__

struct MaskedScatterTilingData {
    uint32_t totalElements;    // Total number of elements in x/mask
    uint32_t updatesElements; // Number of elements in updates
    uint32_t coreDataNum;     // Elements per core
    uint32_t tileSize;        // Elements per tile
    uint32_t tileNum;         // Number of tiles
    uint32_t tailDataNum;     // Elements in last tile
    uint32_t coreNum;         // Number of cores used
    uint32_t tilingKey;       // 0=scalar, 1=tensor mode
    uint32_t coreUpdateStride; // Approx updates per core (= updatesElements / coreNum)
};

#endif  // __MASKED_SCATTER_TILING_DATA_H__
