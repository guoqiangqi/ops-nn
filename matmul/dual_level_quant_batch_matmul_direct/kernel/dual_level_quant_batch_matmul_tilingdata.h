/**
 * dual_level_quant_batch_matmul_tilingdata.h
 *
 * TilingData POD struct for <<<>>> direct-invoke mode.
 * Shared between kernel side and host side.
 * Fields, types, and order match the original DualLevelQuantBatchMatmulBasicTilingData
 * from the registry-invoke project's tiling_data.h exactly.
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_TILINGDATA_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_TILINGDATA_H

#include <cstdint>

enum class L2CacheMode : std::uint32_t
{
    L2_CACHE_DEFAULT = 0,
    A_L2_CACHE_DISABLE = 1,
    B_L2_CACHE_DISABLE = 2,
    ALL_L2_CACHE_DISABLE = 3,
};

// tiling data: 8B aligned, with padding fields where needed
#pragma pack(push, 8)
struct DualLevelQuantBatchMatmulBasicTilingData {
    uint8_t l1BufferNum = 2;
    bool hasBias = false;
    L2CacheMode l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
    uint32_t usedCoreNum = 0;
    uint32_t mSize = 0;
    uint32_t nSize = 0;
    uint32_t kSize = 0;
    uint32_t mL1Size = 256;
    uint32_t nL1Size = 256;
    uint32_t kL1Size = 512;
    uint32_t level0GroupSize = 512;

    // Tail-core optimization parameters
    uint32_t mTailTile = 0;
    uint32_t nTailTile = 0;
    uint32_t mBaseTailSplitCnt = 1;
    uint32_t nBaseTailSplitCnt = 1;
    uint32_t mTailMain = 1;
    uint32_t nTailMain = 1;
};
#pragma pack(pop)

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_TILINGDATA_H
