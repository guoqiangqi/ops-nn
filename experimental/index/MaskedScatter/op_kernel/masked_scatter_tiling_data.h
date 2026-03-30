/**
 * MaskedScatter 算子 Tiling 数据结构
 *
 * 功能：根据布尔掩码张量 mask，将 updates 张量的元素按顺序散布到输入张量 x 中
 */

#ifndef MASKED_SCATTER_TILING_DATA_H
#define MASKED_SCATTER_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

struct MaskedScatterTilingData {
    uint32_t totalElements;      // 总元素数（x 和 mask 的元素数）
    uint32_t updatesElements;    // updates 的元素数
    uint32_t coreDataNum;        // 单核心处理数据量
    uint32_t tileNum;            // 单核心 Tile 分块数
    uint32_t tileSize;           // Tile 大小
    uint32_t tailDataNum;        // 尾块数据量
    uint32_t coreNum;            // 核心数量
    uint32_t tilingKey;          // tilingkey: 0=updates为标量, 1=updates为张量
};

#endif // MASKED_SCATTER_TILING_DATA_H
