/**
 * MaskedScatter operator tiling data structure
 * Huawei Ascend CANN Open Software
 */
#ifndef __MASKED_SCATTER_TILING_DATA_H__
#define __MASKED_SCATTER_TILING_DATA_H__

struct MaskedScatterTilingData {
 uint32_t totalElements; // 总元素数
 uint32_t coreDataNum; // 每个核心处理的数据量
 uint32_t coreNum; // 使用的核心数
 uint32_t tileSize; // 每次处理的数据块大小
 uint32_t tileNum; // 每个核心的数据块数
 uint32_t tailDataNum; // 尾部数据数量
 uint32_t updatesElements; // updates 张量的元素数（仅张量模式使用）
 uint32_t tilingKey; // 0: 标量模式, 1: 张量模式
};
#endif
