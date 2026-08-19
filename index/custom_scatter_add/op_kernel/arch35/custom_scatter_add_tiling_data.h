/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file custom_scatter_add_tiling_data.h
 * \brief tiling data struct for custom_scatter_add
 */

#ifndef CUSTOM_SCATTER_ADD_TILING_DATA_H
#define CUSTOM_SCATTER_ADD_TILING_DATA_H

#include <cstdint>

struct CustomScatterAddTilingData {
    // 三阶段通用
    int32_t  needCoreNum;        // 实际使用核数
    int64_t  totalIndexNum;      // 散点数 N = index.numel()
    int64_t  totalVarElems;      // var 总元素数
    int32_t  varRank;            // var/index/src 的秩 (1~8)
    int32_t  dimNormalized;      // 归一化后的 scatter 维度 [0, rank-1]

    // Phase1 线性索引计算
    int64_t  varDims[8];         // var 各维尺寸（负索引归一化用）
    int64_t  varStrides[8];      // var 各维行主序步长（元素数）
    int64_t  indexDims[8];       // index 各维尺寸
    int64_t  indexStrides[8];    // index 各维行主序步长（坐标反解用）
    int64_t  srcDims[8];         // src 各维尺寸（SUBSET 场景用）
    int64_t  srcStrides[8];      // src 各维行主序步长（SUBSET 场景 srcPos 计算用）

    // Phase2 (SortLib)
    uint32_t numTileData;        // 单 tile 数据量
    uint32_t tileCount;          // tile 总数
    uint32_t activeCores;        // SortLib 实际使用核数
    uint32_t tmpUbSize;          // SortLib 临时 UB 大小
    uint32_t isSingleCore;       // 单核快路径标记（1=单核 AscendC::Sort）

    // workspace 布局（MDE §4.3，相对 usrWs 基址的偏移，单位字节）
    int64_t  sortWsBytes;        // 段1 sortWorkspace 大小
    int64_t  wsLinearIdxOff;     // 段2 linearIdxBuffer 偏移
    int64_t  wsSortedOff;        // 段3 sortedLinearIdxBuffer 偏移
    int64_t  wsPermOff;          // 段4 permutation 偏移
    int64_t  wsSrcPosOff;        // 段5 srcPosBuffer 偏移（SUBSET 场景用，SAME 场景为 0）
};

#endif
