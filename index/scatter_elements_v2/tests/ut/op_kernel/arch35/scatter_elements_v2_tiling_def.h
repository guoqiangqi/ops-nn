/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file scatter_elements_v2_tiling_def.h
 * \brief arch35（Ascend950）WithSorted 路径的 TilingData 桩结构体。
 *        字段定义顺序必须与 op_host/arch35/scatter_elements_v2_asc_tiling.h
 *        BEGIN_TILING_DATA_DEF 完全一致（kernel 通过 GET_TILING_DATA_WITH_STRUCT
 *        按字段顺序解析），本文件由 kernel UT 通过 -include 注入替换真实 tiling 头。
 */
#ifndef TEST_SCATTER_ELEMENTS_V2_ASC_TILING_DEF_H_
#define TEST_SCATTER_ELEMENTS_V2_ASC_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"

struct ScatterElementsV2AscTilingData {
    uint64_t dataStride[7] = {1, 1, 1, 1, 1, 1, 1};
    uint64_t indicesStride[7] = {1, 1, 1, 1, 1, 1, 1};
    uint64_t updatesStride[7] = {1, 1, 1, 1, 1, 1, 1};
    int64_t loopLength = 0;
    int64_t allAxis = 0;
    int64_t dataAxis = 0;
    int64_t updatesAxis = 0;
    int64_t preAxis = 0;
    int64_t midAxis = 0;
    int64_t afterAxis = 0;
    int64_t indicesUsedCoreNum = 0;
    int64_t indicesNormBlockData = 0;
    int64_t indicesTailBlockData = 0;
    int64_t baseS = 0;
    int64_t baseA = 0;
    int64_t isDeterministic = 0;
    int16_t rank = 0;
    int16_t dim = 0;
    uint32_t sortSharedBufSize = 0;
    int64_t indicesTotalNum = 0;
    int64_t keySize = 0;
    int32_t shapeMode = 0;
    int32_t dimNormalized = 0;
    int64_t varAxisDim = 0;
    uint32_t numTileData = 0;
    uint32_t tileCount = 0;
    uint32_t activeCores = 0;
    uint32_t tmpUbSize = 0;
    uint32_t isSingleCore = 0;
    uint64_t wsLinearIdxOff = 0;
    uint64_t wsSortedOff = 0;
    uint64_t wsPermOff = 0;
    uint64_t wsSrcPosOff = 0;
    int32_t countMode = 0;
};

// 桩头在 kernel UT 编译中被 -include 全局注入：
// 1. apt.cpp 的 ORIG_DTYPE_VAR/ORIG_DTYPE_INDICES 据此宏选 dtype（与 AddOpTestCase 编译宏一致）
// 2. kernel 解析 tiling 用 GET_TILING_DATA_WITH_STRUCT（内存布局与 op_host 真实头一致）
// 3. InitTilingData 由桩头自身定义：UT 宿主编译走 memcpy（tiling.bin 字节序 == 结构体布局）
#define ORIG_DTYPE_VAR DT_FLOAT
#define ORIG_DTYPE_INDICES DT_INT32

inline void InitTilingData(uint8_t* tiling, ScatterElementsV2AscTilingData* constData)
{
    memcpy(constData, tiling, sizeof(ScatterElementsV2AscTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg)    \
    ScatterElementsV2AscTilingData tilingData;    \
    InitTilingData(tilingArg, &tilingData)

#endif // TEST_SCATTER_ELEMENTS_V2_ASC_TILING_DEF_H_
