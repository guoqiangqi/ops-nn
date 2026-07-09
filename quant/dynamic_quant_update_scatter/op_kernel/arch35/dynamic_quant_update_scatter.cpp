/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file dynamic_quant_update_scatter.cpp
 * \brief DynamicQuantUpdateScatter arch35 (Ascend950 / DAV_3510) kernel entry.
 *
 * arch35 移植:计算逻辑与 A2 完全一致(动态量化 + scatter 更新),复用同族 A2 的
 * 手写 TPipe/TBuf + 高层 Vec API 计算头(comm + 7 策略头 verbatim),仅 tiling 数据从
 * framework GET_TILING_DATA 换成 regbase 的 plain-POD GET_TILING_DATA_WITH_STRUCT。
 * TilingKey 分发沿用 A2 的 TILING_MODE_AXIS_NEG_2 系列(100~106)。
 */
#include "kernel_operator.h"
#include "dynamic_quant_update_scatter_tiling_data.h"
#include "dynamic_quant_update_scatter_each_core.h"
#include "dynamic_quant_update_scatter_each_core_large_batch.h"
#include "dynamic_quant_update_scatter_each_core_large_ele_little_quant.h"
#include "dynamic_quant_update_scatter_each_core_large_ele_large_quant.h"
#include "dynamic_quant_update_scatter_each_core_large_batch_little_quant.h"
#include "dynamic_quant_update_scatter_each_core_large_batch_large_quant.h"
#include "dynamic_quant_update_scatter_each_core_large_ele_little_quant_mod.h"

#define TILING_MODE_AXIS_NEG_2 100
#define TILING_MODE_AXIS_NEG_2_LARGE_BATCH 101
#define TILING_MODE_AXIS_NEG_2_LARGE_ELE_LITTLE_QUANT 102
#define TILING_MODE_AXIS_NEG_2_LARGE_ELE_LARGE_QUANT 103
#define TILING_MODE_AXIS_NEG_2_LARGE_BATCH_LITTLE_QUANT 104
#define TILING_MODE_AXIS_NEG_2_LARGE_BATCH_LARGE_QUANT 105
#define TILING_MODE_AXIS_NEG_2_LARGE_ELE_LITTLE_MOD_64 106

using namespace AscendC;
using namespace DynamicQuantUpdateScatterND;

extern "C" __global__ __aicore__ void dynamic_quant_update_scatter(GM_ADDR var, GM_ADDR varScale, GM_ADDR indices,
                                                                   GM_ADDR updates, GM_ADDR smoothScales,
                                                                   GM_ADDR varOut, GM_ADDR varScaleOut,
                                                                   GM_ADDR workSpace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(DynamicQuantUpdateScatterRegbaseTilingData);
    if (var == nullptr || varScale == nullptr || indices == nullptr || updates == nullptr) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(DynamicQuantUpdateScatterRegbaseTilingData, tilingData, tiling);
    if (TILING_KEY_IS(TILING_MODE_AXIS_NEG_2)) {
        DynamicQuantUpdateScatterEachCore<DTYPE_VAR, DTYPE_INDICES, DTYPE_UPDATES> op;
        op.Init(var, varScale, indices, updates, smoothScales, &tilingData);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(TILING_MODE_AXIS_NEG_2_LARGE_BATCH)) {
        DynamicQuantUpdateScatterEachCoreLargeBatch<DTYPE_VAR, DTYPE_INDICES, DTYPE_UPDATES> op;
        op.Init(var, varScale, indices, updates, smoothScales, &tilingData);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(TILING_MODE_AXIS_NEG_2_LARGE_ELE_LITTLE_QUANT)) {
        DynamicQuantUpdateScatterEachCoreLargeEleLittleQuant<DTYPE_VAR, DTYPE_INDICES, DTYPE_UPDATES> op;
        op.Init(var, varScale, indices, updates, smoothScales, &tilingData);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(TILING_MODE_AXIS_NEG_2_LARGE_ELE_LARGE_QUANT)) {
        DynamicQuantUpdateScatterEachCoreLargeEleLargeQuant<DTYPE_VAR, DTYPE_INDICES, DTYPE_UPDATES> op;
        op.Init(var, varScale, indices, updates, smoothScales, &tilingData);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(TILING_MODE_AXIS_NEG_2_LARGE_BATCH_LITTLE_QUANT)) {
        DynamicQuantUpdateScatterEachCoreLargeBatchLittleQuant<DTYPE_VAR, DTYPE_INDICES, DTYPE_UPDATES> op;
        op.Init(var, varScale, indices, updates, smoothScales, &tilingData);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(TILING_MODE_AXIS_NEG_2_LARGE_BATCH_LARGE_QUANT)) {
        DynamicQuantUpdateScatterEachCoreLargeBatchLargeQuant<DTYPE_VAR, DTYPE_INDICES, DTYPE_UPDATES> op;
        op.Init(var, varScale, indices, updates, smoothScales, &tilingData);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(TILING_MODE_AXIS_NEG_2_LARGE_ELE_LITTLE_MOD_64)) {
        DynamicQuantUpdateScatterEachCoreLargeEleLittleQuantMod<DTYPE_VAR, DTYPE_INDICES, DTYPE_UPDATES> op;
        op.Init(var, varScale, indices, updates, smoothScales, &tilingData);
        op.Process(&tilingData);
    } else {
    }
}
