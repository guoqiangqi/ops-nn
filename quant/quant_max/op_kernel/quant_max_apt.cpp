/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You can not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/quant_max_per_tensor_regbase.h"
#include "arch35/quant_max_per_tensor_single_core.h"
#include "arch35/quant_max_tiling_data.h"
#include "arch35/quant_max_struct.h"

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace AscendC;
using namespace QuantMax;

// 多核模式 kernel（原有实现）
template <uint64_t RoundMode>
__global__ __aicore__ void quant_max_multi_core(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace, GM_ADDR tiling)
{
    int64_t oriOverflowMode = GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    REGISTER_TILING_DEFAULT(QuantMaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantMaxTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    QuantMaxPerTensorRegbase<DTYPE_X, DTYPE_Y, RoundMode> op(&tilingData);
    op.Init(x, scale, y, amax, workspace);
    op.Process();
    op.MergeAmax();
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
}

// 单核模式 kernel（新实现，数据量 < 4K）
template <uint64_t RoundMode>
__global__ __aicore__ void quant_max_single_core(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace, GM_ADDR tiling)
{
    int64_t oriOverflowMode = GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    REGISTER_TILING_DEFAULT(QuantMaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantMaxTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    QuantMaxPerTensorSingleCore<DTYPE_X, DTYPE_Y, RoundMode> op(&tilingData);
    op.Init(x, scale, y, amax);
    op.Process();
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
}

// 统一的 kernel 入口，根据 isSingleCore 模板参数选择实现
// 模板参数：RoundMode, isSingleCore
template <uint64_t RoundMode, uint32_t IsSingleCore>
__global__ __aicore__ void quant_max(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace, GM_ADDR tiling)
{
    if constexpr (IsSingleCore == TPL_SINGLE_CORE_MODE) {
        quant_max_single_core<RoundMode>(x, scale, y, amax, workspace, tiling);
    } else {
        quant_max_multi_core<RoundMode>(x, scale, y, amax, workspace, tiling);
    }
}
