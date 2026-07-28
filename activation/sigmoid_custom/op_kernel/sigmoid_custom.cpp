/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sigmoid_custom.h"

enum class SigmoidCustomTilingKey : uint32_t
{
    TILING_KEY_FP32 = 0,
    TILING_KEY_FP16 = 1,
    TILING_KEY_BF16 = 2,
    TILING_KEY_FUSED_ADD = 3,
};

template <uint32_t schMode>
__global__ __aicore__ void sigmoid_custom(GM_ADDR x, GM_ADDR y, GM_ADDR bias,
                                          GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SigmoidCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidCustomTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(SigmoidCustomTilingKey::TILING_KEY_FP32)) {
        NsSigmoidCustom::SigmoidCustom<float> op;
        op.Init(x, y, tilingData.totalLength, tilingData.blockDim,
                tilingData.smallCoreDataNum, tilingData.bigCoreDataNum,
                tilingData.finalSmallTileNum, tilingData.finalBigTileNum,
                tilingData.tileLength, tilingData.smallTailDataNum,
                tilingData.bigTailDataNum, tilingData.tailBlockNum);
        op.Process();
    }

    if constexpr (schMode == static_cast<uint32_t>(SigmoidCustomTilingKey::TILING_KEY_FP16)) {
        NsSigmoidCustom::SigmoidCustom<half> op;
        op.Init(x, y, tilingData.totalLength, tilingData.blockDim,
                tilingData.smallCoreDataNum, tilingData.bigCoreDataNum,
                tilingData.finalSmallTileNum, tilingData.finalBigTileNum,
                tilingData.tileLength, tilingData.smallTailDataNum,
                tilingData.bigTailDataNum, tilingData.tailBlockNum);
        op.Process();
    }

    if constexpr (schMode == static_cast<uint32_t>(SigmoidCustomTilingKey::TILING_KEY_BF16)) {
        NsSigmoidCustom::SigmoidCustom<bfloat16_t> op;
        op.Init(x, y, tilingData.totalLength, tilingData.blockDim,
                tilingData.smallCoreDataNum, tilingData.bigCoreDataNum,
                tilingData.finalSmallTileNum, tilingData.finalBigTileNum,
                tilingData.tileLength, tilingData.smallTailDataNum,
                tilingData.bigTailDataNum, tilingData.tailBlockNum);
        op.Process();
    }

    if constexpr (schMode == static_cast<uint32_t>(SigmoidCustomTilingKey::TILING_KEY_FUSED_ADD)) {
        // FusedAdd: input must be float; op_api layer guarantees Cast for FP16/BF16
        NsSigmoidCustom::SigmoidCustom<float> op;
        op.Init(x, y, tilingData.totalLength, tilingData.blockDim,
                tilingData.smallCoreDataNum, tilingData.bigCoreDataNum,
                tilingData.finalSmallTileNum, tilingData.finalBigTileNum,
                tilingData.tileLength, tilingData.smallTailDataNum,
                tilingData.bigTailDataNum, tilingData.tailBlockNum, bias);
        op.ProcessFused();
    }
}
