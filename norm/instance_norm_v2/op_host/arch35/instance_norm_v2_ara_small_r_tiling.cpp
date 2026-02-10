/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file instance_norm_v2_ara_small_r_tiling.cpp
 * \brief InstanceNorm V2 ARA small r tiling implementation for NHWC format
 */

#include "instance_norm_v2_tiling.h"
#include "op_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "util/math_util.h"

using namespace ge;
using namespace Ops::Base;

namespace optiling
{
static constexpr int64_t BLOCK_SIZE = 32;
static constexpr int64_t UB_RESERVED_BYTE = 1024;

bool InstanceNormV2ARASmallRTiling::IsCapable()
{
    OP_CHECK_IF(a0_ == DIM_NUM_ONE,
                    OP_LOGI(context_->GetNodeName(),
                            "ARA small r template is for NHWC format only."),
                    return false);

    OP_CHECK_IF(dataFormat_ != ge::FORMAT_NHWC,
                    OP_LOGI(context_->GetNodeName(), "ARA small r template is for NHWC format only."),
                    return false);

    return true;
}

ge::graphStatus InstanceNormV2ARASmallRTiling::DoOpTiling()
{
    a0TileBase_ = xDtype_ == ge::DT_FLOAT ? vlFp32_ : vlFp16_;

    // Calculate small R factor (how many R elements can be processed at once)
    int64_t bytesPerR = tileA0Len_ * (xDtypeSize_ + FLOAT32_BYTES);
    int64_t smallRFactorMax = (aicoreParams_.ubSize - UB_RESERVED_BYTE) /
        (DOUBLE_BUFFER * bytesPerR + DOUBLE_BUFFER * FLOAT32_BYTES * 3 +  // xQueue, yQueue
         FLOAT32_BYTES * 4 +                                                // xMax, xSum, xSumSq, rstd
         gammaDtypeSize_ + betaDtypeSize_);                                 // gamma, beta

    OP_CHECK_IF(smallRFactorMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "ARA small r template is not capable. ubFactor %ld", smallRFactorMax),
                    return ge::GRAPH_PARAM_INVALID);

    smallRFactorMax = smallRFactorMax > r_ ? r_ : smallRFactorMax;

    int64_t smallRFactor = smallRFactorMax;
    int64_t smallRTotalLoop = CeilDiv(r_, smallRFactor);
    int64_t smallRTail = r_ - smallRFactor * (smallRTotalLoop - 1);
    int64_t smallRLoop = CeilDiv(smallRFactor, vlFp32_);

    // Calculate tile A0 parameters
    int64_t a0FactorMax = CeilDiv(a0_, a0TileBase_);
    int64_t totalTilesMax = a1_ * a0FactorMax;
    int64_t a0Inner = CeilDiv(totalTilesMax, static_cast<int64_t>(aicoreParams_.numBlocks));
    if (a0Inner > a0FactorMax) {
        a0Inner = a0FactorMax;
    }

    tileA0Len_ = a0Inner * a0TileBase_;
    a0Outer_ = CeilDiv(a0_, tileA0Len_);
    tileA0Tail_ = a0_ - tileA0Len_ * (a0Outer_ - 1);

    totalTiles_ = a1_ * a0Outer_;
    tilesPerCore_ = CeilDiv(totalTiles_, static_cast<int64_t>(aicoreParams_.numBlocks));
    usedCoreNums_ = CeilDiv(totalTiles_, tilesPerCore_);

    tilingData_.set_totalRLen(r_);
    tilingData_.set_totalA0Len(a0_);
    tilingData_.set_totalTiles(totalTiles_);
    tilingData_.set_tilesPerCore(tilesPerCore_);
    tilingData_.set_usedCoreNums(usedCoreNums_);
    tilingData_.set_tileA0Outer(a0Outer_);
    tilingData_.set_tileA0Len(tileA0Len_);
    tilingData_.set_tileA0Tail(tileA0Tail_);
    tilingData_.set_smallRFactor(smallRFactor);
    tilingData_.set_smallRLoop(smallRLoop);
    tilingData_.set_smallRTotalLoop(smallRTotalLoop);
    tilingData_.set_smallRTail(smallRTail);
    tilingData_.set_epsilon(epsilon_);

    // Find nearest power of two for rstd calculation
    int64_t powerOfTwoForR = DIM_NUM_ONE;
    int64_t temp = r_;
    while (temp > CONST_TWO) {
        powerOfTwoForR *= CONST_TWO;
        temp /= CONST_TWO;
    }
    tilingData_.set_powerOfTwoForR(powerOfTwoForR);

    return ge::GRAPH_SUCCESS;
}

uint64_t InstanceNormV2ARASmallRTiling::GetTilingKey() const
{
    return TILINGKEY_ARA_SMALL_R;
}

ge::graphStatus InstanceNormV2ARASmallRTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(InstanceNormV2, InstanceNormV2ARASmallRTiling, TEMPLATE_ARA_SMALL_R_PRIORITY);

}  // namespace optiling