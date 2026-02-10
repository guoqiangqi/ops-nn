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
 * \file instance_norm_v2_ar_small_r_tiling.cpp
 * \brief InstanceNorm V2 AR non-full load tiling implementation for NCHW format
 */

#include "instance_norm_v2_tiling.h"
#include "util/math_util.h"
#include "op_util.h"
#include "tiling_base/tiling_templates_registry.h"

using namespace Ops::Base;
using namespace ge;

namespace optiling
{
static constexpr int64_t BLOCK_SIZE = 32;
static constexpr int64_t UB_RESERVED_BYTE = 1024;

bool InstanceNormV2TilingARSmallR::IsCapable()
{
    OP_CHECK_IF(a0_ != DIM_NUM_ONE,
                    OP_LOGI(context_->GetNodeName(), "AR small r template is for NCHW format only."),
                    return false);

    OP_CHECK_IF(dataFormat_ != ge::FORMAT_NCHW,
                    OP_LOGI(context_->GetNodeName(), "AR small r template is for NCHW format only."),
                    return false);

    return true;
}

ge::graphStatus InstanceNormV2TilingARSmallR::DoOpTiling()
{
    // Calculate tile parameters for small r
    int64_t a0Base = xDtype_ == ge::DT_FLOAT ? vlFp32_ : vlFp16_;

    // Calculate tile R size
    int64_t rTileMax = (aicoreParams_.ubSize - UB_RESERVED_BYTE) /
                       (DOUBLE_BUFFER * a0Base * xDtypeSize_ +
                        DOUBLE_BUFFER * a0Base * yDtypeSize_ +
                        DOUBLE_BUFFER * a0Base * FLOAT32_BYTES +
                        a0Base * FLOAT32_BYTES);
    OP_CHECK_IF(rTileMax <= 0,
                    OP_LOGI(context_->GetNodeName(), "AR small r template is not capable. ubFactor %ld", rTileMax),
                    return ge::GRAPH_PARAM_INVALID);

    rTileMax = rTileMax > r_ ? r_ : rTileMax;

    int64_t tileRLen = CeilAlign(rTileMax, (BLOCK_SIZE / xDtypeSize_));
    int64_t tileRTail = r_ - tileRLen * ((r_ + tileRLen - 1) / tileRLen);
    if (tileRTail == tileRLen) {
        tileRTail = 0;
    }

    int64_t a0FactorMax = CeilDiv(a1_, a0Base);
    int64_t a0Inner = a0FactorMax;
    int64_t a0Outer = CeilDiv(a1_, a0Inner);
    int64_t tileA0Len = a0Inner * a0Base;
    int64_t tileA0Tail = a1_ - tileA0Len * (a0Outer - 1);

    int64_t totalTiles = a0Outer;
    int64_t tilesPerCore = CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.numBlocks));
    usedCoreNums_ = CeilDiv(totalTiles, tilesPerCore);

    tilingData_.set_totalA0Len(a1_);
    tilingData_.set_totalRLen(r_);
    tilingData_.set_totalTiles(totalTiles);
    tilingData_.set_tilesPerCore(tilesPerCore);
    tilingData_.set_tileA0Len(tileA0Len);
    tilingData_.set_tileA0Tail(tileA0Tail);
    tilingData_.set_tileRLen(tileRLen);
    tilingData_.set_tileRTail(tileRTail);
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

uint64_t InstanceNormV2TilingARSmallR::GetTilingKey() const
{
    return TILINGKEY_AR_SMALL_R;
}

ge::graphStatus InstanceNormV2TilingARSmallR::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(InstanceNormV2, InstanceNormV2TilingARSmallR, TEMPLATE_AR_SMALL_R_PRIORITY);

}  // namespace optiling