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
 * \file instance_norm_v2_ar_full_load_tiling.cpp
 * \brief InstanceNorm V2 AR full load tiling implementation for NCHW format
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
static constexpr int64_t R_MAX_VALUE = 16384;

bool InstanceNormV2TilingAR::IsCapable()
{
    OP_CHECK_IF(a0_ != DIM_NUM_ONE,
                    OP_LOGI(context_->GetNodeName(), "AR full load template is not capable for NHWC format."),
                    return false);

    OP_CHECK_IF(dataFormat_ != ge::FORMAT_NCHW,
                    OP_LOGI(context_->GetNodeName(), "AR full load template is for NCHW format only."),
                    return false);

    OP_CHECK_IF(r_ > R_MAX_VALUE,
                    OP_LOGI(context_->GetNodeName(),
                            "AR full load template is not capable. actual r is %ld, larger than %ld", r_, R_MAX_VALUE),
                    return false);
    return true;
}

ge::graphStatus InstanceNormV2TilingAR::DoOpTiling()
{
    int64_t rAligned = CeilAlign(r_, (BLOCK_SIZE / xDtypeSize_));

    // Calculate UB factor: how many a values can fit in UB
    // x: r * ubFactor * xDtypeSize
    // y: r * ubFactor * yDtypeSize
    // mean: ubFactor * FLOAT32_BYTES
    // variance: ubFactor * FLOAT32_BYTES
    // rstd: ubFactor * FLOAT32_BYTES
    int64_t ubFactor =
        (aicoreParams_.ubSize - UB_RESERVED_BYTE) /
        (rAligned * FLOAT32_BYTES * DOUBLE_BUFFER +          // x as float32
         rAligned * FLOAT32_BYTES * DOUBLE_BUFFER +          // y as float32
         rAligned * FLOAT32_BYTES +                          // mean (shared with rstd)
         rAligned * FLOAT32_BYTES +                          // variance
         rAligned * FLOAT32_BYTES);                          // rstd

    OP_CHECK_IF((ubFactor <= 0),
                    OP_LOGI(context_->GetNodeName(), "AR full load template is not capable. r is %ld, ubFactor %ld", r_, ubFactor),
                    return ge::GRAPH_PARAM_INVALID);

    int64_t rLoopCount = CeilDiv(rAligned, vlFp32_);

    // 按a1分核
    int64_t aBlockFactor = CeilDiv(a1_, static_cast<int64_t>(aicoreParams_.numBlocks));
    usedCoreNums_ = CeilDiv(a1_, aBlockFactor);

    ubFactor = ubFactor < aBlockFactor ? ubFactor : aBlockFactor;

    // tiling data设置
    tilingData_.set_a(a1_);
    tilingData_.set_r(r_);
    tilingData_.set_rAligned(rAligned);
    tilingData_.set_aBlockFactor(aBlockFactor);
    tilingData_.set_rLoopCount(rLoopCount);
    tilingData_.set_ubFactor(ubFactor);
    tilingData_.set_blockNum(static_cast<int64_t>(aicoreParams_.numBlocks));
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

uint64_t InstanceNormV2TilingAR::GetTilingKey() const
{
    return TILINGKEY_AR;
}

ge::graphStatus InstanceNormV2TilingAR::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(InstanceNormV2, InstanceNormV2TilingAR, TEMPLATE_AR_FULL_LOAD_PRIORITY);

}  // namespace optiling