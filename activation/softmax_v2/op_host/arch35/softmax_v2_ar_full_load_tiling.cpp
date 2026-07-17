/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file softmax_v2_ar_full_load_tiling.cpp
 * \brief
 */
#include "softmax_v2_tiling.h"
#include "util/math_util.h"
#include "op_api/op_util.h"
#include "op_host/tiling_templates_registry.h"

using namespace Ops::Base;
using namespace ge;

namespace optiling {
static constexpr int64_t UB_RESERVED_BYTE = 1024;

// 与kernel侧SoftmaxV2OpsBase::FindNearestPower2(softmax_v2_base.h)保持一致：
// 返回严格小于value的最大2的幂；value <= 1 时返回0。
static int64_t FindNearestPower2(const int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    }
    const int64_t num = value - CONST_ONE;
    const int64_t pow = CONST_SIXTY_THREE - __builtin_clzl(num);
    return (CONST_ONE << pow);
}

bool SoftmaxV2TilingAR::IsCapable()
{
    OP_CHECK_IF(a0_ != DIM_NUM_ONE, OP_LOGI(context_->GetNodeName(), "AR full load template is not capable. "),
                return false);
    return true;
}

ge::graphStatus SoftmaxV2TilingAR::DoOpTiling()
{
    int64_t rAligned = CeilAlign(r_, (blockSize_ / xDtypeSize_));

    // kernel每折叠一级把行内元素数收敛到 FindNearestPower2(ceil(n / VL))，直到不超过 2*VL 才能由Post收尾。
    // 折叠中间态按行存放，行内开销随r增长，必须并入ubFactor的分母，不能按固定尺寸预留。
    // floatsPerBlock 必须与kernel侧FoldOnce的 ops::Aligned(foldPoint, GetUbBlockSize()/sizeof(float))
    // 同源，否则foldTempRow0与kernel实际行距分叉，会越过foldTemp0段写入foldTemp1段。
    const int64_t foldLimit = CONST_TWO * vlFp32_;
    const int64_t floatsPerBlock = blockSize_ / FLOAT32_BYTES;
    int64_t foldTempRow0 = 0;
    int64_t foldTempRow1 = 0;
    int64_t finalFoldCount = r_;
    if (r_ > foldLimit) {
        int64_t foldCount0 = FindNearestPower2(CeilDiv(r_, vlFp32_));
        foldTempRow0 = CeilAlign(foldCount0, floatsPerBlock);
        finalFoldCount = foldCount0;
        if (foldCount0 > foldLimit) {
            int64_t foldCount1 = FindNearestPower2(CeilDiv(foldCount0, vlFp32_));
            foldTempRow1 = CeilAlign(foldCount1, floatsPerBlock);
            finalFoldCount = foldCount1;
        }
    }
    // 两级折叠覆盖 r <= 8*VL^3，UB容量远早于此收敛，这里仅作兜底，避免Post静默不写输出。
    OP_CHECK_IF((finalFoldCount > foldLimit),
                OP_LOGI(context_->GetNodeName(),
                        "AR full load template is not capable. r is %ld, fold count %ld exceeds %ld after 2 levels.",
                        r_, finalFoldCount, foldLimit),
                return ge::GRAPH_PARAM_INVALID);

    int64_t ubFactor = (aicoreParams_.ubSize - UB_RESERVED_BYTE) /
                       (rAligned * FLOAT32_BYTES + DOUBLE_BUFFER * rAligned * xDtypeSize_ +
                        DOUBLE_BUFFER * rAligned * yDtypeSize_ + (foldTempRow0 + foldTempRow1) * FLOAT32_BYTES);
    OP_CHECK_IF(
        (ubFactor <= 0),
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
    tilingData_.set_foldTempRow0(foldTempRow0);
    tilingData_.set_foldTempRow1(foldTempRow1);

    return ge::GRAPH_SUCCESS;
}

uint64_t SoftmaxV2TilingAR::GetTilingKey() const { return TILINGKEY_AR; }

ge::graphStatus SoftmaxV2TilingAR::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(SoftmaxV2, SoftmaxV2TilingAR, TEMPLATE_AR_FULL_LOAD_PRIORITY);

} // namespace optiling
