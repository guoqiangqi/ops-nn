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

static int64_t FindNearestPower2(int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - __builtin_clzl(num);
        return (CONST_ONE << pow);
    }
}

bool SoftmaxV2TilingAR::IsCapable()
{
    OP_CHECK_IF(a0_ != DIM_NUM_ONE || (enableBatchInvariant_ && reduceAxes_ != xShapeSize_ - DIM_NUM_ONE),
                OP_LOGI(context_->GetNodeName(), "AR full load template is not capable. "), return false);

    // 大VL平台（VL=256B，如950/960/350）：维持单轮二分累加的旧行为（r <= 4*VL*VL），不影响既有路径。
    // 小VL平台（VL=32B，如5162）：单轮折叠能力(4*VL^2)远小于UB装载上限，放开r上限——kernel侧
    // SecondNormCompute已支持多轮折叠，放不下UB的shape由DoOpTiling的ubFactor<=0检查兜底
    // （GRAPH_PARAM_INVALID回退ar_recompute模板）
    if (vlFp32_ >= CONST_SIXTEEN) {
        const int64_t rMaxValue = CONST_FOUR * vlFp32_ * vlFp32_;
        OP_CHECK_IF(r_ > rMaxValue,
                    OP_LOGI(context_->GetNodeName(),
                            "AR full load template is not capable. actual r is %ld, larger than %ld", r_, rMaxValue),
                    return false);
    }
    return true;
}

ge::graphStatus SoftmaxV2TilingAR::DoOpTiling()
{
    int64_t rAligned = CeilAlign(r_, (blockSize_ / xDtypeSize_));

    // b16原生计算（小VL平台+fp16 in/out，须与kernel侧NATIVE_B16同源）：临时区按half布局，
    // kernel按满寄存器打包VL_FP16个half/块计算——rLoopCount与折叠点按vlFp16_重算（循环次数减半）；
    // 其余场景维持fp32布局与vlFp32_口径
    const bool nativeB16 = IsNativeB16Compute();
    const int64_t tmpDtypeSize = nativeB16 ? FLOAT16_BYTES : FLOAT32_BYTES;
    const int64_t vlCompute = nativeB16 ? vlFp16_ : vlFp32_;

    int64_t binaryTmpPerRow = 0;
    if (r_ > CONST_TWO * vlCompute) {
        int64_t ceilVLCount = CeilDiv(r_, vlCompute);
        int64_t foldPoint = FindNearestPower2(ceilVLCount);
        int64_t outerLoopDstStride = CeilAlign(foldPoint, blockSize_ / tmpDtypeSize);
        binaryTmpPerRow = outerLoopDstStride * tmpDtypeSize;
    }

    int64_t ubFactor = (aicoreParams_.ubSize - UB_RESERVED_BYTE) /
                       (rAligned * tmpDtypeSize + DOUBLE_BUFFER * rAligned * xDtypeSize_ +
                        DOUBLE_BUFFER * rAligned * yDtypeSize_ + binaryTmpPerRow);
    OP_CHECK_IF(
        (ubFactor <= 0),
        OP_LOGI(context_->GetNodeName(), "AR full load template is not capable. r is %ld, ubFactor %ld", r_, ubFactor),
        return ge::GRAPH_PARAM_INVALID);

    // rLoopCount：kernel按VL_CMP个元素/块处理（native为VL_FP16，其余为VL_FP32）
    int64_t rLoopCount = CeilDiv(rAligned, vlCompute);

    // 按a1分核
    int64_t aBlockFactor = CeilDiv(a1_, static_cast<int64_t>(aicoreParams_.numBlocks));
    usedCoreNums_ = CeilDiv(a1_, aBlockFactor);

    ubFactor = ubFactor < aBlockFactor ? ubFactor : aBlockFactor;

    int64_t binaryTmpSize = ubFactor * binaryTmpPerRow;

    // tiling data设置
    tilingData_.set_a(a1_);
    tilingData_.set_r(r_);
    tilingData_.set_rAligned(rAligned);
    tilingData_.set_aBlockFactor(aBlockFactor);
    tilingData_.set_rLoopCount(rLoopCount);
    tilingData_.set_ubFactor(ubFactor);
    tilingData_.set_binaryTmpSize(binaryTmpSize);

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
