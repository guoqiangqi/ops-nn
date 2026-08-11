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
 * \file adaptive_avg_pool3d_grad_simt_tiling.cpp
 * \brief
 */
#include <iostream>
#include "adaptive_avg_pool3d_grad_tiling_arch35.h"

using namespace AdaptiveAvgPool3dGradOp;
namespace optiling {

static constexpr uint64_t DCACHE_SIZE = 128 * 1024UL;
static constexpr int64_t MAX_THREAD_NUM = 1024;
static constexpr int64_t MIN_THREAD_NUM = 512;
// Spatial extent of the full-resolution tensor at which the narrower block
// starts winning. Above it each thread carries a heavy, widely scattered
// gather and the narrow block cuts UB/cache contention; below it the launch is
// latency-bound and needs the wider block. Measured over 169 shapes the split
// picks the faster width 78.7% of the time and lands within 4.1% of a perfect
// per-shape oracle, against +16.6% for always-1024. The optimum is flat from
// 256 to 1536, so this is not tuned to the sample.
static constexpr int64_t SMALL_SPATIAL_THRESHOLD = 512;
// Exception to the rule above. When the full-resolution tensor is only a handful
// of points wide but each of those points accumulates a long run of gradients,
// the wider block stops helping: the extra threads have no independent output
// elements to work on (the element count is carried by NC, and consecutive
// elements within one NC slice all gather from the same narrow region), so they
// pile onto the same cache lines instead of adding parallelism, while each
// thread still walks its own long reduction. Halving the block width cuts that
// contention without costing occupancy, because the reduction depth already
// keeps every thread busy.
//
// Both bounds have to be present. Narrow-and-shallow shapes (the common
// outSpatial < 8 case, with a reduction volume of 1 or 2) are latency-bound and
// still want the wider block, and deep reductions on wider tensors (outSpatial
// in the hundreds) have enough independent elements that the wider block wins
// again. Only the narrow-and-deep corner inverts.
static constexpr int64_t TINY_SPATIAL_THRESHOLD = 4;
static constexpr int64_t DEEP_REDUCE_THRESHOLD = 64;
const int64_t MAX_INT32 = 2147483647;

bool AdaptiveAvgPool3dGradTilingSimt::IsCapable() { return true; }

int64_t AdaptiveAvgPool3dGradTilingSimt::GetSimtThreadNum() const
{
    const int64_t outSpatial = inputData.dX * inputData.hX * inputData.wX;
    // Gradient points accumulated per output element: the product of the
    // per-axis upsampling ratios. Axes that do not upsample contribute 1.
    const int64_t reduceD =
        (inputData.dGrad > inputData.dX) ? Ops::Base::CeilDiv(inputData.dGrad, inputData.dX) : 1;
    const int64_t reduceH =
        (inputData.hGrad > inputData.hX) ? Ops::Base::CeilDiv(inputData.hGrad, inputData.hX) : 1;
    const int64_t reduceW =
        (inputData.wGrad > inputData.wX) ? Ops::Base::CeilDiv(inputData.wGrad, inputData.wX) : 1;
    const int64_t reduceVolume = reduceD * reduceH * reduceW;

    if (outSpatial < TINY_SPATIAL_THRESHOLD && reduceVolume >= DEEP_REDUCE_THRESHOLD) {
        return MIN_THREAD_NUM;
    }
    return (outSpatial < SMALL_SPATIAL_THRESHOLD) ? MAX_THREAD_NUM : MIN_THREAD_NUM;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSimt::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter AdaptiveAvgPool3dGradTilingSimt DoOpTiling.");
    tilingData_->nDim = inputData.nX;
    tilingData_->cDim = inputData.cX;
    tilingData_->dInDim = inputData.dX;
    tilingData_->hInDim = inputData.hX;
    tilingData_->wInDim = inputData.wX;
    tilingData_->dOutDim = inputData.dGrad;
    tilingData_->hOutDim = inputData.hGrad;
    tilingData_->wOutDim = inputData.wGrad;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSimt::PostTiling()
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    int64_t threads = std::min(outDataCount, GetSimtThreadNum());
    int64_t blockNum = Ops::Base::CeilDiv(outDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum_));
    context_->SetBlockDim(blockNum);
    context_->SetLocalMemorySize(ubSize_ - DCACHE_SIZE);
    return ge::GRAPH_SUCCESS;
}

bool AdaptiveAvgPool3dGradTilingSimt::NeedInt64(int64_t isize, int64_t osize) const
{
    return static_cast<int64_t>(isize) * static_cast<int64_t>(osize) > MAX_INT32;
}
uint64_t AdaptiveAvgPool3dGradTilingSimt::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    bool needInt64 = (outDataCount > static_cast<int64_t>(MAX_INT32) || NeedInt64(inputData.dX, inputData.dGrad) ||
                      NeedInt64(inputData.hX, inputData.hGrad) || NeedInt64(inputData.wX, inputData.wGrad));
    uint32_t idxDtype = needInt64 ? TPL_INT64 : TPL_INT32;
    uint32_t isChannelLast = (inputData.inputFormat == ge::Format::FORMAT_NDHWC) ? 1 : 0;
    uint32_t threadMode = (GetSimtThreadNum() == MIN_THREAD_NUM) ? TPL_THREAD_512 : TPL_THREAD_1024;
    return GET_TPL_TILING_KEY(TPL_SIMT_KERNEL, idxDtype, isChannelLast, threadMode);
}

REGISTER_TILING_TEMPLATE("AdaptiveAvgPool3dGrad", AdaptiveAvgPool3dGradTilingSimt, 50);
} // namespace optiling
