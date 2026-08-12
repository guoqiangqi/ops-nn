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
// 空间尺寸阈值：低于此值时启动延迟占主导，需要宽 block；
// 高于此值时每线程的 gather 较重，窄 block 可缓解 UB/cache 争抢。
static constexpr int64_t SMALL_SPATIAL_THRESHOLD = 512;
// 上述规则的例外：空间尺寸极小且每个输出点归约很深时，宽 block 的额外线程
// 没有独立输出元素可做，只会挤占同一批 cache line，而归约深度已让线程足够忙，
// 收窄宽度可减少争抢且不损失占用率。两个边界缺一不可：窄而浅仍受延迟约束，
// 深归约但空间较大时独立元素足够，都仍需宽 block。
static constexpr int64_t TINY_SPATIAL_THRESHOLD = 4;
static constexpr int64_t DEEP_REDUCE_THRESHOLD = 64;
const int64_t MAX_INT32 = 2147483647;

bool AdaptiveAvgPool3dGradTilingSimt::IsCapable() { return true; }

int64_t AdaptiveAvgPool3dGradTilingSimt::GetSimtThreadNum() const
{
    const int64_t outSpatial = inputData.dX * inputData.hX * inputData.wX;
    // 每个输出元素累加的梯度点数：各轴上采样比的乘积，不上采样的轴记 1。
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
    // 线程宽度随 shape 变化，但不进 tilingKey，改由 kernel 读该字段运行时分发。
    tilingData_->threadMode = (GetSimtThreadNum() == MIN_THREAD_NUM) ? TPL_THREAD_512 : TPL_THREAD_1024;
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
    return GET_TPL_TILING_KEY(TPL_SIMT_KERNEL, idxDtype, isChannelLast);
}

REGISTER_TILING_TEMPLATE("AdaptiveAvgPool3dGrad", AdaptiveAvgPool3dGradTilingSimt, 50);
} // namespace optiling
