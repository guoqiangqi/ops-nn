/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.cpp
 * \brief
 */
#include "adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h"

namespace optiling {
using namespace AdaptiveAvgPool3dGradOp;

void AdaptiveAvgPool3dGradTilingSmallKernel::InitializationVars()
{
    // 统一语义：
    // gradInput*  表示 x / x_grad 对应的 input 空间尺寸（更大）
    // gradOutput* 表示 y / y_grad 对应的 output 空间尺寸（更小）
    gradInputN = inputData.nX;
    gradInputC = inputData.cX;
    gradInputD = inputData.dX;
    gradInputH = inputData.hX;
    gradInputW = inputData.wX;

    gradOutputN = inputData.nGrad;
    gradOutputC = inputData.cGrad;
    gradOutputD = inputData.dGrad;
    gradOutputH = inputData.hGrad;
    gradOutputW = inputData.wGrad;

    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.availableUb = ubSize_ - UB_RESERVED_SIZE - UB_TEMP_BUFF_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = coreNum_;

    baseData.maxDataNumInOneBlockT = baseData.ubBlockSize / baseData.inputBytes;
    baseData.maxDataNumInOneBlockF = baseData.ubBlockSize / FLOAT32_SIZE;
    baseData.floatVfLen = baseData.vRegSize / FLOAT32_SIZE;

    // NC 在 x/y 两侧一致
    baseData.inputNCSize = gradInputN * gradInputC;

    // small-kernel 判定看 forward 的单个 output cell 覆盖 input 的 kernel 大小
    kernelD = Ops::Base::CeilDiv(gradInputD, gradOutputD);
    kernelH = Ops::Base::CeilDiv(gradInputH, gradOutputH);
    kernelW = Ops::Base::CeilDiv(gradInputW, gradOutputW);
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();

    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    if (baseData.inputNCSize <= 0) {
        return false;
    }

    if (kernelD <= 0 || kernelH <= 0 || kernelW <= 0) {
        return false;
    }

    // small-kernel 模板只覆盖 kernel 小的场景
    if (kernelD * kernelH * kernelW >= SMALL_KERNEL_SIZE_LIMIT) {
        return false;
    }

    // NC 太短时，NC 转尾轴的收益很差
    if (baseData.inputNCSize < (baseData.floatVfLen / 2)) {
        return false;
    }

    // 先做最小可行检查：
    // highAxis 切 NC
    // D/H/W 切 output tile（即 y_grad tile）
    splitData.highAxisInner = std::min(baseData.inputNCSize, baseData.floatVfLen);
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = 1;

    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalInputSpan(int64_t outInner, int64_t inSize, int64_t outSize) const
{
    // 一个 output tile 覆盖到 input 侧的最大跨度
    // 保守估计即可，用于 UB 预算
    return Ops::Base::CeilDiv(outInner * inSize, outSize) + 1;
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalWGradAlignT(int64_t wOutputInner) const
{
    int64_t wGradInner = CalInputSpan(wOutputInner, gradInputW, gradOutputW);
    return Ops::Base::CeilAlign(wGradInner, baseData.maxDataNumInOneBlockT);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalWGradAlignF(int64_t wOutputInner) const
{
    int64_t wGradInner = CalInputSpan(wOutputInner, gradInputW, gradOutputW);
    return Ops::Base::CeilAlign(wGradInner, baseData.maxDataNumInOneBlockF);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalWOutAlignT(int64_t wOutputInner) const
{
    return Ops::Base::CeilAlign(wOutputInner, baseData.maxDataNumInOneBlockT);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalWOutAlignF(int64_t wOutputInner) const
{
    return Ops::Base::CeilAlign(wOutputInner, baseData.maxDataNumInOneBlockF);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalMaxDhwAlign16() const
{
    // input region (x_grad tile)
    int64_t dGradInner = CalInputSpan(splitData.dOutputInner, gradInputD, gradOutputD);
    int64_t hGradInner = CalInputSpan(splitData.hOutputInner, gradInputH, gradOutputH);
    int64_t wGradAlignF = CalWGradAlignF(splitData.wOutputInner);

    // output tile (y_grad tile)
    int64_t wOutAlignF = CalWOutAlignF(splitData.wOutputInner);

    int64_t xGradTileDhw = dGradInner * hGradInner * wGradAlignF;
    int64_t yGradTileDhw = splitData.dOutputInner * splitData.hOutputInner * wOutAlignF;

    int64_t maxDhw = std::max(xGradTileDhw, yGradTileDhw);
    return Ops::Base::CeilAlign(maxDhw, TRANS_ADDR_LEN);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    // output tile（y_grad）
    int64_t wOutAlignT = CalWOutAlignT(splitData.wOutputInner);

    // input region（x_grad）
    int64_t dGradInner = CalInputSpan(splitData.dOutputInner, gradInputD, gradOutputD);
    int64_t hGradInner = CalInputSpan(splitData.hOutputInner, gradInputH, gradOutputH);
    int64_t wGradAlignF = CalWGradAlignF(splitData.wOutputInner);

    (void)dGradInner;
    (void)hGradInner;
    (void)wGradAlignF;

    int64_t maxDhwAlign16 = CalMaxDhwAlign16();

    // gradBufferSize:
    //   CopyIn 读入 y_grad output tile，layout 近似 [NC][Dout*Hout*WoutAlignT]
    splitData.gradBufferSize =
        baseData.floatVfLen *
        splitData.dOutputInner *
        splitData.hOutputInner *
        wOutAlignT *
        baseData.inputBytes;

    // outputBufferSize:
    //   最终写出的 x_grad input region，经 TransOut 后 layout [NC][rowAlign16]
    splitData.outputBufferSize =
        maxDhwAlign16 * baseData.floatVfLen * baseData.inputBytes;

    // avgValueBufferSize:
    //   tempBuf0: y_grad 转置后 float
    //   tempBuf1: x_grad region float accum
    //   tempBuf2: cast scratch
    splitData.avgValueBufferSize =
        maxDhwAlign16 * baseData.floatVfLen * FLOAT32_SIZE;

    splitData.totalBufferSize =
        splitData.gradBufferSize +
        splitData.outputBufferSize +
        splitData.avgValueBufferSize * 3;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize() const
{
    return splitData.totalBufferSize <= baseData.availableUb;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::BinarySearchOneFactor(int64_t& factor, char dimTag)
{
    if (factor <= 1) {
        return;
    }

    int64_t left = 1;
    int64_t right = factor;
    int64_t best = 1;

    while (left <= right) {
        int64_t mid = left + (right - left) / 2;
        int64_t backup = factor;
        factor = mid;

        switch (dimTag) {
            case 'd':
                splitData.dOutputInner = factor;
                break;
            case 'h':
                splitData.hOutputInner = factor;
                break;
            case 'w':
                splitData.wOutputInner = factor;
                break;
            default:
                factor = backup;
                return;
        }

        DoBufferCalculate();
        if (IsMeetUBSize()) {
            best = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
        factor = backup;
    }

    factor = best;
    switch (dimTag) {
        case 'd':
            splitData.dOutputInner = factor;
            break;
        case 'h':
            splitData.hOutputInner = factor;
            break;
        case 'w':
            splitData.wOutputInner = factor;
            break;
        default:
            break;
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SearchUbFactorOnDHW()
{
    DoBufferCalculate();
    if (IsMeetUBSize()) {
        return;
    }

    // W 最敏感，优先缩 W
    BinarySearchOneFactor(splitData.wOutputInner, 'w');
    DoBufferCalculate();
    if (IsMeetUBSize()) {
        return;
    }

    BinarySearchOneFactor(splitData.dOutputInner, 'd');
    DoBufferCalculate();
    if (IsMeetUBSize()) {
        return;
    }

    BinarySearchOneFactor(splitData.hOutputInner, 'h');
    DoBufferCalculate();
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SearchBestTiling()
{
    splitData.highAxisInner = std::min(baseData.inputNCSize, baseData.floatVfLen);

    // full output tile 开始搜索（注意这里切的是 y_grad/output-grid）
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    DoBufferCalculate();
    if (IsMeetUBSize()) {
        return;
    }

    SearchUbFactorOnDHW();
    DoBufferCalculate();
    if (IsMeetUBSize()) {
        return;
    }

    // 第一层兜底：W 先收敛到一个 float block
    splitData.wOutputInner = std::min<int64_t>(gradOutputW, baseData.maxDataNumInOneBlockF);
    DoBufferCalculate();
    if (IsMeetUBSize()) {
        return;
    }

    // 第二层兜底：继续收缩
    while (!IsMeetUBSize() &&
           (splitData.wOutputInner > 1 || splitData.dOutputInner > 1 || splitData.hOutputInner > 1)) {
        if (splitData.wOutputInner > 1) {
            splitData.wOutputInner = std::max<int64_t>(1, splitData.wOutputInner / 2);
        } else if (splitData.dOutputInner > 1) {
            splitData.dOutputInner = std::max<int64_t>(1, splitData.dOutputInner / 2);
        } else if (splitData.hOutputInner > 1) {
            splitData.hOutputInner = std::max<int64_t>(1, splitData.hOutputInner / 2);
        }
        DoBufferCalculate();
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    // outer 全是按 output grid（即 y_grad tile）切
    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    int64_t tempDTail = gradOutputD % splitData.dOutputInner;
    splitData.dOutputTail = (tempDTail == 0) ? splitData.dOutputInner : tempDTail;

    int64_t tempHTail = gradOutputH % splitData.hOutputInner;
    splitData.hOutputTail = (tempHTail == 0) ? splitData.hOutputInner : tempHTail;

    int64_t tempWTail = gradOutputW % splitData.wOutputInner;
    splitData.wOutputTail = (tempWTail == 0) ? splitData.wOutputInner : tempWTail;

    int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = (tempHighAxisTail == 0) ? splitData.highAxisInner : tempHighAxisTail;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter *
        splitData.dOutputOuter *
        splitData.hOutputOuter *
        splitData.wOutputOuter;

    splitData.normalCoreProcessNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);

    splitData.usedCoreNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);

    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum -
        splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SetTilingData()
{
    // 统一到 kernel 语义：
    // dInput/hInput/wInput   = x / x_grad 空间
    // dOutput/hOutput/wOutput = y / y_grad 空间
    tilingData->dInput = gradInputD;
    tilingData->hInput = gradInputH;
    tilingData->wInput = gradInputW;

    tilingData->dOutput = gradOutputD;
    tilingData->hOutput = gradOutputH;
    tilingData->wOutput = gradOutputW;

    tilingData->highAxisInner = splitData.highAxisInner;
    tilingData->highAxisTail = splitData.highAxisTail;
    tilingData->highAxisOuter = splitData.highAxisOuter;

    tilingData->dOutputInner = splitData.dOutputInner;
    tilingData->dOutputTail = splitData.dOutputTail;
    tilingData->dOutputOuter = splitData.dOutputOuter;

    tilingData->hOutputInner = splitData.hOutputInner;
    tilingData->hOutputTail = splitData.hOutputTail;
    tilingData->hOutputOuter = splitData.hOutputOuter;

    tilingData->wOutputInner = splitData.wOutputInner;
    tilingData->wOutputTail = splitData.wOutputTail;
    tilingData->wOutputOuter = splitData.wOutputOuter;

    tilingData->normalCoreProcessNum = splitData.normalCoreProcessNum;
    tilingData->tailCoreProcessNum = splitData.tailCoreProcessNum;
    tilingData->usedCoreNum = splitData.usedCoreNum;

    tilingData->outputBufferSize = splitData.outputBufferSize;
    tilingData->gradBufferSize = splitData.gradBufferSize;
    tilingData->avgValueBufferSize = splitData.avgValueBufferSize;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dGradTilingSmallKernel::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;
    uint32_t isCheckRange = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange);
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingSmallKernel, 11);

}  // namespace optiling