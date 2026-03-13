/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_tiling.cpp
 * \brief
 */
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_avg_pool3d_grad_ncdhw_small_tiling.h"
#include <iostream>
#include <algorithm>

namespace optiling {

namespace {
constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t TRANS_ADDR_LEN = 16;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::HasOverlap(int64_t isize, int64_t osize)
{
    return (isize % osize) != 0;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::InitializationVars()
{
    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData.inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.availableUb = ubSize_ - UB_RESVERVED_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;
    baseData.maxDataNumInOneBlock = baseData.ubBlockSize / baseData.inputBytes;
    baseData.proDataNumInOneBeat = baseData.vRegSize / baseData.inputBytes;
    baseData.inputNCSize = inputData.nX * inputData.cX;

    baseData.isOverlap = (HasOverlap(inputData.dX, inputData.dGrad) ||
                          HasOverlap(inputData.hX, inputData.hGrad) ||
                          HasOverlap(inputData.wX, inputData.wGrad)) ? 1 : 0;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    int64_t kernelD = Ops::Base::CeilDiv(inputData.dX, inputData.dGrad);
    int64_t kernelH = Ops::Base::CeilDiv(inputData.hX, inputData.hGrad);
    int64_t kernelW = Ops::Base::CeilDiv(inputData.wX, inputData.wGrad);
    int64_t kernelSize = kernelD * kernelH * kernelW;

    int64_t nc = inputData.nX * inputData.cX;
    int64_t ncParallelOnFloat = baseData.vRegSize / FLOAT32_SIZE; // float 向量 lane 数，一般为 64

    // 小 kernel 模板进入条件：
    // 1) NCDHW
    // 2) kernel 足够小
    // 3) NC 足够大，值得把 NC 转到尾轴做并行
    if (!(nc >= ncParallelOnFloat && kernelSize < 256)) {
        std::cout << "未进入到小kernel模板里" << std::endl;
        return false;
    }

    splitData.highAxisInner = std::min<int64_t>(nc, ncParallelOnFloat);
    splitData.dOutputInner = inputData.dX;
    splitData.hOutputInner = inputData.hX;
    splitData.wOutputInner = inputData.wX;

    DoBufferCalculate();
    std::cout << "进入到小kernel模板里" << std::endl;
    return splitData.totalBufferSize <= baseData.availableUb;
}

uint64_t AdaptiveAvgPool3dGradTilingSmallKernel::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    uint32_t isSimt = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, splitData.isCheckRange);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalculateUpperBound(int64_t tileLen, int64_t isize, int64_t osize)
{
    return (tileLen * isize + osize - 1) / osize + 1;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    // 这里是这次修改的核心：
    // kernel 里后续所有计算都是把 NC 转到 float 向量尾轴做，
    // 所以 UB 估算必须按 float 向量 lane 数估，而不是按 highAxisInner 直接估。
    const int64_t ncVecLen = baseData.vRegSize / FLOAT32_SIZE; // 64
    const int64_t ubAlignNumF = baseData.ubBlockSize / FLOAT32_SIZE;

    // 当前 x_grad tile 对应需要覆盖到的 y_grad 区域上界
    int64_t dGradInner = CalculateUpperBound(splitData.dOutputInner, inputData.dGrad, inputData.dX);
    int64_t hGradInner = CalculateUpperBound(splitData.hOutputInner, inputData.hGrad, inputData.hX);
    int64_t wGradInner = CalculateUpperBound(splitData.wOutputInner, inputData.wGrad, inputData.wX);

    int64_t wGradAlignT = Ops::Base::CeilAlign(wGradInner, baseData.maxDataNumInOneBlock);
    int64_t wGradAlignF = Ops::Base::CeilAlign(wGradInner, ubAlignNumF);
    int64_t wOutputAlignF = Ops::Base::CeilAlign(splitData.wOutputInner, ubAlignNumF);

    // gradQue_：
    // [NCvec][dGrad][hGrad][wGradAlignT]，类型 T
    splitData.gradBufferSize =
        ncVecLen * dGradInner * hGradInner * wGradAlignT * baseData.inputBytes;

    // tempBuf0_/1_/2_ 都需要能容纳最大的 float 中间结果
    // 1) gradCast / gradTrans
    int64_t gradTransSize =
        ncVecLen * dGradInner * hGradInner * wGradAlignF * FLOAT32_SIZE;

    // 2) W reduce:
    // [wOut][dGrad][hGrad][NCvec]
    int64_t wReduceSize =
        wOutputAlignF * dGradInner * hGradInner * ncVecLen * FLOAT32_SIZE;

    // 3) H reduce:
    // [hOut][wOutAlign][dGrad][NCvec]
    int64_t hReduceSize =
        splitData.hOutputInner * wOutputAlignF * dGradInner * ncVecLen * FLOAT32_SIZE;

    // 4) D reduce:
    // [dOut][hOut][wOutAlign][NCvec]
    int64_t dReduceRow =
        splitData.dOutputInner * splitData.hOutputInner * wOutputAlignF;
    int64_t dReduceSize =
        dReduceRow * ncVecLen * FLOAT32_SIZE;

    // 5) TransOut 的临时 float buffer
    int64_t transOutRowAlign = Ops::Base::CeilAlign(dReduceRow, TRANS_ADDR_LEN);
    int64_t transOutTmpSize =
        transOutRowAlign * ncVecLen * FLOAT32_SIZE;

    splitData.avgValueBufferSize = std::max(
        std::max(gradTransSize, wReduceSize),
        std::max(std::max(hReduceSize, dReduceSize), transOutTmpSize));

    // outputQue_：
    // 转置回 [NC][DHW] 后存 T
    splitData.outputBufferSize =
        transOutRowAlign * ncVecLen * baseData.inputBytes;

    // 注意：
    // 现在是 1 个 gradQue + 1 个 outputQue + 3 个 tempBuf
    // 不是你原来那种 (output + grad + avg) * 2
    splitData.totalBufferSize =
        splitData.gradBufferSize +
        splitData.outputBufferSize +
        3 * splitData.avgValueBufferSize;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter
        >= baseData.coreUsedForBestPerformance;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::TrySplitNC()
{
    const int64_t ncVecLen = baseData.vRegSize / FLOAT32_SIZE; // 64

    splitData.wOutputInner = inputData.wX;
    splitData.hOutputInner = inputData.hX;
    splitData.dOutputInner = inputData.dX;

    // highAxisInner 必须服务于“NC 转尾轴 + float 向量并行”
    // 因此优先不超过 64
    int64_t maxNcInner = std::min<int64_t>(baseData.inputNCSize, ncVecLen);
    splitData.highAxisInner = maxNcInner;

    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    // 若 full spatial + 最大 NC 向量块不满足，则尝试减小 NC inner
    int64_t bestSplit = -1;
    for (int64_t cand = maxNcInner; cand >= 1; --cand) {
        splitData.highAxisInner = cand;
        if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
            bestSplit = cand;
            break;
        }
    }

    if (bestSplit != -1) {
        splitData.highAxisInner = bestSplit;
        return true;
    }
    return false;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SplitUnalignDHW()
{
    // NC 仍然优先保持在 float 向量 lane 范围内
    const int64_t ncVecLen = baseData.vRegSize / FLOAT32_SIZE;
    splitData.highAxisInner = std::min<int64_t>(baseData.inputNCSize, ncVecLen);

    splitData.hOutputInner = inputData.hX;
    splitData.wOutputInner = inputData.wX;
    splitData.dOutputInner = inputData.dX;

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);

    while (splitData.hOutputInner != 1 ||
           splitData.dOutputInner != 1 ||
           splitData.wOutputInner != 1) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentDWH();
        } else {
            return;
        }
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DynamicAdjustmentDWH()
{
    if (splitData.dOutputInner != 1) {
        splitData.dOutputOuter++;
        splitData.dOutputInner = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputOuter);
        return;
    }
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputOuter);
        return;
    }
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputOuter);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SearchBestTiling()
{
    splitData.isCheckRange = 0;
    if (TrySplitNC()) {
        return;
    }
    splitData.isCheckRange = 1;
    SplitUnalignDHW();
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    int64_t tempWOutputTail = inputData.wX % splitData.wOutputInner;
    splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    int64_t tempHOutputTail = inputData.hX % splitData.hOutputInner;
    splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;

    splitData.dOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);
    int64_t tempDOutputTail = inputData.dX % splitData.dOutputInner;
    splitData.dOutputTail = tempDOutputTail == 0 ? splitData.dOutputInner : tempDOutputTail;

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = tempHighAxisTail == 0 ? splitData.highAxisInner : tempHighAxisTail;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter * splitData.dOutputOuter;
    splitData.normalCoreProcessNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::PrintBaseData()
{
    OP_LOGD("AdaptiveAvgPool3dGradNCDHW", "[AdaptiveAvgPool3dGradNCDHW] PrintBaseData start running");

    std::ostringstream info;
    info << "baseData.vRegSize: " << baseData.vRegSize << std::endl;
    info << "baseData.ubBlockSize: " << baseData.ubBlockSize << std::endl;
    info << "baseData.inputBytes: " << baseData.inputBytes << std::endl;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;
    info << "baseData.maxDataNumInOneBlock: " << baseData.maxDataNumInOneBlock << std::endl;
    info << "baseData.proDataNumInOneBeat: " << baseData.proDataNumInOneBeat << std::endl;
    info << "baseData.totalCoreNum: " << baseData.totalCoreNum << std::endl;
    info << "baseData.coreUsedForBestPerformance: " << baseData.coreUsedForBestPerformance << std::endl;
    info << "baseData.inputNCSize: " << baseData.inputNCSize << std::endl;

    OP_LOGI("AdaptiveAvgPool3dGradNCDHW", "%s", info.str().c_str());
}

void AdaptiveAvgPool3dGradTilingSmallKernel::PrintSplitData()
{
    OP_LOGD("AdaptiveAvgPool3dGradNCDHW", "[AdaptiveAvgPool3dGradNCDHW] PrintSplitData start running");

    std::ostringstream info;
    info << "splitData.isCheckRange: " << splitData.isCheckRange << std::endl;

    info << "splitData.highAxisInner: " << splitData.highAxisInner << std::endl;
    info << "splitData.highAxisTail: " << splitData.highAxisTail << std::endl;
    info << "splitData.highAxisOuter: " << splitData.highAxisOuter << std::endl;

    info << "splitData.hOutputInner: " << splitData.hOutputInner << std::endl;
    info << "splitData.hOutputTail: " << splitData.hOutputTail << std::endl;
    info << "splitData.hOutputOuter: " << splitData.hOutputOuter << std::endl;

    info << "splitData.wOutputInner: " << splitData.wOutputInner << std::endl;
    info << "splitData.wOutputTail: " << splitData.wOutputTail << std::endl;
    info << "splitData.wOutputOuter: " << splitData.wOutputOuter << std::endl;

    info << "splitData.dOutputInner: " << splitData.dOutputInner << std::endl;
    info << "splitData.dOutputTail: " << splitData.dOutputTail << std::endl;
    info << "splitData.dOutputOuter: " << splitData.dOutputOuter << std::endl;

    info << "splitData.normalCoreProcessNum: " << splitData.normalCoreProcessNum << std::endl;
    info << "splitData.tailCoreProcessNum: " << splitData.tailCoreProcessNum << std::endl;
    info << "splitData.usedCoreNum: " << splitData.usedCoreNum << std::endl;
    info << "splitData.totalBaseBlockNum: " << splitData.totalBaseBlockNum << std::endl;

    info << "splitData.outputBufferSize: " << splitData.outputBufferSize << std::endl;
    info << "splitData.gradBufferSize: " << splitData.gradBufferSize << std::endl;
    info << "splitData.avgValueBufferSize: " << splitData.avgValueBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("AdaptiveAvgPool3dGradNCDHW", "%s", info.str().c_str());
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SetTilingData()
{
    tilingData->dInput = inputData.dGrad;
    tilingData->hInput = inputData.hGrad;
    tilingData->wInput = inputData.wGrad;

    tilingData->dOutput = inputData.dX;
    tilingData->hOutput = inputData.hX;
    tilingData->wOutput = inputData.wX;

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
    tilingData->avgValueBufferSize = splitData.avgValueBufferSize;
    tilingData->gradBufferSize = splitData.gradBufferSize;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    PrintBaseData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("AdaptiveAvgPool3dGrad", AdaptiveAvgPool3dGradTilingSmallKernel, 5);

} // namespace optiling