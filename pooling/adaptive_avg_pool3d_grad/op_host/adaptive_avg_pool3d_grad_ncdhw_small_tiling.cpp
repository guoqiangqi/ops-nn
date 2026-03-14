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

namespace optiling {
//判断窗口是否重叠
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
    baseData.proDataNumInOneBeat = baseData.vRegSize / baseData.inputBytes;  //一拍处理多少数
    baseData.inputNCSize = inputData.nX * inputData.cX; 
    //todo：考虑kernel是否特殊处理
    baseData.isOverlap = (HasOverlap(inputData.dX, inputData.dGrad) ||
                          HasOverlap(inputData.hX, inputData.hGrad) || 
                          HasOverlap(inputData.wX, inputData.wGrad)) ? 1 : 0;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    //todo:进入小kernel模板的条件
    InitializationVars();
    if(inputData.inputFormat != ge::Format::FORMAT_NCDHW)
    {
        return false;
    }
    int64_t kernelD = Ops::Base::CeilDiv(inputData.dX, inputData.dGrad);
    int64_t kernelH = Ops::Base::CeilDiv(inputData.hX, inputData.hGrad);
    int64_t kernelW = Ops::Base::CeilDiv(inputData.wX, inputData.wGrad);

    int64_t kernelSize = kernelD * kernelH * kernelW;

    int64_t nc = inputData.nX * inputData.cX;

    // 不满足小kernel模板 
    if (!(nc > baseData.vRegSize / 2 && kernelSize < 256)) {
        std::cout<<"未进入到小kernel模板里"<<std::endl;
        return false;
    }
    // ub is not enough 
    splitData.highAxisInner = 1;
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min(inputData.wX, baseData.proDataNumInOneBeat);
    DoBufferCalculate();
    std::cout<<"进入到小kernel模板里"<<std::endl;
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
//估算上界
int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalculateUpperBound(int64_t tileLen, int64_t isize, int64_t osize)
{
    return (tileLen * isize + osize - 1) / osize + 1;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    // The calculation only involves inner.
    /*
    buffer分配：
        inputQueue:根据input计算出单次搬运窗口个数
        outputQueue:切分output后，UB能放下的output大小，通过二分计算获得
        avgValue:保存每个窗口的平均数
    */
    //计算output所需要的buffer
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock); //w对齐
    int64_t outputPlaneSizeDHW = splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeDHW * FLOAT32_SIZE; 
    //计算根据input计算出单次搬运窗口个数所需要的buffer
    //需要计算这块y_grad的tile会写到input的哪些区域    
    int64_t dInputInner = CalculateUpperBound(splitData.dOutputInner, inputData.dX, inputData.dGrad);
    int64_t hInputInner = CalculateUpperBound(splitData.hOutputInner, inputData.hX, inputData.hGrad);
    int64_t wInputInner = CalculateUpperBound(splitData.wOutputInner, inputData.wX, inputData.wGrad);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock); 
    int64_t inputPlaneSizeDHW = dInputInner * hInputInner * wInputInnerAligned * baseData.inputBytes;   
    splitData.gradBufferSize = splitData.highAxisInner * inputPlaneSizeDHW;
    //预留一部分空间给平均后的值 //
    splitData.avgValueBufferSize = inputPlaneSizeDHW;
    int64_t tmpTotalBufferSize = splitData.outputBufferSize + splitData.gradBufferSize + splitData.avgValueBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
    
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner); 
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >= baseData.coreUsedForBestPerformance;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::TrySplitNC() 
{
    splitData.wOutputInner = inputData.wX;
    splitData.hOutputInner = inputData.hX;
    splitData.dOutputInner = inputData.dX;
    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNCSize, baseData.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    splitData.highAxisInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = baseData.inputNCSize;
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.highAxisInner = mid;

            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        splitData.highAxisInner = bestSplit;
        return true;
    } else {
        return false;
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SplitUnalignDHW()
{

    splitData.hOutputInner = inputData.hX;
    splitData.wOutputInner = inputData.wX;
    splitData.dOutputInner = inputData.dX;
    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner); 
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);

    while (splitData.hOutputInner != 1 || splitData.dOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeat) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentDWH();
        } else {
            return;
        }
    }

    splitData.wOutputInner = std::min(inputData.wX, baseData.proDataNumInOneBeat);
    return;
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
    return;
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
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter * splitData.dOutputOuter; 
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum); 
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum); 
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
    tilingData->dInput=inputData.dGrad;
    tilingData->hInput=inputData.hGrad;
    tilingData->wInput=inputData.wGrad;
    tilingData->dOutput=inputData.dX;
    tilingData->hOutput=inputData.hX;
    tilingData->wOutput=inputData.wX;
    tilingData->highAxisInner=splitData.highAxisInner;
    tilingData->highAxisTail=splitData.highAxisTail;
    tilingData->highAxisOuter=splitData.highAxisOuter;
    tilingData->dOutputInner=splitData.dOutputInner;
    tilingData->dOutputTail=splitData.dOutputTail;
    tilingData->dOutputOuter=splitData.dOutputOuter;
    tilingData->hOutputInner=splitData.hOutputInner;
    tilingData->hOutputTail=splitData.hOutputTail;
    tilingData->hOutputOuter=splitData.hOutputOuter;
    tilingData->wOutputInner=splitData.wOutputInner;
    tilingData->wOutputTail=splitData.wOutputTail;
    tilingData->wOutputOuter=splitData.wOutputOuter;
    tilingData->normalCoreProcessNum=splitData.normalCoreProcessNum;
    tilingData->tailCoreProcessNum=splitData.tailCoreProcessNum;
    tilingData->usedCoreNum=splitData.usedCoreNum;
    tilingData->outputBufferSize=splitData.outputBufferSize;
    tilingData->avgValueBufferSize=splitData.avgValueBufferSize;
    tilingData->gradBufferSize=splitData.gradBufferSize;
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