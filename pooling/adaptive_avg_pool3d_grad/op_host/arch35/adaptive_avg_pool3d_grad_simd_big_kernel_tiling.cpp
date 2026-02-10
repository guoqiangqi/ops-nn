/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_tiling.cpp
 * \brief
 *
 */

#include "adaptive_avg_pool3d_grad_simd_big_kernel_tiling.h"
#include <iostream>

namespace optiling {
using namespace AdaptiveAvgPool3dGrad;

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::GetShapeAttrsInfo()
{
    OP_LOGD(context_, "AdaptiveAvgPool3dGrad tiling starts running");

    // auto compileInfo = static_cast<const AdaptiveAvgPool3dGradCompileInfo*>(context_->GetCompileInfo());
    // OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    // sysWorkspaceSize = compileInfo->sysWorkspaceSize;
    // coreNum = compileInfo->coreNum;

    // 反向的输入 正向的输出 小的
    auto const gradInputShape = context_->GetInputShape(0)->GetStorageShape();
    // 反向的输出大小 即正向的输入 需要切这个
    auto const xShapeVal = context_->GetInputShape(1)->GetStorageShape();

    inputDtype = context_->GetInputDesc(0)->GetDataType();

    if (gradInputShape.GetDimNum() == 5) {
        gradInputN = gradInputShape.GetDim(0);
        gradInputC = gradInputShape.GetDim(1);
        gradInputD = gradInputShape.GetDim(2);
        gradInputH = gradInputShape.GetDim(3);
        gradInputW = gradInputShape.GetDim(4);
        gradOutputN = xShapeVal.GetDim(0);
        gradOutputC = xShapeVal.GetDim(1);
        gradOutputD = xShapeVal.GetDim(2);
        gradOutputH = xShapeVal.GetDim(3);
        gradOutputW = xShapeVal.GetDim(4);
    } else if (xShapeVal.GetDimNum() == 4) {
        gradInputN = 1;
        gradInputC = gradInputShape.GetDim(0);
        gradInputD = gradInputShape.GetDim(1);
        gradInputH = gradInputShape.GetDim(2);
        gradInputW = gradInputShape.GetDim(3);
        gradOutputN = 1;
        gradOutputC = xShapeVal.GetDim(0);
        gradOutputD = xShapeVal.GetDim(1);
        gradOutputH = xShapeVal.GetDim(2);
        gradOutputW = xShapeVal.GetDim(3);
    }
    OP_LOGD(context_, "gradInputN:%ld", gradInputN);
    OP_LOGD(context_, "gradInputC:%ld", gradInputC);
    OP_LOGD(context_, "gradInputD:%ld", gradInputD);
    OP_LOGD(context_, "gradInputH:%ld", gradInputH);
    OP_LOGD(context_, "gradInputW:%ld", gradInputW);

    OP_LOGD(context_, "gradOutputN:%ld", gradOutputN);
    OP_LOGD(context_, "gradOutputC:%ld", gradOutputC);
    OP_LOGD(context_, "gradOutputD:%ld", gradOutputD);
    OP_LOGD(context_, "gradOutputH:%ld", gradOutputH);
    OP_LOGD(context_, "gradOutputW:%ld", gradOutputW);

    OP_LOGD(context_, "AdaptiveAvgPool3dGrad tiling end running");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const AdaptiveAvgPool3dGradCompileInfo*>(context_->GetCompileInfo());
        // OP_TILING_CHECK(
        //     compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context_, "compile info is null"),
        //     return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<int64_t>(ubSizePlatform);
    }

    // OP_TILING_CHECK(
    //     coreNum == 0, CUBE_INNER_ERR_REPORT(context_, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool3dGradTilingBigKernel::InitializationVars()
{
    // regbase 最大处理长度 并行度 256B
    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    // UB block单元大小 32B
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE; 
    // 这里还要减去
    baseData.availableUb = ubSize_ - UB_RESVERVED_SIZE - UB_TEMP_BUFF_SIZE; 
    baseData.totalCoreNum = coreNum_; 
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum; 

    int64_t oneBlockNum = baseData.ubBlockSize / baseData.inputBytes;

    // 32B对齐的最大数据量
    baseData.maxDataNumInOneBlock = oneBlockNum; 
    // 8 * oneBlockNumT2 = 256B / indexBytes 一个regbase能放多少个index数据
    // 我这里就是能放多少
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNum;  
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoBufferCalculate()
{
    // TODO: 怎么根据Output计算需要的gradInput的大小
    // dOutputInner * gradInputD // gradOutputD 先用这个吧 算的有问题这个 d, h, w都有可能少算
    int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD); 
    // 如果除不尽的情况下 就要考虑overlap时候 上面会少算一行
    if (gradOutputD % gradInputD != 0) {
        dInputInner = dInputInner + 1;
    }
    OP_LOGD(context_, "dInputInner:%ld", dInputInner);
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH); 
    if (gradOutputH % gradInputH != 0) {
        hInputInner = hInputInner + 1;
    }
    OP_LOGD(context_, "hInputInner:%ld", hInputInner);
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW); 
    if (gradOutputW % gradInputW != 0) {
        wInputInner = wInputInner + 1;
    }
    OP_LOGD(context_, "wInputInner:%ld", wInputInner);

    // 数据对32B对齐 不需要对齐了 TODO:nonono 整体数据量还是要对32B对齐
    // int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    // 计算大小
    int64_t inputPlaneSizeDHW = dInputInner * hInputInner * wInputInner;
    int64_t outputPlaneSizeDHW = splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;

    // 估摸这个得对32B搞下Align
    // splitData.gradInputBufferSize = splitData.highAxisInner * inputPlaneSizeDHW * baseData.inputBytes;
    splitData.gradInputBufferSize = Ops::Base::CeilAlign(splitData.highAxisInner * inputPlaneSizeDHW * baseData.inputBytes, ALIGN_NUM);
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeDHW * FLOAT32_SIZE; 

    int64_t tmpTotalBufferSize = splitData.gradInputBufferSize + splitData.outputBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
}

bool AdaptiveAvgPool3dGradTilingBigKernel::IsCapable()
{
    InitializationVars();
    // if(inputData.inputFormat != ge::Format::FORMAT_NCDHW)
    // {
    //     return false;
    // }

    // ub is not enough
    splitData.highAxisInner = 1;
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    // wX 和 单reg可放数据量最小值
    splitData.wOutputInner = std::min(gradOutputW, baseData.proDataNumInOneBeatT2);
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingBigKernel::IsMeetTargetCoreNum()
{
    // 分了几个w h nc 乘起来计算核数量
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner); 
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >= baseData.coreUsedForBestPerformance;
}

bool AdaptiveAvgPool3dGradTilingBigKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingBigKernel::TrySplitNC()
{
    // 直接拉最大计算 dhw全载 nc按core分
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.dOutputInner = gradOutputD;
    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNCSize, baseData.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }
    // 不能拉最大了 nc 循环置为1 二分查找最好的nc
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

void AdaptiveAvgPool3dGradTilingBigKernel::DynamicAdjustmentDWH()
{
    // 从d逐渐减小
    if (splitData.dOutputInner != 1) {
        // 加外部循环 反算内部大小
        splitData.dOutputOuter++;
        splitData.dOutputInner = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputOuter);
        return;
    } 
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputOuter);
        return;
    }
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputOuter);
}

void AdaptiveAvgPool3dGradTilingBigKernel::SplitUnalignDHW()
{
    // nc 循环置为 1
    splitData.highAxisInner = 1;
    // 没pad且 没overlap
    // 先搞成最大的
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;
    splitData.dOutputInner = gradOutputD;
    // 外层循环数量
    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner); 
    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);

    while (splitData.hOutputInner != 1 || splitData.dOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentDWH();
        } else {
            return;
        }
    }
    // 搞不定了 只能最小w去循环
    splitData.wOutputInner = std::min(gradOutputW, baseData.proDataNumInOneBeatT2);
    return;
}

void AdaptiveAvgPool3dGradTilingBigKernel::SearchBestTiling()
{
    if (TrySplitNC()) {
        return;
    }
    SplitUnalignDHW();
    return;
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();
    // 算外层循环数量
    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner); 
    int64_t tempWOutputTail = gradOutputW % splitData.wOutputInner; 
    splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail; 

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tempHOutputTail = gradOutputH % splitData.hOutputInner;
    splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tempDOutputTail = gradOutputD % splitData.dOutputInner;
    splitData.dOutputTail = tempDOutputTail == 0 ? splitData.dOutputInner : tempDOutputTail;
    // NC 100 内循环 15 outer 100//15=7
    // 100%15=10
    // Tail
    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = tempHighAxisTail == 0 ? splitData.highAxisInner : tempHighAxisTail;
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoBlockTiling()
{
    // 外层循环相乘 得到总核数 100 128
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter * splitData.dOutputOuter; 
    // 核内循环 100 // 64 = 2 128 // 64 = 2
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum); 
    // 用的核数量 100 // 2 = 50 128 // 2 = 64
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum); 
    // 100-2*(50-1)=2 128-2*(64-1)=2
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1); 
}

void AdaptiveAvgPool3dGradTilingBigKernel::SetTilingData()
{
    tilingData->dInput=gradInputD;
    tilingData->hInput=gradInputH;
    tilingData->wInput=gradInputW;
    tilingData->dOutput=gradOutputD;
    tilingData->hOutput=gradOutputH;
    tilingData->wOutput=gradOutputW;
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
    tilingData->gradInputBufferSize=splitData.gradInputBufferSize;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    // PrintBaseData();
    // PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dGradTilingBigKernel::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_NCDHW_KERNEL);
    return tilingKey;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingBigKernel, 10);
} // namespace optiling
