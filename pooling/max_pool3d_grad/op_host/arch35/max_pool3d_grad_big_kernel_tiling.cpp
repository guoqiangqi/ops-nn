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
 * \file max_pool3d_grad_big_kernel_tiling.cpp
 * \brief
 */
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_grad_tiling.h"

namespace optiling {
static constexpr int64_t KSIZE_MIN_THRESHOLD = 2048;
static constexpr int64_t KERNEL_NUM_THRESHOLD = 4096;
static constexpr int64_t UB_RESERVED_SIZE = 8192;
static constexpr size_t PADDING_ATTR_INDEX = 2U;

bool MaxPool3DGradNCDHWBigKernelTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGI("IsCapable", "inputFormat error");
        return false;
    }

    int64_t kernelSize = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    bool ksizeCheck = (kernelSize >= KSIZE_MIN_THRESHOLD) && 
                      (kernelSize < static_cast<int64_t>(ubSize) - UB_RESERVED_SIZE);
    if (!ksizeCheck) {
        OP_LOGI("IsCapable", "kernelSize:%ld, ubSize:%ld, ksizeCheck:%d",
                kernelSize, ubSize, ksizeCheck);
        return false;
    }

    int64_t processedKernelCount = 0;
    auto attrs = context_->GetAttrs();
    const char* padMode = attrs->GetAttrPointer<char>(PADDING_ATTR_INDEX);
    std::string padModeStr = padMode;
    int64_t dKernelCount = 0;
    int64_t hKernelCount = 0;
    int64_t wKernelCount = 0;
    if (padModeStr == "VALID") {
        dKernelCount = (inputData.dX - inputData.dKernel + inputData.dStride) / inputData.dStride;
        hKernelCount = (inputData.hX - inputData.hKernel + inputData.hStride) / inputData.hStride;
        wKernelCount = (inputData.wX - inputData.wKernel + inputData.wStride) / inputData.wStride;
    } else if (padModeStr == "SAME") {
        dKernelCount = (inputData.dX + inputData.dStride -1) / inputData.dStride;
        hKernelCount = (inputData.hX + inputData.hStride -1) / inputData.hStride;
        wKernelCount = (inputData.wX + inputData.wStride -1) / inputData.wStride;
    }

    processedKernelCount = dKernelCount * hKernelCount * wKernelCount;
    bool kernelCountCheck = processedKernelCount < KERNEL_NUM_THRESHOLD;

    OP_LOGI("IsCapable", "kernelSize:%ld, processedKernelCount:%ld, ubSize:%ld, finalCheck:%d",
            kernelSize, processedKernelCount, ubSize, kernelCountCheck);
    return kernelCountCheck;
}

uint64_t MaxPool3DGradNCDHWBigKernelTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    uint32_t isSimt = 0;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, 0, useINT64Index);
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::DoOpTiling()
{
    DoUBTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::PostTiling()
{
    context_->SetBlockDim(coreNums_);
    tilingData_->SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_->GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void MaxPool3DGradNCDHWBigKernelTiling::DoUBTiling()
{
    int64_t kernelSize = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    int64_t dtypeSize = ge::GetSizeByDataType(inputData.inputDtype);
    int64_t indexSize = sizeof(int32_t);

    isSigOut_ = (inputData.dX == 1 && inputData.hX == 1 && inputData.wX == 1) ? 1 : 0;
    
    isOverlap_ = ((inputData.dKernel > inputData.dStride) || 
                  (inputData.hKernel > inputData.hStride) || 
                  (inputData.wKernel > inputData.wStride)) ? 1 : 0;
    
    int64_t ubAvailable = static_cast<int64_t>(ubSize) - UB_RESERVED_SIZE;
    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    
    int64_t perKernelDataSize = kernelSize * dtypeSize;
    int64_t perKernelIndexSize = kernelSize * indexSize;
    
    int64_t maxKernelCount = ubAvailable / (perKernelDataSize + perKernelIndexSize);
    
    auto attrs = context_->GetAttrs();
    const char* padMode = attrs->GetAttrPointer<char>(PADDING_ATTR_INDEX);
    std::string padModeStr = padMode;

    int64_t dKernelCount = 0;
    int64_t hKernelCount = 0;
    int64_t wKernelCount = 0;

    if (padModeStr == "VALID") {
        dKernelCount = (inputData.dX - inputData.dKernel + inputData.dStride) / inputData.dStride;
        hKernelCount = (inputData.hX - inputData.hKernel + inputData.hStride) / inputData.hStride;
        wKernelCount = (inputData.wX - inputData.wKernel + inputData.wStride) / inputData.wStride;
    } else if (padModeStr == "SAME") {
        dKernelCount = (inputData.dX + inputData.dStride -1) / inputData.dStride;
        hKernelCount = (inputData.hX + inputData.hStride -1) / inputData.hStride;
        wKernelCount = (inputData.wX + inputData.wStride -1) / inputData.wStride;
    }

    int64_t dhwKernelCount = dKernelCount * hKernelCount * wKernelCount;
    maxKernelCount = maxKernelCount / dhwKernelCount;

    maxKernelCount = Ops::Base::FloorAlign(maxKernelCount, ubBlockSize);

    maxCount_ = maxKernelCount * kernelSize;

    int64_t dhwCount = inputData.dX * inputData.hX * inputData.wX;
    int64_t ncCount = inputData.nX * inputData.cX;

    int64_t baseNc = vRegSize;
    int64_t ncCnt = (ncCount + baseNc - 1) / baseNc;
    int64_t totalCoreNum = static_cast<int64_t>(coreNum);
    
    if (ncCnt >= totalCoreNum) {
        coreNums_ = totalCoreNum;
    } else {
        coreNums_ = ncCnt;
    }

    highAxisOuter_ = ncCount / coreNums_;
    highAxisTail_ = ncCount % coreNums_;
    highAxisInner_ = 1;

    dOutputOuter_ = dhwCount;
    dOutputInner_ = 1;
    dOutputTail_ = 0;

    hOutputOuter_ = 1;
    hOutputInner_ = 1;
    hOutputTail_ = 0;

    wOutputOuter_ = 1;
    wOutputInner_ = 1;
    wOutputTail_ = 0;

    usedCoreNum_ = coreNums_;
    normalCoreProcessNum_ = highAxisOuter_;
    tailCoreProcessNum_ = highAxisOuter_ + (highAxisTail_ > 0 ? 1 : 0);

    inputBufferSize_ = maxCount_ * dtypeSize;
    maxValueBufferSize_ = maxCount_ * dtypeSize;
    argmaxBufferSize_ = maxCount_ * indexSize;
}

void MaxPool3DGradNCDHWBigKernelTiling::SetTilingData()
{
    tilingData_->dInDim = inputData.dX;
    tilingData_->hInDim = inputData.hX;
    tilingData_->wInDim = inputData.wX;
    tilingData_->dArgmax = inputData.dX;
    tilingData_->hArgmax = inputData.hX;
    tilingData_->wArgmax = inputData.wX;
    tilingData_->dMax = inputData.dX;
    tilingData_->hMax = inputData.hX;
    tilingData_->wMax = inputData.wX;
    tilingData_->dGrad = inputData.dGrad;
    tilingData_->hGrad = inputData.hGrad;
    tilingData_->wGrad = inputData.wGrad;
    tilingData_->dOutput = inputData.dX;
    tilingData_->hOutput = inputData.hX;
    tilingData_->wOutput = inputData.wX;
    tilingData_->dKernel = inputData.dKernel;
    tilingData_->hKernel = inputData.hKernel;
    tilingData_->wKernel = inputData.wKernel;
    tilingData_->dStride = inputData.dStride;
    tilingData_->hStride = inputData.hStride;
    tilingData_->wStride = inputData.wStride;
    tilingData_->dPad = inputData.dPad;
    tilingData_->hPad = inputData.hPad;
    tilingData_->wPad = inputData.wPad;
    // tilingData_->blockFactor = blockFactor_;
    // tilingData_->blockTail = blockTail_;
    // tilingData_->totalIdx = totalIdx_;
    // tilingData_->coreNums = coreNums_;
    // tilingData_->maxCount = maxCount_;
    // tilingData_->isSigOut = isSigOut_;
    tilingData_->highAxisInner = highAxisInner_;
    tilingData_->highAxisTail = highAxisTail_;
    tilingData_->highAxisOuter = highAxisOuter_;
    tilingData_->dOutputInner = dOutputInner_;
    tilingData_->dOutputTail = dOutputTail_;
    tilingData_->dOutputOuter = dOutputOuter_;
    tilingData_->hOutputInner = hOutputInner_;
    tilingData_->hOutputTail = hOutputTail_;
    tilingData_->hOutputOuter = hOutputOuter_;
    tilingData_->wOutputInner = wOutputInner_;
    tilingData_->wOutputTail = wOutputTail_;
    tilingData_->wOutputOuter = wOutputOuter_;
    tilingData_->normalCoreProcessNum = normalCoreProcessNum_;
    tilingData_->tailCoreProcessNum = tailCoreProcessNum_;
    tilingData_->usedCoreNum = usedCoreNum_;
    tilingData_->inputBufferSize = inputBufferSize_;
    tilingData_->maxValueBufferSize = maxValueBufferSize_;
    tilingData_->argmaxBufferSize = argmaxBufferSize_;
    tilingData_->isPad = 0;
    tilingData_->dDilation = inputData.dDilation;
    tilingData_->hDilation = inputData.hDilation;
    tilingData_->wDilation = inputData.wDilation;
}

void MaxPool3DGradNCDHWBigKernelTiling::DumpTilingInfo()
{
    std::string str;
    str += " dInDim:" + std::to_string(tilingData_->dInDim);
    str += " hInDim:" + std::to_string(tilingData_->hInDim);
    str += " wInDim:" + std::to_string(tilingData_->wInDim);
    str += " dArgmax:" + std::to_string(tilingData_->dArgmax);
    str += " hArgmax:" + std::to_string(tilingData_->hArgmax);
    str += " wArgmax:" + std::to_string(tilingData_->wArgmax);
    str += " dMax:" + std::to_string(tilingData_->dMax);
    str += " hMax:" + std::to_string(tilingData_->hMax);
    str += " wMax:" + std::to_string(tilingData_->wMax);
    str += " dGrad:" + std::to_string(tilingData_->dGrad);
    str += " hGrad:" + std::to_string(tilingData_->hGrad);
    str += " wGrad:" + std::to_string(tilingData_->wGrad);
    str += " dOutput:" + std::to_string(tilingData_->dOutput);
    str += " hOutput:" + std::to_string(tilingData_->hOutput);
    str += " wOutput:" + std::to_string(tilingData_->wOutput);
    str += " dKernel:" + std::to_string(tilingData_->dKernel);
    str += " hKernel:" + std::to_string(tilingData_->hKernel);
    str += " wKernel:" + std::to_string(tilingData_->wKernel);
    str += " dStride:" + std::to_string(tilingData_->dStride);
    str += " hStride:" + std::to_string(tilingData_->hStride);
    str += " wStride:" + std::to_string(tilingData_->wStride);
    str += " dPad:" + std::to_string(tilingData_->dPad);
    str += " hPad:" + std::to_string(tilingData_->hPad);
    str += " wPad:" + std::to_string(tilingData_->wPad);
    str += " blockFactor:" + std::to_string(tilingData_->blockFactor);
    str += " blockTail:" + std::to_string(tilingData_->blockTail);
    str += " totalIdx:" + std::to_string(tilingData_->totalIdx);
    str += " coreNums:" + std::to_string(tilingData_->coreNums);
    str += " maxCount:" + std::to_string(tilingData_->maxCount);
    str += " isSigOut:" + std::to_string(tilingData_->isSigOut);
    str += " highAxisInner:" + std::to_string(tilingData_->highAxisInner);
    str += " highAxisTail:" + std::to_string(tilingData_->highAxisTail);
    str += " highAxisOuter:" + std::to_string(tilingData_->highAxisOuter);
    str += " dOutputInner:" + std::to_string(tilingData_->dOutputInner);
    str += " dOutputTail:" + std::to_string(tilingData_->dOutputTail);
    str += " dOutputOuter:" + std::to_string(tilingData_->dOutputOuter);
    str += " hOutputInner:" + std::to_string(tilingData_->hOutputInner);
    str += " hOutputTail:" + std::to_string(tilingData_->hOutputTail);
    str += " hOutputOuter:" + std::to_string(tilingData_->hOutputOuter);
    str += " wOutputInner:" + std::to_string(tilingData_->wOutputInner);
    str += " wOutputTail:" + std::to_string(tilingData_->wOutputTail);
    str += " wOutputOuter:" + std::to_string(tilingData_->wOutputOuter);
    str += " normalCoreProcessNum:" + std::to_string(tilingData_->normalCoreProcessNum);
    str += " tailCoreProcessNum:" + std::to_string(tilingData_->tailCoreProcessNum);
    str += " usedCoreNum:" + std::to_string(tilingData_->usedCoreNum);
    str += " inputBufferSize:" + std::to_string(tilingData_->inputBufferSize);
    str += " maxValueBufferSize:" + std::to_string(tilingData_->maxValueBufferSize);
    str += " argmaxBufferSize:" + std::to_string(tilingData_->argmaxBufferSize);
    str += " isPad:" + std::to_string(tilingData_->isPad);
    str += " dDilation:" + std::to_string(tilingData_->dDilation);
    str += " hDilation:" + std::to_string(tilingData_->hDilation);
    str += " wDilation:" + std::to_string(tilingData_->wDilation);
    OP_LOGI(context_, "%s", str.c_str());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNCDHWBigKernelTiling, 1);

} // namespace optiling
