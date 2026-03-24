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
static constexpr size_t PADDING_ATTR_INDEX = 2U;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t DOUBLE_BUFFER = 1;

bool MaxPool3DGradNCDHWBigKernelTiling::IsCapable()
{
    auto ret = InitializationVars();
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGI("IsCapable", "InitializationVars error");
        return false;
    }

    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGI("IsCapable", "inputFormat error");
        return false;
    }

    bool ksizeCheck = (baseData.kernelSize >= KSIZE_MIN_THRESHOLD) && 
                      (baseData.kernelMemory <= baseData.availableUb);
    if (!ksizeCheck) {
        OP_LOGI("IsCapable", "kernelSize:%ld, ubSize_:%ld, kernelMemory:%d",
                baseData.kernelSize, ubSize_, baseData.kernelMemory);
        return false;
    }

    bool kernelCountCheck = baseData.dhwKernelCount < KERNEL_NUM_THRESHOLD;

    OP_LOGI("IsCapable", "kernelSize:%ld, dhwKernelCount:%ld, ubSize_:%ld, finalCheck:%d",
            baseData.kernelSize, baseData.dhwKernelCount, ubSize_, kernelCountCheck);
    return kernelCountCheck;
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::InitializationVars()
{
    baseData.vRegSize = Ops::Base::GetVRegSize(context_); // 256B
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);  // 32B
    baseData.inputBytes = ge::GetSizeByDataType(inputData.inputDtype); 
    baseData.indexBytes = inputData.isInt32Meet ? INT64_SIZE : INT32_SIZE;
    baseData.availableUb =
        (ubSize_ - KERNEL_NUM_THRESHOLD * baseData.inputBytes - KERNEL_NUM_THRESHOLD * baseData.indexBytes) / DOUBLE_BUFFER; 
    baseData.totalCoreNum = coreNum_; 
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum; 
    int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes; 
    baseData.maxDataNumInOneBlock = oneBlockNumT1; 
    baseData.inputNCSize = inputData.nX * inputData.cX;
    baseData.kernelSize = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    baseData.kernelMemory = baseData.kernelSize * baseData.inputBytes;  // 对齐?

    baseData.isPad = 0;
    if (inputData.hPad != 0 || inputData.wPad != 0 || inputData.dPad != 0) {
        baseData.isPad = 1;
    }
    baseData.dProBatchSize = 1;
    if (inputData.dKernel > inputData.dStride) {
        baseData.dProBatchSize = Ops::Base::CeilDiv(inputData.dKernel, inputData.dStride);
    }

    baseData.hProBatchSize = 1;
    if (inputData.hKernel > inputData.hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData.hKernel, inputData.hStride);
    }

    baseData.wProBatchSize = 1;
    if (inputData.wKernel > inputData.wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData.wKernel, inputData.wStride);
    }

    baseData.isOverlap = 0;
    if (baseData.wProBatchSize != 1 || baseData.hProBatchSize != 1 || baseData.dProBatchSize != 1) {
        baseData.isOverlap = 1;
    }

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* padMode = attrs->GetAttrPointer<char>(PADDING_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padMode);
    std::string padModeStr = padMode;
    if (padModeStr == "VALID") {
        baseData.dKernelCount = (inputData.dX - inputData.dKernel + inputData.dStride) / inputData.dStride;
        baseData.hKernelCount = (inputData.hX - inputData.hKernel + inputData.hStride) / inputData.hStride;
        baseData.wKernelCount = (inputData.wX - inputData.wKernel + inputData.wStride) / inputData.wStride;
    } else if (padModeStr == "SAME") {
        baseData.dKernelCount = (inputData.dX + inputData.dStride -1) / inputData.dStride;
        baseData.hKernelCount = (inputData.hX + inputData.hStride -1) / inputData.hStride;
        baseData.wKernelCount = (inputData.wX + inputData.wStride -1) / inputData.wStride;
    }
    baseData.dhwKernelCount = baseData.dKernelCount * baseData.hKernelCount * baseData.wKernelCount;
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPool3DGradNCDHWBigKernelTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    uint32_t isSimt = 0;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, 0, useINT64Index); // 新增参数
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::DoOpTiling()
{
    DoBlockTiling();
    DoUBTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::PostTiling()
{
    context_->SetBlockDim(bigKernelTilingData_->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

void MaxPool3DGradNCDHWBigKernelTiling::DoUBTiling()
{
    int64_t dhwKernelMemory = baseData.kernelMemory * baseData.dhwKernelCount;
    splitData.dhwProcessCount = Ops::Base::CeilDiv(dhwKernelMemory, baseData.availableUb); // 单个NC的kernel搬入ub需要的次数
    if (splitData.dhwProcessCount == 1) { // 1次可以将单个NC的kernel搬入ub
        int64_t numProcessNC = baseData.availableUb / dhwKernelMemory; // ub可以处理完整nc的个数
        splitData.loopProcessNormalCount = Ops::Base::CeilDiv(splitData.normalCoreProcessNum, numProcessNC); // 处理整核nc的次数
        int64_t numProcessNormalNC = Ops::Base::CeilDiv(splitData.normalCoreProcessNum, splitData.loopProcessNormalCount); // 每次处理整核nc的个数
        splitData.normalKernelNum = numProcessNormalNC * baseData.dhwKernelCount; // 每次处理整核nc的kernel个数
        int64_t numProcessNormalNCLast = splitData.normalCoreProcessNum -
                                         numProcessNormalNC * (splitData.loopProcessNormalCount - 1); // 最后一次处理整核nc个数
        splitData.normalKernelNumLast = numProcessNormalNCLast * baseData.dhwKernelCount; // 最后一次处理整核nc的kernel个数
        splitData.loopProcessTailCount = Ops::Base::CeilDiv(splitData.tailCoreProcessNum, numProcessNC); // 处理尾核nc的次数
        int64_t numProcessTailNC = Ops::Base::CeilDiv(splitData.tailCoreProcessNum, splitData.loopProcessTailCount); // 每次处理尾核nc的个数
        splitData.tailKernelNum = numProcessTailNC * baseData.dhwKernelCount; // 每次处理尾核nc的kernel个数
        int64_t numProcessTailNCLast = splitData.tailCoreProcessNum -
                                       numProcessTailNC * (splitData.loopProcessTailCount - 1); // 最后一次处理整核nc个数
        splitData.tailKernelNumLast = numProcessTailNCLast * baseData.dhwKernelCount; // 最后一次处理整核nc的kernel个数
    } else { // 需要多次将单个NC的kernel搬入ub
        int64_t numProcessKernel = Ops::Base::CeilDiv(baseData.dhwKernelCount, splitData.dhwProcessCount); // 每次搬入ub的kernel个数
        int64_t numProcessKernelLast = baseData.dhwKernelCount - numProcessKernel * (splitData.dhwProcessCount - 1); // 最后一次搬入ub的kernel个数
        splitData.loopProcessNormalCount = splitData.normalCoreProcessNum;
        splitData.normalKernelNum = numProcessKernel;
        splitData.normalKernelNumLast = numProcessKernelLast;
        splitData.loopProcessTailCount = splitData.tailCoreProcessNum;
        splitData.tailKernelNum = numProcessKernel;
        splitData.tailKernelNumLast = numProcessKernelLast;
    }
}

void MaxPool3DGradNCDHWBigKernelTiling::DoBlockTiling()
{
    splitData.totalBaseBlockNum = baseData.inputNCSize; // NC按核切分，保持DHW不动
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum); // 向上取整算出单核处理NC数
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum); // 再次向上取整算出实际使用核数
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1); // 计算尾核处理NC数量
}

void MaxPool3DGradNCDHWBigKernelTiling::SetTilingData()
{
    bigKernelTilingData_->dInDim = inputData.dX;
    bigKernelTilingData_->hInDim = inputData.hX;
    bigKernelTilingData_->wInDim = inputData.wX;
    bigKernelTilingData_->dArgmax = inputData.dX;
    bigKernelTilingData_->hArgmax = inputData.hX;
    bigKernelTilingData_->wArgmax = inputData.wX;
    bigKernelTilingData_->dGrad = inputData.dGrad;
    bigKernelTilingData_->hGrad = inputData.hGrad;
    bigKernelTilingData_->wGrad = inputData.wGrad;
    bigKernelTilingData_->dOutput = inputData.dX;
    bigKernelTilingData_->hOutput = inputData.hX;
    bigKernelTilingData_->wOutput = inputData.wX;
    bigKernelTilingData_->dKernel = inputData.dKernel;
    bigKernelTilingData_->hKernel = inputData.hKernel;
    bigKernelTilingData_->wKernel = inputData.wKernel;
    bigKernelTilingData_->dStride = inputData.dStride;
    bigKernelTilingData_->hStride = inputData.hStride;
    bigKernelTilingData_->wStride = inputData.wStride;
    bigKernelTilingData_->dPad = inputData.dPad;
    bigKernelTilingData_->hPad = inputData.hPad;
    bigKernelTilingData_->wPad = inputData.wPad;
    bigKernelTilingData_->normalCoreProcessNum = splitData.normalCoreProcessNum;
    bigKernelTilingData_->tailCoreProcessNum = splitData.tailCoreProcessNum;
    bigKernelTilingData_->usedCoreNum = splitData.usedCoreNum;
    bigKernelTilingData_->dhwProcessCount = splitData.dhwProcessCount;
    bigKernelTilingData_->loopProcessNormalCount = splitData.loopProcessNormalCount;
    bigKernelTilingData_->loopProcessTailCount = splitData.loopProcessTailCount;
    bigKernelTilingData_->normalKernelNum = splitData.normalKernelNum;
    bigKernelTilingData_->tailKernelNum = splitData.tailKernelNum;
    bigKernelTilingData_->normalKernelNumLast = splitData.normalKernelNumLast;
    bigKernelTilingData_->tailKernelNumLast = splitData.tailKernelNumLast;
    bigKernelTilingData_->dKernelCount = baseData.dKernelCount;
    bigKernelTilingData_->hKernelCount = baseData.hKernelCount;
    bigKernelTilingData_->wKernelCount = baseData.wKernelCount;
}

void MaxPool3DGradNCDHWBigKernelTiling::DumpTilingInfo()
{
    std::string str;
    str += " dInDim:" + std::to_string(bigKernelTilingData_->dInDim);
    str += " hInDim:" + std::to_string(bigKernelTilingData_->hInDim);
    str += " wInDim:" + std::to_string(bigKernelTilingData_->wInDim);
    str += " dArgmax:" + std::to_string(bigKernelTilingData_->dArgmax);
    str += " hArgmax:" + std::to_string(bigKernelTilingData_->hArgmax);
    str += " wArgmax:" + std::to_string(bigKernelTilingData_->wArgmax);
    str += " dGrad:" + std::to_string(bigKernelTilingData_->dGrad);
    str += " hGrad:" + std::to_string(bigKernelTilingData_->hGrad);
    str += " wGrad:" + std::to_string(bigKernelTilingData_->wGrad);
    str += " dOutput:" + std::to_string(bigKernelTilingData_->dOutput);
    str += " hOutput:" + std::to_string(bigKernelTilingData_->hOutput);
    str += " wOutput:" + std::to_string(bigKernelTilingData_->wOutput);
    str += " dKernel:" + std::to_string(bigKernelTilingData_->dKernel);
    str += " hKernel:" + std::to_string(bigKernelTilingData_->hKernel);
    str += " wKernel:" + std::to_string(bigKernelTilingData_->wKernel);
    str += " dStride:" + std::to_string(bigKernelTilingData_->dStride);
    str += " hStride:" + std::to_string(bigKernelTilingData_->hStride);
    str += " wStride:" + std::to_string(bigKernelTilingData_->wStride);
    str += " dPad:" + std::to_string(bigKernelTilingData_->dPad);
    str += " hPad:" + std::to_string(bigKernelTilingData_->hPad);
    str += " wPad:" + std::to_string(bigKernelTilingData_->wPad);
    str += " normalCoreProcessNum:" + std::to_string(bigKernelTilingData_->normalCoreProcessNum);
    str += " tailCoreProcessNum:" + std::to_string(bigKernelTilingData_->tailCoreProcessNum);
    str += " usedCoreNum:" + std::to_string(bigKernelTilingData_->usedCoreNum);
    str += " dhwProcessCount:" + std::to_string(bigKernelTilingData_->dhwProcessCount);
    str += " loopProcessNormalCount:" + std::to_string(bigKernelTilingData_->loopProcessNormalCount);
    str += " loopProcessTailCount:" + std::to_string(bigKernelTilingData_->loopProcessTailCount);
    str += " normalKernelNum:" + std::to_string(bigKernelTilingData_->normalKernelNum);
    str += " tailKernelNum:" + std::to_string(bigKernelTilingData_->tailKernelNum);
    str += " normalKernelNumLast:" + std::to_string(bigKernelTilingData_->normalKernelNumLast);
    str += " tailKernelNumLast:" + std::to_string(bigKernelTilingData_->tailKernelNumLast);
    str += " dKernelCount:" + std::to_string(bigKernelTilingData_->dKernelCount);
    str += " hKernelCount:" + std::to_string(bigKernelTilingData_->hKernelCount);
    str += " wKernelCount:" + std::to_string(bigKernelTilingData_->wKernelCount);
    OP_LOGI(context_, "%s", str.c_str());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNCDHWBigKernelTiling, 1);

} // namespace optiling
