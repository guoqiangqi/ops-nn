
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
 * \file max_pool3d_grad_small_kernel_tiling.cpp
 * \brief
 */
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_grad_tiling.h"

namespace optiling {
static constexpr int64_t KSIZE_THRESHOLD_BIG = 128;
static constexpr int64_t BIG_MERGE_BUF_ALIGN = 32;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t KERNEL_OFFSET = 1;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t MAX_INPUT_ELEMENTS = std::numeric_limits<uint16_t>::max();

void MaxPool3DGradNCDHWTilingHelper::DoBufferCalculate()
{
    Pool3DGradNCDHWSplitInfo& splitInfo = GetSplitData();
    Pool3DGradNCDHWBaseInfo& baseInfo = GetBaseData();
    
    int64_t dInputInner = Ops::Base::CeilDiv(splitInfo.dOutputInner + inputData->dKernel - 1, inputData->dStride);
    int64_t hInputInner = Ops::Base::CeilDiv(splitInfo.hOutputInner + inputData->hKernel - 1, inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(splitInfo.wOutputInner + inputData->wKernel - 1, inputData->wStride);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseInfo.maxDataNumInOneBlock);
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitInfo.wOutputInner, baseInfo.maxDataNumInOneBlock);
    int64_t wInputAligned = Ops::Base::CeilAlign(
        splitInfo.wOutputInner + ((inputData->wKernel - KERNEL_OFFSET) * inputData->wDilation) * DOUBLE,
        baseInfo.maxDataNumInOneBlock);

    int64_t inputPlaneSizeDHW = dInputInner * hInputInner * wInputInnerAligned;
    int64_t outputPlaneSizeDHW = splitInfo.dOutputInner * splitInfo.hOutputInner * wOutputInnerAligned;

    splitInfo.gradBufferSize = splitInfo.highAxisInner * inputPlaneSizeDHW * baseInfo.inputBytes;
    splitInfo.argmaxBufferSize = splitInfo.highAxisInner * dInputInner * hInputInner * wInputInner *
                                 (inputData->isInt32Meet ? INT64_SIZE : INT32_SIZE);
    splitInfo.outputBufferSize = splitInfo.highAxisInner * outputPlaneSizeDHW * FLOAT32_SIZE;

    if (isBigKernel) {
        int64_t kernelVolume = inputData->dKernel * inputData->hKernel * inputData->wKernel;
        splitInfo.inputBufferSize = kernelVolume * wInputAligned * baseInfo.inputBytes;
        
        int64_t forwardSize = splitInfo.inputBufferSize * DOUBLE_BUFFER + BIG_MERGE_BUF_ALIGN;
        int64_t backwardSize = splitInfo.gradBufferSize * DOUBLE_BUFFER + splitInfo.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        splitInfo.totalBufferSize = splitInfo.argmaxBufferSize + sharedSize;
    } else {
        splitInfo.inputBufferSize = splitInfo.highAxisInner *
                                    (splitInfo.dOutputInner +
                                     ((inputData->dKernel - KERNEL_OFFSET) * inputData->dDilation) * DOUBLE) *
                                    (splitInfo.hOutputInner +
                                     ((inputData->hKernel - KERNEL_OFFSET) * inputData->hDilation) * DOUBLE) *
                                    wInputAligned * baseInfo.inputBytes;
        
        int64_t forwardSize = splitInfo.inputBufferSize * DOUBLE_BUFFER;
        int64_t backwardSize = splitInfo.gradBufferSize * DOUBLE_BUFFER + 
                               splitInfo.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        splitInfo.totalBufferSize = splitInfo.argmaxBufferSize + sharedSize;
        if (baseInfo.isPad == 1) {
            splitInfo.totalBufferSize += splitInfo.inputBufferSize;
        }
    }
}

bool MaxPool3DGradNCDHWTilingHelper::IsMeetUBSize()
{
    DoBufferCalculate();
    Pool3DGradNCDHWSplitInfo& splitInfo = GetSplitData();
    Pool3DGradNCDHWBaseInfo& baseInfo = GetBaseData();
    
    if (baseInfo.inputBytes == FLOAT16_SIZE) {
        return splitInfo.totalBufferSize <= baseInfo.availableUb &&
               splitInfo.gradBufferSize <= MAX_INPUT_ELEMENTS * baseInfo.inputBytes;
    }
    return splitInfo.totalBufferSize <= baseInfo.availableUb;
}

bool MaxPool3DGradNCDHWSmallKernelTiling::IsCapable()
{
    base->InitializationVars(context_, ubSize_, coreNum_);
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGW("IsCapable", "inputFormat invalid");
        return false;
    }
    if (inputData.dDilation != 1 || inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "dDilation:%ld,  hDilation:%ld,  wDilation:%ld", inputData.dDilation, inputData.hDilation,
                inputData.wDilation);
        return false;
    }
    int64_t inputDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    if (inputDataCount > MAX_INT32) {
        OP_LOGI("IsCapable", "inputDataCount:%ld exceeds int32, fast div not supported", inputDataCount);
        return false;
    }
    int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    
    // 判断大小 kernel
    base->isBigKernel = (kv >= KSIZE_THRESHOLD_BIG) ? 1 : 0;
    
    // ub is not enough
    base->GetSplitData().highAxisInner = 1;
    base->GetSplitData().dOutputInner = 1;
    base->GetSplitData().hOutputInner = 1;
    base->GetSplitData().wOutputInner = std::min(inputData.wX, base->GetBaseData().proDataNumInOneBeatT2);
    base->DoBufferCalculate();
    
    OP_LOGI("IsCapable", "kv=%ld, isBigKernel:%ld, totalBufferSize:%ld, availableUb:%ld", kv,
            base->isBigKernel, base->GetSplitData().totalBufferSize, base->GetBaseData().availableUb);
    return base->GetSplitData().totalBufferSize <= base->GetBaseData().availableUb;
}

uint64_t MaxPool3DGradNCDHWSmallKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, static_cast<uint32_t>(isCheckRange_), useINT64Index);
}

ge::graphStatus MaxPool3DGradNCDHWSmallKernelTiling::DoOpTiling() 
{ 
    auto ret = base->DoOpTiling(context_);
    isCheckRange_ = base->GetSplitData().isCheckRange;
    return ret;
}

ge::graphStatus MaxPool3DGradNCDHWSmallKernelTiling::PostTiling() { return base->PostTiling(context_, GetTilingKey()); }

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNCDHWSmallKernelTiling, 0);

} // namespace optiling
