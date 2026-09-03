/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "max_pool3d_grad_tiling.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

static constexpr int64_t NOT_GATHER_THRESHOLD = 64;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 5120;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t KERNEL_OFFSET = 1;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t KSIZE_THRESHOLD = 4096;
static constexpr int64_t BIG_KERNEL_THRESHOLD = 128;
static constexpr int64_t MERGE_BUF_ALIGN = 32;
static constexpr int64_t CACHE_LINE_SIZE = 128;
static constexpr int64_t BATCH_LIMIT = 256;

bool MaxPool3DGradNDHWCSmallKernelTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NDHWC) {
        OP_LOGW("IsCapable", "inputFormat invalid, expected NDHWC");
        return false;
    }
    
    if (inputData.dDilation != 1 || inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "dilation not supported: d=%ld, h=%ld, w=%ld", 
                inputData.dDilation, inputData.hDilation, inputData.wDilation);
        return false;
    }
    
    int64_t inputDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    if (inputDataCount > MAX_INT32) {
        OP_LOGI("IsCapable", "inputDataCount:%ld exceeds int32, fast div not supported", inputDataCount);
        return false;
    }
    
    int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    bool ksizeCheck = (kv < KSIZE_THRESHOLD);
    if (!ksizeCheck) {
        OP_LOGI("IsCapable", "ksize too large: %ld", kv);
        return false;
    }
    
    // BATCH_LIMIT 检查
    int64_t batchSize = ndhwcTilingData_->base.dProBatchSize * 
                        ndhwcTilingData_->base.hProBatchSize * 
                        ndhwcTilingData_->base.wProBatchSize;
    if (batchSize >= BATCH_LIMIT) {
        OP_LOGI("IsCapable", "batch size too large: %ld", batchSize);
        return false;
    }
    
    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    int64_t inputBytes = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;
    int64_t indexBytes = INT32_SIZE;
    int64_t availableUb = ubSize_ - UB_RESERVED_SIZE;
    
    int64_t minWOutputInner = std::min(inputData.wX, static_cast<int64_t>(vRegSize / indexBytes));
    int64_t minDInputInner = Ops::Base::CeilDiv(minWOutputInner + inputData.dKernel - 1, inputData.dStride);
    int64_t minHInputInner = Ops::Base::CeilDiv(minWOutputInner + inputData.hKernel - 1, inputData.hStride);
    int64_t minWInputInner = Ops::Base::CeilDiv(minWOutputInner + inputData.wKernel - 1, inputData.wStride);
    
    int64_t minCOutputInner = std::min(inputData.cX, static_cast<int64_t>(vRegSize / indexBytes));
    int64_t minCAligned = Ops::Base::CeilAlign(minCOutputInner, ubBlockSize / inputBytes);
    
    int64_t minInputBufferSize = minDInputInner * minHInputInner * minWInputInner * minCAligned * inputBytes;
    int64_t minGradBufferSize = minDInputInner * minHInputInner * minWInputInner * minCAligned * inputBytes;
    int64_t minOutputBufferSize = minWOutputInner * minCAligned * FLOAT32_SIZE;
    int64_t minArgmaxBufferSize = minWOutputInner * indexBytes;
    
    int64_t minTotalBufferSize = (minInputBufferSize + minGradBufferSize + minOutputBufferSize + minArgmaxBufferSize) * DOUBLE_BUFFER;
    
    OP_LOGI("IsCapable", "minTotalBufferSize=%ld, availableUb=%ld", minTotalBufferSize, availableUb);
    
    return minTotalBufferSize <= availableUb;
}

uint64_t MaxPool3DGradNDHWCSmallKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 1;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange_, useINT64Index);
}

ge::graphStatus MaxPool3DGradNDHWCSmallKernelTiling::DoOpTiling()
{
    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    int64_t inputBytes = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;
    int64_t indexBytes = INT32_SIZE;
    int64_t availableUb = ubSize_ - UB_RESERVED_SIZE;
    int64_t totalCoreNum = coreNum_;
    
    SearchBestTiling();
    
    ndhwcTilingData_->base.dOutputOuter = Ops::Base::CeilDiv(inputData.dX, ndhwcTilingData_->base.dOutputInner);
    int64_t tempDOutputTail = inputData.dX % ndhwcTilingData_->base.dOutputInner;
    ndhwcTilingData_->base.dOutputTail = (tempDOutputTail == 0) ? ndhwcTilingData_->base.dOutputInner : tempDOutputTail;
    
    ndhwcTilingData_->base.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, ndhwcTilingData_->base.hOutputInner);
    int64_t tempHOutputTail = inputData.hX % ndhwcTilingData_->base.hOutputInner;
    ndhwcTilingData_->base.hOutputTail = (tempHOutputTail == 0) ? ndhwcTilingData_->base.hOutputInner : tempHOutputTail;
    
    ndhwcTilingData_->base.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, ndhwcTilingData_->base.wOutputInner);
    int64_t tempWOutputTail = inputData.wX % ndhwcTilingData_->base.wOutputInner;
    ndhwcTilingData_->base.wOutputTail = (tempWOutputTail == 0) ? ndhwcTilingData_->base.wOutputInner : tempWOutputTail;
    
    ndhwcTilingData_->cOutputOuter = Ops::Base::CeilDiv(inputData.cX, ndhwcTilingData_->cOutputInner);
    int64_t tempCOutputTail = inputData.cX % ndhwcTilingData_->cOutputInner;
    ndhwcTilingData_->cOutputTail = (tempCOutputTail == 0) ? ndhwcTilingData_->cOutputInner : tempCOutputTail;
    
    ndhwcTilingData_->base.highAxisOuter = Ops::Base::CeilDiv(inputData.nX, ndhwcTilingData_->base.highAxisInner);
    int64_t tempHighAxisTail = inputData.nX % ndhwcTilingData_->base.highAxisInner;
    ndhwcTilingData_->base.highAxisTail = (tempHighAxisTail == 0) ? ndhwcTilingData_->base.highAxisInner : tempHighAxisTail;
    
    int64_t totalBaseBlockNum = ndhwcTilingData_->base.highAxisOuter * ndhwcTilingData_->cOutputOuter *
                                ndhwcTilingData_->base.dOutputOuter * ndhwcTilingData_->base.hOutputOuter * 
                                ndhwcTilingData_->base.wOutputOuter;
    ndhwcTilingData_->base.normalCoreProcessNum = Ops::Base::CeilDiv(totalBaseBlockNum, totalCoreNum);
    ndhwcTilingData_->base.usedCoreNum = Ops::Base::CeilDiv(totalBaseBlockNum, ndhwcTilingData_->base.normalCoreProcessNum);
    ndhwcTilingData_->base.tailCoreProcessNum = totalBaseBlockNum - 
                                                 ndhwcTilingData_->base.normalCoreProcessNum * (ndhwcTilingData_->base.usedCoreNum - 1);
    
    ndhwcTilingData_->base.dArgmax = inputData.dGrad;
    ndhwcTilingData_->base.hArgmax = inputData.hGrad;
    ndhwcTilingData_->base.wArgmax = inputData.wGrad;
    ndhwcTilingData_->base.dOutput = inputData.dX;
    ndhwcTilingData_->base.hOutput = inputData.hX;
    ndhwcTilingData_->base.wOutput = inputData.wX;
    ndhwcTilingData_->base.dKernel = inputData.dKernel;
    ndhwcTilingData_->base.hKernel = inputData.hKernel;
    ndhwcTilingData_->base.wKernel = inputData.wKernel;
    ndhwcTilingData_->base.dStride = inputData.dStride;
    ndhwcTilingData_->base.hStride = inputData.hStride;
    ndhwcTilingData_->base.wStride = inputData.wStride;
    ndhwcTilingData_->base.padD = inputData.dPad;
    ndhwcTilingData_->base.padH = inputData.hPad;
    ndhwcTilingData_->base.padW = inputData.wPad;
    ndhwcTilingData_->base.padDBack = inputData.dPadBack;
    ndhwcTilingData_->base.padHBack = inputData.hPadBack;
    ndhwcTilingData_->base.padWBack = inputData.wPadBack;
    ndhwcTilingData_->base.dilationD = inputData.dDilation;
    ndhwcTilingData_->base.dilationH = inputData.hDilation;
    ndhwcTilingData_->base.dilationW = inputData.wDilation;
    
    ndhwcTilingData_->cDim = inputData.cX;
    
    // 判断是否使用大 kernel 路径
    // 条件：C <= vl/2 且 kD*kH*kW >= 128
    int64_t vlHalf = vRegSize / 2;
    int64_t kernelVolume = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    if (inputData.cX <= vlHalf && kernelVolume >= BIG_KERNEL_THRESHOLD) {
        ndhwcTilingData_->isBigKernel = 1;
    } else {
        ndhwcTilingData_->isBigKernel = 0;
    }
    
    ndhwcTilingData_->base.dProBatchSize = 1;
    if (inputData.dKernel > inputData.dStride) {
        ndhwcTilingData_->base.dProBatchSize = Ops::Base::CeilDiv(inputData.dKernel, inputData.dStride);
    }
    ndhwcTilingData_->base.hProBatchSize = 1;
    if (inputData.hKernel > inputData.hStride) {
        ndhwcTilingData_->base.hProBatchSize = Ops::Base::CeilDiv(inputData.hKernel, inputData.hStride);
    }
    ndhwcTilingData_->base.wProBatchSize = 1;
    if (inputData.wKernel > inputData.wStride) {
        ndhwcTilingData_->base.wProBatchSize = Ops::Base::CeilDiv(inputData.wKernel, inputData.wStride);
    }
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCSmallKernelTiling::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(ndhwcTilingData_->base.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

void MaxPool3DGradNDHWCSmallKernelTiling::DoBufferCalculate()
{
    int64_t inputBytes = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;
    int64_t indexBytes = INT32_SIZE;
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    
    int64_t dInputInner = Ops::Base::CeilDiv(ndhwcTilingData_->base.dOutputInner + inputData.dKernel - 1, inputData.dStride);
    int64_t hInputInner = Ops::Base::CeilDiv(ndhwcTilingData_->base.hOutputInner + inputData.hKernel - 1, inputData.hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(ndhwcTilingData_->base.wOutputInner + inputData.wKernel - 1, inputData.wStride);
    
    int64_t cAligned = Ops::Base::CeilAlign(ndhwcTilingData_->cOutputInner, ubBlockSize / inputBytes);
    
    // 判断是否使用大 kernel 路径
    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    int64_t vlHalf = vRegSize / 2;
    int64_t kernelVolume = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    bool useBigKernel = (inputData.cX <= vlHalf && kernelVolume >= BIG_KERNEL_THRESHOLD);
    
    if (useBigKernel) {
        // 大 kernel：inputBuf 只需容纳单个输出位置的 kernel 窗口
        ndhwcTilingData_->base.inputBufferSize = kernelVolume * cAligned * inputBytes;
        ndhwcTilingData_->base.gradBufferSize = ndhwcTilingData_->base.highAxisInner * dInputInner * hInputInner * 
                                                 wInputInner * cAligned * inputBytes;
        ndhwcTilingData_->base.outputBufferSize = ndhwcTilingData_->base.highAxisInner * 
                                                   ndhwcTilingData_->base.dOutputInner * 
                                                   ndhwcTilingData_->base.hOutputInner * 
                                                   ndhwcTilingData_->base.wOutputInner * cAligned * FLOAT32_SIZE;
        ndhwcTilingData_->base.argmaxBufferSize = ndhwcTilingData_->base.highAxisInner * 
                                                   ndhwcTilingData_->base.dOutputInner * 
                                                   ndhwcTilingData_->base.hOutputInner * 
                                                   ndhwcTilingData_->base.wOutputInner * indexBytes;
        
        int64_t forwardSize = ndhwcTilingData_->base.inputBufferSize * DOUBLE_BUFFER + MERGE_BUF_ALIGN;
        int64_t backwardSize = ndhwcTilingData_->base.gradBufferSize * DOUBLE_BUFFER + 
                               ndhwcTilingData_->base.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        ndhwcTilingData_->base.totalBufferSize = ndhwcTilingData_->base.argmaxBufferSize + sharedSize;
    } else {
        // 小 kernel：inputBuf 需容纳完整 input tile
        ndhwcTilingData_->base.inputBufferSize = ndhwcTilingData_->base.highAxisInner * dInputInner * hInputInner * 
                                                  wInputInner * cAligned * inputBytes;
        ndhwcTilingData_->base.gradBufferSize = ndhwcTilingData_->base.highAxisInner * dInputInner * hInputInner * 
                                                 wInputInner * cAligned * inputBytes;
        ndhwcTilingData_->base.outputBufferSize = ndhwcTilingData_->base.highAxisInner * 
                                                   ndhwcTilingData_->base.dOutputInner * 
                                                   ndhwcTilingData_->base.hOutputInner * 
                                                   ndhwcTilingData_->base.wOutputInner * cAligned * FLOAT32_SIZE;
        ndhwcTilingData_->base.argmaxBufferSize = ndhwcTilingData_->base.highAxisInner * 
                                                   ndhwcTilingData_->base.dOutputInner * 
                                                   ndhwcTilingData_->base.hOutputInner * 
                                                   ndhwcTilingData_->base.wOutputInner * indexBytes;
        
        int64_t forwardSize = ndhwcTilingData_->base.inputBufferSize * DOUBLE_BUFFER;
        int64_t backwardSize = ndhwcTilingData_->base.gradBufferSize * DOUBLE_BUFFER + 
                               ndhwcTilingData_->base.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        ndhwcTilingData_->base.totalBufferSize = ndhwcTilingData_->base.argmaxBufferSize + sharedSize;
        
        bool isPad = (inputData.dPad != 0 || inputData.hPad != 0 || inputData.wPad != 0 ||
                      inputData.dPadBack != 0 || inputData.hPadBack != 0 || inputData.wPadBack != 0);
        if (isPad) {
            ndhwcTilingData_->base.totalBufferSize += ndhwcTilingData_->base.inputBufferSize;
        }
    }
}

void MaxPool3DGradNDHWCSmallKernelTiling::SearchBestTiling()
{
    isCheckRange_ = 0;
    
    if (TrySplitN()) {
        return;
    }
    
    bool isPad = (inputData.dPad != 0 || inputData.hPad != 0 || inputData.wPad != 0 ||
                  inputData.dPadBack != 0 || inputData.hPadBack != 0 || inputData.wPadBack != 0);
    bool isOverlap = (ndhwcTilingData_->base.dProBatchSize != 1 || 
                      ndhwcTilingData_->base.hProBatchSize != 1 || 
                      ndhwcTilingData_->base.wProBatchSize != 1);
    
    if (!isPad && !isOverlap) {
        if (TrySplitAlignD()) {
            return;
        }
        if (TrySplitAlignH()) {
            return;
        }
        if (TrySplitAlignW()) {
            return;
        }
        if (TrySplitAlignC()) {
            return;
        }
    }
    
    isCheckRange_ = 1;
    SplitUnalignDHWC();
}

bool MaxPool3DGradNDHWCSmallKernelTiling::TrySplitN()
{
    ndhwcTilingData_->base.wOutputInner = inputData.wX;
    ndhwcTilingData_->base.hOutputInner = inputData.hX;
    ndhwcTilingData_->base.dOutputInner = inputData.dX;
    ndhwcTilingData_->cOutputInner = inputData.cX;
    ndhwcTilingData_->base.highAxisInner = Ops::Base::CeilDiv(inputData.nX, coreNum_);
    
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }
    
    ndhwcTilingData_->base.highAxisInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = inputData.nX;
        int64_t bestSplit = 1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            ndhwcTilingData_->base.highAxisInner = mid;
            
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        ndhwcTilingData_->base.highAxisInner = bestSplit;
        return true;
    }
    
    return false;
}

bool MaxPool3DGradNDHWCSmallKernelTiling::TrySplitAlignD()
{
    ndhwcTilingData_->base.highAxisInner = 1;
    ndhwcTilingData_->base.hOutputInner = inputData.hX;
    ndhwcTilingData_->base.wOutputInner = inputData.wX;
    ndhwcTilingData_->cOutputInner = inputData.cX;
    ndhwcTilingData_->base.dOutputInner = inputData.dStride;
    
    int64_t halfInput = inputData.dX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData.dStride);
        int64_t bestSplit = 1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            ndhwcTilingData_->base.dOutputInner = mid * inputData.dStride;
            
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        ndhwcTilingData_->base.dOutputInner = bestSplit * inputData.dStride;
        return true;
    }
    
    return false;
}

bool MaxPool3DGradNDHWCSmallKernelTiling::TrySplitAlignH()
{
    ndhwcTilingData_->base.highAxisInner = 1;
    ndhwcTilingData_->base.dOutputInner = inputData.dX;
    ndhwcTilingData_->base.wOutputInner = inputData.wX;
    ndhwcTilingData_->cOutputInner = inputData.cX;
    ndhwcTilingData_->base.hOutputInner = inputData.hStride;
    
    int64_t halfInput = inputData.hX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData.hStride);
        int64_t bestSplit = 1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            ndhwcTilingData_->base.hOutputInner = mid * inputData.hStride;
            
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        ndhwcTilingData_->base.hOutputInner = bestSplit * inputData.hStride;
        return true;
    }
    
    return false;
}

bool MaxPool3DGradNDHWCSmallKernelTiling::TrySplitAlignW()
{
    ndhwcTilingData_->base.highAxisInner = 1;
    ndhwcTilingData_->base.dOutputInner = inputData.dX;
    ndhwcTilingData_->base.hOutputInner = inputData.hX;
    ndhwcTilingData_->cOutputInner = inputData.cX;
    ndhwcTilingData_->base.wOutputInner = inputData.wStride;
    
    int64_t halfInput = inputData.wX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData.wStride);
        int64_t bestSplit = 1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            ndhwcTilingData_->base.wOutputInner = mid * inputData.wStride;
            
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        ndhwcTilingData_->base.wOutputInner = bestSplit * inputData.wStride;
        return true;
    }
    
    return false;
}

bool MaxPool3DGradNDHWCSmallKernelTiling::TrySplitAlignC()
{
    ndhwcTilingData_->base.highAxisInner = 1;
    ndhwcTilingData_->base.dOutputInner = inputData.dStride;
    ndhwcTilingData_->base.hOutputInner = inputData.hStride;
    ndhwcTilingData_->base.wOutputInner = inputData.wStride;
    
    int64_t inputBytes = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;
    int64_t indexBytes = INT32_SIZE;
    int64_t moveDataNumCacheLine = CACHE_LINE_SIZE / indexBytes;
    
    int64_t tmpCAligned = (inputData.cX < moveDataNumCacheLine) ? inputData.cX : moveDataNumCacheLine;
    ndhwcTilingData_->cOutputInner = tmpCAligned;
    
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(inputData.cX / 2, moveDataNumCacheLine);
        int64_t bestSplit = 1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            ndhwcTilingData_->cOutputInner = mid * moveDataNumCacheLine;
            
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        ndhwcTilingData_->cOutputInner = bestSplit * moveDataNumCacheLine;
        return true;
    }
    
    return false;
}

void MaxPool3DGradNDHWCSmallKernelTiling::SplitUnalignDHWC()
{
    ndhwcTilingData_->base.highAxisInner = 1;
    
    bool isPad = (inputData.dPad != 0 || inputData.hPad != 0 || inputData.wPad != 0 ||
                  inputData.dPadBack != 0 || inputData.hPadBack != 0 || inputData.wPadBack != 0);
    bool isOverlap = (ndhwcTilingData_->base.dProBatchSize != 1 || 
                      ndhwcTilingData_->base.hProBatchSize != 1 || 
                      ndhwcTilingData_->base.wProBatchSize != 1);
    
    if (!isPad && !isOverlap) {
        ndhwcTilingData_->base.hOutputInner = inputData.hStride;
        ndhwcTilingData_->base.wOutputInner = inputData.wStride;
        ndhwcTilingData_->base.dOutputInner = inputData.dStride;
        int64_t indexBytes = INT32_SIZE;
        int64_t moveDataNumCacheLine = CACHE_LINE_SIZE / indexBytes;
        ndhwcTilingData_->cOutputInner = std::min(inputData.cX, moveDataNumCacheLine);
    } else {
        ndhwcTilingData_->base.hOutputInner = inputData.hX;
        ndhwcTilingData_->base.wOutputInner = inputData.wX;
        ndhwcTilingData_->base.dOutputInner = inputData.dX;
        ndhwcTilingData_->cOutputInner = inputData.cX;
    }
    
    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    int64_t indexBytes = INT32_SIZE;
    int64_t proDataNumInOneBeatT2 = vRegSize / indexBytes;
    
    while (ndhwcTilingData_->base.hOutputInner != 1 || 
           ndhwcTilingData_->base.dOutputInner != 1 ||
           ndhwcTilingData_->base.wOutputInner > proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            if (ndhwcTilingData_->base.dOutputInner != 1) {
                ndhwcTilingData_->base.dOutputOuter++;
                ndhwcTilingData_->base.dOutputInner = Ops::Base::CeilDiv(inputData.dX, ndhwcTilingData_->base.dOutputOuter);
            } else if (ndhwcTilingData_->base.hOutputInner != 1) {
                ndhwcTilingData_->base.hOutputOuter++;
                ndhwcTilingData_->base.hOutputInner = Ops::Base::CeilDiv(inputData.hX, ndhwcTilingData_->base.hOutputOuter);
            } else {
                ndhwcTilingData_->base.wOutputOuter++;
                ndhwcTilingData_->base.wOutputInner = Ops::Base::CeilDiv(inputData.wX, ndhwcTilingData_->base.wOutputOuter);
            }
        } else {
            return;
        }
    }
    
    if (inputData.cX <= proDataNumInOneBeatT2) {
        ndhwcTilingData_->cOutputInner = inputData.cX;
        return;
    } else if (IsMeetUBSize()) {
        ndhwcTilingData_->cOutputInner = proDataNumInOneBeatT2;
        return;
    } else {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(inputData.cX / 2, proDataNumInOneBeatT2);
        int64_t bestSplit = 1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            ndhwcTilingData_->cOutputInner = mid * proDataNumInOneBeatT2;
            
            if (IsMeetUBSize()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        ndhwcTilingData_->cOutputInner = bestSplit * proDataNumInOneBeatT2;
    }
}

bool MaxPool3DGradNDHWCSmallKernelTiling::IsMeetUBSize()
{
    DoBufferCalculate();
    int64_t availableUb = ubSize_ - UB_RESERVED_SIZE;
    return ndhwcTilingData_->base.totalBufferSize <= availableUb;
}

bool MaxPool3DGradNDHWCSmallKernelTiling::IsMeetTargetCoreNum()
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData.wX, ndhwcTilingData_->base.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData.hX, ndhwcTilingData_->base.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(inputData.dX, ndhwcTilingData_->base.dOutputInner);
    int64_t tmpCOutputOuter = Ops::Base::CeilDiv(inputData.cX, ndhwcTilingData_->cOutputInner);
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(inputData.nX, ndhwcTilingData_->base.highAxisInner);
    
    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpCOutputOuter * tmpHighAxisOutputOuter >= coreNum_;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCSmallKernelTiling, 1);

} // namespace optiling
