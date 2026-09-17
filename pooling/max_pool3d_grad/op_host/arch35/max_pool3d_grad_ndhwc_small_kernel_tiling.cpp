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

static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t KERNEL_OFFSET = 1;
static constexpr int64_t KSIZE_THRESHOLD = 4096;
static constexpr int64_t BIG_KERNEL_THRESHOLD = 128;
static constexpr int64_t MERGE_BUF_ALIGN = 32;
static constexpr int64_t BATCH_LIMIT = 256;
static constexpr int64_t MAX_INPUT_ELEMENTS = std::numeric_limits<uint16_t>::max();

void MaxPool3DGradNDHWCTilingImpl::DoBufferCalculate()
{
    int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner + inputData->dKernel - 1, inputData->dStride);
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride);
    
    int64_t cAligned = Ops::Base::CeilAlign(splitData.cOutputInner, baseData.maxDataNumInOneBlock);
    
    int64_t kernelVolume = inputData->dKernel * inputData->hKernel * inputData->wKernel;
    // 大 kernel 条件：kv>=128 且非大C（cX*dataSize <= vRegSize/2，与 kernel 侧 isBigC_ 精确互斥）
    bool useBigKernel = (inputData->cX * baseData.inputBytes <= baseData.vRegSize / 2 &&
                         kernelVolume >= BIG_KERNEL_THRESHOLD);
    
    if (useBigKernel) {
        splitData.inputBufferSize = kernelVolume * cAligned * baseData.inputBytes;
        splitData.gradBufferSize = splitData.nOutputInner * dInputInner * hInputInner *
                                   wInputInner * cAligned * baseData.inputBytes;
        splitData.outputBufferSize = splitData.nOutputInner * splitData.dOutputInner *
                                     splitData.hOutputInner * splitData.wOutputInner * cAligned * FLOAT32_SIZE;
        // argmax dense [n][d'][h'][w'][C]，d'/h'/w' 为重算数（NCDHW PStart/PEnd 区间），上界 dInputInner 等
        splitData.argmaxBufferSize = splitData.nOutputInner * splitData.cOutputInner * dInputInner *
                                     hInputInner * wInputInner * baseData.indexBytes;

        int64_t mergeBufSize = std::max(MERGE_BUF_ALIGN, cAligned * baseData.inputBytes);
        int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER + mergeBufSize;
        int64_t backwardSize = splitData.gradBufferSize * DOUBLE_BUFFER +
                               splitData.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        splitData.totalBufferSize = splitData.argmaxBufferSize + sharedSize;
    } else {
        // inputBufferSize：期望（unclamped）口径，上界 (N + (k-1)*dil*2)，覆盖重算数 N' 的 (N'-1)*s + effK
        // （镜像 NCDHW max_pool3d_grad_small_kernel_tiling.cpp 同款公式）
        int64_t dInExpect = splitData.dOutputInner +
                            (inputData->dKernel - KERNEL_OFFSET) * inputData->dDilation * DOUBLE_BUFFER;
        int64_t hInExpect = splitData.hOutputInner +
                            (inputData->hKernel - KERNEL_OFFSET) * inputData->hDilation * DOUBLE_BUFFER;
        int64_t wInExpect = splitData.wOutputInner +
                            (inputData->wKernel - KERNEL_OFFSET) * inputData->wDilation * DOUBLE_BUFFER;
        splitData.inputBufferSize = splitData.nOutputInner * dInExpect * hInExpect *
                                    wInExpect * cAligned * baseData.inputBytes;
        // grad 按重算区间加载：[n][d'][h'][w'][cAligned]
        splitData.gradBufferSize = splitData.nOutputInner * dInputInner * hInputInner *
                                   wInputInner * cAligned * baseData.inputBytes;
        splitData.outputBufferSize = splitData.nOutputInner * splitData.dOutputInner *
                                     splitData.hOutputInner * splitData.wOutputInner * cAligned * FLOAT32_SIZE;
        // argmax dense [n][d'][h'][w'][C]，重算数口径
        splitData.argmaxBufferSize = splitData.nOutputInner * splitData.cOutputInner * dInputInner *
                                     hInputInner * wInputInner * baseData.indexBytes;

        int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER;
        int64_t backwardSize = splitData.gradBufferSize * DOUBLE_BUFFER +
                               splitData.outputBufferSize * DOUBLE_BUFFER;
        int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        splitData.totalBufferSize = splitData.argmaxBufferSize + sharedSize;

        if (baseData.isPad) {
            splitData.totalBufferSize += splitData.inputBufferSize;
        }
    }
}

bool MaxPool3DGradNDHWCTilingImpl::IsMeetUBSize()
{
    DoBufferCalculate();
    if (baseData.inputBytes == FLOAT16_SIZE) {
        // fp16 gather 索引 uint16：input（正向 gather）与 grad（反向 scatter）均不得超 65535 元素
        return splitData.totalBufferSize <= baseData.availableUb &&
               splitData.inputBufferSize <= MAX_INPUT_ELEMENTS * baseData.inputBytes &&
               splitData.gradBufferSize <= MAX_INPUT_ELEMENTS * baseData.inputBytes;
    }
    return splitData.totalBufferSize <= baseData.availableUb;
}

void MaxPool3DGradNDHWCTilingImpl::SetTilingData(gert::TilingContext* context)
{
    Pool3DGradNDHWCTilingData* tilingData = context->GetTilingData<Pool3DGradNDHWCTilingData>();
    
    tilingData->base.dArgmax = inputData->dGrad;
    tilingData->base.hArgmax = inputData->hGrad;
    tilingData->base.wArgmax = inputData->wGrad;
    tilingData->base.dOutput = inputData->dX;
    tilingData->base.hOutput = inputData->hX;
    tilingData->base.wOutput = inputData->wX;
    tilingData->base.dKernel = inputData->dKernel;
    tilingData->base.hKernel = inputData->hKernel;
    tilingData->base.wKernel = inputData->wKernel;
    tilingData->base.dStride = inputData->dStride;
    tilingData->base.hStride = inputData->hStride;
    tilingData->base.wStride = inputData->wStride;
    tilingData->base.padD = inputData->dPad;
    tilingData->base.padH = inputData->hPad;
    tilingData->base.padW = inputData->wPad;
    tilingData->base.padDBack = inputData->dPadBack;
    tilingData->base.padHBack = inputData->hPadBack;
    tilingData->base.padWBack = inputData->wPadBack;
    tilingData->base.dilationD = inputData->dDilation;
    tilingData->base.dilationH = inputData->hDilation;
    tilingData->base.dilationW = inputData->wDilation;
    
    tilingData->base.highAxisInner = splitData.nOutputInner;
    tilingData->base.highAxisTail = splitData.nOutputTail;
    tilingData->base.highAxisOuter = splitData.nOutputOuter;
    tilingData->base.dOutputInner = splitData.dOutputInner;
    tilingData->base.dOutputTail = splitData.dOutputTail;
    tilingData->base.dOutputOuter = splitData.dOutputOuter;
    tilingData->base.hOutputInner = splitData.hOutputInner;
    tilingData->base.hOutputTail = splitData.hOutputTail;
    tilingData->base.hOutputOuter = splitData.hOutputOuter;
    tilingData->base.wOutputInner = splitData.wOutputInner;
    tilingData->base.wOutputTail = splitData.wOutputTail;
    tilingData->base.wOutputOuter = splitData.wOutputOuter;
    tilingData->base.normalCoreProcessNum = splitData.normalCoreProcessNum;
    tilingData->base.tailCoreProcessNum = splitData.tailCoreProcessNum;
    tilingData->base.usedCoreNum = splitData.usedCoreNum;
    tilingData->base.inputBufferSize = splitData.inputBufferSize;
    tilingData->base.outputBufferSize = splitData.outputBufferSize;
    tilingData->base.gradBufferSize = splitData.gradBufferSize;
    tilingData->base.argmaxBufferSize = splitData.argmaxBufferSize;
    tilingData->base.dProBatchSize = baseData.dProBatchSize;
    tilingData->base.hProBatchSize = baseData.hProBatchSize;
    tilingData->base.wProBatchSize = baseData.wProBatchSize;
    
    tilingData->cDim = inputData->cX;
    tilingData->cOutputInner = splitData.cOutputInner;
    tilingData->cOutputTail = splitData.cOutputTail;
    tilingData->cOutputOuter = splitData.cOutputOuter;
    tilingData->isBigKernel = splitData.isBigKernel;
    
    int64_t kernelVolume = inputData->dKernel * inputData->hKernel * inputData->wKernel;
    // 与 DoBufferCalculate 的 useBigKernel 条件保持一致（非大C 且 kv>=128）
    // 联调合一版: isBigKernel 由各 tiling 模板写入 splitData（大kernel=1/兜底=0）,
    // 此处仅拷贝 —— 不再按 kv/C 重算（C-tile 形状会被误判成 small）
}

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
    if (kv >= KSIZE_THRESHOLD) {
        OP_LOGI("IsCapable", "ksize too large: %ld", kv);
        return false;
    }
    
    ndhwcBase->InitializationVars(context_, ubSize_, coreNum_);
    
    int64_t batchSize = ndhwcBase->GetBaseData().dProBatchSize * 
                        ndhwcBase->GetBaseData().hProBatchSize * 
                        ndhwcBase->GetBaseData().wProBatchSize;
    if (batchSize >= BATCH_LIMIT) {
        OP_LOGI("IsCapable", "batch size too large: %ld", batchSize);
        return false;
    }
    
    auto& split = ndhwcBase->GetSplitData();
    split.nOutputInner = 1;
    split.dOutputInner = 1;
    split.hOutputInner = 1;
    split.wOutputInner = std::min(inputData.wX, ndhwcBase->GetBaseData().proDataNumInOneBeat);
    split.cOutputInner = std::min(inputData.cX, ndhwcBase->GetBaseData().proDataNumInOneBeat);
    
    ndhwcBase->DoBufferCalculate();
    return split.totalBufferSize <= ndhwcBase->GetBaseData().availableUb;
}

uint64_t MaxPool3DGradNDHWCSmallKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 1;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, static_cast<uint32_t>(isCheckRange_), useINT64Index);
}

ge::graphStatus MaxPool3DGradNDHWCSmallKernelTiling::DoOpTiling()
{
    ndhwcBase->DoOpTiling(context_);
    isCheckRange_ = ndhwcBase->GetSplitData().isCheckRange;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCSmallKernelTiling::PostTiling()
{
    return ndhwcBase->PostTiling(context_, GetTilingKey());
}

// 联调合一版: NDHWC 大 kernel 由独立的 BigKernelTiling(优先级1, input切分)处理,
// 本模板降为优先级2, 仅兜底小 kernel 路径(isBigKernel 强制 0, 防 big 分支以
// 本 tiling 的预算公式喂 BigKernel 类造成缓冲区语义错配)
REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCSmallKernelTiling, 2);

}
