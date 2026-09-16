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
    // P0-38: C 门不再在此判定 —— cX 超出 vReg 时由 big-kernel tiling 做 C 轴 tile
    // (cOutputInner = chunk)，本分支只看 kv；argmax 布局为 [windows][cChunk]，
    // 故 argmaxBufferSize 按 cOutputInner 计（原 cX 仅在 cOutputOuter==1 时等值）。
    bool useBigKernel = (kernelVolume >= BIG_KERNEL_THRESHOLD);

    if (useBigKernel) {
        splitData.inputBufferSize = kernelVolume * cAligned * baseData.inputBytes;
        splitData.gradBufferSize = splitData.nOutputInner * inputData->dGrad * inputData->hGrad * inputData->wGrad *
                                   cAligned * baseData.inputBytes;
        splitData.outputBufferSize = splitData.nOutputInner * splitData.dOutputInner * splitData.hOutputInner *
                                     splitData.wOutputInner * cAligned * FLOAT32_SIZE;
        splitData.argmaxBufferSize = splitData.nOutputInner * inputData->dGrad * inputData->hGrad * inputData->wGrad *
                                     splitData.cOutputInner * baseData.indexBytes;

        int64_t mergeFloats = cAligned > 64 ? cAligned : 64;
        // 记账 = 实绑（00072 后不变式）：前向 inputQue 深度 2（逐窗流式
        // MTE∥VEC 真重叠，pool_3d_big_kernel_ndhwc BN=2 库形态）；反向 grad/
        // output 队列深度 1（backward 循环严格串行，深度 2 为死保留——
        // adaptive_avg_pool3d_grad_ncdhw_small_kernel TQue<...,1> 同款）。
        int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER + mergeFloats * FLOAT32_SIZE;
        int64_t backwardSize = splitData.gradBufferSize + splitData.outputBufferSize;
        int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        splitData.totalBufferSize = splitData.argmaxBufferSize + sharedSize;
    } else {
        splitData.inputBufferSize = splitData.nOutputInner * dInputInner * hInputInner * wInputInner * cAligned *
                                    baseData.inputBytes;
        splitData.gradBufferSize = splitData.nOutputInner * dInputInner * hInputInner * wInputInner * cAligned *
                                   baseData.inputBytes;
        splitData.outputBufferSize = splitData.nOutputInner * splitData.dOutputInner * splitData.hOutputInner *
                                     splitData.wOutputInner * cAligned * FLOAT32_SIZE;
        splitData.argmaxBufferSize = splitData.nOutputInner * splitData.dOutputInner * splitData.hOutputInner *
                                     splitData.wOutputInner * baseData.indexBytes;

        int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER;
        int64_t backwardSize = splitData.gradBufferSize * DOUBLE_BUFFER + splitData.outputBufferSize * DOUBLE_BUFFER;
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
        return splitData.totalBufferSize <= baseData.availableUb &&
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
    // P0-39 M1: pooled-D 平面切分字段透传；M3: H/W 轴
    tilingData->isPlaneSplit = splitData.isPlaneSplit;
    tilingData->pDOuter = splitData.pDOuter;
    tilingData->pDInner = splitData.pDInner;
    tilingData->pDTail = splitData.pDTail;
    tilingData->pHOuter = splitData.pHOuter;
    tilingData->pHInner = splitData.pHInner;
    tilingData->pHTail = splitData.pHTail;
    tilingData->pWOuter = splitData.pWOuter;
    tilingData->pWInner = splitData.pWInner;
    tilingData->pWTail = splitData.pWTail;

    int64_t kernelVolume = inputData->dKernel * inputData->hKernel * inputData->wKernel;
    // P0-38: C 任意值可走 big kernel（cX > vReg/bytes 时 tiling 按 C 轴 tile），只看 kv
    isBigKernel = (kernelVolume >= BIG_KERNEL_THRESHOLD) ? 1 : 0;
    tilingData->isBigKernel = isBigKernel;
}

bool MaxPool3DGradNDHWCSmallKernelTiling::IsCapable()
{
    OP_LOGI("IsCapable", "NDHWC small-kernel tiling is out of scope: the unified big-kernel class has no small "
                         "gather path; fall back to SIMT");
    return false;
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
    ndhwcBase->DoOpTiling(context_);
    isCheckRange_ = ndhwcBase->GetSplitData().isCheckRange;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCSmallKernelTiling::PostTiling()
{
    return ndhwcBase->PostTiling(context_, GetTilingKey());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCSmallKernelTiling, 2);

} // namespace optiling
