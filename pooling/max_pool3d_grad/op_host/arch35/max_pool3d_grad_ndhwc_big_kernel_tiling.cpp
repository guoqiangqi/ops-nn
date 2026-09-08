/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel_tiling.cpp
 * \brief NDHWC big-kernel tiling template for MaxPool3DGrad (SE design phase-1: overlap-only).
 *
 * Capability gate (SE spec 2.4.4 preconditions):
 *   - NDHWC format, dilation == 1, total elements <= INT32;
 *   - small C (cX <= vRegSize / 2) and large kernel (kv >= 128);
 *   - overlap scenario only (phase-1): the whole HW plane stays per core so the
 *     argmax covers a full NC plane resident in UB for the backward gather;
 *   - kernel tile fits the input buffer (UB does not split a window);
 *   - grad + index of one HW plane < available UB / 2 (double-buffered stages).
 */

#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_grad_ndhwc_big_kernel_tiling.h"

namespace optiling {
namespace {
constexpr int64_t BIG_KERNEL_THRESHOLD = 128;
constexpr int64_t KSIZE_THRESHOLD = 4096;
constexpr int64_t MAX_INT32 = 2147483647;
} // namespace

uint64_t MaxPool3DGradNDHWCBigKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 1;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, ndhwcBase->GetSplitData().isCheckRange, useINT64Index);
}

bool MaxPool3DGradNDHWCBigKernelTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NDHWC) {
        OP_LOGW("IsCapable", "inputFormat invalid, expected NDHWC");
        return false;
    }

    if (inputData.dDilation != 1 || inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "dilation not supported: d=%ld, h=%ld, w=%ld", inputData.dDilation, inputData.hDilation,
                inputData.wDilation);
        return false;
    }

    int64_t inputDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    if (inputDataCount > MAX_INT32) {
        OP_LOGI("IsCapable", "inputDataCount:%ld exceeds int32, fast div not supported", inputDataCount);
        return false;
    }

    ndhwcBase->InitializationVars(context_, ubSize_, coreNum_);

    int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    std::printf("[DBG] shape: cX=%ld vReg=%ld kv=%ld\n", inputData.cX, ndhwcBase->GetBaseData().vRegSize, kv);
    std::fflush(stdout);
    bool bigKernelShape = inputData.cX <= ndhwcBase->GetBaseData().vRegSize / 2 && kv >= BIG_KERNEL_THRESHOLD;
    if (!bigKernelShape) {
        OP_LOGI("IsCapable", "not a big-kernel shape: cX=%ld, kv=%ld", inputData.cX, kv);
        return false;
    }
    if (kv >= KSIZE_THRESHOLD) {
        OP_LOGI("IsCapable", "ksize too large: %ld", kv);
        return false;
    }

    if (!ndhwcBase->GetBaseData().isOverlap) {
        OP_LOGI("IsCapable", "big-kernel non-overlap path not implemented yet (SE phase-1 is overlap-only)");
        return false;
    }

    auto& split = ndhwcBase->GetSplitData();
    split.nOutputInner = 1;
    split.dOutputInner = inputData.dX;
    split.hOutputInner = inputData.hX;
    split.wOutputInner = inputData.wX;
    split.cOutputInner = inputData.cX;

    ndhwcBase->DoBufferCalculate();
    if (split.totalBufferSize > ndhwcBase->GetBaseData().availableUb) {
        OP_LOGI("IsCapable", "totalBufferSize:%ld exceeds availableUb:%ld", split.totalBufferSize,
                ndhwcBase->GetBaseData().availableUb);
        return false;
    }
    int64_t hwPlaneBytes = splitData2HwPlaneBytes(split);
    if (hwPlaneBytes * 2 > ndhwcBase->GetBaseData().availableUb) {
        OP_LOGI("IsCapable", "overlap hw-plane grad+index %ld exceeds half of availableUb", hwPlaneBytes);
        return false;
    }
    return true;
}

int64_t MaxPool3DGradNDHWCBigKernelTiling::splitData2HwPlaneBytes(const Pool3DGradNDHWCSplitInfo& split) const
{
    int64_t gradBytes = inputData.dGrad * inputData.hGrad * inputData.wGrad * inputData.cX *
                        ndhwcBase->GetBaseData().inputBytes;
    int64_t indexBytes = inputData.dGrad * inputData.hGrad * inputData.wGrad * inputData.cX *
                         ndhwcBase->GetBaseData().indexBytes;
    return gradBytes + indexBytes;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::DoOpTiling()
{
    auto& split = ndhwcBase->GetSplitData();
    split.nOutputInner = 1;
    split.dOutputInner = inputData.dX;
    split.hOutputInner = inputData.hX;
    split.wOutputInner = inputData.wX;
    split.cOutputInner = inputData.cX;
    split.dOutputOuter = 1;
    split.hOutputOuter = 1;
    split.wOutputOuter = 1;
    split.cOutputOuter = 1;
    split.dOutputTail = inputData.dX;
    split.hOutputTail = inputData.hX;
    split.wOutputTail = inputData.wX;
    split.cOutputTail = inputData.cX;
    split.nOutputInner = 1;
    split.nOutputTail = 1;
    split.nOutputOuter = inputData.nX;
    split.isCheckRange = 0;
    ndhwcBase->DoBufferCalculate();
    // [DBG-BISECT] P0-25 定位实验：临时关闭整图驻留，全部走重构后的逐窗路径。
    // _1 过 → bug 在 ForwardWholeTile 管线；仍挂 → bug 在共享重构（调用点 DeQue/池账目）。
    constexpr bool ENABLE_WHOLE_TILE_RESIDENT = false;
    // A1 整图驻留：整图双缓冲 + merge 缓冲装得下才启用，覆写逐窗语义的 buffer 尺寸；
    // 否则保持 DoBufferCalculate 的逐窗双缓冲结果（大输入 shape 不受影响）。
    // kernel 侧以 inputBufferSize == wholeTileBytes 等值判定驻留（无歧义：若
    // windowBytes == wholeTileBytes 且逐窗方案可行，则整图方案必然可行、已被本分支选中）。
    {
        constexpr int64_t BIG_DOUBLE_BUFFER = 2;
        constexpr int64_t BIG_FLOAT32_SIZE = 4;
        constexpr int64_t BIG_MERGE_MIN_FLOATS = 64;
        const auto& baseData = ndhwcBase->GetBaseData();
        int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);
        int64_t wholeTileBytes = split.dOutputInner * split.hOutputInner * split.wOutputInner * cAligned *
                                 baseData.inputBytes;
        int64_t mergeFloats = cAligned > BIG_MERGE_MIN_FLOATS ? cAligned : BIG_MERGE_MIN_FLOATS;
        int64_t backwardSize = split.gradBufferSize * BIG_DOUBLE_BUFFER + split.outputBufferSize * BIG_DOUBLE_BUFFER;
        // P0-25: 驻留路径同样双缓冲（单缓冲跨 n 复用有 MTE/VEC 赛跑，实测 N>1 每 n 换位错误）
        int64_t wholeForwardSize = wholeTileBytes * BIG_DOUBLE_BUFFER + mergeFloats * BIG_FLOAT32_SIZE;
        int64_t wholeTotalSize = split.argmaxBufferSize +
                                 (wholeForwardSize > backwardSize ? wholeForwardSize : backwardSize);
        if (ENABLE_WHOLE_TILE_RESIDENT && wholeTotalSize <= baseData.availableUb) {
            split.inputBufferSize = wholeTileBytes;
            split.totalBufferSize = wholeTotalSize;
        }
        std::printf("[DBG] big whole-tile: wholeBytes=%ld resident=%ld total=%ld ub=%ld\n", wholeTileBytes,
                    (wholeTotalSize <= baseData.availableUb) ? 1 : 0, split.totalBufferSize, baseData.availableUb);
        std::fflush(stdout);
    }
    int64_t totalBlocks = inputData.nX;
    split.normalCoreProcessNum = (totalBlocks + coreNum_ - 1) / coreNum_;
    split.usedCoreNum = (totalBlocks + split.normalCoreProcessNum - 1) / split.normalCoreProcessNum;
    split.tailCoreProcessNum = totalBlocks - split.normalCoreProcessNum * (split.usedCoreNum - 1);
    ndhwcBase->SetTilingData(context_);
    std::printf("[DBG] big DoOpTiling done: dInner=%ld hInner=%ld wInner=%ld\n", split.dOutputInner, split.hOutputInner,
                split.wOutputInner);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::PostTiling()
{
    return ndhwcBase->PostTiling(context_, GetTilingKey());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCBigKernelTiling, 1);

} // namespace optiling
