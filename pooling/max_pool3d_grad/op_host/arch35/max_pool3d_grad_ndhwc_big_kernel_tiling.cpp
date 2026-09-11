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
 *   - large kernel (kv >= 128); C unconstrained: cX <= vReg/bytes runs as a single
 *     tile (design branch ①), cX beyond that splits into C-axis tiles of
 *     cOutputInner = vReg/bytes + tail (P0-38) — tile register paths identical;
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
    // P0-37: C 门放开到 vReg 元素数（fp16/bf16 = 256B/2B = 128，fp32 = 256B/4B = 64），
    // 覆盖设计书分支①"c 大在 c 上做并发"。原 vRegSize/2 只是 fp16 的元素数换算（半宽），
    // 正确边界 = vRegSize / dtypeSize。前向 c0 按 vlIdx(64) 分块（P0-27），反向 cBase
    // 按 BATCH_LANE_CAP(64) 分块（P0-24）。
    // P0-38: cX 超出 cLimit 时不再拒绝 —— 按 C 轴 tile（cOutputInner = cLimit, cOutputOuter =
    // ceil(cX/cLimit)），argmax/grad/y 逐通道独立，tile 间零交互；tile 内寄存器路径与
    // 单 tile C<=cLimit 完全一致（c0/cBase 分块已就绪）。
    const int64_t cLimit = static_cast<int64_t>(ndhwcBase->GetBaseData().vRegSize / ndhwcBase->GetBaseData().inputBytes);
    const int64_t cChunk = inputData.cX < cLimit ? inputData.cX : cLimit;
    bool bigKernelShape = kv >= BIG_KERNEL_THRESHOLD;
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
    split.cOutputInner = cChunk;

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
    // P0-38: 逐 tile 检查（grad 行距 = cAligned(chunk)，argmax 行距 = chunk 原值）
    const auto& baseData = ndhwcBase->GetBaseData();
    int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);
    int64_t gradBytes = inputData.dGrad * inputData.hGrad * inputData.wGrad * cAligned *
                        baseData.inputBytes;
    int64_t indexBytes = inputData.dGrad * inputData.hGrad * inputData.wGrad * split.cOutputInner *
                         baseData.indexBytes;
    return gradBytes + indexBytes;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::DoOpTiling()
{
    auto& split = ndhwcBase->GetSplitData();
    split.nOutputInner = 1;
    split.dOutputInner = inputData.dX;
    split.hOutputInner = inputData.hX;
    split.wOutputInner = inputData.wX;
    // P0-38: C 轴 tile —— chunk = min(cX, vReg 元素数)；cX <= cLimit 时 cOutputOuter==1，
    // 与历史行为逐字节一致（含 P0-37 待验 case 11/27/28/40/41 的单 tile 配置）
    const int64_t cLimit = static_cast<int64_t>(ndhwcBase->GetBaseData().vRegSize / ndhwcBase->GetBaseData().inputBytes);
    const int64_t cChunk = inputData.cX < cLimit ? inputData.cX : cLimit;
    split.cOutputInner = cChunk;
    split.dOutputOuter = 1;
    split.hOutputOuter = 1;
    split.wOutputOuter = 1;
    split.cOutputOuter = (inputData.cX + cChunk - 1) / cChunk;
    split.dOutputTail = inputData.dX;
    split.hOutputTail = inputData.hX;
    split.wOutputTail = inputData.wX;
    split.cOutputTail = inputData.cX - (split.cOutputOuter - 1) * cChunk;
    split.nOutputInner = 1;
    split.nOutputTail = 1;
    split.nOutputOuter = inputData.nX;
    split.isCheckRange = 0;
    ndhwcBase->DoBufferCalculate();
    // 整图驻留（A1）：整图双缓冲 + merge 装得下 availableUb 时覆写逐窗语义的 buffer
    // 尺寸（前向一次整图 DMA，省逐窗搬运与逐窗 barrier）；kernel 侧以
    // inputBufferSize == wholeTileBytes 等值判定驻留并叠加 N==1 安全门（P0-26）。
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
        int64_t wholeForwardSize = wholeTileBytes * BIG_DOUBLE_BUFFER + mergeFloats * BIG_FLOAT32_SIZE;
        int64_t wholeTotalSize = split.argmaxBufferSize +
                                 (wholeForwardSize > backwardSize ? wholeForwardSize : backwardSize);
        if (wholeTotalSize <= baseData.availableUb) {
            split.inputBufferSize = wholeTileBytes;
            split.totalBufferSize = wholeTotalSize;
        }
    }
    // P0-38: totalBlocks 含 C 轴 tile 数（N → C → D → H → W 五级分解已就绪）
    int64_t totalBlocks = inputData.nX * split.cOutputOuter;
    split.normalCoreProcessNum = (totalBlocks + coreNum_ - 1) / coreNum_;
    split.usedCoreNum = (totalBlocks + split.normalCoreProcessNum - 1) / split.normalCoreProcessNum;
    split.tailCoreProcessNum = totalBlocks - split.normalCoreProcessNum * (split.usedCoreNum - 1);
    ndhwcBase->SetTilingData(context_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::PostTiling()
{
    return ndhwcBase->PostTiling(context_, GetTilingKey());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCBigKernelTiling, 1);

} // namespace optiling
