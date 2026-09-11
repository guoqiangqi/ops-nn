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
// P0-39 M1 平面切分常量
constexpr int64_t P039_MIN_PDARGMAX = 8; // pooled-D 深度门：浅于 8 不切（halo 占比失控）
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t DOUBLE_BUFFER = 2;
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
    // ==================== P0-39 M1: pooled-D 平面切分 ====================
    // 归属规则：pooled o ∈ [tileStart, tileEnd) 归属唯一核（窗口可任意越界，
    // argmax 为全局 flat 值不变）；y-tile 改感受野口径（tile+halo），相邻核
    // 感受野交叠区由 kernel 侧原子块加合并。
    // 预算不变量（已证，无需 UB 回退循环）：切分后 output/grad/argmax 三个
    // buffer 均 <= 整平面口径（rfWorst<=dX, pDInner<=dGrad），而 IsCapable 已
    // 按整平面口径验过 UB —— 切分只会更省。
    {
        const auto& baseData = ndhwcBase->GetBaseData();
        const int64_t dArgmax = inputData.dGrad;
        const int64_t blocksBefore = inputData.nX * split.cOutputOuter;
        // 防护门：pooled-D 足够深(>=8)、有空闲核、且切完每 tile >= 2 个窗口
        // （1 窗/tile 时 halo 占比失控）。dArgmax<8 或核已铺满 → 不切，零行为变化。
        int64_t pTarget = 1;
        if (dArgmax >= P039_MIN_PDARGMAX && blocksBefore < coreNum_) {
            int64_t byCore = (coreNum_ + blocksBefore - 1) / blocksBefore; // 每份现有 block 可摊的核数
            int64_t byWindow = (dArgmax + 1) / 2;                          // 每 tile >= 2 窗
            pTarget = byCore < byWindow ? byCore : byWindow;
            pTarget = pTarget < dArgmax ? pTarget : dArgmax;
        }
        if (pTarget > 1) {
            split.pDInner = (dArgmax + pTarget - 1) / pTarget;
            split.pDOuter = (dArgmax + split.pDInner - 1) / split.pDInner;
            split.pDTail = dArgmax - (split.pDOuter - 1) * split.pDInner;
            split.isPlaneSplit = 1;
            // buffer 改感受野/pooled-tile 口径（nOutputInner=1）
            int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);
            // 最坏 RF = 满 tile（pDInner 窗）的输入 D 跨度，边界 tile 只会更小
            int64_t rfWorst = std::min(inputData.dX,
                                       (split.pDInner - 1) * inputData.dStride + inputData.dKernel);
            split.outputBufferSize = split.nOutputInner * rfWorst * inputData.hX * inputData.wX *
                                     cAligned * FLOAT32_SIZE;
            split.gradBufferSize = split.nOutputInner * split.pDInner * inputData.hGrad * inputData.wGrad *
                                   cAligned * baseData.inputBytes;
            split.argmaxBufferSize = split.nOutputInner * split.pDInner * inputData.hGrad * inputData.wGrad *
                                     split.cOutputInner * baseData.indexBytes;
            int64_t mergeFloats = cAligned > 64 ? cAligned : 64;
            int64_t forwardSize = split.inputBufferSize * DOUBLE_BUFFER + mergeFloats * FLOAT32_SIZE;
            int64_t backwardSize = split.gradBufferSize * DOUBLE_BUFFER +
                                   split.outputBufferSize * DOUBLE_BUFFER;
            split.totalBufferSize = split.argmaxBufferSize +
                                    (forwardSize > backwardSize ? forwardSize : backwardSize);
            OP_LOGI("MaxPool3DGrad",
                    "P039 split ON: dArgmax=%ld blocksBefore=%ld coreNum=%ld pTarget=%ld -> pDOuter=%ld "
                    "pDInner=%ld pDTail=%ld rfWorst=%ld outBuf=%ld gradBuf=%ld argmaxBuf=%ld totalBlocks=%ld",
                    dArgmax, blocksBefore, coreNum_, pTarget, split.pDOuter, split.pDInner, split.pDTail,
                    rfWorst, split.outputBufferSize, split.gradBufferSize, split.argmaxBufferSize,
                    inputData.nX * split.cOutputOuter * split.pDOuter);
        } else {
            OP_LOGI("MaxPool3DGrad", "P039 split OFF: dArgmax=%ld blocksBefore=%ld coreNum=%ld", dArgmax,
                    blocksBefore, coreNum_);
        }
    }
    // 整图驻留（A1）：整图双缓冲 + merge 装得下 availableUb 时覆写逐窗语义的 buffer
    // 尺寸（前向一次整图 DMA，省逐窗搬运与逐窗 barrier）；kernel 侧以
    // inputBufferSize == wholeTileBytes 等值判定驻留并叠加 N==1 安全门（P0-26）。
    // P0-39: 切分 tile 走逐窗前向（M2 再做 halo 驻留），驻留覆写仅在未切分时生效。
    if (split.isPlaneSplit == 0) {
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
    // P0-38: totalBlocks 含 C 轴 tile 数；P0-39: 含 pooled-D 平面 tile 数
    // （block 分解顺序 N → C → P(占 D 位) → H → W）
    int64_t totalBlocks = inputData.nX * split.cOutputOuter * split.pDOuter;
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

// P0-39 M1: b16 平面切分需要 fp32 workspace 做无损原子累加（halo 区多核贡献
// 在 fp32 域合并，尾遍 cast 写 y —— 参照 adaptive_max_pool3d_grad_normal 同款）
ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::GetWorkspaceSize()
{
    const auto& split = ndhwcBase->GetSplitData();
    size_t usrWorkspaceSize = 0;
    if (split.isPlaneSplit && inputData.inputDtype != ge::DT_FLOAT) {
        usrWorkspaceSize = static_cast<size_t>(inputData.nX * inputData.dX * inputData.hX * inputData.wX *
                                               inputData.cX * sizeof(float));
    }
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = usrWorkspaceSize + WS_SYS_SIZE;
    OP_LOGI("MaxPool3DGrad", "P039 workspace: split=%ld usr=%zu", split.isPlaneSplit, usrWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCBigKernelTiling, 1);

} // namespace optiling
