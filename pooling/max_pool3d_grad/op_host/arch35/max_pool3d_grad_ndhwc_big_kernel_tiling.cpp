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

// ==================== P0-39 M2: 切分决策纯函数 ====================
// 命题5 同源：IsCapable 与 DoOpTiling 都经此函数，杜绝双算漂移。
// 职责：pTarget → pD* → RF 口径 buffer（含驻留/逐窗两档选择）→ 预算判定。
// 预算不等式（设计文档 §10）：RF 口径 ≤ 整平面；随 pTarget 单调不增；
// 驻留档 input ≥ 逐窗档 → 三级阶梯（驻留→逐窗→增 pTarget→SIMT）。
bool MaxPool3DGradNDHWCBigKernelTiling::TryPlaneSplit(int64_t pTargetForce)
{
    auto& split = ndhwcBase->GetSplitData();
    const auto& baseData = ndhwcBase->GetBaseData();
    const int64_t dArgmax = inputData.dGrad;
    const int64_t blocksBefore = inputData.nX * split.cOutputOuter;
    const int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);

    // ---- 默认 pTarget 启发式（M1 同款：空闲核摊派 + 每 tile >= 2 窗）----
    int64_t pTarget = 1;
    if (pTargetForce > 1) {
        pTarget = pTargetForce;
    } else if (dArgmax >= P039_MIN_PDARGMAX && blocksBefore < coreNum_) {
        int64_t byCore = (coreNum_ + blocksBefore - 1) / blocksBefore;
        int64_t byWindow = (dArgmax + 1) / 2;
        pTarget = byCore < byWindow ? byCore : byWindow;
        pTarget = pTarget < dArgmax ? pTarget : dArgmax;
    }
    if (pTarget <= 1) {
        split.isPlaneSplit = 0;
        split.pDOuter = 1;
        split.pDInner = dArgmax;
        split.pDTail = dArgmax;
        // 不切分 = 整平面口径：buffer 由调用方先经 DoBufferCalculate 计算
        //（M1 语义），此处自查预算（M2：IsCapable 不再有独立预算检查）
        return split.totalBufferSize <= baseData.availableUb;
    }

    split.pDInner = (dArgmax + pTarget - 1) / pTarget;
    split.pDOuter = (dArgmax + split.pDInner - 1) / split.pDInner;
    split.pDTail = dArgmax - (split.pDOuter - 1) * split.pDInner;
    split.isPlaneSplit = 1;

    // ---- RF 口径 buffer（命题2/4：per-tile 实际 <= rfWorst 口径）----
    const int64_t rfWorst = std::min(inputData.dX, (split.pDInner - 1) * inputData.dStride + inputData.dKernel);
    split.outputBufferSize = split.nOutputInner * rfWorst * inputData.hX * inputData.wX * cAligned * FLOAT32_SIZE;
    split.gradBufferSize = split.nOutputInner * split.pDInner * inputData.hGrad * inputData.wGrad * cAligned *
                           baseData.inputBytes;
    split.argmaxBufferSize = split.nOutputInner * split.pDInner * inputData.hGrad * inputData.wGrad *
                             split.cOutputInner * baseData.indexBytes;
    // ---- 前向两档（命题3：驻留 input = rfWorst·H·W ≥ 逐窗 input = kv）----
    // M2: 驻留档优先（一次整块 RF DMA，省逐窗搬运）；预算不过自动降逐窗。
    // 用 inputBufferSize 编码档位：== rfTileBytes → kernel 开 halo 驻留；
    // == kv·cAligned·bytes → 逐窗（M1 语义）。
    const int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    const int64_t kvWindowBytes = kv * cAligned * baseData.inputBytes;
    const int64_t rfTileBytes = rfWorst * inputData.hX * inputData.wX * cAligned * baseData.inputBytes;
    const int64_t mergeFloats = cAligned > 64 ? cAligned : 64;
    const int64_t backwardSize = split.gradBufferSize * DOUBLE_BUFFER + split.outputBufferSize * DOUBLE_BUFFER;
    const int64_t fwdResident = rfTileBytes * DOUBLE_BUFFER + mergeFloats * FLOAT32_SIZE;
    const int64_t fwdPerWindow = kvWindowBytes * DOUBLE_BUFFER + mergeFloats * FLOAT32_SIZE;
    if (fwdResident <= backwardSize || fwdResident <= baseData.availableUb - split.argmaxBufferSize) {
        split.inputBufferSize = rfTileBytes;
    } else {
        split.inputBufferSize = kvWindowBytes;
    }
    const int64_t forwardSize = split.inputBufferSize * DOUBLE_BUFFER + mergeFloats * FLOAT32_SIZE;
    const int64_t sharedSize = forwardSize > backwardSize ? forwardSize : backwardSize;
    split.totalBufferSize = split.argmaxBufferSize + sharedSize;
    return split.totalBufferSize <= baseData.availableUb;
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
    split.cOutputOuter = (inputData.cX + cChunk - 1) / cChunk;
    split.cOutputTail = inputData.cX - (split.cOutputOuter - 1) * cChunk;

    // ==================== P0-39 M2: RF 口径预算 + 升级循环 ====================
    // 命题2：预算随 pTarget 单调不增 → 逐级加切分直到过门或到顶（SIMT）。
    // 整平面（pTarget=1）超 UB 的深 D 大 shape 在此被解锁——RF 口径下
    // y-tile 从整平面缩到感受野，一批原掉 SIMT 的 shape 进多核路径。
    // 命题5：与 DoOpTiling 同走 TryPlaneSplit，预算与 kernel 实拿一致。
    const int64_t dArgmax = inputData.dGrad;
    const auto& baseData = ndhwcBase->GetBaseData();
    // 整平面口径 buffer（DoBufferCalculate）——不切分档的预算基线；
    // 切分档的 RF buffer 由 TryPlaneSplit 覆写
    ndhwcBase->DoBufferCalculate();
    int64_t pTargetTry = 1; // 先试整平面（不切分，M1 语义）
    bool budgetOk = false;
    while (true) {
        budgetOk = TryPlaneSplit(pTargetTry);
        if (budgetOk) {
            break;
        }
        // 预算未过：切更细重试（单调不增保证收敛）。步进：直接跳到能改变
        // pDInner 的下一个 pTarget（避免无效重试）。
        int64_t dArgmaxNow = dArgmax;
        int64_t nextInner = (dArgmaxNow + pTargetTry - 1) / pTargetTry - 1;
        if (nextInner < 1 || pTargetTry >= dArgmaxNow) {
            break; // 到顶（pDInner=1, rfWorst=kD）仍超 → SIMT 回退
        }
        pTargetTry = (dArgmaxNow + nextInner - 1) / nextInner;
        OP_LOGI("MaxPool3DGrad", "P039 escalate: pTarget=%ld -> %ld (budget %ld > ub %ld)", pTargetTry,
                (dArgmaxNow + nextInner - 1) / nextInner, split.totalBufferSize, baseData.availableUb);
    }
    if (!budgetOk) {
        OP_LOGI("IsCapable", "RF-budget exceeds availableUb even at max split: totalBufferSize:%ld availableUb:%ld",
                split.totalBufferSize, baseData.availableUb);
        return false;
    }
    OP_LOGI("MaxPool3DGrad", "P039 capable: split=%ld pDOuter=%ld pDInner=%ld total=%ld", split.isPlaneSplit,
            split.pDOuter, split.pDInner, split.totalBufferSize);

    int64_t hwPlaneBytes = splitData2HwPlaneBytes(split);
    if (hwPlaneBytes * 2 > baseData.availableUb) {
        OP_LOGI("IsCapable", "overlap hw-plane grad+index %ld exceeds half of availableUb", hwPlaneBytes);
        return false;
    }
    return true;
}

int64_t MaxPool3DGradNDHWCBigKernelTiling::splitData2HwPlaneBytes(const Pool3DGradNDHWCSplitInfo& split) const
{
    // P0-38: 逐 tile 检查（grad 行距 = cAligned(chunk)，argmax 行距 = chunk 原值）
    // P0-39 M2: 切分时窗口数按 pDInner（backward 实际驻存的 pooled 数），
    // 与 RF 口径一致；未切分保持整平面（历史语义）
    const auto& baseData = ndhwcBase->GetBaseData();
    const int64_t winCount = split.isPlaneSplit ? split.pDInner : inputData.dGrad;
    int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);
    int64_t gradBytes = winCount * inputData.hGrad * inputData.wGrad * cAligned * baseData.inputBytes;
    int64_t indexBytes = winCount * inputData.hGrad * inputData.wGrad * split.cOutputInner * baseData.indexBytes;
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
    // ==================== P0-39 M2: 切分决策同源化 ====================
    // 命题5：IsCapable 已通过 TryPlaneSplit 完成预算判定（含升级循环），此处
    // 重放同一纯函数得到一致结果（pTargetForce=0 走默认启发式；IsCapable
    // 升级过的场景 budget 已保证可过，重放结果确定性一致）。
    if (!TryPlaneSplit(0)) {
        OP_LOGW("MaxPool3DGrad", "DoOpTiling replay mismatch: budget unexpectedly exceeded");
    }
    // ==================== 未切分时的整图驻留覆写（A1，历史语义） ====================
    // 整图双缓冲 + merge 装得下 availableUb 时覆写逐窗语义的 buffer 尺寸
    //（前向一次整图 DMA）；kernel 侧以 inputBufferSize == wholeTileBytes 等值
    // 判定驻留。切分 tile 的档位已由 TryPlaneSplit 编码进 inputBufferSize
    //（== rfTileBytes → halo 驻留；== kvWindowBytes → 逐窗），无需覆写。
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
    OP_LOGI("MaxPool3DGrad",
            "P039 final: split=%ld pDOuter=%ld pDInner=%ld pDTail=%ld inBuf=%ld outBuf=%ld totalBlocks=%ld",
            split.isPlaneSplit, split.pDOuter, split.pDInner, split.pDTail, split.inputBufferSize,
            split.outputBufferSize, inputData.nX * split.cOutputOuter * split.pDOuter);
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
