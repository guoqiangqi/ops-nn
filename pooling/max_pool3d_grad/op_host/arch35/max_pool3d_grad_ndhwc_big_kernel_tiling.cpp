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
// 预算封顶（平台契约防御）：Ascend950 soc ini VectorCoreSpec ub_size=253952
// （34 个 Ascend950 变体同值）。ST 运行时 GetCoreMemSize(UB) 过报 ≥274176，
// 若直接信任会把 (252928, 273152] 区间的预算放行到真机（aivec(263,82) 0x4
// "MTE2 to write UB out of bounds"，P039 capable 日志 ubRaw 字段已取证，转
// 平台问题单）。库内全族算子确实直接信任 GetCoreMemSize（pool_3d_ndhwc:86
// 等），本 clamp 是平台 bug 下的防御性偏差：取 min 保证不超架构真值，运行时
// 值更小（诚实平台/UT 196608）时原样生效。
constexpr int64_t TRUSTED_UB_SIZE = 253952;
// 前向 inputQue 深度 2：逐窗流式循环（barrier 已删）MTE(窗N+1)∥VEC(窗N)
// 真重叠 —— 库形态同 pool_3d_big_kernel_ndhwc in/out 队列 BUFFER_NUM=2、
// avg_pool:28 / max_pool_v3:22 全族同款。
constexpr int64_t FORWARD_BUFFER_NUM = 2;
} // namespace

uint64_t MaxPool3DGradNDHWCBigKernelTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 1;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, ndhwcBase->GetSplitData().isCheckRange, useINT64Index);
}

// ==================== P0-39 M3: 三轴贪心切分决策纯函数 ====================
// 命题5 同源：IsCapable 与 DoOpTiling 都经此函数。totalTarget>0 时跳过默认
// 启发式用给定总切分数（升级循环用）。贪心分配（pool_3d SearchBestTiling
// 同款思路）：按 pooled 维降序逐轴分配 needed，每轴上限 = min(维长, 2窗约束)。
// 预算口径（M2 命题推广）：三轴 RF worst 各自 (pInner-1)*s+k clip 维长；
// output = rfD*rfH*rfW*cAligned*4；grad/argmax 按 pInner 三轴乘积。
bool MaxPool3DGradNDHWCBigKernelTiling::TryPlaneSplit(int64_t totalTarget)
{
    auto& split = ndhwcBase->GetSplitData();
    const auto& baseData = ndhwcBase->GetBaseData();
    const int64_t dArgmax = inputData.dGrad;
    const int64_t hArgmax = inputData.hGrad;
    const int64_t wArgmax = inputData.wGrad;
    const int64_t blocksBefore = inputData.nX * split.cOutputOuter;
    const int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);

    // ---- 三轴上限（每轴 >=2 窗，M1 约束推广；<2 窗的轴不参与）----
    const int64_t capD = (dArgmax + 1) / 2 >= 1 ? (dArgmax + 1) / 2 : 1;
    const int64_t capH = (hArgmax + 1) / 2 >= 1 ? (hArgmax + 1) / 2 : 1;
    const int64_t capW = (wArgmax + 1) / 2 >= 1 ? (wArgmax + 1) / 2 : 1;
    const bool canD = dArgmax >= P039_MIN_PDARGMAX;
    const bool canH = hArgmax >= P039_MIN_PDARGMAX;
    const bool canW = wArgmax >= P039_MIN_PDARGMAX;

    // ---- 默认总目标：铺满空闲核 ----
    int64_t targetTotal = 1;
    if (totalTarget > 1) {
        targetTotal = totalTarget;
    } else if ((canD || canH || canW) && blocksBefore < coreNum_) {
        targetTotal = (coreNum_ + blocksBefore - 1) / blocksBefore;
    }

    // ---- 共享池字节上限（vReg 保留 + FloorAlign，pool_3d_ndhwc:86
    // `ub/dtype/BN - vRegSize` + :104/:117 FloorAlign 同款 slack 形态）----
    // 预算 = kernel 实绑（argmax TBuf 池外独立 + helpBuf 1024 池外独立）：
    // 真机峰值 = argmax + 1024 + pool ≤ poolCap + 1024 ≤ TRUSTED_UB，恒不越界。
    const int64_t poolCap =
        Ops::Base::FloorAlign(baseData.availableUb - baseData.vRegSize, baseData.vRegSize);

    if (targetTotal <= 1 || (!canD && !canH && !canW)) {
        split.isPlaneSplit = 0;
        split.pDOuter = 1;
        split.pDInner = dArgmax;
        split.pDTail = dArgmax;
        split.pHOuter = 1; split.pHInner = hArgmax; split.pHTail = hArgmax;
        split.pWOuter = 1; split.pWInner = wArgmax; split.pWTail = wArgmax;
        // 不切分 = 整平面口径：buffer 由调用方先经 DoBufferCalculate 计算，
        // 此处自查预算（M2：IsCapable 不再有独立预算检查）
        return split.totalBufferSize <= poolCap;
    }

    // ---- 贪心分配（pooled 维降序；宽 D case 全给 D，M2 行为保真）----
    struct AxisCap {
        int64_t pooled;
        int64_t cap;
    };
    AxisCap axes[3] = {{canD ? dArgmax : 0, canD ? capD : 1}, {canH ? hArgmax : 0, canH ? capH : 1},
                       {canW ? wArgmax : 0, canW ? capW : 1}};
    // 简单排序：降序（轴数=3，手工三交换）
    for (int i = 0; i < 2; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (axes[j].pooled > axes[i].pooled) {
                AxisCap tmp = axes[i];
                axes[i] = axes[j];
                axes[j] = tmp;
            }
        }
    }
    int64_t take[3] = {1, 1, 1};
    int64_t needed = targetTotal;
    for (int i = 0; i < 3; ++i) {
        if (needed <= 1) {
            break;
        }
        take[i] = axes[i].cap < needed ? axes[i].cap : needed;
        needed = (needed + take[i] - 1) / take[i];
    }
    // take[] 按 axes 排序序对应轴；映射回 D/H/W
    int64_t tD = 1, tH = 1, tW = 1;
    const int64_t dims[3] = {dArgmax, hArgmax, wArgmax};
    const int64_t caps[3] = {canD ? capD : 1, canH ? capH : 1, canW ? capW : 1};
    bool used[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) {
        int64_t best = -1;
        for (int a = 0; a < 3; ++a) {
            if (used[a]) {
                continue;
            }
            if (best < 0 || dims[a] > dims[best] || (dims[a] == dims[best] && a < best)) {
                best = a;
            }
        }
        used[best] = true;
        int64_t t = take[i];
        t = t < caps[best] ? t : caps[best];
        if (best == 0) {
            tD = t;
        } else if (best == 1) {
            tH = t;
        } else {
            tW = t;
        }
    }

    split.pDInner = (dArgmax + tD - 1) / tD;
    split.pDOuter = (dArgmax + split.pDInner - 1) / split.pDInner;
    split.pDTail = dArgmax - (split.pDOuter - 1) * split.pDInner;
    split.pHInner = (hArgmax + tH - 1) / tH;
    split.pHOuter = (hArgmax + split.pHInner - 1) / split.pHInner;
    split.pHTail = hArgmax - (split.pHOuter - 1) * split.pHInner;
    split.pWInner = (wArgmax + tW - 1) / tW;
    split.pWOuter = (wArgmax + split.pWInner - 1) / split.pWInner;
    split.pWTail = wArgmax - (split.pWOuter - 1) * split.pWInner;
    split.isPlaneSplit = 1;

    // ---- 三轴 RF 口径 buffer ----
    const int64_t rfD = std::min(inputData.dX, (split.pDInner - 1) * inputData.dStride + inputData.dKernel);
    const int64_t rfH = std::min(inputData.hX, (split.pHInner - 1) * inputData.hStride + inputData.hKernel);
    const int64_t rfW = std::min(inputData.wX, (split.pWInner - 1) * inputData.wStride + inputData.wKernel);
    split.outputBufferSize = split.nOutputInner * rfD * rfH * rfW * cAligned * FLOAT32_SIZE;
    split.gradBufferSize = split.nOutputInner * split.pDInner * split.pHInner * split.pWInner * cAligned *
                           baseData.inputBytes;
    split.argmaxBufferSize = split.nOutputInner * split.pDInner * split.pHInner * split.pWInner *
                             split.cOutputInner * baseData.indexBytes;
    // ---- 前向两档（驻留优先，inputBufferSize 编码档位）----
    const int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    const int64_t kvWindowBytes = kv * cAligned * baseData.inputBytes;
    const int64_t rfTileBytes = rfD * rfH * rfW * cAligned * baseData.inputBytes;
    const int64_t mergeFloats = cAligned > 64 ? cAligned : 64;
    // 记账 = 实绑（00072 后不变式）：
    // - 反向 grad/output 队列深度 1 —— backward 循环严格串行（Alloc→散射→EnQue→
    //   DeQue→CopyOut→Free 同迭代完成，CopyOut 尾 PIPE_ALL 排空跨块复用），
    //   深度 2 第二缓冲为死保留（00072: y-tile 第二缓冲 134KB 致越界 VEC_ERROR）。
    //   arch35 同款：adaptive_avg_pool3d_grad_ncdhw_small_kernel TQue<...,1>×3。
    const int64_t backwardSize = split.gradBufferSize + split.outputBufferSize;
    // - 前向 inputQue 深度 2 —— 逐窗流式循环（barrier 已删）MTE(窗N+1)∥VEC(窗N)
    //   真重叠，pool_3d_big_kernel_ndhwc in/out 队列 BN=2 库形态。
    const int64_t fwdResident = rfTileBytes * FORWARD_BUFFER_NUM + mergeFloats * FLOAT32_SIZE;
    if (fwdResident <= backwardSize || fwdResident <= poolCap - split.argmaxBufferSize) {
        split.inputBufferSize = rfTileBytes;
    } else {
        split.inputBufferSize = kvWindowBytes;
    }
    const int64_t forwardSize = split.inputBufferSize * FORWARD_BUFFER_NUM + mergeFloats * FLOAT32_SIZE;
    const int64_t sharedSize = forwardSize > backwardSize ? forwardSize : backwardSize;
    // 共享池两阶段取 max（forward/backward 分时复用同一池，kernel
    // InitBufPool alias），argmax/helpBuf 池外独立 —— totalBuffer 即 kernel 真实
    // UB 占用（不含 availableUb 已扣的 1024 helpBuf）。
    split.totalBufferSize = split.argmaxBufferSize + sharedSize;
    return split.totalBufferSize <= poolCap;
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

    // 平台契约防御：预算按 min(运行时值, soc ini 架构值) 记账（TRUSTED_UB_SIZE
    // 注释）。ST 运行时 GetCoreMemSize 过报，直接信任会放行 (252928,273152] 区间
    // 预算 → 真机 VEC_ERROR（00072 家族复现路径）。
    const int64_t ubTrusted = ubSize_ < TRUSTED_UB_SIZE ? ubSize_ : TRUSTED_UB_SIZE;
    ndhwcBase->InitializationVars(context_, ubTrusted, coreNum_);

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

    // ==================== P0-39 M3: 三轴 RF 预算 + 总量升级循环 ====================
    // 命题2 推广：三轴预算随总切分数单调不增 → 总量逐级 +1 直到过门或到顶。
    // 整平面超 UB 的 shape（任意轴向深）在此被解锁。命题5：与 DoOpTiling
    // 同走 TryPlaneSplit。到顶 = 三轴各自 pInner=1（RF=kernel 尺寸）仍超 → SIMT。
    const int64_t pooledTotal = inputData.dGrad * inputData.hGrad * inputData.wGrad;
    const auto& baseData = ndhwcBase->GetBaseData();
    // 整平面口径 buffer（DoBufferCalculate）——不切分档的预算基线；
    // 切分档的 RF buffer 由 TryPlaneSplit 覆写
    ndhwcBase->DoBufferCalculate();
    // totalTry=1 = 默认启发式（铺满空闲核的贪心切分；预算过即用）；
    // 失败才逐级 +totalTry 升级（更细切分）。整平面档仅当贪心本就不切
    //（三轴全 <8 或核已满）时经 TryPlaneSplit 的 unsplit 分支自查预算。
    int64_t totalTry = 1;
    bool budgetOk = false;
    while (true) {
        budgetOk = TryPlaneSplit(totalTry);
        if (budgetOk) {
            break;
        }
        if (totalTry >= pooledTotal) {
            break; // 到顶（三轴 pInner=1，RF=kD×kH×kW）仍超 → SIMT 回退
        }
        ++totalTry; // 总量步进（贪心内部自动把增量分给最划算的轴）
        OP_LOGI("MaxPool3DGrad", "P039 escalate: totalTarget=%ld (budget %ld > ub %ld)", totalTry,
                split.totalBufferSize, baseData.availableUb);
    }
    if (!budgetOk) {
        OP_LOGI("IsCapable", "RF-budget exceeds availableUb even at max split: totalBufferSize:%ld availableUb:%ld",
                split.totalBufferSize, baseData.availableUb);
        return false;
    }
    // 命题5：记下升级循环批准的 totalTarget，DoOpTiling 按同值重放（重放默认
    // 启发式会把升级场景的超预算配置写进 tilingData → kernel 越界分配）。
    approvedTarget_ = totalTry;
    OP_LOGI("MaxPool3DGrad",
            "P039 capable: split=%ld pD=%ld/%ld pDOuter=%ld pHOuter=%ld pWOuter=%ld blocks=%ld total=%ld ubRaw=%ld "
            "ubTrusted=%ld ubAvail=%ld",
            split.isPlaneSplit, split.pDInner, split.pDOuter, split.pHOuter, split.pWOuter,
            inputData.nX * split.cOutputOuter * split.pDOuter * split.pHOuter * split.pWOuter,
            split.totalBufferSize, ubSize_, ubTrusted, baseData.availableUb);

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
    // P0-39 M3: 切分时窗口数按三轴 pInner 乘积（backward 实际驻存量），RF 口径
    const auto& baseData = ndhwcBase->GetBaseData();
    const int64_t winCount = split.isPlaneSplit ?
                                 split.pDInner * split.pHInner * split.pWInner :
                                 inputData.dGrad * inputData.hGrad * inputData.wGrad;
    int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);
    int64_t gradBytes = winCount * cAligned * baseData.inputBytes;
    int64_t indexBytes = winCount * split.cOutputInner * baseData.indexBytes;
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
    // 按批准的 totalTarget 重放同一纯函数得到一致结果。必须同值重放：
    // 重放默认启发式时，升级过的场景（默认切分超预算）会把超预算配置留在
    // split 字段并写进 tilingData → kernel 按超预算分配 → 真机越界。
    if (!TryPlaneSplit(approvedTarget_)) {
        OP_LOGW("MaxPool3DGrad", "DoOpTiling replay mismatch: budget unexpectedly exceeded");
    }
    // ==================== 未切分时的整图驻留覆写（A1，历史语义） ====================
    // 整图 inputQue 深度 2 + merge 装得下 poolCap 时覆写逐窗语义的 buffer 尺寸
    //（kernel 侧以 inputBufferSize == wholeTileBytes 等值判定驻留）。切分 tile
    // 的档位已由 TryPlaneSplit 编码进 inputBufferSize（== rfTileBytes → halo
    // 驻留容量；== kvWindowBytes → 逐窗），无需覆写。记账 = 实绑：前向 ×2
    //（inputQue 深度 2）、反向 ×1（串行队列）。
    if (split.isPlaneSplit == 0) {
        constexpr int64_t BIG_DOUBLE_BUFFER = 2;
        constexpr int64_t BIG_FLOAT32_SIZE = 4;
        constexpr int64_t BIG_MERGE_MIN_FLOATS = 64;
        const auto& baseData = ndhwcBase->GetBaseData();
        int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);
        int64_t wholeTileBytes = split.dOutputInner * split.hOutputInner * split.wOutputInner * cAligned *
                                 baseData.inputBytes;
        int64_t mergeFloats = cAligned > BIG_MERGE_MIN_FLOATS ? cAligned : BIG_MERGE_MIN_FLOATS;
        int64_t backwardSize = split.gradBufferSize + split.outputBufferSize;
        int64_t wholeForwardSize = wholeTileBytes * BIG_DOUBLE_BUFFER + mergeFloats * BIG_FLOAT32_SIZE;
        int64_t wholeTotalSize = split.argmaxBufferSize +
                                 (wholeForwardSize > backwardSize ? wholeForwardSize : backwardSize);
        int64_t poolCap =
            Ops::Base::FloorAlign(baseData.availableUb - baseData.vRegSize, baseData.vRegSize);
        if (wholeTotalSize <= poolCap) {
            split.inputBufferSize = wholeTileBytes;
            split.totalBufferSize = wholeTotalSize;
        }
    }
    OP_LOGI("MaxPool3DGrad",
            "P039 final: split=%ld pD=%ld/%ld/%ld pH=%ld/%ld/%ld pW=%ld/%ld/%ld inBuf=%ld outBuf=%ld totalBlocks=%ld",
            split.isPlaneSplit, split.pDOuter, split.pDInner, split.pDTail, split.pHOuter, split.pHInner, split.pHTail,
            split.pWOuter, split.pWInner, split.pWTail, split.inputBufferSize, split.outputBufferSize,
            inputData.nX * split.cOutputOuter * split.pDOuter * split.pHOuter * split.pWOuter);
    // P0-38: totalBlocks 含 C 轴 tile 数；P0-39 M3: 含三轴 pooled 平面 tile 数
    // （block 分解顺序 N → C → P_D → P_H → P_W）
    int64_t totalBlocks = inputData.nX * split.cOutputOuter * split.pDOuter * split.pHOuter * split.pWOuter;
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
