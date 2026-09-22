/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel_tiling.cpp
 * \brief NDHWC big-kernel tiling template for MaxPool3DGrad (overlap scenarios).
 */

#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_grad_ndhwc_big_kernel_tiling.h"

namespace optiling {
namespace {
constexpr int64_t BIG_KERNEL_THRESHOLD = 128;
constexpr int64_t KSIZE_THRESHOLD = 4096;
constexpr int64_t MAX_INT32 = 2147483647;
constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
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

// b16 反向 gather 用 u16 索引: grad buffer 元素数须 ≤ 65535(fp32 无此约束)
static bool GradIdxBoundOk(const Pool3DGradNDHWCSplitInfo& split, const Pool3DGradNDHWCBaseInfo& baseData)
{
    if (baseData.inputBytes == FLOAT32_SIZE) {
        return true;
    }
    return split.gradBufferSize / baseData.inputBytes <= 65535;
}

// ==================== W-run 批量前向 input 预算 ====================
// 一批 DMA 装 kD×kH×((nWin-1)×sW+kW) 列; nWin 自 64/cChunk 逐级减半至 UB 可容纳,
// nWin=1 兜底即原单窗口口径。
static void FitBatchedInputBuffer(Pool3DGradNDHWCSplitInfo& split, const Pool3DGradNDHWCBaseInfo& baseData,
                                  const Pool3DGradNCDHWInputInfo& inputData, int64_t cAligned, int64_t argmaxSize,
                                  int64_t backwardSize)
{
    constexpr int64_t BATCH_LANE_CAP = 64;
    constexpr int64_t BATCH_IDX_U16_MAX = 65535;
    const int64_t rows = inputData.dKernel * inputData.hKernel;
    const int64_t kv = rows * inputData.wKernel;
    int64_t nWinLane = split.cOutputInner < BATCH_LANE_CAP ? BATCH_LANE_CAP / split.cOutputInner : 1;

    for (int64_t nWin = nWinLane; nWin >= 2; nWin /= 2) {
        const int64_t runCols = (nWin - 1) * inputData.wStride + inputData.wKernel;
        const int64_t runElems = rows * runCols * cAligned;
        if (baseData.inputBytes == FLOAT16_SIZE && runElems > BATCH_IDX_U16_MAX) {
            continue; // fp16: 打包 gather 的 u16 索引上限 → 减半再试
        }
        split.inputBufferSize = runElems * baseData.inputBytes;
        const int64_t forwardSize = split.inputBufferSize * FORWARD_BUFFER_NUM;             // 乒乓双缓冲
        const int64_t sharedSize = forwardSize > backwardSize ? forwardSize : backwardSize; // 阶段池取大者
        split.totalBufferSize = argmaxSize + sharedSize + NDHWC_BIG_HELP_BUF_SIZE;
        if (split.totalBufferSize <= baseData.availableUb) {
            return; // 装得下 → 锁定此 nWin(最大可容纳批量)
        }
    }
    // nWin=1 兜底: 单窗口口径(无 u16 索引约束); total 仍可能超 UB, 由调用方返回 false → 升级循环切更细
    split.inputBufferSize = kv * cAligned * baseData.inputBytes;
    const int64_t forwardSize = split.inputBufferSize * FORWARD_BUFFER_NUM;
    const int64_t sharedSize = forwardSize > backwardSize ? forwardSize : backwardSize;
    split.totalBufferSize = argmaxSize + sharedSize + NDHWC_BIG_HELP_BUF_SIZE;
}

// ==================== 三轴贪心切分决策纯函数 ====================
// 三重身份: ①写三轴 Inner/Outer/Tail ②写 5 个 buffer 尺寸 ③可行性判定(返回值)。
// 纯函数契约: 只读 inputData/coreNum_ 与 split 的预置字段, 不读任何自己写的字段 →
// IsCapable 升级循环与 DoOpTiling 重放传同 totalTarget 必得相同结果。
// totalTarget ≤ 1 = 默认启发式(铺满空闲核); > 1 = 强制三轴切分总数。
bool MaxPool3DGradNDHWCBigKernelTiling::TryPlaneSplit(int64_t totalTarget)
{
    auto& split = ndhwcBase->GetSplitData();
    const auto& baseData = ndhwcBase->GetBaseData();
    const int64_t dX = inputData.dX;
    const int64_t hX = inputData.hX;
    const int64_t wX = inputData.wX;
    const int64_t blocksBefore = inputData.nX * split.cOutputOuter; // 空间切分前已占 block 数
    // C chunk 对齐到整 32B 块(grad/y/前向缓冲的行宽口径, argmax 例外用 dense C);
    // 按 cOutputInner(上限)预算 → C-tail tile 天然富余
    const int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);

    int64_t targetTotal = 1;
    if (totalTarget > 1) {
        targetTotal = totalTarget;
    } else if (blocksBefore < coreNum_) {
        targetTotal = (coreNum_ + blocksBefore - 1) / blocksBefore; // 铺满空闲核
    }

    // ---- 不切分支(整平面一个 tile): buffer 按 pooled 精确计数, 与 kernel 绑定严格一致 ----
    if (targetTotal <= 1) {
        split.dOutputInner = dX; // Inner = 全长; Outer/Tail 靠调用方预置(与切分分支不对称)
        split.hOutputInner = hX;
        split.wOutputInner = wX;
        const int64_t pooledCnt = static_cast<int64_t>(inputData.dGrad) * inputData.hGrad * inputData.wGrad;
        split.gradBufferSize = pooledCnt * cAligned * baseData.inputBytes;
        split.outputBufferSize = dX * hX * wX * cAligned * FLOAT32_SIZE;               // y 恒 fp32 累加
        split.argmaxBufferSize = pooledCnt * split.cOutputInner * baseData.indexBytes; // dense C × int32
        const int64_t bwdSize = split.gradBufferSize + split.outputBufferSize;
        FitBatchedInputBuffer(split, baseData, inputData, cAligned, split.argmaxBufferSize, bwdSize);
        return GradIdxBoundOk(split, baseData) && split.totalBufferSize <= baseData.availableUb;
    }

    // ---- 贪心分配: targetTotal 按乘法拆到三轴, 优先给最长轴 ----
    struct AxisCap {
        int64_t dim;
    };
    AxisCap axes[3] = {{dX}, {hX}, {wX}};
    for (int i = 0; i < 2; ++i) { // 按轴长降序(相等不换位, 保重放确定性)
        for (int j = i + 1; j < 3; ++j) {
            if (axes[j].dim > axes[i].dim) {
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
        take[i] = axes[i].dim < needed ? axes[i].dim : needed;
        needed = (needed + take[i] - 1) / take[i]; // 乘法语义的剩余需求
    }
    // take[] 映射回 D/H/W: 第 i 优先分给第 i 大的轴(并列取先者 D>H>W, 与排序稳定性一致)
    int64_t tD = 1, tH = 1, tW = 1;
    const int64_t dims[3] = {dX, hX, wX};
    bool used[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) {
        int64_t best = -1;
        for (int a = 0; a < 3; ++a) {
            if (used[a])
                continue;
            if (best < 0 || dims[a] > dims[best])
                best = a;
        }
        used[best] = true;
        int64_t t = take[i];
        if (best == 0)
            tD = t;
        else if (best == 1)
            tH = t;
        else
            tW = t;
    }

    // ---- Inner/Outer/Tail 标准分解(H/W 与 D 同构) ----
    split.dOutputInner = (dX + tD - 1) / tD;
    split.dOutputOuter = (dX + split.dOutputInner - 1) / split.dOutputInner;
    split.dOutputTail = dX - (split.dOutputOuter - 1) * split.dOutputInner;
    split.hOutputInner = (hX + tH - 1) / tH;
    split.hOutputOuter = (hX + split.hOutputInner - 1) / split.hOutputInner;
    split.hOutputTail = hX - (split.hOutputOuter - 1) * split.hOutputInner;
    split.wOutputInner = (wX + tW - 1) / tW;
    split.wOutputOuter = (wX + split.wOutputInner - 1) / split.wOutputInner;
    split.wOutputTail = wX - (split.wOutputOuter - 1) * split.wOutputInner;

    // 重算区间上界: 与长 p 的 tile 相交的 pooled 窗口数 ≤ ceil((p+k-1)/s) ——
    // kernel 侧 dArgmaxActual_ = PEnd−PStart 被它罩住, 是 argmax/grad buffer 不越界的数学保证
    const int64_t dInputInner = Ops::Base::CeilDiv(split.dOutputInner + inputData.dKernel - 1, inputData.dStride);
    const int64_t hInputInner = Ops::Base::CeilDiv(split.hOutputInner + inputData.hKernel - 1, inputData.hStride);
    const int64_t wInputInner = Ops::Base::CeilDiv(split.wOutputInner + inputData.wKernel - 1, inputData.wStride);

    // 三个 buffer 的 C 口径(cAligned/cAligned/dense C)分别镜像 kernel 三种 UB 布局 —— 记账=实绑
    split.outputBufferSize = split.nOutputInner * split.dOutputInner * split.hOutputInner * split.wOutputInner *
                             cAligned * FLOAT32_SIZE;
    split.gradBufferSize = split.nOutputInner * dInputInner * hInputInner * wInputInner * cAligned *
                           baseData.inputBytes;
    split.argmaxBufferSize = split.nOutputInner * dInputInner * hInputInner * wInputInner * split.cOutputInner *
                             baseData.indexBytes;

    const int64_t backwardSize = split.gradBufferSize + split.outputBufferSize;
    FitBatchedInputBuffer(split, baseData, inputData, cAligned, split.argmaxBufferSize, backwardSize);
    return GradIdxBoundOk(split, baseData) && split.totalBufferSize <= baseData.availableUb;
}

// ==================== 能力门禁 ====================
// 五道硬门禁(布局 NDHWC / dilation=1 / 总元素 int32 内 / kv>=128 / kv<4096)
// → 预置切分基态 → 升级循环逐级加细找可行切分; 到顶仍超预算 → 让贤 SIMT。
// 中标副作用契约: split 留下可行方案, approvedTarget_ 记下批准的总切分数。
bool MaxPool3DGradNDHWCBigKernelTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NDHWC) {
        OP_LOGW("IsCapable", "inputFormat invalid, expected NDHWC");
        return false;
    }

    // dilation>1 会低估 buffer, 内存安全级约束
    if (inputData.dDilation != 1 || inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "dilation not supported: d=%ld, h=%ld, w=%ld", inputData.dDilation, inputData.hDilation,
                inputData.wDilation);
        return false;
    }

    // argmax flat 索引与反向 FastDiv 全链路 int32, 超限形状让 SIMT 的 int64 变体接手
    int64_t inputDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    if (inputDataCount > MAX_INT32) {
        OP_LOGI("IsCapable", "inputDataCount:%ld exceeds int32, fast div not supported", inputDataCount);
        return false;
    }

    ndhwcBase->InitializationVars(context_, ubSize_, coreNum_);

    int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;

    // C 门 = vReg 元素数: cX 超出则按 C 轴 tile(逐通道独立, tile 间零交互)
    const int64_t cLimit = static_cast<int64_t>(ndhwcBase->GetBaseData().vRegSize /
                                                ndhwcBase->GetBaseData().inputBytes);
    const int64_t cChunk = inputData.cX < cLimit ? inputData.cX : cLimit;
    bool bigKernelShape = kv >= BIG_KERNEL_THRESHOLD; // kv>=128 才是大 kernel(小窗口交给小 kernel)
    if (!bigKernelShape) {
        OP_LOGI("IsCapable", "not a big-kernel shape: cX=%ld, kv=%ld", inputData.cX, kv);
        return false;
    }
    if (kv >= KSIZE_THRESHOLD) { // 窗口过大直接拒, 免得升级循环空转到顶
        OP_LOGI("IsCapable", "ksize too large: %ld", kv);
        return false;
    }

    // P0-44: non-overlap 形状已放开 —— 大 kernel 数学(PStart/PEnd/逐窗 DMA/四级 Scatter)
    // 对 k<=s 天然成立; 裁掉会把原 no-overlap 形状挤到小 kernel 超预算分支 → 前向越界。

    // 预置切分基态(TryPlaneSplit 是纯函数, 读的字段先设好; 须与 DoOpTiling 预置严格一致)
    auto& split = ndhwcBase->GetSplitData();
    split.nOutputInner = 1;
    split.dOutputInner = inputData.dX;
    split.hOutputInner = inputData.hX;
    split.wOutputInner = inputData.wX;
    split.cOutputInner = cChunk;
    split.cOutputOuter = (inputData.cX + cChunk - 1) / cChunk;
    split.cOutputTail = inputData.cX - (split.cOutputOuter - 1) * cChunk;

    const int64_t inputTotal = inputData.dX * inputData.hX * inputData.wX; // 升级上限: 三轴切到全 1
    const auto& baseData = ndhwcBase->GetBaseData();
    // 升级循环: totalTry=1 默认启发式, 失败逐级 +1(预算随切分变细单调不增)
    int64_t totalTry = 1;
    bool budgetOk = false;
    while (true) {
        budgetOk = TryPlaneSplit(totalTry);
        if (budgetOk) {
            break;
        }
        if (totalTry >= inputTotal) {
            break; // 到顶仍超 → SIMT 回退
        }
        ++totalTry;
        OP_LOGI("MaxPool3DGrad", "BigKernel escalate: totalTarget=%ld (budget %ld > ub %ld)", totalTry,
                split.totalBufferSize, baseData.availableUb);
    }
    if (!budgetOk) {
        OP_LOGI("IsCapable",
                "input-tile budget exceeds availableUb even at max split: totalBufferSize:%ld availableUb:%ld",
                split.totalBufferSize, baseData.availableUb);
        return false;
    }
    // 记下批准的 totalTarget, DoOpTiling 按同值重放
    approvedTarget_ = totalTry;
    OP_LOGI("MaxPool3DGrad",
            "BigKernel capable: split=%ld d=%ld/%ld h=%ld/%ld w=%ld/%ld blocks=%ld total=%ld ubRaw=%ld ubAvail=%ld",
            totalTry, split.dOutputOuter, split.dOutputInner, split.hOutputOuter, split.hOutputInner,
            split.wOutputOuter, split.wOutputInner,
            inputData.nX * split.cOutputOuter * split.dOutputOuter * split.hOutputOuter * split.wOutputOuter,
            split.totalBufferSize, ubSize_, baseData.availableUb);

    return true;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::DoOpTiling()
{
    auto& split = ndhwcBase->GetSplitData();
    split.nOutputInner = 1;
    split.dOutputInner = inputData.dX;
    split.hOutputInner = inputData.hX;
    split.wOutputInner = inputData.wX;
    const int64_t cLimit = static_cast<int64_t>(ndhwcBase->GetBaseData().vRegSize /
                                                ndhwcBase->GetBaseData().inputBytes);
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
    split.isCheckRange = 1; // input 切分下 argmax 可能落在 tile 外, 反向界内掩蔽必开
    split.isBigKernel = 1;
    // 切分决策同源化: 按批准的 totalTarget 重放同一纯函数得到一致结果
    // (重放默认启发式会把超预算配置写进 tilingData → kernel 越界分配)
    if (!TryPlaneSplit(approvedTarget_)) {
        OP_LOGW("MaxPool3DGrad", "DoOpTiling replay mismatch: budget unexpectedly exceeded");
    }
    OP_LOGI("MaxPool3DGrad",
            "BigKernel final: d=%ld/%ld/%ld h=%ld/%ld/%ld w=%ld/%ld/%ld inBuf=%ld outBuf=%ld totalBlocks=%ld",
            split.dOutputOuter, split.dOutputInner, split.dOutputTail, split.hOutputOuter, split.hOutputInner,
            split.hOutputTail, split.wOutputOuter, split.wOutputInner, split.wOutputTail, split.inputBufferSize,
            split.outputBufferSize,
            inputData.nX * split.cOutputOuter * split.dOutputOuter * split.hOutputOuter * split.wOutputOuter);
    // block 分解顺序 N → C → D → H → W
    int64_t totalBlocks = inputData.nX * split.cOutputOuter * split.dOutputOuter * split.hOutputOuter *
                          split.wOutputOuter;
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

// input 切分 tile 间不重叠, 无原子累加, 无需 fp32 workspace
ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::GetWorkspaceSize()
{
    size_t usrWorkspaceSize = 0;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = usrWorkspaceSize + WS_SYS_SIZE;
    OP_LOGI("MaxPool3DGrad", "BigKernel workspace: usr=%zu", usrWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCBigKernelTiling, 1);

} // namespace optiling
