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
 * \brief NDHWC big-kernel tiling template for MaxPool3DGrad (overlap scenarios).
 *
 * Capability gate:
 *   - NDHWC format, dilation == 1, total elements <= INT32;
 *   - large kernel (128 <= kv < 4096), overlap (k > s on some axis);
 *   - C unconstrained: cX <= vReg/bytes runs as a single tile, beyond that
 *     splits into C-axis tiles of cOutputInner = vReg/bytes + tail;
 *   - input-tile budget of the split tile must fit poolCap (escalation loop tries
 *     finer splits; exhausted -> SIMT fallback);
 *   - grad + index of one pooled plane < available UB / 2.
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

// ==================== 三轴贪心切分决策纯函数 ====================
// IsCapable 与 DoOpTiling 都经此函数（同源防双算漂移）。totalTarget>0 时跳过
// 默认启发式用给定总切分数（升级循环用）。贪心分配（pool_3d SearchBestTiling
// 同款思路）：按 pooled 维降序逐轴分配 needed，每轴上限 = min(维长, 2窗约束)。
// 预算口径：三轴 RF worst 各自 (pInner-1)*s+k clip 维长；
// output = rfD*rfH*rfW*cAligned*4；grad/argmax 按 pInner 三轴乘积。
// ==================== 三轴贪心切分（input 空间, avg_pool3_d_grad 同款形态） ====================
// avg_pool3_d_grad DoBufferCalculate:110 同款公式:
//   dInputInner = CeilDiv(dOutputInner + kD - 1, sD)  ← recompute range
// 差异仅一点: 贪心按最长 input 轴分配取代逐轴 D→H→W 递减
// (深轴 shape 收敛 1 步 vs common 逐级 500 步)
// b16 grad gather 索引宽度护栏: BackwardBase GetConCurrentInput 的 b16 路径
// 经 Cast<uint16_t, uint32_t> 收缩 grad 偏移向量（b16 gather 以 u16 元素索引
// 寻址）, grad tile 元素数 > 65535 会高位截断 → 错误散射。全驻留口径
// 预算（grad×2）隐式保证 ≤ 63232; 本仓阶段池预算更宽, 须显式约束
// （fp32 路径为 u32 索引, 无此限制）。
static bool GradIdxBoundOk(const Pool3DGradNDHWCSplitInfo& split, const Pool3DGradNDHWCBaseInfo& baseData)
{
    if (baseData.inputBytes == FLOAT32_SIZE) {
        return true;
    }
    return split.gradBufferSize / baseData.inputBytes <= 65535;
}

// IsCapable 与 DoOpTiling 都经此函数（同源防双算漂移）。
// ==================== W-run 批量前向 input 预算 ====================
// 正向一批 DMA 装载 rows(kD×kH) × ((nWin-1)×sW+kW) 列, 向量 lane=(窗口, C),
// kernel 元素循环内一次向量指令算 nWin 个窗口（移植自小 kernel ProcessWNDHWC 口径）。
// nWin 从 lane 预算(64/cChunk; C≥64 时=1, 即退化单窗口) 逐级减半至预算可容纳:
//   - fp16 且 nWin>1: 打包 gather 索引 u16 上限, runElems ≤ 65535
//     (nWin=1 走旧逐窗路径的对齐 DataCopy, 无此约束)
//   - totalBufferSize(含 input×2) ≤ availableUb
// nWin=1 兜底即原单窗口口径, 调用方以 totalBufferSize 判定是否升级切分。
static void FitBatchedInputBuffer(Pool3DGradNDHWCSplitInfo& split, const Pool3DGradNDHWCBaseInfo& baseData,
                                  const Pool3DGradNCDHWInputInfo& inputData, int64_t cAligned, int64_t argmaxSize,
                                  int64_t backwardSize)
{
    constexpr int64_t BATCH_LANE_CAP = 64;       // int32 索引 lane 上限 (vReg/4)
    constexpr int64_t BATCH_IDX_U16_MAX = 65535; // fp16 打包 gather 索引上限
    const int64_t rows = inputData.dKernel * inputData.hKernel;
    const int64_t kv = rows * inputData.wKernel;
    int64_t nWinLane = split.cOutputInner < BATCH_LANE_CAP ? BATCH_LANE_CAP / split.cOutputInner : 1;
    for (int64_t nWin = nWinLane; nWin >= 2; nWin /= 2) {
        const int64_t runCols = (nWin - 1) * inputData.wStride + inputData.wKernel;
        const int64_t runElems = rows * runCols * cAligned;
        if (baseData.inputBytes == FLOAT16_SIZE && runElems > BATCH_IDX_U16_MAX) {
            continue;
        }
        split.inputBufferSize = runElems * baseData.inputBytes;
        const int64_t forwardSize = split.inputBufferSize * FORWARD_BUFFER_NUM;
        const int64_t sharedSize = forwardSize > backwardSize ? forwardSize : backwardSize;
        split.totalBufferSize = argmaxSize + sharedSize + NDHWC_BIG_HELP_BUF_SIZE;
        if (split.totalBufferSize <= baseData.availableUb) {
            return;
        }
    }
    // nWin=1 兜底: 原单窗口口径（对齐 DataCopy 路径, 无 u16 索引约束）
    split.inputBufferSize = kv * cAligned * baseData.inputBytes;
    const int64_t forwardSize = split.inputBufferSize * FORWARD_BUFFER_NUM;
    const int64_t sharedSize = forwardSize > backwardSize ? forwardSize : backwardSize;
    split.totalBufferSize = argmaxSize + sharedSize + NDHWC_BIG_HELP_BUF_SIZE;
}

bool MaxPool3DGradNDHWCBigKernelTiling::TryPlaneSplit(int64_t totalTarget)
{
    auto& split = ndhwcBase->GetSplitData();
    const auto& baseData = ndhwcBase->GetBaseData();
    const int64_t dX = inputData.dX;
    const int64_t hX = inputData.hX;
    const int64_t wX = inputData.wX;
    const int64_t blocksBefore = inputData.nX * split.cOutputOuter;
    const int64_t cAligned = Ops::Base::CeilAlign(split.cOutputInner, baseData.maxDataNumInOneBlock);

    // ---- 默认总目标：铺满空闲核 ----
    int64_t targetTotal = 1;
    if (totalTarget > 1) {
        targetTotal = totalTarget;
    } else if (blocksBefore < coreNum_) {
        targetTotal = (coreNum_ + blocksBefore - 1) / blocksBefore;
    }

    if (targetTotal <= 1) {
        split.dOutputInner = dX;
        split.hOutputInner = hX;
        split.wOutputInner = wX;
        // 不切分 = 整平面: buffer 自算（精确 pooled 计数）, 不依赖公共
        // DoBufferCalculate —— 联调版其公式独立演化, buffer 语义必须与
        // 本 kernel 的绑定（W-run 批量 fwd / grad+out 深度1）严格一致
        const int64_t pooledCnt = static_cast<int64_t>(inputData.dGrad) * inputData.hGrad * inputData.wGrad;
        split.gradBufferSize = pooledCnt * cAligned * baseData.inputBytes;
        split.outputBufferSize = dX * hX * wX * cAligned * FLOAT32_SIZE;
        split.argmaxBufferSize = pooledCnt * split.cOutputInner * baseData.indexBytes;
        const int64_t bwdSize = split.gradBufferSize + split.outputBufferSize;
        FitBatchedInputBuffer(split, baseData, inputData, cAligned, split.argmaxBufferSize, bwdSize);
        return GradIdxBoundOk(split, baseData) && split.totalBufferSize <= baseData.availableUb;
    }

    // ---- 贪心分配（input 维降序，pool_3d SearchBestTiling 同款思路） ----
    struct AxisCap {
        int64_t dim;
    };
    AxisCap axes[3] = {{dX}, {hX}, {wX}};
    for (int i = 0; i < 2; ++i) {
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
        needed = (needed + take[i] - 1) / take[i];
    }
    // take[] 按降序对应轴；映射回 D/H/W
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

    split.dOutputInner = (dX + tD - 1) / tD;
    split.dOutputOuter = (dX + split.dOutputInner - 1) / split.dOutputInner;
    split.dOutputTail = dX - (split.dOutputOuter - 1) * split.dOutputInner;
    split.hOutputInner = (hX + tH - 1) / tH;
    split.hOutputOuter = (hX + split.hOutputInner - 1) / split.hOutputInner;
    split.hOutputTail = hX - (split.hOutputOuter - 1) * split.hOutputInner;
    split.wOutputInner = (wX + tW - 1) / tW;
    split.wOutputOuter = (wX + split.wOutputInner - 1) / split.wOutputInner;
    split.wOutputTail = wX - (split.wOutputOuter - 1) * split.wOutputInner;

    // ---- 预算（avg_pool3_d_grad DoBufferCalculate:110 同款公式）----
    // dInputInner = recompute range（input tile 覆盖的 pooled 窗口数）
    // avg_pool3_d_grad: dInputInner = CeilDiv(dOutputInner + kD - 1, sD)
    const int64_t dInputInner = Ops::Base::CeilDiv(split.dOutputInner + inputData.dKernel - 1, inputData.dStride);
    const int64_t hInputInner = Ops::Base::CeilDiv(split.hOutputInner + inputData.hKernel - 1, inputData.hStride);
    const int64_t wInputInner = Ops::Base::CeilDiv(split.wOutputInner + inputData.wKernel - 1, inputData.wStride);

    split.outputBufferSize = split.nOutputInner * split.dOutputInner * split.hOutputInner * split.wOutputInner *
                             cAligned * FLOAT32_SIZE;
    split.gradBufferSize = split.nOutputInner * dInputInner * hInputInner * wInputInner * cAligned *
                           baseData.inputBytes;
    split.argmaxBufferSize = split.nOutputInner * dInputInner * hInputInner * wInputInner * split.cOutputInner *
                             baseData.indexBytes;

    // ---- 前向为 W-run 批量（nWin 由预算反推, nWin=1 即原单窗口口径；
    //      dilation 只跳元素不加元素, tiling 保证 ≥ 裁剪后最大 run）----
    const int64_t backwardSize = split.gradBufferSize + split.outputBufferSize;
    FitBatchedInputBuffer(split, baseData, inputData, cAligned, split.argmaxBufferSize, backwardSize);
    // helpBuf: BackwardBase 索引/掩码初始化常驻（池外持久, 预算须含）——已含于
    // FitBatchedInputBuffer 的 totalBufferSize
    return GradIdxBoundOk(split, baseData) && split.totalBufferSize <= baseData.availableUb;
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

    // 库标准形态：直接信任 GetCoreMemSize（pool_3d_ndhwc:86 / avg_pool:75 等
    // 全族同款），availableUb = ub − 1024 池外保留（InitializationVars 内）。
    // ST 运行时过报属平台契约违约（证据见 pool_grad_common 注释与平台问题单），
    // 由平台侧修复，本算子不感知。
    ndhwcBase->InitializationVars(context_, ubSize_, coreNum_);

    int64_t kv = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    // C 门 = vReg 元素数（fp16/bf16 = 256B/2B = 128，fp32 = 256B/4B = 64）。
    // cX 超出 cLimit 时按 C 轴 tile（cOutputInner = cLimit, cOutputOuter =
    // ceil(cX/cLimit)）——argmax/grad/y 逐通道独立，tile 间零交互；tile 内
    // 寄存器路径与单 tile C<=cLimit 完全一致（前向 c0 / 反向 cBase 均按
    // lane 上限分块）。
    const int64_t cLimit = static_cast<int64_t>(ndhwcBase->GetBaseData().vRegSize /
                                                ndhwcBase->GetBaseData().inputBytes);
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

    // P0-44: 放开 non-overlap 门控 —— 大 kernel 数学（PStart/PEnd 重算区间、逐窗
    // DMA、四级 Scatter）对 k<=s 天然成立（scatter 无窗口间竞争, 比 overlap 更简单）,
    // phase-1 的 overlap-only 裁剪仅是测试面控制。原 no-overlap + kv>=128 形状被拒后
    // 落到小 kernel tiling 的 useBigKernel 预算分支（单窗 inputBufferSize）→ 前向
    // 越界（mp3g_*_anc_g1 系列 error 341/82）。放开后这些形状回到大 kernel 正确路径。

    auto& split = ndhwcBase->GetSplitData();
    split.nOutputInner = 1;
    split.dOutputInner = inputData.dX;
    split.hOutputInner = inputData.hX;
    split.wOutputInner = inputData.wX;
    split.cOutputInner = cChunk;
    split.cOutputOuter = (inputData.cX + cChunk - 1) / cChunk;
    split.cOutputTail = inputData.cX - (split.cOutputOuter - 1) * cChunk;

    // ==================== 三轴 RF 预算 + 总量升级循环 ====================
    // 三轴预算随总切分数单调不增 → 总量逐级 +1 直到过门或到顶；整平面超
    // UB 的 shape 由此解锁。到顶 = 各轴切到最细仍超 → SIMT 回退。
    const int64_t inputTotal = inputData.dX * inputData.hX * inputData.wX;
    const auto& baseData = ndhwcBase->GetBaseData();
    // 整平面口径 buffer（DoBufferCalculate）——不切分档的预算基线；
    // 切分档的 RF buffer 由 TryPlaneSplit 覆写
    ndhwcBase->DoBufferCalculate();
    // totalTry=1 = 默认启发式（铺满空闲核的贪心切分；预算过即用）；
    // 失败才逐级 +totalTry 升级（更细切分）。整平面档仅当贪心本就不切
    // （三轴全 <8 或核已满）时经 TryPlaneSplit 的 unsplit 分支自查预算。
    int64_t totalTry = 1;
    bool budgetOk = false;
    while (true) {
        budgetOk = TryPlaneSplit(totalTry);
        if (budgetOk) {
            break;
        }
        if (totalTry >= inputTotal) {
            break; // 到顶（三轴 pInner=1，RF=kD×kH×kW）仍超 → SIMT 回退
        }
        ++totalTry; // 总量步进（贪心内部自动把增量分给最划算的轴）
        OP_LOGI("MaxPool3DGrad", "BigKernel escalate: totalTarget=%ld (budget %ld > ub %ld)", totalTry,
                split.totalBufferSize, baseData.availableUb);
    }
    if (!budgetOk) {
        OP_LOGI("IsCapable",
                "input-tile budget exceeds availableUb even at max split: totalBufferSize:%ld availableUb:%ld",
                split.totalBufferSize, baseData.availableUb);
        return false;
    }
    // 记下升级循环批准的 totalTarget，DoOpTiling 按同值重放（重放默认
    // 启发式会把升级场景的超预算配置写进 tilingData → kernel 越界分配）。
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
    // C 轴 tile —— chunk = min(cX, vReg 元素数)；cX <= cLimit 时 cOutputOuter==1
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
    // input 切分下窗口 argmax 可落在 tile 外, 反向 FilterMask3D 界内掩蔽必开
    // （非对齐切分恒 isCheckRange=1）
    split.isCheckRange = 1;
    // 本模板认领的形状一律走大 kernel（entry 运行时按此字段分发）
    split.isBigKernel = 1;
    ndhwcBase->DoBufferCalculate();
    // ==================== 切分决策同源化 ====================
    // IsCapable 已通过 TryPlaneSplit 完成预算判定（含升级循环），此处按批准的
    // totalTarget 重放同一纯函数得到一致结果。必须同值重放：重放默认启发式时，
    // 升级过的场景（默认切分超预算）会把超预算配置留在 split 字段并写进
    // tilingData → kernel 按超预算分配 → 真机越界。
    if (!TryPlaneSplit(approvedTarget_)) {
        OP_LOGW("MaxPool3DGrad", "DoOpTiling replay mismatch: budget unexpectedly exceeded");
    }
    OP_LOGI("MaxPool3DGrad",
            "BigKernel final: d=%ld/%ld/%ld h=%ld/%ld/%ld w=%ld/%ld/%ld inBuf=%ld outBuf=%ld totalBlocks=%ld",
            split.dOutputOuter, split.dOutputInner, split.dOutputTail, split.hOutputOuter, split.hOutputInner,
            split.hOutputTail, split.wOutputOuter, split.wOutputInner, split.wOutputTail, split.inputBufferSize,
            split.outputBufferSize,
            inputData.nX * split.cOutputOuter * split.dOutputOuter * split.hOutputOuter * split.wOutputOuter);
    // totalBlocks 含 C 轴 tile 数与三轴 input 平面 tile 数
    // （block 分解顺序 N → C → D → H → W）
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

// input 切分 tile 间不重叠，无原子累加，无需 fp32 workspace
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
