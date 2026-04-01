/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_dynamic_mx_quant_recompute_tiling.cpp
 * \brief RmsNormDynamicMxQuant Recompute tiling implementation
 */

#include "rms_norm_dynamic_mx_quant_tiling_arch35.h"

using namespace ge;

namespace optiling {

// ============================================================
// helpers
// ============================================================
int64_t RmsNormDynamicMxQuantRecomputeTiling::GetPowerSplit(int64_t baseN, int64_t numN) const
{
    // constexpr int64_t ULONG_BIT_LEN = 64;
    int64_t ubLoops = Ops::Base::CeilDiv(numN, baseN);
    int64_t powerSplit = ubLoops == 0 ? 1 : (1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(ubLoops)));
    powerSplit = (powerSplit == ubLoops) ? powerSplit / CONST_TWO : powerSplit;
    if (ubLoops == 1) {
        powerSplit = 1;
    }
    return powerSplit;
}

int64_t RmsNormDynamicMxQuantRecomputeTiling::GetCacheId(int64_t idx) const
{
    return __builtin_popcountll(idx ^ (idx + 1)) - 1;
}

// ============================================================
// IsCapable: recompute 至少需要 numN >= baseN 才能做一次 ub 间二分
// ============================================================
bool RmsNormDynamicMxQuantRecomputeTiling::IsCapable()
{
    return true;
}

// ============================================================
// DoOpTiling
// ============================================================
ge::graphStatus RmsNormDynamicMxQuantRecomputeTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter RmsNormDynamicMxQuantRecomputeTiling DoOpTiling.");

    // ---------- mx quant 常量 ----------
    int64_t mxBlockSize = MX_BLOCK_SIZE;
    int64_t nMxblockAligned = Ops::Base::CeilAlign(numN_, MX_BLOCK_SIZE);
    int64_t nMxblockNum = nMxblockAligned / MX_BLOCK_SIZE;
    int64_t nMxblockNumAlignedTwo = Ops::Base::CeilAlign(nMxblockNum, CONST_TWO);
    int64_t needPadN = (nMxblockAligned == numN_) ? 0 : 1;
    int64_t needPadScale = (nMxblockNumAlignedTwo == nMxblockNum) ? 0 : 1;

    // ---------- 二分累加参数：扩大 baseN 直到 UB 放不下 ----------
    // ub 内存布局（recompute 单行视角）：
    //  xBuf         : baseN * sizeof(T_X)            （用于 square reduce）
    //  xFp32TmpBuf  : baseN * FP32_BYTES
    //  binaryAddBuf : vlFp32 * 2 * FP32_BYTES
    //  cacheBuf     : (resultCacheID + 1) * ubBlockSize
    //  rstdBuf      : baseM * FP32_BYTES (aligned to ubBlockSize)
    //  -- 以下是第二遍读取 x 做量化输出 --
    //  gammaBetaBuf : numN * gammaDtypeSize (全局缓存 gamma/beta)
    //  xInBuf       : baseN * sizeof(T_X)  * DOUBLE_BUFFER
    //  normOutBuf   : nMxblockAligned * sizeof(T_X) (pad0 后 norm 结果)
    //  scaleOutBuf  : nMxblockNumAlignedTwo * FP16_BYTES (halfScale)
    //  maxExpBuf    : nMxblockNumAlignedTwo * FP16_BYTES
    //  mxScaleOutBuf: nMxblockNumAlignedTwo (1B per scale)
    //  yOutBuf      : depends on fp4/fp8

    constexpr int64_t RESERVED_UB_SIZE = 1024;

    // gamma/beta 固定大小，全程驻 UB
    int64_t gammaAlignedSize = Ops::Base::CeilAlign(numN_ * gammaDtypeSize_, ubBlockSize_);
    int64_t gammaBetaUbSize = hasInputBeta_ ? gammaAlignedSize * CONST_TWO : gammaAlignedSize;

    // 动态 mx quant 量化输出 buffer（每次处理 1 行 nMxblockAligned 个元素）
    // yOutBuf 大小（fp8 or fp4）
    auto GetYOutBufSize = [&](int64_t nMxAligned) -> int64_t {
        if (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0) {
            return Ops::Base::CeilAlign(nMxAligned / CONST_TWO, ubBlockSize_);
        }
        return Ops::Base::CeilAlign(nMxAligned, ubBlockSize_);
    };

    // 辅助：扩大 baseN 的 UB 消耗估算
    // 注：recompute 二分部分每次只处理 1 行的 baseN 片段，所以按 baseN 计算
    auto GetUbSize = [&](int64_t bn) -> int64_t {
        // rstd buf (baseM 行的 rstd)
        int64_t rstdBufSize =
            Ops::Base::CeilAlign(static_cast<int64_t>(baseM_ * FP32_BYTES), ubBlockSize_);
        // binaryAdd buf (两个向量寄存器长度的 FP32)
        int64_t binaryAddBufSize = vlFp32_ * CONST_TWO * FP32_BYTES;
        // cache buf
        int64_t powerSplit = GetPowerSplit(bn, numN_);
        int64_t cacheId = GetCacheId(powerSplit - 1);
        int64_t cacheBufSize = Ops::Base::CeilAlign(static_cast<int64_t>((cacheId + 1) * ubBlockSize_), ubBlockSize_);
        // x 相关 buf（二分阶段，单行）
        // xInQueue_ 和 xFoldInQueue_ 各一个双 buffer，x 仅支持 bf16/fp16，均占 FP16_BYTES
        int64_t xBufSize = CONST_TWO * DOUBLE_BUFFER * Ops::Base::CeilAlign(bn * FP16_BYTES, ubBlockSize_);
        int64_t xFp32TmpBufSize = Ops::Base::CeilAlign(bn * FP32_BYTES, ubBlockSize_);
        // norm 中间结果 buf（N 分块 baseN 个元素）
        int64_t normOutBufSize = Ops::Base::CeilAlign(bn * FP16_BYTES, ubBlockSize_);
        // mx quant scale buf（x 仅支持 bf16/fp16，均占 FP16_BYTES）
        int64_t scaleBufSize =
            Ops::Base::CeilAlign(static_cast<int64_t>(nMxblockNumAlignedTwo * FP16_BYTES), ubBlockSize_);
        int64_t maxExpBufSize = scaleBufSize;
        int64_t mxScaleBufSize = Ops::Base::CeilAlign(nMxblockNumAlignedTwo, ubBlockSize_);
        // y out buf（fp4 时按 baseN/2 计算）
        int64_t yOutBufSize = DOUBLE_BUFFER * GetYOutBufSize(bn);
        // scale out double buffer
        int64_t scaleOutBufSize = DOUBLE_BUFFER * Ops::Base::CeilAlign(
            static_cast<int64_t>(nMxblockNumAlignedTwo * FP16_BYTES), ubBlockSize_);
        if (needPadScale) {
            scaleOutBufSize += scaleBufSize; // tmp buf for pad
        }
        // rstd output buf (if needed)
        int64_t rstdOutBufSize = 0;
        if (hasOutputRstd_) {
            rstdOutBufSize = DOUBLE_BUFFER * Ops::Base::CeilAlign(
                static_cast<int64_t>(baseM_ * FP32_BYTES), ubBlockSize_);
        }

        return RESERVED_UB_SIZE + gammaBetaUbSize + rstdBufSize + binaryAddBufSize + cacheBufSize +
               xBufSize + xFp32TmpBufSize + normOutBufSize +
               scaleBufSize + maxExpBufSize + mxScaleBufSize +
               yOutBufSize + scaleOutBufSize + rstdOutBufSize;
    };

    // 尽量扩大 baseN（保持 2 的幂次）
    while (baseN_ * CONST_TWO <= numN_ && GetUbSize(baseN_ * CONST_TWO) <= ubSize_) {
        baseN_ *= CONST_TWO;
    }

    OP_CHECK_IF(
        GetUbSize(baseN_) > ubSize_,
        OP_LOGE(
            context_->GetNodeName(),
            "recompute_template: input shape (%ld, %ld) too large, UB required %ld > UB size %ld.",
            numM_, numN_, GetUbSize(baseN_), ubSize_),
        return ge::GRAPH_FAILED);

    // ---------- 分核 ----------
    usedCoreNum_ = std::min(numM_, totalCoreNum_);
    if (usedCoreNum_ == 0) {
        OP_LOGE(context_->GetNodeName(), "DoOpTiling failed, usedCoreNum must not be 0.");
        return ge::GRAPH_FAILED;
    }
    int64_t mPerCore = numM_ / usedCoreNum_;
    int64_t mTailCores = numM_ - usedCoreNum_ * mPerCore;
    int64_t mPerTailCore = mTailCores > 0 ? (mPerCore + 1) : mPerCore;
    int64_t mLastCore = mPerTailCore;

    // ---------- R 轴切分 ----------
    int64_t nUbLoops = Ops::Base::CeilDiv(numN_, baseN_);

    // UB 内二分折叠点（小于 baseN 的最大 2 次幂）
    // constexpr int64_t ULONG_BIT_LEN = 64;
    int64_t binAddQuotient = baseN_ <= 1 ? 0 : (1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(baseN_ - 1)));
    if (binAddQuotient == baseN_) {
        binAddQuotient /= CONST_TWO;
    }
    if (baseN_ <= CONST_TWO) {
        binAddQuotient = (baseN_ == CONST_TWO) ? CONST_ONE : CONST_ZERO;
    }

    // UB 间二分累加
    int64_t powerSplit = GetPowerSplit(baseN_, numN_);
    int64_t mainFoldCount = (static_cast<int64_t>(powerSplit) * baseN_ > numN_)
        ? 0
        : (numN_ - powerSplit * baseN_) / baseN_;
    int64_t foldTail = numN_ % baseN_;

    // ---------- 填充 tiling data ----------
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_mTailCores(mTailCores);
    tilingData_.set_numM(numM_);
    tilingData_.set_numN(numN_);
    tilingData_.set_baseM(baseM_);
    tilingData_.set_baseN(baseN_);
    tilingData_.set_mPerCore(mPerCore);
    tilingData_.set_mLastCore(mLastCore);
    tilingData_.set_nUbLoops(nUbLoops);
    tilingData_.set_binAddQuotient(binAddQuotient);
    tilingData_.set_powerSplit(powerSplit);
    tilingData_.set_mainFoldCount(mainFoldCount);
    tilingData_.set_foldTail(foldTail);
    tilingData_.set_mxBlockSize(mxBlockSize);
    tilingData_.set_nMxblockAligned(nMxblockAligned);
    tilingData_.set_nMxblockNumAlignedTwo(nMxblockNumAlignedTwo);
    tilingData_.set_nMxblockNum(nMxblockNum);
    tilingData_.set_needPadN(needPadN);
    tilingData_.set_needPadScale(needPadScale);
    tilingData_.set_scaleAlg(scaleAlg_);
    tilingData_.set_roundMode(roundMode_);
    tilingData_.set_hasInputBeta(hasInputBeta_);
    tilingData_.set_hasOutputRstd(hasOutputRstd_);
    tilingData_.set_epsilon(epsilon_);
    tilingData_.set_avgFactor(avgFactor_);

    OP_LOGI(
        context_->GetNodeName(),
        "Recompute Tiling: usedCoreNum: %ld, numM: %ld, numN: %ld, baseM: %ld, baseN: %ld, "
        "mPerCore: %ld, mLastCore: %ld, mTailCores: %ld, nUbLoops: %ld, "
        "binAddQuotient: %ld, powerSplit: %ld, mainFoldCount: %ld, foldTail: %ld, "
        "needPadN: %ld, needPadScale: %ld",
        usedCoreNum_, numM_, numN_, baseM_, baseN_,
        mPerCore, mLastCore, mTailCores, nUbLoops,
        binAddQuotient, powerSplit, mainFoldCount, foldTail,
        needPadN, needPadScale);

    return ge::GRAPH_SUCCESS;
}

uint64_t RmsNormDynamicMxQuantRecomputeTiling::GetTilingKey() const
{
    if (IsOptimizeCondition()) {
        return TILINGKEY_RECOMPUTE_OPTIMIZE;
    }
    return TILINGKEY_RECOMPUTE;
}

ge::graphStatus RmsNormDynamicMxQuantRecomputeTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(
    RmsNormDynamicMxQuant, RmsNormDynamicMxQuantRecomputeTiling, TEMPLATE_RECOMPUTE_PRIORITY);

} // namespace optiling
