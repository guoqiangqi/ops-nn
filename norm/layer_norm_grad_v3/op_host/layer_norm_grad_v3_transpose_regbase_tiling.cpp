/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_v3_transpose_regbase_tiling.cpp
 * \brief Transpose RegBase tiling for LayerNormGradV3 (arch35/ascend950)
 */

#include <iostream>
#include <vector>
#include "layer_norm_grad_v3_tiling.h"

namespace optiling {
constexpr static int64_t M_TILE_MIN_SIZE = 16;
constexpr static int64_t TRANSPOSE_128B_LIMIT = 128;
constexpr static int64_t TRANSPOSE_M_THRESHOLD = 256;
constexpr static int64_t GAMMA_BETA_M_ALIGN_MAX = 512;
constexpr static int64_t GAMMA_BETA_M_ALIGN_MIN = 64;

bool LayerNormGradV3TransposeRegBaseTiling::IsCapable()
{
    if (!commonParams.isRegBase) {
        return false;
    }
    uint64_t dtypeSize = (commonParams.dyDtype == ge::DT_FLOAT) ? FLOAT_SIZE : HALF_SIZE;
    uint64_t colBytes = commonParams.colSize * dtypeSize;
    if (colBytes > TRANSPOSE_128B_LIMIT) {
        return false;
    }
    int64_t row = static_cast<int64_t>(commonParams.rowSize);
    if (row <= TRANSPOSE_M_THRESHOLD) {
        return false;
    }
    return true;
}

// 给定MAlign候选，计算UB空间限制下的MMax
// MMax = (UB - 16*N - 8*N*count) / (28*N + 24)，其中count由MAlign推导
int64_t LayerNormGradV3TransposeRegBaseTiling::CalcGammaBetaMMax(
    int64_t mAlign, int64_t row, int64_t coreNum, int64_t nAlign, int64_t ubSize)
{
    // 基于mAlign计算多核切分，得到主核totalRounds
    int64_t maxBlockDim = row / mAlign;
    int64_t blockDim = std::min(coreNum, maxBlockDim);
    if (blockDim < 1) {
        blockDim = 1;
    }
    int64_t mPerCore = row / blockDim;
    int64_t mainCoreM = mPerCore + (row % blockDim > 0 ? 1 : 0); // 主核比尾核多1行
    int64_t mainCoreLoop = mainCoreM / mAlign;
    int64_t mainCoreTail = mainCoreM % mAlign;
    int64_t totalRounds = mainCoreLoop + (mainCoreTail > 0 ? 1 : 0); // 主核总迭代轮数

    // 二分累加参数：basicBlockLoop是totalRounds向下取最近的2的幂
    int64_t basicBlockLoop = FindNearestPower2(totalRounds);
    // cacheBufferCount = 2的幂次（1~64），即UB中cache buffer的存活层数
    int64_t count = 1;
    if (basicBlockLoop != 0) {
        count = ULONG_BIT_LEN - static_cast<int64_t>(
            __builtin_clzl(static_cast<uint64_t>(basicBlockLoop)));
    }

    // 代入UB空间公式，返回当前mAlign+count约束下的MMax
    return (ubSize - 16 * nAlign - 8 * nAlign * count) / (28 * nAlign + 24);
}

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::GammaBetaKernelTiling()
{
    int64_t row = static_cast<int64_t>(commonParams.rowSize);
    int64_t col = static_cast<int64_t>(commonParams.colSize);
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);

    // Step1: N轴对齐，fp32按8对齐，fp16/bf16按16对齐
    int64_t NAlign = ops::CeilAlign(col, static_cast<int64_t>(B32_BLOCK_ALIGN_NUM));
    if (commonParams.dyDtype == ge::DT_FLOAT16 || commonParams.dyDtype == ge::DT_BF16) {
        NAlign = ops::CeilAlign(col, static_cast<int64_t>(B16_BLOCK_ALIGN_NUM));
    }

    // Step2: 二分查找最大可行MAlign（64的倍数，区间[64, 32*64]即[64, 2048]）
    // 循环依赖：MMax = (UB - 16*N - 8*N*count) / (28*N + 24)，其中count依赖MAlign
    // 解法：对每个MAlign候选，先算多核切分得到主核totalRounds，再算basicBlockLoop和count，
    //       最后用count代入公式算MMax，验证MMax >= MAlign是否成立
    constexpr int64_t M_ALIGN_UNIT = 64;
    constexpr int64_t M_ALIGN_MAX = 32 * M_ALIGN_UNIT; // 2048
    int64_t lo = 1; // 二分下界（unit为单位），0表示未找到可行值
    int64_t hi = M_ALIGN_MAX / M_ALIGN_UNIT;
    int64_t bestUnit = 0;

    // 二分查找：MMax >= candidate 说明candidate可行，尝试更大的值
    while (lo <= hi) {
        int64_t mid = (lo + hi) / 2;
        int64_t candidate = mid * M_ALIGN_UNIT;
        int64_t mMax = CalcGammaBetaMMax(candidate, row, coreNum, NAlign, ubSize);
        if (mMax >= candidate) {
            bestUnit = mid;  // 可行，记录并尝试更大
            lo = mid + 1;
        } else {
            hi = mid - 1;    // 不可行，缩小
        }
    }

    // bestUnit为0表示连最小MAlign(64)都无法满足，UB空间不足
    if (bestUnit == 0) {
        OP_LOGI(context_->GetNodeName(),
                "Transpose RegBase gamma_beta is not capable. col: %ld, ubSize: %luB",
                col, commonParams.ubSizePlatForm);
        return ge::GRAPH_PARAM_INVALID;
    }

    int64_t MAlign = bestUnit * M_ALIGN_UNIT;

    // Step3: 基于最终MAlign计算多核切分
    int64_t maxBlockDim = row / MAlign;
    int64_t blockDim = std::min(coreNum, maxBlockDim);
    if (blockDim < 1) {
        blockDim = 1;
    }

    int64_t mPerCore = row / blockDim;
    int64_t remainder = row % blockDim;

    int64_t mainCoreNum = remainder;
    int64_t tailCoreNum = blockDim - remainder;
    int64_t mainCoreM = mPerCore + 1;
    int64_t tailCoreM = mPerCore;

    int64_t mainCoreLoop = mainCoreM / MAlign;
    int64_t mainCoreTail = mainCoreM % MAlign;

    int64_t tailCoreLoop = tailCoreM / MAlign;
    int64_t tailCoreTail = tailCoreM % MAlign;

    if (mainCoreNum == 0) {
        mainCoreNum = blockDim;
        mainCoreLoop = tailCoreLoop;
        mainCoreTail = tailCoreTail;
        tailCoreNum = 0;
        tailCoreLoop = 0;
        tailCoreTail = 0;
    }

    td_.set_gammaBetaNAlign(NAlign);
    td_.set_gammaBetaMAlign(MAlign);
    td_.set_gammaBetaMainCoreNum(mainCoreNum);
    td_.set_gammaBetaMainCoreLoop(mainCoreLoop);
    td_.set_gammaBetaMainCoreMainBlockSize(MAlign);
    td_.set_gammaBetaMainCoreTailBlockSize(mainCoreTail);
    td_.set_gammaBetaTailCoreNum(tailCoreNum);
    td_.set_gammaBetaTailCoreLoop(tailCoreLoop);
    td_.set_gammaBetaTailCoreMainBlockSize(MAlign);
    td_.set_gammaBetaTailCoreTailBlockSize(tailCoreTail);
    td_.set_gammaBetaBlockDim(blockDim);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::BackwardKernelTiling()
{
    int64_t row = static_cast<int64_t>(commonParams.rowSize);
    int64_t col = static_cast<int64_t>(commonParams.colSize);
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);

    int64_t NAlign = ops::CeilAlign(col, static_cast<int64_t>(B32_BLOCK_ALIGN_NUM));
    if (commonParams.dyDtype == ge::DT_FLOAT16 || commonParams.dyDtype == ge::DT_BF16) {
        NAlign = ops::CeilAlign(col, static_cast<int64_t>(B16_BLOCK_ALIGN_NUM));
    }

    int64_t MMax = (static_cast<int64_t>(commonParams.ubSizePlatForm) - 4 * NAlign) /
                   (28 * NAlign + 28);
    if (MMax < M_TILE_MIN_SIZE) {
        OP_LOGI(context_->GetNodeName(),
                "Transpose RegBase backward is not capable. MMax: %ld < %ld, col: %ld, ubSize: %luB",
                MMax, M_TILE_MIN_SIZE, col, commonParams.ubSizePlatForm);
        return ge::GRAPH_PARAM_INVALID;
    }

    int64_t MAlignUnit = static_cast<int64_t>(B16_BLOCK_ALIGN_NUM);
    int64_t MAlign = ops::FloorAlign(MMax, MAlignUnit);
    if (MAlign < M_TILE_MIN_SIZE) {
        MAlign = M_TILE_MIN_SIZE;
    }

    int64_t blockFormer = ops::CeilDiv(row, coreNum);
    int64_t blockDim = ops::CeilDiv(row, blockFormer);

    while (blockFormer < M_TILE_MIN_SIZE && blockDim > 1) {
        blockDim--;
        blockFormer = ops::CeilDiv(row, blockDim);
    }

    int64_t blockTail = row - (blockDim - 1) * blockFormer;

    int64_t mLoopMain = blockFormer / MAlign;
    int64_t mTailMain = blockFormer - mLoopMain * MAlign;

    int64_t mLoopTail = blockTail / MAlign;
    int64_t mTailTail = blockTail - mLoopTail * MAlign;

    td_.set_transposeNfactorBlockAligned(NAlign);
    td_.set_transposeMfactorBlockAligned(MAlign);
    td_.set_transposeMAlign(MAlign);
    td_.set_transposeBlockFormer(blockFormer);
    td_.set_transposeBlockTail(blockTail);
    td_.set_transposeMLoopMain(mLoopMain);
    td_.set_transposeMLoopTail(mLoopTail);
    td_.set_transposeMTailMain(mTailMain);
    td_.set_transposeMTailTail(mTailTail);
    td_.set_transposeBlockDim(blockDim);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::DoOpTiling()
{
    td_.set_row(static_cast<int64_t>(commonParams.rowSize));
    td_.set_col(static_cast<int64_t>(commonParams.colSize));
    td_.set_pdxIsRequire(static_cast<int32_t>(commonParams.pdxIsRequire));
    td_.set_pdgammaIsRequire(static_cast<int32_t>(commonParams.pdgammaIsRequire));
    td_.set_pdbetaIsRequire(static_cast<int32_t>(commonParams.pdbetaIsRequire));

    if (commonParams.pdgammaIsRequire || commonParams.pdbetaIsRequire) {
        ge::graphStatus statusGammaBeta = GammaBetaKernelTiling();
        OP_TILING_CHECK(statusGammaBeta != ge::GRAPH_SUCCESS, , return statusGammaBeta);
    }

    if (commonParams.pdxIsRequire) {
        ge::graphStatus statusBackward = BackwardKernelTiling();
        OP_TILING_CHECK(statusBackward != ge::GRAPH_SUCCESS, , return statusBackward);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::GetWorkspaceSize()
{
    constexpr int64_t DEFAULT_WORKSPACE_SIZE = 16 * 1024 * 1024;
    constexpr int64_t NUM_TWO = 2;
    int64_t gammaBetaBlockDim = td_.get_gammaBetaBlockDim();
    int64_t gammaBetaNAlign = td_.get_gammaBetaNAlign();
    int64_t wsSize = gammaBetaBlockDim * gammaBetaNAlign * NUM_TWO *
                     static_cast<int64_t>(FLOAT_SIZE) + DEFAULT_WORKSPACE_SIZE;
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(wsSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::PostTiling()
{
    int64_t gammaBetaBlockDim = td_.get_gammaBetaBlockDim();
    int64_t backwardBlockDim = td_.get_transposeBlockDim();
    int64_t numBlocks = std::max(gammaBetaBlockDim, backwardBlockDim);
    context_->SetBlockDim(numBlocks);
    context_->SetScheduleMode(SCHEDULE_MODE);
    td_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

uint64_t LayerNormGradV3TransposeRegBaseTiling::GetTilingKey() const
{
    constexpr uint64_t LNG_TRANSPOSE_REGBASE_TILINGKEY = 800;
    return LNG_TRANSPOSE_REGBASE_TILINGKEY;
}

REGISTER_TILING_TEMPLATE("LayerNormGradV3", LayerNormGradV3TransposeRegBaseTiling, 500);
} // namespace optiling
