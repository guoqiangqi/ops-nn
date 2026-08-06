/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_v3_transpose_recompute_tiling.cpp
 * \brief Transpose+Recompute tiling for LayerNormGradV3 (arch35/ascend950)
 *        dx uses transpose backward, gamma/beta uses recompute
 */

#include <iostream>
#include <vector>
#include "layer_norm_grad_v3_tiling.h"

namespace optiling {
constexpr static int64_t CONST_ZERO = 0;
constexpr static int64_t CONST_ONE = 1;
constexpr static int64_t CONST_TWO = 2;
constexpr static int64_t CONST_THREE = 3;
constexpr static int64_t CONST_SIX = 6;
constexpr static int64_t CONST_EIGHT = 8;
constexpr static int64_t M_TILE_MIN_SIZE = 16;
constexpr static int64_t TRANSPOSE_128B_LIMIT = 128;
constexpr static int64_t TRANSPOSE_M_THRESHOLD = 8192;

constexpr int64_t DEFAULT_GAMMA_BETA_M_FACTOR = 128;
#ifdef DAVID_FPGA
constexpr int64_t DEFAULT_GAMMA_BETA_N_FACTOR = 16;
#else
constexpr int64_t DEFAULT_GAMMA_BETA_N_FACTOR = 64;
#endif

bool LayerNormGradV3TransposeRecomputeTiling::IsCapable()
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

ge::graphStatus LayerNormGradV3TransposeRecomputeTiling::GammaBetaKernelTiling()
{
    int64_t rowSize = static_cast<int64_t>(commonParams.rowSize);
    int64_t colSize = static_cast<int64_t>(commonParams.colSize);

    int64_t mFactor = std::min(DEFAULT_GAMMA_BETA_M_FACTOR, rowSize);

    int64_t mLoop = ops::FloorDiv(rowSize, mFactor);
    int64_t mTotalLoop = ops::CeilDiv(rowSize, mFactor);
    int64_t mTail = rowSize - mLoop * mFactor;
    int64_t basicBlockLoop = FindNearestPower2(mTotalLoop);
    int64_t mainFoldCount = mLoop - basicBlockLoop;
    int64_t cacheBufferCount = CONST_ONE;
    int64_t resultCacheID = 0;
    if (basicBlockLoop != 0) {
        cacheBufferCount = ULONG_BIT_LEN - static_cast<int64_t>(__builtin_clzl(static_cast<uint64_t>(basicBlockLoop)));
        resultCacheID = GetCacheID(basicBlockLoop - 1);
    }

    int64_t nFactorBase = DEFAULT_GAMMA_BETA_N_FACTOR;
    int64_t mainBlockFactor = ops::CeilDiv(colSize, static_cast<int64_t>(commonParams.coreNum));
    mainBlockFactor = std::max(mainBlockFactor, nFactorBase);
    int64_t numBlocks = ops::CeilDiv(colSize, mainBlockFactor);
    int64_t tailBlockFactor = colSize - (numBlocks - CONST_ONE) * mainBlockFactor;
    int64_t nFactorMax = (commonParams.ubSizePlatForm / sizeof(float) - mFactor * CONST_TWO) /
                         (mFactor * CONST_SIX + CONST_THREE + cacheBufferCount * CONST_TWO);
    OP_TILING_CHECK(nFactorMax < nFactorBase,
                    OP_LOGI(context_->GetNodeName(),
                            "Transpose Recompute template is not capable. merged shape is (%lu, %lu), ub size: %luB, "
                            "mFactor: %ld, cacheBufferCount: %ld, nFactorMax: %ld.",
                            commonParams.rowSize, commonParams.colSize, commonParams.ubSizePlatForm, mFactor,
                            cacheBufferCount, nFactorMax),
                    return ge::GRAPH_PARAM_INVALID);

    int64_t nFactor = ops::FloorAlign(nFactorMax, nFactorBase);
    int64_t nLoopMain = ops::CeilDiv(mainBlockFactor, nFactor);
    int64_t nTailMain = mainBlockFactor - (nLoopMain - CONST_ONE) * nFactor;
    int64_t nLoopTail = ops::CeilDiv(tailBlockFactor, nFactor);
    int64_t nTailTail = tailBlockFactor - (nLoopTail - CONST_ONE) * nFactor;

    td_.set_gammaBetaMainBlockFactor(mainBlockFactor);
    td_.set_gammaBetaBlockDim(static_cast<int32_t>(numBlocks));
    td_.set_gammaBetaNloopMainBlock(nLoopMain);
    td_.set_gammaBetaNtailMainBlock(nTailMain);
    td_.set_gammaBetaNloopTailBlock(nLoopTail);
    td_.set_gammaBetaNtailTailBlock(nTailTail);
    td_.set_gammaBetaMtail(mTail);
    td_.set_gammaBetaBasicBlockLoop(basicBlockLoop);
    td_.set_gammaBetaMainFoldCount(mainFoldCount);
    td_.set_gammaBetaCacheBufferCount(static_cast<int32_t>(cacheBufferCount));
    td_.set_gammaBetaResultCacheID(static_cast<int32_t>(resultCacheID));
    td_.set_gammaBetaNfactor(static_cast<int32_t>(nFactor));
    td_.set_gammaBetaMfactor(static_cast<int32_t>(mFactor));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRecomputeTiling::BackwardKernelTiling()
{
    int64_t row = static_cast<int64_t>(commonParams.rowSize);
    int64_t col = static_cast<int64_t>(commonParams.colSize);
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);

    int64_t NAlign = ops::CeilAlign(col, static_cast<int64_t>(B32_BLOCK_ALIGN_NUM));
    if (commonParams.dyDtype == ge::DT_FLOAT16 || commonParams.dyDtype == ge::DT_BF16) {
        NAlign = ops::CeilAlign(col, static_cast<int64_t>(B16_BLOCK_ALIGN_NUM));
    }

    int64_t ubSizeFloat = static_cast<int64_t>(commonParams.ubSizePlatForm) / static_cast<int64_t>(FLOAT_SIZE);

    int64_t MMax = (ubSizeFloat - static_cast<int64_t>(CONST_SIX) * NAlign) /
                   (static_cast<int64_t>(24) * NAlign + static_cast<int64_t>(CONST_EIGHT));
    if (MMax < M_TILE_MIN_SIZE) {
        OP_LOGI(context_->GetNodeName(),
                "Transpose Recompute backward is not capable. MMax: %ld < %ld, col: %ld, ubSize: %luB",
                MMax, M_TILE_MIN_SIZE, col, commonParams.ubSizePlatForm);
        return ge::GRAPH_PARAM_INVALID;
    }

    int64_t MAlignUnit = static_cast<int64_t>(B32_BLOCK_ALIGN_NUM);
    if (commonParams.dyDtype == ge::DT_FLOAT16 || commonParams.dyDtype == ge::DT_BF16) {
        MAlignUnit = static_cast<int64_t>(B16_BLOCK_ALIGN_NUM);
    }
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

    float coefficient = static_cast<float>(1.0) / static_cast<float>(col);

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
    td_.set_transposeCoefficient(coefficient);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRecomputeTiling::DoOpTiling()
{
    td_.set_row(static_cast<int64_t>(commonParams.rowSize));
    td_.set_col(static_cast<int64_t>(commonParams.colSize));
    td_.set_pdxIsRequire(static_cast<int32_t>(commonParams.pdxIsRequire));
    td_.set_pdgammaIsRequire(static_cast<int32_t>(commonParams.pdgammaIsRequire));
    td_.set_pdbetaIsRequire(static_cast<int32_t>(commonParams.pdbetaIsRequire));

    ge::graphStatus statusGammaBeta = GammaBetaKernelTiling();
    OP_TILING_CHECK(statusGammaBeta != ge::GRAPH_SUCCESS, , return statusGammaBeta);

    if (commonParams.pdxIsRequire) {
        ge::graphStatus statusBackward = BackwardKernelTiling();
        OP_TILING_CHECK(statusBackward != ge::GRAPH_SUCCESS, , return statusBackward);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRecomputeTiling::GetWorkspaceSize()
{
    constexpr int64_t DEFAULT_WORKSPACE_SIZE = 16 * 1024 * 1024;
    constexpr int64_t NUM_TWO = 2;
    int64_t wsSize = static_cast<int64_t>(commonParams.coreNum) * static_cast<int64_t>(commonParams.colSize) *
                     NUM_TWO * static_cast<int64_t>(FLOAT_SIZE) + DEFAULT_WORKSPACE_SIZE;
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(wsSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3TransposeRecomputeTiling::PostTiling()
{
    int64_t numBlocks = static_cast<int64_t>(commonParams.coreNum);
    context_->SetBlockDim(numBlocks);
    context_->SetScheduleMode(SCHEDULE_MODE);
    td_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

uint64_t LayerNormGradV3TransposeRecomputeTiling::GetTilingKey() const
{
    constexpr uint64_t LNG_TRANSPOSE_RECOMPUTE_TILINGKEY = 900;
    return LNG_TRANSPOSE_RECOMPUTE_TILINGKEY;
}

REGISTER_TILING_TEMPLATE("LayerNormGradV3", LayerNormGradV3TransposeRecomputeTiling, 400);
} // namespace optiling
