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
constexpr static int64_t CONST_ZERO = 0;
constexpr static int64_t CONST_ONE = 1;
constexpr static int64_t CONST_TWO = 2;
constexpr static int64_t CONST_THREE = 3;
constexpr static int64_t CONST_SIX = 6;
constexpr static int64_t CONST_EIGHT = 8;
constexpr static int64_t CONST_SIXTEEN = 16;
constexpr static int64_t MAX_CORE_NUM = 64;
constexpr static int64_t M_TILE_MIN_SIZE = 16;
constexpr static int64_t TRANSPOSE_128B_LIMIT = 128;
constexpr static int64_t TRANSPOSE_M_THRESHOLD = 8192;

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

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::GammaBetaKernelTiling()
{
    constexpr static int64_t gammaBetaMfactor = 64;
    constexpr static int64_t gammaBetaNfactor = 64;

    int64_t row = static_cast<int64_t>(commonParams.rowSize);
    int64_t col = static_cast<int64_t>(commonParams.colSize);
    int64_t blockNum = static_cast<int64_t>(commonParams.coreNum);
    blockNum = std::min(MAX_CORE_NUM, blockNum);
    int64_t blocksNeeded = ops::CeilDiv(row, gammaBetaMfactor);
    int64_t usableBlocks = std::min(blocksNeeded, blockNum);

    int64_t mPerBlock = ops::FloorDiv(row, usableBlocks);
    int64_t remainder = row - usableBlocks * mPerBlock;

    int64_t nLoop = ops::FloorDiv(col, gammaBetaNfactor);
    int64_t nTail = col - nLoop * gammaBetaNfactor;

    int64_t nFactorBlockAligned = ops::CeilAlign(static_cast<int64_t>(gammaBetaNfactor * sizeof(float)),
                                                 static_cast<int64_t>(commonParams.blockSize)) /
                                   sizeof(float);
    int64_t mFactorBlockAligned = ops::CeilAlign(static_cast<int64_t>(gammaBetaMfactor * sizeof(float)),
                                                 static_cast<int64_t>(commonParams.blockSize)) /
                                   sizeof(float);

    int64_t mToProcessMainBlock = mPerBlock + 1;
    int64_t mToProcessTailBlock = mPerBlock;

    int64_t mLoopMainBlock = ops::FloorDiv(mToProcessMainBlock, gammaBetaMfactor);
    int64_t mTotalLoopMainBlock = ops::CeilDiv(mToProcessMainBlock, gammaBetaMfactor);
    int64_t mTailMainBlock = mToProcessMainBlock - mLoopMainBlock * gammaBetaMfactor;
    int64_t basicBlockLoopMainBlock = FindNearestPower2(mTotalLoopMainBlock);
    int64_t mainFoldCountMainBlock = mLoopMainBlock - basicBlockLoopMainBlock;

    int64_t cacheBufferCountMainBlock = 1;
    int64_t resultCacheIDMainBlock = 0;
    if (basicBlockLoopMainBlock != 0) {
        cacheBufferCountMainBlock = ULONG_BIT_LEN - static_cast<int64_t>(
                                                        __builtin_clzl(static_cast<uint64_t>(basicBlockLoopMainBlock)));
        resultCacheIDMainBlock = GetCacheID(basicBlockLoopMainBlock - 1);
    }

    int64_t mLoopTailBlock = ops::FloorDiv(mToProcessTailBlock, gammaBetaMfactor);
    int64_t mTotalLoopTailBlock = ops::CeilDiv(mToProcessTailBlock, gammaBetaMfactor);
    int64_t mTailTailBlock = mToProcessTailBlock - mLoopTailBlock * gammaBetaMfactor;
    int64_t basicBlockLoopTailBlock = FindNearestPower2(mTotalLoopTailBlock);
    int64_t mainFoldCountTailBlock = mLoopTailBlock - basicBlockLoopTailBlock;

    int64_t cacheBufferCountTailBlock = 1;
    int64_t resultCacheIDTailBlock = 0;
    if (basicBlockLoopTailBlock != 0) {
        cacheBufferCountTailBlock = ULONG_BIT_LEN - static_cast<int64_t>(
                                                        __builtin_clzl(static_cast<uint64_t>(basicBlockLoopTailBlock)));
        resultCacheIDTailBlock = GetCacheID(basicBlockLoopTailBlock - 1);
    }

    int64_t ubSizeNeed = (gammaBetaMfactor * gammaBetaNfactor * CONST_SIX + gammaBetaMfactor * CONST_TWO +
                          gammaBetaNfactor * CONST_THREE + gammaBetaNfactor * cacheBufferCountMainBlock * CONST_TWO) *
                         sizeof(float);
    OP_TILING_CHECK(ubSizeNeed > static_cast<int64_t>(commonParams.ubSizePlatForm),
                    OP_LOGI(context_->GetNodeName(),
                            "Transpose RegBase template is not capable. merged shape is (%lu, %lu), ub size: %luB, "
                            "ubSizeNeed: %ldB for gamma beta compute.",
                            commonParams.rowSize, commonParams.colSize, commonParams.ubSizePlatForm, ubSizeNeed),
                    return ge::GRAPH_PARAM_INVALID);

    int64_t mLoopStg2 = ops::FloorDiv(usableBlocks, gammaBetaMfactor);
    int64_t mTotalLoopStg2 = ops::CeilDiv(usableBlocks, gammaBetaMfactor);
    int64_t mTailStg2 = usableBlocks - mLoopStg2 * gammaBetaMfactor;
    int64_t mBasicBlockLoopStg2 = FindNearestPower2(mTotalLoopStg2);
    int64_t mMainFoldCountStg2 = mTotalLoopStg2 - mBasicBlockLoopStg2;
    int64_t mResultCacheIDStg2 = 0;
    if (mBasicBlockLoopStg2 != 0) {
        mResultCacheIDStg2 = GetCacheID(mBasicBlockLoopStg2 - 1);
    }
    OP_TILING_CHECK(cacheBufferCountMainBlock < mBasicBlockLoopStg2,
                    OP_LOGI(context_->GetNodeName(),
                            "Transpose RegBase template is not capable. merged shape is (%lu, %lu), ub size: %luB, "
                            "betaGammaCacheBufferCount: %ld, betaGammaCacheBufferCountStg2: %ld.",
                            commonParams.rowSize, commonParams.colSize, commonParams.ubSizePlatForm,
                            cacheBufferCountMainBlock, mBasicBlockLoopStg2),
                    return ge::GRAPH_PARAM_INVALID);

    td_.set_gammaBetaUsableBlocks(usableBlocks);
    td_.set_gammaBetaMPerBlock(mPerBlock);
    td_.set_gammaBetaMReminder(remainder);
    td_.set_gammaBetaNloop(nLoop);
    td_.set_gammaBetaNtail(nTail);
    td_.set_gammaBetaMfactorBlockAligned(mFactorBlockAligned);
    td_.set_gammaBetaNfactorBlockAligned(nFactorBlockAligned);

    td_.set_gammabetaMToProcessMainBlock(mToProcessMainBlock);
    td_.set_gammabetaMLoopMainBlock(mLoopMainBlock);
    td_.set_gammabetaMTotalLoopMainBlock(mTotalLoopMainBlock);
    td_.set_gammabetaMTailMainBlock(mTailMainBlock);
    td_.set_gammabetaBasicBlockLoopMainBlock(basicBlockLoopMainBlock);
    td_.set_gammabetaMainFoldCountMainBlock(mainFoldCountMainBlock);
    td_.set_gammabetaCacheBufferCountMainBlock(cacheBufferCountMainBlock);
    td_.set_gammabetaResultCacheIDMainBlock(resultCacheIDMainBlock);

    td_.set_gammabetaMToProcessTailBlock(mToProcessTailBlock);
    td_.set_gammabetaMLoopTailBlock(mLoopTailBlock);
    td_.set_gammabetaMTotalLoopTailBlock(mTotalLoopTailBlock);
    td_.set_gammabetaMTailTailBlock(mTailTailBlock);
    td_.set_gammabetaBasicBlockLoopTailBlock(basicBlockLoopTailBlock);
    td_.set_gammabetaMainFoldCountTailBlock(mainFoldCountTailBlock);
    td_.set_gammabetaCacheBufferCountTailBlock(cacheBufferCountTailBlock);
    td_.set_gammabetaResultCacheIDTailBlock(resultCacheIDTailBlock);

    td_.set_gammaBetaMTailStg2(mTailStg2);
    td_.set_gammaBetaMBasicBlockLoopStg2(mBasicBlockLoopStg2);
    td_.set_gammaBetaMMainFoldCountStg2(mMainFoldCountStg2);
    td_.set_gammaBetaMResultCacheIDStg2(mResultCacheIDStg2);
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

    int64_t ubSizeFloat = static_cast<int64_t>(commonParams.ubSizePlatForm) / static_cast<int64_t>(FLOAT_SIZE);

    int64_t MMax = (ubSizeFloat - static_cast<int64_t>(CONST_SIX) * NAlign) /
                   (static_cast<int64_t>(24) * NAlign + static_cast<int64_t>(CONST_EIGHT));
    if (MMax < M_TILE_MIN_SIZE) {
        OP_LOGI(context_->GetNodeName(),
                "Transpose RegBase backward is not capable. MMax: %ld < %ld, col: %ld, ubSize: %luB",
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

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::DoOpTiling()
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

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::GetWorkspaceSize()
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

ge::graphStatus LayerNormGradV3TransposeRegBaseTiling::PostTiling()
{
    int64_t numBlocks = static_cast<int64_t>(commonParams.coreNum);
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
