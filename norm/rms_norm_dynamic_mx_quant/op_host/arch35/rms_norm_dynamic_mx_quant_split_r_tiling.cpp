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
 * \file rms_norm_dynamic_mx_quant_full_load_general_tiling.cpp
 * \brief RmsNormDynamicMxQuant FullLoad General tiling implementation
 */

#include "rms_norm_dynamic_mx_quant_tiling_arch35.h"

using namespace ge;

namespace optiling {

bool RmsNormDynamicMxQuantSplitRTiling::IsCapable()
{
    // return numN_ <= FULL_LOAD_THRESHOLD;
    return true;
}

int64_t RmsNormDynamicMxQuantSplitRTiling::ComputeTotalBufSize(int64_t mFactor, int64_t nFactor)
{
    // uint32_t bufferNum = computeTotalBufSizeParam.bufferNum;
    // ge::DataType dtype = computeTotalBufSizeParam.dtype;
    // uint32_t dtypeSizeX = computeTotalBufSizeParam.dtypeSizeX;
    // uint32_t dtypeSizeGamma = computeTotalBufSizeParam.dtypeSizeGamma;
    // uint32_t length = computeTotalBufSizeParam.length;
    // bool split = computeTotalBufSizeParam.split;

    // // queBuferSize: 计算搬运需要空间大小
    // uint32_t queBufSize = bufferNum * length * dtypeSizeX * MULTI_FACTOR_2 + bufferNum * length * dtypeSizeGamma +
    //                       FLOAT_PER_REAPEAT * bufferNum * FLOAT_BYTE_SIZE;
    // uint32_t tmpBufSize = 0; // tmpBufSize: UB内需要临时空间大小

    // tmpBufSize = length * FLOAT_BYTE_SIZE;
    // return queBufSize + tmpBufSize + RETAINED_SIZE;
    return 0;
}

ge::graphStatus RmsNormDynamicMxQuantSplitRTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter RmsNormDynamicMxQuantSplitRTiling DoOpTiling.");

    // 分核
    usedCoreNum_ = std::min(numM_, totalCoreNum_);
    int64_t mPerCore = numM_ / usedCoreNum_;
    int64_t mTailCores = numM_ - usedCoreNum_ * mPerCore;
    int64_t mPerTailCore = mTailCores > 0 ? (mPerCore + 1) : mPerCore;

    // ub
    constexpr int64_t mFactorDefault = 64;
    constexpr int64_t nFactorDefault = 256; // mx aligned  ub aligned
    int64_t mFactor = mFactorDefault < mPerTailCore ? mFactorDefault : mPerTailCore;

    int64_t nAligned256 = (numN_ + nFactorDefault - 1) / nFactorDefault * nFactorDefault;

    // int64_t nFactor = 32;
    // while (ComputeTotalBufSize(mFactor, nFactor) < ubSize_) {
    //     nFactor *= 2;
    // }
    int64_t nFactor = 256;

    int64_t nTail = numN_ % nFactor;

    int64_t nTailMxblockAligned = (nTail + 31) / 32 * 32;

    int64_t nLoop = 1UL;
    while (nLoop * 2 * nFactor <= numN_) {
        nLoop *= 2;
    }

    // mx quant
    int64_t mxBlockSize = MX_BLOCK_SIZE;
    int64_t nMxblockAligned = (numN_ + mxBlockSize - 1) / mxBlockSize * mxBlockSize;
    int64_t needPadN = nMxblockAligned == numN_ ? 0 : 1;
    int64_t nMxblockNum = nMxblockAligned / mxBlockSize;
    int64_t nMxblockNumAlignedTwo = (nMxblockNum + 1) / 2 * 2;
    int64_t needPadScale = nMxblockNumAlignedTwo == nMxblockNum ? 0 : 1;

    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_mTailCores(mTailCores);
    tilingData_.set_numM(numM_);
    tilingData_.set_numN(numN_);
    tilingData_.set_mPerCore(mPerCore);
    tilingData_.set_mFactor(mFactor);
    tilingData_.set_nFactor(nFactor);
    tilingData_.set_nLoop(nLoop);
    tilingData_.set_nTailMxblockAligned(nTailMxblockAligned);

    tilingData_.set_nAligned256(nAligned256);
    tilingData_.set_nMxblockAligned(nMxblockAligned);
    tilingData_.set_nMxblockNum(nMxblockNum);
    tilingData_.set_nMxblockNumAlignedTwo(nMxblockNumAlignedTwo);
    tilingData_.set_mxBlockSize(mxBlockSize);
    // tilingData_.set_totalNMxBlockAligned(totalNMxBlockAligned);
    // tilingData_.set_nMxblockNumAlignedTwo(nMxblockNumAlignedTwo);
    // tilingData_.set_totalNMxBlockNum(totalNMxBlockNum);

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
        "SplitR Tiling: usedCoreNum: %ld, numM: %ld, numN: %ld, "
        "mPerCore: %ld, mTailCores: %ld, needPadN: %ld, mFactor: %ld, nFactor: %ld, nLoop: %ld",
        usedCoreNum_, numM_, numN_, mPerCore, mTailCores, needPadN, mFactor, nFactor, nLoop);

    return ge::GRAPH_SUCCESS;
}

uint64_t RmsNormDynamicMxQuantSplitRTiling::GetTilingKey() const
{
    if (IsOptimizeCondition()) {
        return TILING_KEY_SPLIT_R_OPTIMIZE;
    }
    return TILING_KEY_SPLIT_R_GENERAL;
}

ge::graphStatus RmsNormDynamicMxQuantSplitRTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(RmsNormDynamicMxQuant, RmsNormDynamicMxQuantSplitRTiling, TEMPLATE_SPLIT_R_PRIORITY);

} // namespace optiling
