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
 * \file rms_norm_dynamic_mx_quant_split_axis_optimize_tiling.cpp
 * \brief RmsNormDynamicMxQuant SplitAxis Optimize tiling implementation
 */

#include "rms_norm_dynamic_mx_quant_tiling_arch35.h"
#include "tiling_base/tiling_templates_registry.h"

using namespace ge;

namespace optiling {

bool RmsNormDynamicMxQuantSplitAxisOptimizeTiling::IsCapable()
{
    if (!IsOptimizeCondition()) {
        return false;
    }
    return numN_ > FULL_LOAD_THRESHOLD;
}

ge::graphStatus RmsNormDynamicMxQuantSplitAxisOptimizeTiling::CalShapeAlign(int64_t& nAlignNum)
{
    mAlignSize_ = ((numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    mAlignBlockSize_ = (numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE;

    nAlignNum = N_ALIGN128;
    if (numM_ <= N_ALIGN32) {
        nAlignNum = N_ALIGN32;
    } else if (numM_ <= N_ALIGN64) {
        nAlignNum = N_ALIGN64;
    }

    nAlignSize_ = ((numM_ + nAlignNum - 1) / nAlignNum) * nAlignNum;
    nAlignBlockSize_ = (numM_ + nAlignNum - 1) / nAlignNum;

    mAlignGroupSize_ = (numN_ + BLOCK_SIZE * 2 - 1) / (BLOCK_SIZE * 2);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormDynamicMxQuantSplitAxisOptimizeTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter RmsNormDynamicMxQuantSplitAxisOptimizeTiling DoOpTiling.");

    int64_t nAlignNum = 0;
    CalShapeAlign(nAlignNum);

    quantAxisIsOdd_ = numN_ % 2;
    totalGroupNum_ = numM_ * ((numN_ + BLOCK_SIZE * 2 - 1) / (BLOCK_SIZE * 2));

    numBlocks_ = (numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mPerCore_ = (numM_ + totalCoreNum_ - 1) / totalCoreNum_;
    mLastCore_ = numM_ - (totalCoreNum_ - 1) * mPerCore_;
    usedCoreNum_ = std::min(numM_, totalCoreNum_);
    isPad_ = (numN_ % BLOCK_SIZE != 0) ? 1 : 0;

    int64_t maxUbAvailable = (ubSize_ - RESERVED_UB_SIZE) / DOUBLE_BUFFER / BYTES_OF_INPUT_TYPE / 4;
    ubFactor_ = std::min(maxUbAvailable, numN_);
    ubFactor_ = (ubFactor_ / BLOCK_SIZE) * BLOCK_SIZE;
    if (ubFactor_ == 0) {
        ubFactor_ = BLOCK_SIZE;
    }
    ubLoop_ = (numN_ + ubFactor_ - 1) / ubFactor_;
    ubFactorTail_ = numN_ % ubFactor_;
    if (ubFactorTail_ == 0) {
        ubFactorTail_ = ubFactor_;
    }
    mxScaleSize_ = numM_ * ((numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE);

    groupPerCore_ = (totalGroupNum_ + usedCoreNum_ - 1) / usedCoreNum_;
    groupPerTail_ = totalGroupNum_ - (usedCoreNum_ - 1) * groupPerCore_;

    tilingData_.set_totalCoreNum(totalCoreNum_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_numM(numM_);
    tilingData_.set_numN(numN_);
    tilingData_.set_numBlocks(numBlocks_);
    tilingData_.set_mPerCore(mPerCore_);
    tilingData_.set_mLastCore(mLastCore_);
    tilingData_.set_ubFactor(ubFactor_);
    tilingData_.set_ubLoop(ubLoop_);
    tilingData_.set_ubFactorTail(ubFactorTail_);
    tilingData_.set_mAlignSize(mAlignSize_);
    tilingData_.set_nAlignSize(nAlignSize_);
    tilingData_.set_mAlignBlockSize(mAlignBlockSize_);
    tilingData_.set_nAlignBlockSize(nAlignBlockSize_);
    tilingData_.set_mAlignGroupSize(mAlignGroupSize_);
    tilingData_.set_quantAxisIsOdd(quantAxisIsOdd_);
    tilingData_.set_totalGroupNum(totalGroupNum_);
    tilingData_.set_groupPerCore(groupPerCore_);
    tilingData_.set_groupPerTail(groupPerTail_);
    tilingData_.set_epsilon(epsilon_);
    tilingData_.set_dstType(dstType_);
    tilingData_.set_quantAlg(quantAlg_);
    tilingData_.set_roundMode(roundMode_);
    tilingData_.set_isOutputRstd(isOutputRstd_);
    tilingData_.set_isPad(isPad_);
    tilingData_.set_tilingKey(TILINGKEY_SPLIT_AXIS_OPTIMIZE);
    tilingData_.set_mxScaleSize(mxScaleSize_);

    OP_LOGI(
        context_->GetNodeName(),
        "SplitAxisOptimize Tiling: totalCoreNum: %ld, usedCoreNum: %ld, numM: %ld, numN: %ld, "
        "numBlocks: %ld, mPerCore: %ld, mLastCore: %ld, ubFactor: %ld, ubLoop: %ld, ubFactorTail: %ld, "
        "mAlignSize: %ld, nAlignSize: %ld, mAlignBlockSize: %ld, nAlignBlockSize: %ld, mAlignGroupSize: %ld, "
        "quantAxisIsOdd: %ld, totalGroupNum: %ld, groupPerCore: %ld, groupPerTail: %ld, "
        "isPad: %ld, mxScaleSize: %ld",
        totalCoreNum_, usedCoreNum_, numM_, numN_, numBlocks_, mPerCore_, mLastCore_, ubFactor_, ubLoop_, ubFactorTail_,
        mAlignSize_, nAlignSize_, mAlignBlockSize_, nAlignBlockSize_, mAlignGroupSize_, quantAxisIsOdd_, totalGroupNum_,
        groupPerCore_, groupPerTail_, isPad_, mxScaleSize_);

    return ge::GRAPH_SUCCESS;
}

uint64_t RmsNormDynamicMxQuantSplitAxisOptimizeTiling::GetTilingKey() const
{
    return TILINGKEY_SPLIT_AXIS_OPTIMIZE;
}

ge::graphStatus RmsNormDynamicMxQuantSplitAxisOptimizeTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_ + Ops::Base::CeilAlign(mxScaleSize_, WORKSPACE_ALIGN_SIZE);

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(
    RmsNormDynamicMxQuant, RmsNormDynamicMxQuantSplitAxisOptimizeTiling, TEMPLATE_SPLIT_AXIS_OPTIMIZE_PRIORITY);

} // namespace optiling
