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

bool RmsNormDynamicMxQuantFullLoadGeneralTiling::IsCapable()
{
    return numN_ <= FULL_LOAD_THRESHOLD;
}

ge::graphStatus RmsNormDynamicMxQuantFullLoadGeneralTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter RmsNormDynamicMxQuantFullLoadGeneralTiling DoOpTiling.");

    // mx quant
    int64_t mxBlockSize = MX_BLOCK_SIZE; // numN_ < blockSize ? numN_ : MX_BLOCK_SIZE;
    int64_t numNMxBlockAligned = (numN_ + MX_BLOCK_SIZE - 1) / MX_BLOCK_SIZE * MX_BLOCK_SIZE;
    int64_t hasPad = numNMxBlockAligned == numN_ ? 0 : 1;
    int64_t numNMxBlockNum = numNMxBlockAligned / MX_BLOCK_SIZE;
    int64_t numNMxBlockNumAlignedTwo = (numNMxBlockNum +1)/2*2;
    int64_t needPadScale = numNMxBlockNumAlignedTwo == numNMxBlockNum ? 0:1;

    int64_t numNMxBlockNumSplitNum = numNMxBlockNum/DIM1_BLOCK_COUNT;

    // 分核
    usedCoreNum_ = std::min(numM_, totalCoreNum_);
    int64_t mPerCore = Ops::Base::CeilDiv(numM_, usedCoreNum_);
    int64_t mLastCore = numM_ - (usedCoreNum_ - 1) * mPerCore;

    // ub切分
    int64_t mUbFactor = 1;

    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_numM(numM_);
    tilingData_.set_numN(numN_);
    tilingData_.set_mPerCore(mPerCore);
    tilingData_.set_mLastCore(mLastCore);
    tilingData_.set_mUbFactor(mUbFactor);
    tilingData_.set_mxBlockSize(mxBlockSize);
    tilingData_.set_numNMxBlockAligned(numNMxBlockAligned);
    tilingData_.set_numNMxBlockNum(numNMxBlockNum);
    tilingData_.set_numNMxBlockNumAlignedTwo(numNMxBlockNumAlignedTwo);
    tilingData_.set_numNMxBlockNumSplitNum(numNMxBlockNumSplitNum);    
    tilingData_.set_hasPad(hasPad);
    tilingData_.set_needPadScale(needPadScale);
    tilingData_.set_scaleAlg(quantAlg_);
    tilingData_.set_hasInputBeta(hasInputBeta_);
    tilingData_.set_hasOutputRstd(hasOutputRstd_);
    tilingData_.set_epsilon(epsilon_);
    tilingData_.set_avgFactor(avgFactor_);

    OP_LOGI(
        context_->GetNodeName(),
        "FullLoadGeneral Tiling: usedCoreNum: %ld, numM: %ld, numN: %ld, "
        "mPerCore: %ld, mLastCore: %ld, hasPad: %ld",
        usedCoreNum_, numM_, numN_, mPerCore, mLastCore, hasPad);

    return ge::GRAPH_SUCCESS;
}

uint64_t RmsNormDynamicMxQuantFullLoadGeneralTiling::GetTilingKey() const
{
    return TILINGKEY_FULL_LOAD_GENERAL;
}

ge::graphStatus RmsNormDynamicMxQuantFullLoadGeneralTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_ ;//+ Ops::Base::CeilAlign(mxScaleSize_, WORKSPACE_ALIGN_SIZE);

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(
    RmsNormDynamicMxQuant, RmsNormDynamicMxQuantFullLoadGeneralTiling, TEMPLATE_FULL_LOAD_GENERAL_PRIORITY);

} // namespace optiling
