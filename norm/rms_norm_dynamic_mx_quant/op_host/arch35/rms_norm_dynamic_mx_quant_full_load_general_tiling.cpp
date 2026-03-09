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
#include "tiling_base/tiling_templates_registry.h"

using namespace ge;

namespace optiling {

bool RmsNormDynamicMxQuantFullLoadGeneralTiling::IsCapable()
{
    return numN_ <= FULL_LOAD_THRESHOLD;
}

ge::graphStatus RmsNormDynamicMxQuantFullLoadGeneralTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter RmsNormDynamicMxQuantFullLoadGeneralTiling DoOpTiling.");

    mPerCore_ = (numM_ + totalCoreNum_ - 1) / totalCoreNum_;
    mLastCore_ = numM_ - (totalCoreNum_ - 1) * mPerCore_;
    usedCoreNum_ = std::min(numM_, totalCoreNum_);
    isPad_ = (numN_ % BLOCK_SIZE != 0) ? 1 : 0;
    mxScaleSize_ = numM_ * ((numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE);

    tilingData_.set_totalCoreNum(totalCoreNum_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_numM(numM_);
    tilingData_.set_numN(numN_);
    tilingData_.set_mPerCore(mPerCore_);
    tilingData_.set_mLastCore(mLastCore_);
    tilingData_.set_epsilon(epsilon_);
    tilingData_.set_dstType(dstType_);
    tilingData_.set_quantAlg(quantAlg_);
    tilingData_.set_roundMode(roundMode_);
    tilingData_.set_isOutputRstd(isOutputRstd_);
    tilingData_.set_isPad(isPad_);
    tilingData_.set_tilingKey(TILINGKEY_FULL_LOAD_GENERAL);
    tilingData_.set_mxScaleSize(mxScaleSize_);

    OP_LOGI(
        context_->GetNodeName(),
        "FullLoadGeneral Tiling: totalCoreNum: %ld, usedCoreNum: %ld, numM: %ld, numN: %ld, "
        "mPerCore: %ld, mLastCore: %ld, isPad: %ld, mxScaleSize: %ld",
        totalCoreNum_, usedCoreNum_, numM_, numN_, mPerCore_, mLastCore_, isPad_, mxScaleSize_);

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
    workspaces[0] = workspaceSize_ + Ops::Base::CeilAlign(mxScaleSize_, WORKSPACE_ALIGN_SIZE);

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(
    RmsNormDynamicMxQuant, RmsNormDynamicMxQuantFullLoadGeneralTiling, TEMPLATE_FULL_LOAD_GENERAL_PRIORITY);

} // namespace optiling
