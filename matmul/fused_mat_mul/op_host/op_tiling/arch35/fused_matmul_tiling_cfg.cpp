/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_matmul_tiling_cfg.cc
 * \brief
 */

#include "fused_matmul_tiling_cfg.h"
#include "fused_matmul_common.h"
#include "matmul/fused_mat_mul/op_kernel/arch35/fused_mat_mul_tilingkey.h"

#include "error_util.h"

namespace optiling {
using namespace matmul_v3_advanced;
// bmm tiling key bit width, define in batch_mat_mul_v3_tiling_key.h
constexpr uint64_t TRANS_A_LSB = 4;
constexpr uint64_t TRANS_B_LSB = 6;

ge::graphStatus FusedMatMulTilingCfg::Update(const TilingResult& tiling)
{
    OP_TILING_CHECK(
        SetTilingData(tiling) == ge::GRAPH_FAILED,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "set tiling data failed!"), return ge::GRAPH_FAILED);
    context_->SetBlockDim(tiling.blockDim);

    uint64_t newTilingKey = 0;
    UpdateTilingKey(tiling.tilingKey, newTilingKey);
    context_->SetTilingKey(newTilingKey);

    if (tiling.workspaceSize.size() > 0) {
        size_t* workspaces = context_->GetWorkspaceSizes(1); // set workapce
        OP_TILING_CHECK(
            workspaces == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "workspace is nullptr"),
            return ge::GRAPH_FAILED);
        workspaces[0] = tiling.workspaceSize[0];
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulTilingCfg::GetTranMode(const uint64_t tilingKey, uint64_t& transMode)
{
    uint64_t transA = (tilingKey & (static_cast<uint64_t>(1) << TRANS_A_LSB)) >> TRANS_A_LSB;
    uint64_t transB = (tilingKey & (static_cast<uint64_t>(1) << TRANS_B_LSB)) >> TRANS_B_LSB;
    transMode = transA + (transB << 1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulTilingCfg::GetOpTypeValue(const uint64_t tilingKey, uint64_t& opTypeValue)
{
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType_ = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    opTypeValue = static_cast<uint64_t>(FUSED_OP_TYPE_MAP.at(opType_));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulTilingCfg::UpdateTilingKey(const uint64_t tilingKey, uint64_t& newTilingKey)
{
    uint64_t transMode = 0;
    GetTranMode(tilingKey, transMode);
    uint64_t opTypeValue = 0;
    GetOpTypeValue(tilingKey, opTypeValue);
    newTilingKey = transMode + (opTypeValue << TRANS_MODE_BIT_WIDTH);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulTilingCfg::SetTilingData(const TilingResult& tiling)
{
    OP_TILING_CHECK(
        context_->GetRawTilingData() == nullptr,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "GetRawTilingData() is nullptr"), return ge::GRAPH_FAILED);
    for (uint64_t i = 0; i < TILINGDATA_SPLIT_NUM; ++i) {
        errno_t ret = memcpy_s(
            (uint8_t*)context_->GetRawTilingData()->GetData() + i * TILINGDATA_OFFSET,
            context_->GetRawTilingData()->GetCapacity() - i * TILINGDATA_OFFSET, tiling.tilingData,
            tiling.tilingDataSize);
        if (ret != EOK) {
            OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
            return ge::GRAPH_FAILED;
        }
    }
    context_->GetRawTilingData()->SetDataSize(
        ops::CeilAlign(tiling.tilingDataSize, TILINGDATA_OFFSET) + tiling.tilingDataSize);
    return ge::GRAPH_SUCCESS;
};
} // namespace optiling