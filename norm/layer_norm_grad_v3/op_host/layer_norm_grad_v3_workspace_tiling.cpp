/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_v3_workspace_tiling.cc
 * \brief
 */

#include "layer_norm_grad_v3_tiling.h"

namespace optiling {
static const int64_t LNG_TMP_BUFFER_SIZE_0 = 64;
static const int64_t LNG_B32_DTYPE_SIZE = 4;
static const int64_t LNG_B16_ALIGN_FACTOR = 16;
static const int64_t LNG_B32_ALIGN_FACTOR = 8;
static const int64_t LNG_MAX_BUFFER_NUM = 6;
static const int64_t LNG_CONSTANT_THREE = 3;
static const size_t LNG_WORKSPACE_RESERVED = 16 * 1024 * 1024;
static const int64_t LNG_MAX_COL = 12176;

static inline int64_t CeilDiv(int64_t value, int64_t factor)
{
    return factor == 0 ? value : (value + factor - 1) / factor;
}

bool LayerNormGradV3WorkspaceTiling::IsCapable()
{
    if (commonParams.isRegBase) {
        return false;
    }
    return true;
}

uint64_t LayerNormGradV3WorkspaceTiling::GetTilingKey() const
{
    uint64_t templateKey = static_cast<uint64_t>(LNGTemplateKey::WORKSPACE);
    return templateKey * LNG_TEMPLATE_KEY_WEIGHT + commonParams.isDeterministicKey * LNG_DETERMINISTIC_KEY_WEIGHT +
           static_cast<uint64_t>(commonParams.dtypeKey);
}

ge::graphStatus LayerNormGradV3WorkspaceTiling::PostTiling()
{
    context_->SetBlockDim(commonParams.coreNum);
    td_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3WorkspaceTiling::DoOpTiling()
{
    int64_t colAlignV =
        CeilDiv(static_cast<int64_t>(commonParams.colSize), LNG_B16_ALIGN_FACTOR) * LNG_B16_ALIGN_FACTOR;
    int64_t colAlignM = 0;
    if (commonParams.dyDtype == ge::DataType::DT_FLOAT) {
        colAlignM = colAlignV;
    } else {
        colAlignM = CeilDiv(static_cast<int64_t>(commonParams.colSize), LNG_B16_ALIGN_FACTOR) * LNG_B16_ALIGN_FACTOR;
    }

    td_.set_row(commonParams.rowSize);
    td_.set_col(commonParams.colSize);
    td_.set_colAlignV(colAlignV);
    td_.set_colAlignM(colAlignM);
    // calculate block tiling, row split block
    int64_t blockFormer =
        CeilDiv(static_cast<int64_t>(commonParams.rowSize), static_cast<int64_t>(commonParams.coreNum));
    int64_t blockNum = CeilDiv(static_cast<int64_t>(commonParams.rowSize), blockFormer);
    int64_t blockTail = commonParams.rowSize - (blockNum - 1) * blockFormer;
    td_.set_blockFormer(blockFormer);
    td_.set_blockNum(blockNum);
    td_.set_blockTail(blockTail);
    // calculate ub tiling, row split block
    int64_t maxBufferSize = (commonParams.ubSizePlatForm - LNG_TMP_BUFFER_SIZE_0 * LNG_CONSTANT_THREE) /
                            LNG_MAX_BUFFER_NUM / LNG_B32_DTYPE_SIZE / LNG_B16_ALIGN_FACTOR * LNG_B16_ALIGN_FACTOR;
    int64_t ubFormer = std::min(maxBufferSize, colAlignV);
    int64_t ubLoop = CeilDiv(static_cast<int64_t>(commonParams.colSize), ubFormer);
    int64_t ubTail = commonParams.colSize - (ubLoop - 1) * ubFormer;
    td_.set_ubFormer(ubFormer);
    td_.set_ubLoop(ubLoop);
    td_.set_ubTail(ubTail);
    
    // Calculate chunk parameters for workspace optimization
    // Workspace limit: 64MB
    const int64_t WORKSPACE_LIMIT = 64 * 1024 * 1024;
    const int64_t WORKSPACE_NUM = 4;  // Number of workspace buffers per block
    int64_t currentWorkspace = blockNum * colAlignV * LNG_B32_DTYPE_SIZE * WORKSPACE_NUM;
    
    if (currentWorkspace <= WORKSPACE_LIMIT) {
        // No need for chunk processing
        td_.set_need_chunk(0);
        td_.set_chunk_size(colAlignV);
        td_.set_chunk_num(1);
        td_.set_chunk_tail(0);
    } else {
        // Need chunk processing to limit workspace within 64MB
        td_.set_need_chunk(1);
        // Calculate chunk_size to fit within workspace limit
        // workspace_size = blockNum * chunk_size * 4 * WORKSPACE_NUM
        int64_t chunk_size = WORKSPACE_LIMIT / (blockNum * LNG_B32_DTYPE_SIZE * WORKSPACE_NUM);
        // Align chunk_size to LNG_B16_ALIGN_FACTOR
        chunk_size = (chunk_size / LNG_B16_ALIGN_FACTOR) * LNG_B16_ALIGN_FACTOR;
        if (chunk_size == 0) {
            chunk_size = LNG_B16_ALIGN_FACTOR;  // Minimum chunk size
        }
        td_.set_chunk_size(chunk_size);
        // Calculate chunk_num and chunk_tail
        int64_t chunk_num = CeilDiv(colAlignV, chunk_size);
        int64_t chunk_tail = colAlignV - (chunk_num - 1) * chunk_size;
        td_.set_chunk_num(chunk_num);
        td_.set_chunk_tail(chunk_tail);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormGradV3WorkspaceTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    // workspace size calculation with chunk optimization
    // Use chunk_size instead of colAlignV when chunk processing is needed
    int64_t workspaceColSize = td_.get_need_chunk() ? td_.get_chunk_size() : td_.get_colAlignV();
    workspaces[0] = td_.get_blockNum() * workspaceColSize * LNG_B32_DTYPE_SIZE * 4 + LNG_WORKSPACE_RESERVED;

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("LayerNormGradV3", LayerNormGradV3WorkspaceTiling, 4000);
} // namespace optiling
