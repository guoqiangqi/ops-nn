/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sync_batch_norm_gather_stats_fused_tiling.h"

namespace optiling {

static const int64_t WORKSPACE_BLOCK_BYTES = 32;
static const int64_t WORKSPACE_B32_DTYPE_SIZE = 4;
static const int64_t WORKSPACE_B16_DTYPE_SIZE = 2;
static const int64_t WORKSPACE_B32_ALIGN_FACTOR = 8;
static const int64_t WORKSPACE_B16_ALIGN_FACTOR = 16;
static const int64_t WORKSPACE_MIN_C = 1025;

static inline int64_t CeilDiv(int64_t value, int64_t factor)
{
    return factor == 0 ? value : (value + factor - 1) / factor;
}

static inline int64_t CeilAlign(int64_t value, int64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

bool SyncBatchNormGatherStatsFusedWorkspaceTiling::IsCapable()
{
    if (commonParams.cLength <= WORKSPACE_MIN_C) {
        OP_LOGI(context_, "SyncBatchNormGatherStatsFusedWorkspaceTiling: cLength=%ld is too small, use common",
                commonParams.cLength);
        return false;
    }
    return true;
}

uint64_t SyncBatchNormGatherStatsFusedWorkspaceTiling::GetTilingKey() const
{
    uint64_t templateKey = static_cast<uint64_t>(TemplateKey::WORKSPACE);
    return templateKey * TEMPLATE_KEY_WEIGHT + static_cast<uint64_t>(commonParams.dtypeKey);
}

ge::graphStatus SyncBatchNormGatherStatsFusedWorkspaceTiling::DoOpTiling()
{
    int64_t cAlign = CeilAlign(commonParams.cLength, VL_FP32);
    int64_t nAlign = CeilAlign(commonParams.nLength, VL_FP32);
    
    td_.set_nLength(commonParams.nLength);
    td_.set_cLength(commonParams.cLength);
    td_.set_cAlign(cAlign);
    td_.set_nAlign(nAlign);
    
    int64_t blockFormer = CeilDiv(commonParams.cLength, static_cast<int64_t>(commonParams.coreNum));
    int64_t blockNum = CeilDiv(commonParams.cLength, blockFormer);
    int64_t blockTail = commonParams.cLength - (blockNum - 1) * blockFormer;
    td_.set_blockFormer(blockFormer);
    td_.set_blockNum(blockNum);
    td_.set_blockTail(blockTail);
    
    int64_t dtypeSize = (commonParams.dtype == ge::DT_FLOAT16 || commonParams.dtype == ge::DT_BF16) ?
                        WORKSPACE_B16_DTYPE_SIZE : WORKSPACE_B32_DTYPE_SIZE;
    
    int64_t curCAlign = CeilAlign(blockFormer, VL_FP32);
    
    int64_t countBufBytes = nAlign * WORKSPACE_B32_DTYPE_SIZE;
    int64_t sumAllBufBytes = curCAlign * WORKSPACE_B32_DTYPE_SIZE;
    int64_t squareSumAllBufBytes = curCAlign * WORKSPACE_B32_DTYPE_SIZE;
    int64_t tmpBufBytes = curCAlign * WORKSPACE_B32_DTYPE_SIZE * 3;
    int64_t meanSampleBufBytes = curCAlign * dtypeSize;
    int64_t invstdSampleBufBytes = curCAlign * dtypeSize;
    int64_t castBufBytes = 0;
    if (commonParams.dtype != ge::DT_FLOAT) {
        castBufBytes = curCAlign * WORKSPACE_B32_DTYPE_SIZE * 2;
    }
    
    countBufBytes = CeilAlign(countBufBytes, WORKSPACE_BLOCK_BYTES);
    sumAllBufBytes = CeilAlign(sumAllBufBytes, WORKSPACE_BLOCK_BYTES);
    squareSumAllBufBytes = CeilAlign(squareSumAllBufBytes, WORKSPACE_BLOCK_BYTES);
    tmpBufBytes = CeilAlign(tmpBufBytes, WORKSPACE_BLOCK_BYTES);
    meanSampleBufBytes = CeilAlign(meanSampleBufBytes, WORKSPACE_BLOCK_BYTES);
    invstdSampleBufBytes = CeilAlign(invstdSampleBufBytes, WORKSPACE_BLOCK_BYTES);
    castBufBytes = CeilAlign(castBufBytes, WORKSPACE_BLOCK_BYTES);
    
    int64_t totalUB = countBufBytes + sumAllBufBytes + squareSumAllBufBytes + tmpBufBytes +
                      meanSampleBufBytes + invstdSampleBufBytes + castBufBytes;
    
    int64_t ubFormer = blockFormer;
    if (totalUB > commonParams.ubSizePlatForm) {
        int64_t maxCurCAlign = (commonParams.ubSizePlatForm - countBufBytes - tmpBufBytes) / 
                               (WORKSPACE_B32_DTYPE_SIZE * 5 + dtypeSize * 2);
        if (commonParams.dtype != ge::DT_FLOAT) {
            maxCurCAlign = maxCurCAlign / (WORKSPACE_B32_DTYPE_SIZE * 7 + dtypeSize * 2);
        }
        maxCurCAlign = CeilAlign(maxCurCAlign, VL_FP32);
        ubFormer = std::min(maxCurCAlign, blockFormer);
    }
    
    int64_t ubLoopOfFormerBlock = CeilDiv(blockFormer, ubFormer);
    int64_t ubLoopOfTailBlock = CeilDiv(blockTail, ubFormer);
    int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;
    int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;
    
    td_.set_ubFormer(ubFormer);
    td_.set_ubLoopOfFormerBlock(ubLoopOfFormerBlock);
    td_.set_ubLoopOfTailBlock(ubLoopOfTailBlock);
    td_.set_ubTailOfFormerBlock(ubTailOfFormerBlock);
    td_.set_ubTailOfTailBlock(ubTailOfTailBlock);
    
    td_.set_momentum(commonParams.momentum);
    td_.set_eps(commonParams.eps);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsFusedWorkspaceTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint16_t>(td_.get_blockNum()));
    td_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsFusedWorkspaceTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("SyncBatchNormGatherStatsFused", 
                         SyncBatchNormGatherStatsFusedWorkspaceTiling, 2000);

} // namespace optiling