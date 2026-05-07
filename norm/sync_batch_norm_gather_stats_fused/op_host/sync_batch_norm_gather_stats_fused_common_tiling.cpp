/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sync_batch_norm_gather_stats_fused_tiling.h"

namespace optiling {

static const int64_t COMMON_BLOCK_BYTES = 32;
static const int64_t COMMON_B32_DTYPE_SIZE = 4;
static const int64_t COMMON_B16_DTYPE_SIZE = 2;
static const int64_t COMMON_B32_ALIGN_FACTOR = 8;
static const int64_t COMMON_B16_ALIGN_FACTOR = 16;
static const int64_t COMMON_MAX_C = 1024;

static inline int64_t CommonCeilDiv(int64_t value, int64_t factor)
{
    return factor == 0 ? value : (value + factor - 1) / factor;
}

static inline int64_t CommonCeilAlign(int64_t value, int64_t alignment)
{
    return CommonCeilDiv(value, alignment) * alignment;
}

bool SyncBatchNormGatherStatsFusedCommonTiling::IsCapable()
{
    if (commonParams.cLength > COMMON_MAX_C) {
        OP_LOGI(context_, "SyncBatchNormGatherStatsFusedCommonTiling: cLength=%ld exceeds limit %ld",
                commonParams.cLength, COMMON_MAX_C);
        return false;
    }
    return true;
}

uint64_t SyncBatchNormGatherStatsFusedCommonTiling::GetTilingKey() const
{
    uint64_t templateKey = static_cast<uint64_t>(TemplateKey::COMMON);
    return templateKey * TEMPLATE_KEY_WEIGHT + static_cast<uint64_t>(commonParams.dtypeKey);
}

ge::graphStatus SyncBatchNormGatherStatsFusedCommonTiling::DoOpTiling()
{
    cAlign_ = CommonCeilAlign(commonParams.cLength, VL_FP32);
    nAlign_ = CommonCeilAlign(commonParams.nLength, VL_FP32);
    
    td_.set_nLength(commonParams.nLength);
    td_.set_cLength(commonParams.cLength);
    td_.set_cAlign(cAlign_);
    td_.set_nAlign(nAlign_);
    
    int64_t blockFormer = CommonCeilDiv(commonParams.cLength, static_cast<int64_t>(commonParams.coreNum));
    int64_t blockNum = CommonCeilDiv(commonParams.cLength, blockFormer);
    int64_t blockTail = commonParams.cLength - (blockNum - 1) * blockFormer;
    td_.set_blockFormer(blockFormer);
    td_.set_blockNum(blockNum);
    td_.set_blockTail(blockTail);
    
    int64_t dtypeSize = (commonParams.dtype == ge::DT_FLOAT16 || commonParams.dtype == ge::DT_BF16) ?
                        COMMON_B16_DTYPE_SIZE : COMMON_B32_DTYPE_SIZE;
    
    int64_t curCAlign = CommonCeilAlign(blockFormer, VL_FP32);
    
    int64_t countBufBytes = nAlign_ * COMMON_B32_DTYPE_SIZE;
    int64_t sumAllBufBytes = curCAlign * COMMON_B32_DTYPE_SIZE;
    int64_t squareSumAllBufBytes = curCAlign * COMMON_B32_DTYPE_SIZE;
    int64_t tmpBufBytes = curCAlign * COMMON_B32_DTYPE_SIZE * 3;
    int64_t meanSampleBufBytes = curCAlign * dtypeSize;
    int64_t invstdSampleBufBytes = curCAlign * dtypeSize;
    int64_t castBufBytes = 0;
    
    if (commonParams.dtype != ge::DT_FLOAT) {
        castBufBytes = curCAlign * COMMON_B32_DTYPE_SIZE * 2;
    }
    
    countBufBytes = CommonCeilAlign(countBufBytes, COMMON_BLOCK_BYTES);
    sumAllBufBytes = CommonCeilAlign(sumAllBufBytes, COMMON_BLOCK_BYTES);
    squareSumAllBufBytes = CommonCeilAlign(squareSumAllBufBytes, COMMON_BLOCK_BYTES);
    tmpBufBytes = CommonCeilAlign(tmpBufBytes, COMMON_BLOCK_BYTES);
    meanSampleBufBytes = CommonCeilAlign(meanSampleBufBytes, COMMON_BLOCK_BYTES);
    invstdSampleBufBytes = CommonCeilAlign(invstdSampleBufBytes, COMMON_BLOCK_BYTES);
    castBufBytes = CommonCeilAlign(castBufBytes, COMMON_BLOCK_BYTES);
    
    int64_t totalUB = countBufBytes + sumAllBufBytes + squareSumAllBufBytes + tmpBufBytes +
                      meanSampleBufBytes + invstdSampleBufBytes + castBufBytes;
    
    if (totalUB > commonParams.ubSizePlatForm) {
        OP_LOGE(context_, "SyncBatchNormGatherStatsFusedCommonTiling: totalUB=%ld exceeds ubSizePlatForm=%ld",
                totalUB, commonParams.ubSizePlatForm);
        return ge::GRAPH_FAILED;
    }
    
    int64_t ubFormer = blockFormer;
    int64_t ubLoopOfFormerBlock = 1;
    int64_t ubLoopOfTailBlock = 1;
    int64_t ubTailOfFormerBlock = blockFormer;
    int64_t ubTailOfTailBlock = blockTail;
    
    td_.set_ubFormer(ubFormer);
    td_.set_ubLoopOfFormerBlock(ubLoopOfFormerBlock);
    td_.set_ubLoopOfTailBlock(ubLoopOfTailBlock);
    td_.set_ubTailOfFormerBlock(ubTailOfFormerBlock);
    td_.set_ubTailOfTailBlock(ubTailOfTailBlock);
    
    td_.set_momentum(commonParams.momentum);
    td_.set_eps(commonParams.eps);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsFusedCommonTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint16_t>(td_.get_blockNum()));
    td_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsFusedCommonTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = 0;  // workspace后续再处理
    
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("SyncBatchNormGatherStatsFused", SyncBatchNormGatherStatsFusedCommonTiling, 1000);

} // namespace optiling