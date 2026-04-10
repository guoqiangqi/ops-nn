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
 * \file rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp
 * \brief Full-load tiling class implementation
 */

#include "rms_norm_s_dynamic_mx_quant_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "tiling/tiling_api.h"

using namespace ge;

namespace optiling {

// dst_type enum values (matching CANN ge:: namespace)
static constexpr int64_t DST_TYPE_FP4_E2M1 = 40;
static constexpr int64_t DST_TYPE_FP4_E1M2 = 41;
static constexpr int64_t DST_TYPE_FP8_E4M3FN = 36;
static constexpr int64_t DST_TYPE_FP8_E5M2 = 35;

static inline uint64_t CeilAlignU64(uint64_t x, uint64_t align)
{
    return (x + align - 1) / align * align;
}

static inline uint64_t CeilDivU64(uint64_t x, uint64_t y)
{
    return (x + y - 1) / y;
}

// Compute colFoldFactor = 2^floor(log2(headDimAligned - 1))
static uint64_t ComputeColFoldFactor(uint64_t headDimAligned)
{
    if (headDimAligned <= 1) {
        return 1;
    }
    uint64_t val = headDimAligned - 1;
    uint64_t result = 1;
    while (result <= val) {
        result <<= 1;
    }
    return result >> 1;
}

// TilingKey 编码: 百位(模板策略) + 十位(优化模式) + 个位(预留)
// 百位: 1=full_load, 2=split_d(预留)
// 十位: 0=normal, 1=high_perf(预留)
// 个位: 0=default
// 数据类型不编码进 key，由 binary 编译期确定

ge::graphStatus RmsNormSDmqFullLoadTiling::DoTiling()
{
    auto ret = SetTilingParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    SetTilingData();
    SetTilingKey();
    PrintTilingData();

    // Write tiling data to raw buffer
    auto* rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    tilingData_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData_.GetDataSize());

    context_->SetBlockDim(usedCoreNum_);

    size_t* ws = context_->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = 16 * 1024 * 1024;  // 16MB workspace
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqFullLoadTiling::SetTilingParams()
{
    // Platform info
    auto compileInfo = context_->GetCompileInfo<RmsNormSDynamicMxQuantCompileInfo>();
    if (compileInfo != nullptr && compileInfo->coreNum > 0) {
        coreNum_ = compileInfo->coreNum;
    }

    // Input shape: x has shape [..., headNum, headDim]
    auto xShapeRef = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapeRef);
    const auto& xShape = xShapeRef->GetStorageShape();
    size_t dimNum = xShape.GetDimNum();

    headDim_ = static_cast<uint64_t>(xShape.GetDim(dimNum - 1));
    headNum_ = static_cast<uint64_t>(xShape.GetDim(dimNum - 2));

    batchSize_ = 1;
    for (size_t i = 0; i < dimNum - 2; i++) {
        batchSize_ *= static_cast<uint64_t>(xShape.GetDim(i));
    }

    // Input element size for alignment
    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();
    uint32_t xElemSize = (xDtype == ge::DT_FLOAT) ? 4 : 2;

    headDimAligned_ = CeilAlignU64(headDim_ * xElemSize, 32) / xElemSize;
    quantRowLen_ = headNum_ * headDim_;
    nMxBlock_ = CeilDivU64(quantRowLen_, 32);

    // Multi-core split on batch dimension
    blockFactor_ = static_cast<uint32_t>(CeilDivU64(batchSize_, coreNum_));
    usedCoreNum_ = static_cast<uint32_t>(CeilDivU64(batchSize_, blockFactor_));

    // Attributes: epsilon(0), scale_alg(1), dst_type(3)
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const float* epsilonPtr = attrs->GetAttrPointer<float>(0);
    if (epsilonPtr != nullptr) {
        epsilon_ = *epsilonPtr;
    }

    const int64_t* scaleAlgPtr = attrs->GetAttrPointer<int64_t>(1);
    if (scaleAlgPtr != nullptr) {
        scaleAlg_ = *scaleAlgPtr;
    }

    // round_mode: attr index 2, string → int64_t mapping
    // MODE_ROUND=0, MODE_FLOOR=1, MODE_RINT=4 (matching reference dynamic_mx_quant)
    const char* roundModePtr = attrs->GetAttrPointer<char>(2);
    if (roundModePtr != nullptr) {
        std::string roundModeStr = roundModePtr;
        if (roundModeStr == "rint") {
            roundMode_ = 4;
        } else if (roundModeStr == "round") {
            roundMode_ = 0;
        } else if (roundModeStr == "floor") {
            roundMode_ = 1;
        }
    }

    dstType_ = DST_TYPE_FP8_E4M3FN;
    const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(3);
    if (dstTypePtr != nullptr) {
        dstType_ = *dstTypePtr;
    }

    avgFactor_ = (headDim_ > 0) ? (1.0f / static_cast<float>(headDim_)) : 0.0f;
    colFoldFactor_ = ComputeColFoldFactor(headDimAligned_);

    // UB capacity check: must match kernel Init buffer allocation
    constexpr uint64_t BLOCK_SIZE_BYTES = 32;
    constexpr uint64_t DB_NUM = 2;
    constexpr uint64_t MX_BLK = 32;
    uint64_t quantRowAligned = nMxBlock_ * MX_BLK;  // quant phase needs nMxBlock*32 elements

    uint64_t xBufElems = (headDim_ == headDimAligned_) ? quantRowLen_ : (headNum_ * headDimAligned_);
    if (xBufElems < quantRowAligned) xBufElems = quantRowAligned;
    uint64_t xBufSize = CeilAlignU64(xBufElems * xElemSize, BLOCK_SIZE_BYTES);

    uint64_t normedBufElems = (headNum_ > 0) ? ((headNum_ - 1) * headDim_ + headDimAligned_) : headDimAligned_;
    if (normedBufElems < quantRowAligned) normedBufElems = quantRowAligned;
    uint64_t normedBufSize = CeilAlignU64(normedBufElems * 4, BLOCK_SIZE_BYTES);  // fp32

    uint64_t xFp32BufSize = CeilAlignU64(headDimAligned_ * 4, BLOCK_SIZE_BYTES);
    uint64_t gammaBufSize = CeilAlignU64(headDimAligned_ * xElemSize, BLOCK_SIZE_BYTES);
    uint64_t yBufSize = CeilAlignU64(quantRowAligned > quantRowLen_ ? quantRowAligned : quantRowLen_, BLOCK_SIZE_BYTES);
    uint64_t scaleBufSize = CeilAlignU64(nMxBlock_ * 2, BLOCK_SIZE_BYTES);  // uint16_t per scale
    uint64_t workBufSize = 256 * 2 * 4;  // ONCE_VEC_SIZE * UNROLL_2 * sizeof(float)
    uint64_t maxExpBufSize = CeilAlignU64(nMxBlock_ * 2, BLOCK_SIZE_BYTES);
    uint64_t invScaleBufSize = maxExpBufSize;

    uint64_t totalUbSize = DB_NUM * xBufSize      // inQueueX (double buffer)
                         + gammaBufSize            // inQueueGamma
                         + DB_NUM * yBufSize       // outQueueY (double buffer)
                         + DB_NUM * scaleBufSize   // outQueueScale (double buffer)
                         + normedBufSize           // normedFp32Buf
                         + xFp32BufSize            // xFp32Buf
                         + workBufSize             // workLocalBuf
                         + maxExpBufSize            // maxExpBuf
                         + invScaleBufSize;         // invScaleBuf

    // Optional smooth_scale buffer
    bool hasSmoothScale = (context_->GetInputShape(2) != nullptr);
    if (hasSmoothScale) {
        totalUbSize += CeilAlignU64(quantRowLen_ * xElemSize, BLOCK_SIZE_BYTES);
    }

    uint64_t ubSize = 0;
    if (compileInfo != nullptr) {
        ubSize = compileInfo->ubSize;
    }
    if (ubSize > 0 && totalUbSize > ubSize) {
        printf("[TILING][ERROR] UB overflow: need %lu bytes, available %lu bytes\n", totalUbSize, ubSize);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

void RmsNormSDmqFullLoadTiling::SetTilingData()
{
    tilingData_.set_batchSize(batchSize_);
    tilingData_.set_headNum(headNum_);
    tilingData_.set_headDim(headDim_);
    tilingData_.set_headDimAligned(headDimAligned_);
    tilingData_.set_quantRowLen(quantRowLen_);
    tilingData_.set_nMxBlock(nMxBlock_);
    tilingData_.set_blockFactor(blockFactor_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_epsilon(epsilon_);
    tilingData_.set_avgFactor(avgFactor_);
    tilingData_.set_colFoldFactor(colFoldFactor_);
    tilingData_.set_scaleAlg(scaleAlg_);
    tilingData_.set_roundMode(roundMode_);
}

void RmsNormSDmqFullLoadTiling::SetTilingKey()
{
    context_->SetTilingKey(100);
}

void RmsNormSDmqFullLoadTiling::PrintTilingData()
{
    printf("[TILING] batch=%lu headNum=%lu headDim=%lu quantRowLen=%lu nMxBlock=%lu "
           "blockFactor=%u usedCoreNum=%u epsilon=%f avgFactor=%f dstType=%ld scaleAlg=%ld roundMode=%ld\n",
           batchSize_, headNum_, headDim_, quantRowLen_, nMxBlock_,
           blockFactor_, usedCoreNum_, epsilon_, avgFactor_, dstType_, scaleAlg_, roundMode_);
}

}  // namespace optiling
