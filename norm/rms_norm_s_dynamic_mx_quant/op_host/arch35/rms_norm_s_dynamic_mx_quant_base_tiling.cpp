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
 * \file rms_norm_s_dynamic_mx_quant_base_tiling.cpp
 * \brief Base tiling: IMPL_OP_OPTILING entry + TilingBaseClass base class implementation
 */

#include "rms_norm_s_dynamic_mx_quant_tiling_arch35.h"
#include <algorithm>
#include <string>
#include "log/log.h"
#include "tiling/tiling_api.h"

using namespace ge;

namespace optiling {

// ====================================================================
// Entry: dispatch to TilingRegistry (template-based)
// ====================================================================
ge::graphStatus Tiling4RmsNormSDynamicMxQuant(gert::TilingContext* context)
{
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4RmsNormSDynamicMxQuant(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<RmsNormSDynamicMxQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfoPtr->totalCoreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->maxUbSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RmsNormSDynamicMxQuant)
    .Tiling(Tiling4RmsNormSDynamicMxQuant)
    .TilingParse<RmsNormSDynamicMxQuantCompileInfo>(TilingPrepare4RmsNormSDynamicMxQuant);

// ====================================================================
// RmsNormSDmqRegbaseTilingBase: shared implementation
// ====================================================================

ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const RmsNormSDynamicMxQuantCompileInfo*>(context_->GetCompileInfo());
    if (compileInfo != nullptr) {
        tilingParams.totalCoreNum = compileInfo->totalCoreNum;
        tilingParams.maxUbSize    = compileInfo->maxUbSize;
    }
    // Fallback when runtime platform info is missing (e.g., Ascend950PR_957c variant)
    if (tilingParams.maxUbSize == 0) { tilingParams.maxUbSize = 192 * 1024; }
    if (tilingParams.totalCoreNum == 0) { tilingParams.totalCoreNum = 48; }
    tilingParams.vecLength   = 64;   // VL_FP32 for arch35
    tilingParams.ubBlockSize = 32;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetShapeAttrsInfo()
{
    // Input shape: x has shape [..., headNum, headDim]
    auto xShapeRef = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapeRef);
    const auto& xShape = xShapeRef->GetStorageShape();
    size_t dimNum = xShape.GetDimNum();
    tilingParams.headDim = xShape.GetDim(dimNum - 1);
    tilingParams.headNum = xShape.GetDim(dimNum - 2);
    tilingParams.batchSize = 1;
    for (size_t i = 0; i < dimNum - 2; i++) {
        tilingParams.batchSize *= xShape.GetDim(i);
    }

    // dtype
    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();
    tilingParams.xElemSize     = (xDtype == ge::DT_FLOAT) ? 4 : 2;
    tilingParams.xDtypeSize    = tilingParams.xElemSize;

    auto gammaDesc = context_->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaDesc);
    tilingParams.gammaDtypeSize = (gammaDesc->GetDataType() == ge::DT_FLOAT) ? 4 : 2;

    tilingParams.hasSmoothScale = (context_->GetOptionalInputDesc(2) != nullptr);

    // attrs: epsilon(0), scale_alg(1), round_mode(2, string), dst_type(3)
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* eps = attrs->GetAttrPointer<float>(0);
    if (eps != nullptr) tilingParams.epsilon = *eps;
    auto* sa = attrs->GetAttrPointer<int64_t>(1);
    if (sa != nullptr) tilingParams.scaleAlg = *sa;
    auto* rmStr = attrs->GetAttrPointer<char>(2);
    if (rmStr != nullptr) {
        std::string s = rmStr;
        if (s == "rint") tilingParams.roundMode = 4;
        else if (s == "round") tilingParams.roundMode = 0;
        else if (s == "floor") tilingParams.roundMode = 1;
    }
    auto* dt = attrs->GetAttrPointer<int64_t>(3);
    if (dt != nullptr) tilingParams.dstType = *dt;

    return SetInputParams();
}

ge::graphStatus RmsNormSDmqRegbaseTilingBase::SetInputParams()
{
    OP_CHECK_IF(!CheckInputDtype(),
        OP_LOGE(nodeName.c_str(), "input dtype check failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputShape(),
        OP_LOGE(nodeName.c_str(), "input shape check failed"),
        return ge::GRAPH_FAILED);

    tilingParams.headDimAligned =
        (tilingParams.headDim * tilingParams.xElemSize + 31) / 32 * 32 / tilingParams.xElemSize;
    tilingParams.quantRowLen = tilingParams.headNum * tilingParams.headDim;
    tilingParams.nMxBlock    = (tilingParams.quantRowLen + 31) / 32;
    tilingParams.nMxBlockAligned = (tilingParams.nMxBlock + 1) / 2 * 2;  // 对 2 向上对齐，永远偶数
    tilingParams.avgFactor   = tilingParams.headDim > 0
                                 ? (1.0f / static_cast<float>(tilingParams.headDim))
                                 : 0.0f;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetWorkspaceSize()
{
    size_t* ws = context_->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        // Per-block workspace = Phase-4 unalign compact round-trip 临时缓冲，
        // 需容纳一批 curM 行 (mUbFactor) × headNum × headDimAligned 的 DX 元素。
        // 此时 DoOpTiling 已经跑过，mUbFactor / blockFactor / usedCoreNum 都可用。
        // 为保守起见按 max(mUbFactor, rowFactor, blockFactor) 对应的一个 UB 批次来算 per-core。
        int64_t mUbFactor = tilingParams.mUbFactor > 0 ? tilingParams.mUbFactor : 1;
        int64_t rowFactor = tilingParams.rowFactor > 0 ? tilingParams.rowFactor : 1;
        int64_t blockFactor = tilingParams.blockFactor > 0 ? tilingParams.blockFactor : 1;
        int64_t maxBatch = std::max(mUbFactor, rowFactor);
        if (maxBatch > blockFactor) { maxBatch = blockFactor; }
        if (maxBatch <= 0) { maxBatch = 1; }

        int64_t headNum = tilingParams.headNum > 0 ? tilingParams.headNum : 1;
        int64_t headDimAligned = tilingParams.headDimAligned > 0 ? tilingParams.headDimAligned : 1;
        int64_t xElemSize = tilingParams.xElemSize > 0 ? tilingParams.xElemSize : 1;

        size_t perCoreBytes = static_cast<size_t>(maxBatch) *
                              static_cast<size_t>(headNum) *
                              static_cast<size_t>(headDimAligned) *
                              static_cast<size_t>(xElemSize);
        perCoreBytes = (perCoreBytes + 31) / 32 * 32;  // 32B align for DMA
        int64_t cores = tilingParams.usedCoreNum > 0 ? tilingParams.usedCoreNum : 1;
        ws[0] = perCoreBytes * (static_cast<size_t>(cores) + 1);  // +1 block safety margin
    }
    return ge::GRAPH_SUCCESS;
}

bool RmsNormSDmqRegbaseTilingBase::CheckInputDtype()
{
    // x: bf16 / fp16 / fp32
    auto xDesc = context_->GetInputDesc(0);
    if (xDesc == nullptr) return false;
    ge::DataType xDtype = xDesc->GetDataType();
    if (xDtype != ge::DT_BF16 && xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT) {
        OP_LOGE(nodeName.c_str(), "x dtype must be bf16/fp16/fp32, got %d", static_cast<int>(xDtype));
        return false;
    }
    // gamma: 与 x 同 dtype 或 fp32
    auto gammaDesc = context_->GetInputDesc(1);
    if (gammaDesc == nullptr) return false;
    ge::DataType gDtype = gammaDesc->GetDataType();
    if (gDtype != xDtype && gDtype != ge::DT_FLOAT) {
        OP_LOGE(nodeName.c_str(), "gamma dtype must match x or be fp32, got %d", static_cast<int>(gDtype));
        return false;
    }
    // smooth（可选）: 必须与 x 同 dtype
    if (tilingParams.hasSmoothScale) {
        auto sDesc = context_->GetOptionalInputDesc(2);
        if (sDesc != nullptr && sDesc->GetDataType() != xDtype) {
            OP_LOGE(nodeName.c_str(), "smooth_scale dtype must match x, got %d",
                    static_cast<int>(sDesc->GetDataType()));
            return false;
        }
    }
    // y 输出（FP8 量化）的校验由 dstType attr 承担，这里不查
    return true;
}

bool RmsNormSDmqRegbaseTilingBase::CheckInputShape()
{
    return tilingParams.headDim > 0 && tilingParams.headNum > 0 && tilingParams.batchSize > 0;
}

}  // namespace optiling
