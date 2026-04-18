/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/platform_util.h"

using namespace ge;

namespace optiling {

namespace {
constexpr int64_t BLOCK_BYTES       = 32;
constexpr int64_t MX_BLK            = 32;
constexpr int64_t MX_BLOCK_ALIGN    = 2;
constexpr int64_t BYTES_B32         = static_cast<int64_t>(sizeof(float));
constexpr int64_t BYTES_B16         = static_cast<int64_t>(sizeof(uint16_t));
constexpr int64_t DST_TYPE_E5M2     = 35;
constexpr int64_t DST_TYPE_E4M3FN   = 36;
// scale_alg 枚举（OCP / cuBLAS）；当前 tiling 校验只允许 OCP
constexpr int64_t SCALE_ALG_OCP     = 0;
constexpr int64_t SCALE_ALG_CUBLAS  = 1;
// Attribute 索引（与 def.cpp 中 Attr 注册顺序对应）
constexpr size_t  ATTR_IDX_EPSILON   = 0;
constexpr size_t  ATTR_IDX_SCALE_ALG = 1;
constexpr size_t  ATTR_IDX_DST_TYPE  = 2;
// Tensor rank 约束
constexpr size_t  MIN_X_RANK     = 3;  // x 至少 3 维：[..., headNum, headDim]
constexpr size_t  GAMMA_RANK     = 1;  // gamma: [headDim]
constexpr size_t  SMOOTH_RANK    = 2;  // smooth_scale: [headNum, headDim]

inline int64_t CeilAlign(int64_t x, int64_t a) { return (x + a - 1) / a * a; }
inline int64_t CeilDiv(int64_t x, int64_t a)   { return (x + a - 1) / a; }
}  // namespace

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
    tilingParams.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    tilingParams.vecLength   = Ops::Base::GetVRegSize(context_) / sizeof(float);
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
    tilingParams.xElemSize     = (xDtype == ge::DT_FLOAT) ? BYTES_B32 : BYTES_B16;
    tilingParams.xDtypeSize    = tilingParams.xElemSize;

    auto gammaDesc = context_->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaDesc);
    tilingParams.gammaDtypeSize = (gammaDesc->GetDataType() == ge::DT_FLOAT) ? BYTES_B32 : BYTES_B16;

    // attrs: epsilon, scale_alg, dst_type
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* eps = attrs->GetAttrPointer<float>(ATTR_IDX_EPSILON);
    if (eps != nullptr) tilingParams.epsilon = *eps;
    auto* sa = attrs->GetAttrPointer<int64_t>(ATTR_IDX_SCALE_ALG);
    if (sa != nullptr) tilingParams.scaleAlg = *sa;
    auto* dt = attrs->GetAttrPointer<int64_t>(ATTR_IDX_DST_TYPE);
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
    OP_CHECK_IF(!CheckAttrs(),
        OP_LOGE(nodeName.c_str(), "attr check failed"),
        return ge::GRAPH_FAILED);

    tilingParams.headDimAligned =
        CeilAlign(tilingParams.headDim * tilingParams.xElemSize, BLOCK_BYTES) / tilingParams.xElemSize;
    tilingParams.quantRowLen = tilingParams.headNum * tilingParams.headDim;
    tilingParams.nMxBlock    = CeilDiv(tilingParams.quantRowLen, MX_BLK);
    // 2 对齐：匹配 infershape 的 mxscale.shape[:-2] + [ceil(nMx/2), 2] 的 per-row 容量。
    tilingParams.nMxBlockAligned = CeilAlign(tilingParams.nMxBlock, MX_BLOCK_ALIGN);
    tilingParams.avgFactor   = tilingParams.headDim > 0
                                 ? (1.0f / static_cast<float>(tilingParams.headDim))
                                 : 0.0f;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetWorkspaceSize()
{
    // Workspace size is set in the concrete subclass's PostTiling() (per
    // framework convention — see rms_norm_s_dynamic_mx_quant_full_load_tiling).
    return ge::GRAPH_SUCCESS;
}

bool RmsNormSDmqRegbaseTilingBase::CheckInputDtype()
{
    // x: bf16 / fp16（不支持 fp32）
    auto xDesc = context_->GetInputDesc(0);
    if (xDesc == nullptr) return false;
    ge::DataType xDtype = xDesc->GetDataType();
    if (xDtype != ge::DT_BF16 && xDtype != ge::DT_FLOAT16) {
        OP_LOGE(nodeName.c_str(), "x dtype must be bf16/fp16, got %d", static_cast<int>(xDtype));
        return false;
    }
    // gamma: 仅允许 fp32（新增约束；算子原型 def 暂不改动，此处 tiling 层收紧）
    auto gammaDesc = context_->GetInputDesc(1);
    if (gammaDesc == nullptr) return false;
    ge::DataType gDtype = gammaDesc->GetDataType();
    if (gDtype != ge::DT_FLOAT) {
        OP_LOGE(nodeName.c_str(), "gamma dtype must be fp32, got %d", static_cast<int>(gDtype));
        return false;
    }
    // smooth_scale（可选）: 如果传入，必须与 x 同 dtype
    if (context_->GetOptionalInputDesc(2) != nullptr) {
        auto sDesc = context_->GetOptionalInputDesc(2);
        if (sDesc->GetDataType() != xDtype) {
            OP_LOGE(nodeName.c_str(), "smooth_scale dtype must match x, got %d",
                    static_cast<int>(sDesc->GetDataType()));
            return false;
        }
    }
    // dst_type: 仅允许 36(e4m3fn)（新增约束：不再支持 e5m2）
    if (tilingParams.dstType != DST_TYPE_E4M3FN) {
        OP_LOGE(nodeName.c_str(), "dst_type must be %ld(e4m3fn), got %ld",
                DST_TYPE_E4M3FN, tilingParams.dstType);
        return false;
    }
    auto yDesc = context_->GetOutputDesc(0);
    if (yDesc != nullptr) {
        ge::DataType yDtype = yDesc->GetDataType();
        if (yDtype != ge::DT_FLOAT8_E4M3FN) {
            OP_LOGE(nodeName.c_str(), "y dtype must be FP8_E4M3FN, got %d",
                    static_cast<int>(yDtype));
            return false;
        }
    }
    return true;
}

bool RmsNormSDmqRegbaseTilingBase::CheckAttrs()
{
    // scale_alg: 仅允许 SCALE_ALG_OCP（新增约束：不再支持 cuBLAS 路径）
    if (tilingParams.scaleAlg != SCALE_ALG_OCP) {
        OP_LOGE(nodeName.c_str(), "scale_alg must be %ld (OCP only), got %ld",
                SCALE_ALG_OCP, tilingParams.scaleAlg);
        return false;
    }
    return true;
}

bool RmsNormSDmqRegbaseTilingBase::CheckInputShape()
{
    // x: 至少 3 维 [..., headNum, headDim]
    auto xShapeRef = context_->GetInputShape(0);
    if (xShapeRef == nullptr) return false;
    const auto& xShape = xShapeRef->GetStorageShape();
    size_t xDimNum = xShape.GetDimNum();
    if (xDimNum < MIN_X_RANK) {
        OP_LOGE(nodeName.c_str(), "x rank must be >= %lu, got %lu", MIN_X_RANK, xDimNum);
        return false;
    }
    if (tilingParams.headDim <= 0 || tilingParams.headNum <= 0 || tilingParams.batchSize <= 0) {
        OP_LOGE(nodeName.c_str(), "x dims must be positive: headDim=%ld headNum=%ld batchSize=%ld",
                tilingParams.headDim, tilingParams.headNum, tilingParams.batchSize);
        return false;
    }

    // gamma: 必须 1 维，且等于 x 的最后一维 (headDim)
    auto gammaShapeRef = context_->GetInputShape(1);
    if (gammaShapeRef == nullptr) return false;
    const auto& gammaShape = gammaShapeRef->GetStorageShape();
    if (gammaShape.GetDimNum() != GAMMA_RANK) {
        OP_LOGE(nodeName.c_str(), "gamma rank must be %lu, got %lu",
                GAMMA_RANK, gammaShape.GetDimNum());
        return false;
    }
    if (gammaShape.GetDim(0) != tilingParams.headDim) {
        OP_LOGE(nodeName.c_str(), "gamma dim[0]=%ld must equal x headDim=%ld",
                gammaShape.GetDim(0), tilingParams.headDim);
        return false;
    }

    // smooth_scale（可选）: 如果传入，必须 2 维，且与 x 的最后两维 [headNum, headDim] 一致
    if (context_->GetOptionalInputShape(2) != nullptr) {
        auto smoothShapeRef = context_->GetOptionalInputShape(2);
        {
            const auto& smoothShape = smoothShapeRef->GetStorageShape();
            if (smoothShape.GetDimNum() != SMOOTH_RANK) {
                OP_LOGE(nodeName.c_str(), "smooth_scale rank must be %lu, got %lu",
                        SMOOTH_RANK, smoothShape.GetDimNum());
                return false;
            }
            if (smoothShape.GetDim(0) != tilingParams.headNum ||
                smoothShape.GetDim(1) != tilingParams.headDim) {
                OP_LOGE(nodeName.c_str(),
                        "smooth_scale shape [%ld, %ld] must match x last 2 dims [%ld, %ld]",
                        smoothShape.GetDim(0), smoothShape.GetDim(1),
                        tilingParams.headNum, tilingParams.headDim);
                return false;
            }
        }
    }

    return true;
}

}  // namespace optiling
