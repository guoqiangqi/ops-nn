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
 * \file rms_norm_dynamic_mx_quant_base_tiling.cpp
 * \brief RmsNormDynamicMxQuant base tiling implementation
 */

#include "rms_norm_dynamic_mx_quant_tiling_arch35.h"
#include "tiling_base/tiling_templates_registry.h"
#include "log/log.h"

using namespace ge;
using namespace platform_ascendc;

namespace optiling {

// ============== RoundMode ==============
RoundModeList RmsNormDynamicMxQuantTilingBase::GetRoundMode(const std::string& roundMode)
{
    if (roundMode == "rint") {
        return RoundModeList::MODE_RINT;
    } else if (roundMode == "round") {
        return RoundModeList::MODE_ROUND;
    } else if (roundMode == "floor") {
        return RoundModeList::MODE_FLOOR;
    } else if (roundMode == "ceil") {
        return RoundModeList::MODE_CEIL;
    } else if (roundMode == "trunc") {
        return RoundModeList::MODE_TRUNC;
    }
    return RoundModeList::MODE_UNDEFINED;
}

// ============== Platform Info ==============
ge::graphStatus RmsNormDynamicMxQuantTilingBase::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfo = context_->GetCompiledInfo<RmsNormDynamicMxQuantCompileInfo>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
        totalCoreNum_ = compileInfo->coreNum;
        ubSize_ = compileInfo->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        totalCoreNum_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSize = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        ubSize_ = static_cast<int64_t>(ubSize);
        workspaceSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    }

    OP_CHECK_IF(
        totalCoreNum_ <= 0, OP_LOGE(context_->GetNodeName(), "Failed to get core num."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ubSize_ <= 0, OP_LOGE(context_->GetNodeName(), "Failed to get ub size."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ============== Dtype Check ==============
ge::graphStatus RmsNormDynamicMxQuantTilingBase::CheckDtype()
{
    auto inputXPtr = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXPtr);
    xDtype_ = inputXPtr->GetDataType();
    OP_CHECK_IF(
        X_SUPPORT_DTYPE_SET.count(xDtype_) == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "Input x's data type[%s] only support FLOAT16 and BFLOAT16 currently, please check.",
            Ops::Base::ToString(static_cast<ge::DataType>(xDtype_)).c_str()),
        return ge::GRAPH_FAILED);

    auto inputGammaPtr = context_->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputGammaPtr);
    auto gammaDtype = inputGammaPtr->GetDataType();
    OP_CHECK_IF(
        GAMMA_SUPPORT_DTYPE_SET.count(gammaDtype) == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "Input gamma's data type[%s] only support FLOAT16, BFLOAT16 and FLOAT currently, please check.",
            Ops::Base::ToString(static_cast<ge::DataType>(gammaDtype)).c_str()),
        return ge::GRAPH_FAILED);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYPtr);
    yDtype_ = outputYPtr->GetDataType();
    OP_CHECK_IF(
        Y_SUPPORT_DTYPE_SET.count(yDtype_) == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "Output y's data type[%s] only support FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2 currently, please "
            "check.",
            Ops::Base::ToString(static_cast<ge::DataType>(yDtype_)).c_str()),
        return ge::GRAPH_FAILED);

    auto outputMxScalePtr = context_->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputMxScalePtr);
    auto mxscaleDtype = outputMxScalePtr->GetDataType();
    OP_CHECK_IF(
        MXSCALE_SUPPORT_DTYPE_SET.count(mxscaleDtype) == 0,
        OP_LOGE(
            context_->GetNodeName(), "Output mxscale's data type[%s] only support FLOAT8_E8M0 currently, please check.",
            Ops::Base::ToString(static_cast<ge::DataType>(mxscaleDtype)).c_str()),
        return ge::GRAPH_FAILED);

    auto rstdShapePtr = context_->GetOutputShape(2);
    if (rstdShapePtr != nullptr) {
        auto outputRstdPtr = context_->GetOutputDesc(2);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outputRstdPtr);
        auto rstdDtype = outputRstdPtr->GetDataType();
        OP_CHECK_IF(
            RSTD_SUPPORT_DTYPE_SET.count(rstdDtype) == 0,
            OP_LOGE(
                context_->GetNodeName(), "Output rstd's data type[%s] only support FLOAT currently, please check.",
                Ops::Base::ToString(static_cast<ge::DataType>(rstdDtype)).c_str()),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

// ============== Get Attr ==============
ge::graphStatus RmsNormDynamicMxQuantTilingBase::GetAttr()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const float* epsilonPtr = attrs->GetAttrPointer<float>(0);
    epsilon_ = (epsilonPtr != nullptr) ? *epsilonPtr : epsilon_;

    const int64_t* quantAlgPtr = attrs->GetAttrPointer<int64_t>(1);
    quantAlg_ = (quantAlgPtr != nullptr) ? static_cast<int64_t>(*quantAlgPtr) : quantAlg_;
    OP_CHECK_IF(
        quantAlg_ < 0 || quantAlg_ > 1,
        OP_LOGE(context_->GetNodeName(), "The quant_alg[%ld] should be 0 or 1, please check.", quantAlg_),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        quantAlg_ == 1 && Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0,
        OP_LOGE(context_->GetNodeName(), "When y's data type is FLOAT4_E2M1/FLOAT4_E1M2, quant_alg must be set to 0."),
        return ge::GRAPH_FAILED);

    const char* roundModePtr = attrs->GetAttrPointer<char>(2);
    if (roundModePtr != nullptr) {
        std::string roundModeStr(roundModePtr);
        RoundModeList roundMode = GetRoundMode(roundModeStr);
        OP_CHECK_IF(
            roundMode == RoundModeList::MODE_UNDEFINED,
            OP_LOGE(
                context_->GetNodeName(),
                "invalid round_mode:%s; round_mode should be one of {rint, round, floor, ceil, trunc}", roundModePtr),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            Y_SUPPORT_DTYPE_FP8_SET.count(yDtype_) != 0 && roundMode != RoundModeList::MODE_RINT,
            OP_LOGE(
                context_->GetNodeName(),
                "When output y's data type is FLOAT8_E4M3FN/FLOAT8_E5M2, round_mode only support rint, please check."),
            return ge::GRAPH_FAILED);
        roundMode_ = static_cast<int64_t>(roundMode);
    }

    const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(3);
    dstType_ = (dstTypePtr != nullptr) ? static_cast<int64_t>(*dstTypePtr) : dstType_;
    int checkDstType = static_cast<int>(dstType_);
    OP_CHECK_IF(
        (yDtype_ == ge::DT_FLOAT4_E2M1 && checkDstType != 40) ||
            (yDtype_ == ge::DT_FLOAT4_E1M2 && checkDstType != 41) ||
            (yDtype_ == ge::DT_FLOAT8_E4M3FN && checkDstType != 36) ||
            (yDtype_ == ge::DT_FLOAT8_E5M2 && checkDstType != 35),
        OP_LOGE(
            context_->GetNodeName(),
            "y's data type[%s] and dst_type[%d] is not corresponded, y's data type: "
            "FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2 correspond to dst_type: 40/41/36/35, please check.",
            Ops::Base::ToString(static_cast<ge::DataType>(yDtype_)).c_str(), checkDstType),
        return ge::GRAPH_FAILED);

    auto rstdShapePtr = context_->GetOutputShape(2);
    isOutputRstd_ = (rstdShapePtr != nullptr) ? 1 : 0;

    return ge::GRAPH_SUCCESS;
}

// ============== Shape Check ==============
ge::graphStatus RmsNormDynamicMxQuantTilingBase::CheckShape()
{
    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();

    OP_CHECK_IF(
        xShape.GetDimNum() < 1 || xShape.GetDimNum() > MAX_DIM_NUM,
        OP_LOGE(context_->GetNodeName(), "Input x rank[%zu] should be in [1, 7].", xShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    auto gammaShapePtr = context_->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaShapePtr);
    auto gammaShape = gammaShapePtr->GetStorageShape();
    int64_t xLastDim = xShape.GetDim(xShape.GetDimNum() - 1);
    int64_t gammaDim = gammaShape.GetDim(gammaShape.GetDimNum() - 1);

    OP_CHECK_IF(
        gammaShape.GetDimNum() != 1,
        OP_LOGE(context_->GetNodeName(), "Input gamma rank[%zu] should be 1.", gammaShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        gammaDim != xLastDim,
        OP_LOGE(
            context_->GetNodeName(), "Input gamma's last dim[%ld] should be equal to x's last dim[%ld].", gammaDim,
            xLastDim),
        return ge::GRAPH_FAILED);

    auto yShapePtr = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShapePtr);
    auto yShape = yShapePtr->GetStorageShape();
    OP_CHECK_IF(
        xShape != yShape,
        OP_LOGE(
            context_->GetNodeName(), "Output y shape[%s] must be same with input x shape[%s].",
            Shape2String(yShape).c_str(), Shape2String(xShape).c_str()),
        return ge::GRAPH_FAILED);

    if (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0) {
        OP_CHECK_IF(
            xLastDim % 2 != 0,
            OP_LOGE(
                context_->GetNodeName(),
                "When output y's data type is FLOAT4_E2M1/FLOAT4_E1M2, the last axis should be even, please check."),
            return ge::GRAPH_FAILED);
    }

    numM_ = 1;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        numM_ *= xShape.GetDim(i);
    }
    numN_ = xLastDim;

    return ge::GRAPH_SUCCESS;
}

// ============== Is Optimize Condition ==============
bool RmsNormDynamicMxQuantTilingBase::IsOptimizeCondition()
{
    if (xDtype_ != ge::DT_FLOAT16) {
        return false;
    }
    if (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) == 0) {
        return false;
    }
    if (quantAlg_ != 0) {
        return false;
    }
    if (roundMode_ != static_cast<int64_t>(RoundModeList::MODE_RINT) &&
        roundMode_ != static_cast<int64_t>(RoundModeList::MODE_ROUND)) {
        return false;
    }
    return true;
}

// ============== GetShapeAttrsInfo ==============
ge::graphStatus RmsNormDynamicMxQuantTilingBase::GetShapeAttrsInfo()
{
    OP_CHECK_IF(
        context_ == nullptr, OP_LOGE("RmsNormDynamicMxQuantTilingBase", "context is nullptr."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetAttr() != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckShape() != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);

    OP_LOGD(
        context_->GetNodeName(), "numM: %ld, numN: %ld, epsilon: %f, dstType: %ld, quantAlg: %ld, roundMode: %ld",
        numM_, numN_, epsilon_, dstType_, quantAlg_, roundMode_);

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
