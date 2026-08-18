/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_quant_matmul_activation_quant_weight_nz.h"
#include "quant_matmul_activation_quant_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include <dlfcn.h>
#include "securec.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "quant_matmul_activation_quant.h"
#include "quant_matmul_activation_quant_check.h"
#include "util/math_util.h"

using namespace op;
using namespace QBMMActivationQuant;
using Ops::NN::FormatString;
using Ops::NN::StripEnclosingSquareBrackets;
using Ops::NN::SwapLastTwoDimValue;

namespace {

constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr const char* API_NAME = "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize";

static aclnnStatus CheckFormat(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    if (params.x1->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(API_NAME, "x1",
                                                 op::ToString(params.x1->GetStorageFormat()).GetString(),
                                                 "the format of x1 must be ND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x2->GetStorageFormat() != Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(API_NAME, "x2",
                                                 op::ToString(params.x2->GetStorageFormat()).GetString(),
                                                 "the format of x2 must be FORMAT_FRACTAL_NZ");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x1Scale->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(API_NAME, "x1Scale",
                                                 op::ToString(params.x1Scale->GetStorageFormat()).GetString(),
                                                 "the format of x1Scale must be ND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x2Scale->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(API_NAME, "x2Scale",
                                                 op::ToString(params.x2Scale->GetStorageFormat()).GetString(),
                                                 "the format of x2Scale must be ND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.bias != nullptr && params.bias->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(API_NAME, "bias",
                                                 op::ToString(params.bias->GetStorageFormat()).GetString(),
                                                 "the format of bias must be ND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus IsMxQuantDim(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    // scale 由固定 3 维（M/K/2 或 K/N/2）加上与 x1 一致的 batch 维度组成
    int64_t x1DimNum = static_cast<int64_t>(params.x1->GetViewShape().GetDimNum());
    int64_t x1BatchDimNum = std::max<int64_t>(x1DimNum - static_cast<int64_t>(MX_X1_DIM), 0);
    int64_t expectedScaleDimNum = static_cast<int64_t>(MX_X1_SCALE_DIM) + x1BatchDimNum;

    auto x1ScaleDimNum = params.x1Scale->GetViewShape().GetDimNum();
    auto x2ScaleDimNum = params.x2Scale->GetViewShape().GetDimNum();
    if (static_cast<int64_t>(x2ScaleDimNum) != expectedScaleDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x2Scale",
            FormatString("%zuD", x2ScaleDimNum).c_str(),
            FormatString("when the quantization mode is mx, the shape dim of x2Scale must be %ld "
                         "(batch dim of x1 %ld + fixed dim %zu)",
                         expectedScaleDimNum, x1BatchDimNum, MX_X2_SCALE_DIM)
                .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (static_cast<int64_t>(x1ScaleDimNum) != expectedScaleDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x1Scale",
            FormatString("%zuD", x1ScaleDimNum).c_str(),
            FormatString("when the quantization mode is mx, the shape dim of x1Scale must be %ld "
                         "(batch dim of x1 %ld + fixed dim %zu)",
                         expectedScaleDimNum, x1BatchDimNum, MX_X1_SCALE_DIM)
                .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckInputDtypeValid(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    if (!CheckType(params.x1->GetDataType(), X1_DTYPE_SUPPORT_LIST)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x1",
                                              op::ToString(params.x1->GetDataType()).GetString(),
                                              FormatString("the dtype of x1 must be in dtype support list %s",
                                                           op::ToString(X1_DTYPE_SUPPORT_LIST).GetString())
                                                  .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckType(params.x2->GetDataType(), X2_DTYPE_SUPPORT_LIST)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x2",
                                              op::ToString(params.x2->GetDataType()).GetString(),
                                              FormatString("the dtype of x2 must be in dtype support list %s",
                                                           op::ToString(X2_DTYPE_SUPPORT_LIST).GetString())
                                                  .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckMxfp8DtypeValid(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    if (CheckInputDtypeValid(params) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x1Scale->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x1Scale",
            op::ToString(params.x1Scale->GetDataType()).GetString(),
            "when the quantization mode is mx, the dtype of x1Scale must be FLOAT8_E8M0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x2Scale->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x2Scale",
            op::ToString(params.x2Scale->GetDataType()).GetString(),
            "when the quantization mode is mx, the dtype of x2Scale must be FLOAT8_E8M0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    OP_LOGD("QuantMatmulActivationQuant CheckMxfp8DtypeValid success.");
    return ACLNN_SUCCESS;
}

static inline bool IsMxFp8Input(const aclTensor* x1, const aclTensor* x2, const aclTensor* y,
                                const aclTensor* yScale)
{
    if (x1 == nullptr || x2 == nullptr || y == nullptr || yScale == nullptr) {
        return false;
    }
    auto x1Dtype = x1->GetDataType();
    auto x2Dtype = x2->GetDataType();
    auto yDtype = y->GetDataType();
    if (!(x1Dtype == op::DataType::DT_FLOAT8_E4M3FN || x1Dtype == op::DataType::DT_FLOAT8_E5M2)) {
        return false;
    }
    if (x2Dtype != op::DataType::DT_FLOAT8_E4M3FN) {
        return false;
    }
    if (yDtype != op::DataType::DT_FLOAT8_E4M3FN && yDtype != op::DataType::DT_FLOAT8_E5M2) {
        return false;
    }
    if (yScale->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        return false;
    }
    return true;
}

static inline bool IsMxFp4Input(const aclTensor* x1, const aclTensor* x2, const aclTensor* y,
                                const aclTensor* yScale)
{
    if (x1 == nullptr || x2 == nullptr || y == nullptr || yScale == nullptr) {
        return false;
    }
    return x1->GetDataType() == op::DataType::DT_FLOAT4_E2M1 &&
           x2->GetDataType() == op::DataType::DT_FLOAT4_E2M1 &&
           y->GetDataType() == op::DataType::DT_FLOAT4_E2M1 &&
           yScale->GetDataType() == op::DataType::DT_FLOAT8_E8M0;
}

static aclnnStatus CheckMxfp4DtypeValid(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    if (params.x1->GetDataType() != op::DataType::DT_FLOAT4_E2M1) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x1",
            op::ToString(params.x1->GetDataType()).GetString(),
            "when the quantization mode is mx and x2 is FP4, the dtype of x1 must be FLOAT4_E2M1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x2->GetDataType() != op::DataType::DT_FLOAT4_E2M1) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x2",
            op::ToString(params.x2->GetDataType()).GetString(),
            "when the quantization mode is mx and x1 is FP4, the dtype of x2 must be FLOAT4_E2M1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x1Scale->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x1Scale",
            op::ToString(params.x1Scale->GetDataType()).GetString(),
            "when the quantization mode is mx, the dtype of x1Scale must be FLOAT8_E8M0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.x2Scale->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x2Scale",
            op::ToString(params.x2Scale->GetDataType()).GetString(),
            "when the quantization mode is mx, the dtype of x2Scale must be FLOAT8_E8M0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    OP_LOGD("QuantMatmulActivationQuant CheckMxfp4DtypeValid success.");
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtype(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    auto x1Dtype = params.x1->GetDataType();
    auto x2Dtype = params.x2->GetDataType();
    auto x1ScaleDtype = params.x1Scale->GetDataType();
    auto x2ScaleDtype = params.x2Scale->GetDataType();
    auto yDtype = params.y->GetDataType();
    auto yScaleDtype = params.yScale->GetDataType();
    if (IsMxFp8Input(params.x1, params.x2, params.y, params.yScale)) {
        CHECK_COND(IsMxQuantDim(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID, "Check IsMxQuantDim failed.");
        if (params.bias != nullptr && params.bias->GetDataType() != op::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "bias",
                                                  op::ToString(params.bias->GetDataType()).GetString(),
                                                  "the dtype of bias must be FLOAT");
            return ACLNN_ERR_PARAM_INVALID;
        }
        return CheckMxfp8DtypeValid(params);
    } else if (IsMxFp4Input(params.x1, params.x2, params.y, params.yScale)) {
        CHECK_COND(IsMxQuantDim(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID, "Check IsMxQuantDim failed.");
        if (params.bias != nullptr && params.bias->GetDataType() != op::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "bias",
                                                  op::ToString(params.bias->GetDataType()).GetString(),
                                                  "the dtype of bias must be FLOAT");
            return ACLNN_ERR_PARAM_INVALID;
        }
        return CheckMxfp4DtypeValid(params);
    } else {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            "aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "x1, x2, x1Scale, x2Scale, y, yScale",
            FormatString("%s, %s, %s, %s", op::ToString(x1Dtype).GetString(), op::ToString(x2Dtype).GetString(),
                         op::ToString(x1ScaleDtype).GetString(), op::ToString(x2ScaleDtype).GetString())
                .c_str(),
            FormatString("when the dtypes of x1 and x2 are %s and %s, and the dtypes of x1Scale and x2Scale are %s "
                         "and %s, this dtype combination can not be supported",
                         op::ToString(x1Dtype).GetString(), op::ToString(x2Dtype).GetString(),
                         op::ToString(x1ScaleDtype).GetString(), op::ToString(x2ScaleDtype).GetString())
                .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
}

static aclnnStatus CheckOptioanlAlg(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    CHECK_RET(params.activationType != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    const std::string activationType(params.activationType);
    if (activationType != "gelu_tanh" && activationType != "gelu_erf") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize",
                                              "activationType", activationType,
                                              "The activationType must be gelu_tanh or gelu_erf");
        return ACLNN_ERR_PARAM_INVALID;
    }
    CHECK_RET(params.quantMode != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    const std::string quantMode(params.quantMode);
    if (quantMode != "mx") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "quantMode",
                                              quantMode, "The quantMode must be mx");
        return ACLNN_ERR_PARAM_INVALID;
    }
    CHECK_RET(params.roundMode != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    std::string roundMode(params.roundMode);
    if (roundMode != "rint" && roundMode != "floor" && roundMode != "round") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "roundMode",
                                              roundMode,
                                              "roundMode optional values are rint/floor/round, it's enabled when "
                                              "dynamic mx quant, fp8 only support rint, fp4 support all");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.scaleAlg != 0 && params.scaleAlg != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "scaleAlg",
                                              std::to_string(params.scaleAlg), "The scaleAlg optional values are 0/1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckType(params.y->GetDataType(), Y_DTYPE_SUPPORT_LIST) && roundMode != "rint") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "roundMode",
                                              roundMode,
                                              FormatString("roundMode must be rint when the dtype of y in %s",
                                                           op::ToString(Y_DTYPE_SUPPORT_LIST).GetString())
                                                  .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckType(params.y->GetDataType(), Y_DTYPE_SUPPORT_LIST) && params.scaleAlg == 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize", "scaleAlg",
                                              std::to_string(params.scaleAlg),
                                              FormatString("scaleAlg can't be 1 when the dtype of y not in %s",
                                                           op::ToString(Y_DTYPE_SUPPORT_LIST).GetString())
                                                  .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static MatmulShapeInfo GetMatmulShapeInfo(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    int64_t x1DimNum = params.x1->GetViewShape().GetDimNum();
    int64_t x2DimNum = params.x2->GetViewShape().GetDimNum();
    return {
        params.transposeX1 ?
            params.x1->GetViewShape().GetDim(x1DimNum - 1) :
            params.x1->GetViewShape().GetDim(x1DimNum - QuantMatmulActivationQuantAclnnCheck::PENULTIMATE_DIM),
        params.transposeX1 ?
            params.x1->GetViewShape().GetDim(x1DimNum - QuantMatmulActivationQuantAclnnCheck::PENULTIMATE_DIM) :
            params.x1->GetViewShape().GetDim(x1DimNum - 1),
        params.transposeX2 ?
            params.x2->GetViewShape().GetDim(x2DimNum - QuantMatmulActivationQuantAclnnCheck::PENULTIMATE_DIM) :
            params.x2->GetViewShape().GetDim(x2DimNum - 1),
    };
}

static aclnnStatus CheckInputOutDims(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    auto x1DimNum = params.x1->GetViewShape().GetDimNum();
    auto x2DimNum = params.x2->GetStorageShape().GetDimNum();
    if (x1DimNum < MX_X1_DIM_MIN || x1DimNum > MX_X1_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(API_NAME, "x1",
                                                  FormatString("%zuD", x1DimNum).c_str(),
                                                  FormatString("the shape dim of x1 must be in the range of 2 to 6"));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x2DimNum < MX_X2_DIM_MIN || x2DimNum > MX_X2_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(API_NAME, "x2",
                                                  FormatString("%zuD", x2DimNum).c_str(),
                                                  FormatString("the shape dim of x2 must be in the range of 4 to 8"));
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckWeightNzParamsDAV3510(const aclTensor* x1, const aclTensor* x2)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510) {
        return ACLNN_SUCCESS;
    }

    if (x1 == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "x1", "null",
                                               "x1 can not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (x2 == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "x2", "null",
                                               "x2 can not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (static_cast<ge::Format>(ge::GetPrimaryFormat(x2->GetStorageFormat())) != Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(API_NAME, "x2",
                                                op::ToString(x2->GetStorageFormat()).GetString(),
                                                "the format of x2 must be FRACTAL_NZ");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // NZ情况下，x2的k和n不能为1
    int64_t dim1 = x2->GetViewShape().GetDimNum() - 1;
    int64_t dim2 = x2->GetViewShape().GetDimNum() - QuantMatmulActivationQuantAclnnCheck::PENULTIMATE_DIM;
    if (x2->GetViewShape().GetDim(dim2) == 1 || x2->GetViewShape().GetDim(dim1) == 1) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            API_NAME, "x2 K, x2 N",
            FormatString("%ld, %ld", x2->GetViewShape().GetDim(dim2), x2->GetViewShape().GetDim(dim1)).c_str(),
            "when the format of x2 is FRACTAL_NZ, the k dimension and n dimension of x2 can not be 1");
        return ACLNN_ERR_PARAM_INVALID;
    }

    OP_LOGD("QuantMatmulWeightNz check params success.");
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    CHECK_COND(CheckInputOutDims(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID, "Check CheckInputOutDims failed.");
    MatmulShapeInfo shapeInfo = GetMatmulShapeInfo(params);
    CHECK_COND(CheckShapeInfoMatch(params, shapeInfo, API_NAME) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "CheckShapeInfoMatch failed.");

    if (!CheckMKN(shapeInfo.mDim, shapeInfo.kDim, shapeInfo.nDim, API_NAME)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckMKN failed.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    CHECK_COND(CheckMxScaleLastDim(params, API_NAME) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID, "CheckMxScaleLastDim failed.");

    if (params.bias != nullptr) {
        auto biasDimNum = params.bias->GetViewShape().GetDimNum();
        auto outDimNum = params.y->GetViewShape().GetDimNum();
        auto nDim = shapeInfo.nDim;
        if (biasDimNum != 1 && biasDimNum != 3) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(API_NAME, "bias",
                                                     FormatString("%zuD", biasDimNum).c_str(),
                                                     "the shape dim of bias must be 1 or 3");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (biasDimNum == 1) {
            CHECK_COND(params.bias->GetViewShape().GetDim(0) == nDim, ACLNN_ERR_PARAM_INVALID,
                        "bias dim should be equal to N dim %ld, but is %ld", nDim,
                        params.bias->GetViewShape().GetDim(0));
        } else {
            if (outDimNum == 2 || outDimNum == 4 || outDimNum == 5 || outDimNum == 6) {
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    API_NAME, "bias",
                    FormatString("%zuD", biasDimNum).c_str(),
                    FormatString("when out dim-num is %zu, bias only support 1D, but is 3D", outDimNum).c_str());
                return ACLNN_ERR_PARAM_INVALID;
            }
            CHECK_COND(params.bias->GetViewShape().GetDim(1) == 1, ACLNN_ERR_PARAM_INVALID,
                        "bias 2nd dim should be 1, but is %ld", params.bias->GetViewShape().GetDim(1));
            CHECK_COND(params.bias->GetViewShape().GetDim(2) == nDim, ACLNN_ERR_PARAM_INVALID,
                        "bias 3rd dim should be equal to N dim %ld, but is %ld", nDim,
                        params.bias->GetViewShape().GetDim(2));
            int64_t inferedOutbatchValue = InferOutputShape(params);
            if (inferedOutbatchValue == OUTPUT_INFER_FAIL) {
                return ACLNN_ERR_PARAM_INVALID;
            }
            CHECK_COND(params.bias->GetViewShape().GetDim(0) == inferedOutbatchValue, ACLNN_ERR_PARAM_INVALID,
                        "bias 1st dim should be batch, but is %ld", params.bias->GetViewShape().GetDim(0));
        }
    }

    return CheckExpectedShapes(params, shapeInfo, API_NAME);
}

static aclnnStatus CheckParams(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    OP_LOGD("QuantMatmulActivationQuant check params.");
    CHECK_RET(CheckNotNull(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtype(params, API_NAME) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOptionalAlg(params, API_NAME) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    OP_LOGD("QuantMatmulActivationQuant check params success.");

    return ACLNN_SUCCESS;
}

static aclnnStatus PreProcessOriginalShape(const aclTensor* x1, const aclTensor* x1Scale, const aclTensor* x2Scale)
{
    // original shape must be set before contiguous
    if (x1 != nullptr) {
        x1->SetOriginalShape(x1->GetViewShape());
        OP_LOGD("x1 original shape set to view shape.");
    }

    if (x1Scale != nullptr) {
        x1Scale->SetOriginalShape(x1Scale->GetViewShape());
        OP_LOGD("x1Scale original shape set to view shape.");
    }

    if (x2Scale != nullptr) {
        x2Scale->SetOriginalShape(x2Scale->GetViewShape());
        OP_LOGD("x2Scale original shape set to view shape.");
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSizeCommon(
    QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params, aclOpExecutor* executor)
{
    auto x2ScaleNd = QuantMatmulActivationQuantAclnnCheck::SetTensorToNDFormat(params.x2Scale);
    CHECK_RET(x2ScaleNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
    params.x2Scale = x2ScaleNd;
    auto x1ScaleNd = QuantMatmulActivationQuantAclnnCheck::SetTensorToNDFormat(params.x1Scale);
    CHECK_RET(x1ScaleNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
    params.x1Scale = x1ScaleNd;

    if (params.bias != nullptr) {
        auto biasNd = QuantMatmulActivationQuantAclnnCheck::SetTensorToNDFormat(params.bias);
        CHECK_RET(biasNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
        params.bias = biasNd;
    }

    auto reformatedX1 = QuantMatmulActivationQuantAclnnCheck::SetTensorToNDFormat(params.x1);
    CHECK_RET(reformatedX1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    params.x1 = reformatedX1;
    CHECK_RET(QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(params.x1, params.transposeX1, executor),
              ACLNN_ERR_INNER_NULLPTR);
    if (params.bias != nullptr) {
        bool biasTransposeValue = false;
        CHECK_RET(
            QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(params.bias, biasTransposeValue, executor),
            ACLNN_ERR_INNER_NULLPTR);
    }
    CHECK_RET(MxScaleContiguousProcess(params.x1Scale, params.transposeX1, executor), ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(MxScaleContiguousProcess(params.x2Scale, params.transposeX2, executor), ACLNN_ERR_INNER_NULLPTR);

    // 设置x2的OriginalShape为它的ViewShape
    auto retNZProcess = QuantMatmulActivationQuantAclnnCheck::WeightNZCaseProcess(params.x2, params.transposeX2,
                                                                                  executor);
    CHECK_RET(retNZProcess == ACLNN_SUCCESS, retNZProcess);

    GetTranspose(params, params.transposeX1, params.transposeX2);

    CHECK_COND(CheckGroupSize(params, API_NAME), ACLNN_ERR_PARAM_INVALID, "CheckGroupSize failed.");

    // 固定写法，参数检查
    auto ret = CheckParams(params);
    CHECK_RET(ret == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    // Invoke l0 operator QuantMatmulActivationQuant for calculation.
    auto quantMatmulActivationQuantResults = l0op::QuantMatmulActivationQuant(
        params.x1, params.x2, params.bias, params.x1Scale, params.x2Scale, params.transposeX1, params.transposeX2,
        params.groupSize, params.activationType, params.y_dtype, params.quantMode, params.roundMode, params.scaleAlg,
        params.dstTypeMax, executor);

    auto yComputeOut = std::get<IDX_0>(quantMatmulActivationQuantResults);
    auto yScaleComputeOut = std::get<IDX_1>(quantMatmulActivationQuantResults);

    // 校验输出不为空
    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(yScaleComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将结果拷贝到输出tensor
    auto viewCopyYResult = l0op::ViewCopy(yComputeOut, params.y, executor);
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyYScaleResult = l0op::ViewCopy(yScaleComputeOut, params.yScale, executor);
    CHECK_RET(viewCopyYScaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif
aclnnStatus aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x1ScaleOptional, const aclTensor* x2Scale,
    const aclTensor* biasOptional, bool transposeX1, bool transposeX2, int64_t groupSize, const char* activationType,
    const char* quantMode, const char* roundMode, int64_t scaleAlg, double dstTypeMax, aclTensor* y, aclTensor* yScale,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnQuantMatmulActivationQuantWeightNz,
                   DFX_IN(x1, x2, x1ScaleOptional, x2Scale, biasOptional, transposeX1, transposeX2, groupSize,
                          activationType, quantMode, roundMode, scaleAlg, dstTypeMax),
                   DFX_OUT(y, yScale));

    auto ret = CheckWeightNzParamsDAV3510(x1, x2);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    CHECK_RET(x1 != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    auto y_dtype = x1->GetDataType();
    QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams params{
        x1,          x2,        x1ScaleOptional, x2Scale, biasOptional, y,         yScale,   transposeX1,
        transposeX2, groupSize, activationType,  y_dtype, quantMode,    roundMode, scaleAlg, dstTypeMax};

    CHECK_RET(CheckNotNull(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_NULLPTR);

    // 空tensor 处理
    if (params.x1->IsEmpty() || params.x2->IsEmpty() || (params.x1Scale != nullptr && params.x1Scale->IsEmpty()) ||
        (params.x2Scale != nullptr && params.x2Scale->IsEmpty()) ||
        (params.bias != nullptr && params.bias->IsEmpty())) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            API_NAME, "x1, x2, x1Scale, x2Scale, bias",
            Ops::NN::FormatString(
                "%s, %s, %s, %s, %s", op::ToString(x1->GetViewShape()).GetString(),
                op::ToString(x2->GetViewShape()).GetString(),
                params.x1Scale != nullptr ? op::ToString(params.x1Scale->GetViewShape()).GetString() : "null",
                op::ToString(x2Scale->GetViewShape()).GetString(),
                params.bias != nullptr ? op::ToString(params.bias->GetViewShape()).GetString() : "null")
                .c_str(),
            Ops::NN::FormatString("The shapes of %s cannot be %s", "x1, x2, x1Scale, x2Scale, bias", "empty").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Step 1: 设置original_shape（必须在Contiguous之前）
    ret = PreProcessOriginalShape(params.x1, params.x1Scale, params.x2Scale);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    CHECK_COND(CheckInputOutDims(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID, "Check CheckInputOutDims failed.");

    CHECK_RET(x2 != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    params.transposeX2 = GetTransposeAttrValue(x2, transposeX2, false);

    op::Shape weightNzShape = QuantMatmulActivationQuantAclnnCheck::GetWeightNzShape(x2, transposeX2);
    if (!QuantMatmulActivationQuantAclnnCheck::CheckWeightNzStorageShape(weightNzShape, x2->GetStorageShape())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "x2'format only support NZ, but now x2's format is not NZ(Ascend affinity format). \
            aclnnCalculateMatmulWeightSizeV2 and aclnnTransMatmulWeight can be used to convert the input format from ND to Ascend \
            affinity format.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    auto executorPtr = uniqueExecutor.get();
    CHECK_RET(executorPtr != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    x2 = QuantMatmulActivationQuantAclnnCheck::SetTensorToNZFormat(x2, weightNzShape, executorPtr);
    CHECK_RET(x2 != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    params.x2 = x2;

    ret = aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSizeCommon(params, executorPtr);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Standard syntax, get the size of workspace needed during computation.
    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQuantMatmulActivationQuantWeightNz(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnQuantMatmulActivationQuantWeightNz);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in QuantMatmulActivationQuantWeightNz launch aicore.");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
