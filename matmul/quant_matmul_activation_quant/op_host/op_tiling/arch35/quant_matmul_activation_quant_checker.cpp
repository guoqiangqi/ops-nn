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
 * \file quant_matmul_activation_quant_checker.cpp
 * \brief
 */

#include "common/op_host/op_tiling/tiling_type.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "quant_matmul_activation_quant_checker.h"
#include "error_util.h"

namespace {
constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;
constexpr size_t SCALE_THREE_DIM = 3;
constexpr size_t BIAS_THREE_DIM = 3;
constexpr size_t X1_INNER_IDX = 0;
constexpr size_t X1_OUTER_IDX = 1;
constexpr size_t X2_INNER_IDX = 2;
constexpr size_t X2_OUTER_IDX = 3;

inline constexpr bool IsFp8E4M3Pair(ge::DataType aDtype, ge::DataType bDtype)
{
    return aDtype == ge::DT_FLOAT8_E4M3FN && bDtype == ge::DT_FLOAT8_E4M3FN;
}

inline constexpr bool IsLowFloatInputType(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2;
}
}

namespace optiling {

using Ops::NN::FormatString;

bool QuantMatmulActivationQuantChecker::LogicXOR(bool cond1, bool cond2) const
{
    uint64_t result = static_cast<uint64_t>(cond1) ^ static_cast<uint64_t>(cond2);
    return static_cast<bool>(result);
}

bool QuantMatmulActivationQuantChecker::CheckABDtypesSame() const
{
    OP_TILING_CHECK(
        LogicXOR((inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2),
                 (inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.bDtype == ge::DT_FLOAT8_E5M2)),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            FormatString("%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "when the dtype of one input is FLOAT8, the dtype of the other input must be FLOAT8"),
        return false);
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckABDtypes() const
{
    if (!CheckABDtypesSame()) {
        return false;
    }
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckScaleDtypeWithPertoken() const
{
    bool isFp8 = inputParams_.aDtype == ge::DT_FLOAT8_E5M2 || inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN;
    OP_TILING_CHECK(isFp8 &&
                    inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "scale",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                        "when the dtype of input is FLOAT8 and pertokenScale exists, the dtype of scale must be FLOAT8_E8M0"),
                    return false);

    return true;
}

bool QuantMatmulActivationQuantChecker::CheckScalesDtype() const
{
    if (context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
        context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr) {
        OP_TILING_CHECK(!CheckScaleDtypeWithPertoken(),
            CUBE_INNER_ERR_REPORT(inputParams_.opName, "Failed to check scale dtype with pertokenScale."),
            return false);
    }
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckBiasDtype() const
{
    auto biasDesc = context_->GetOptionalInputDesc(GetBiasIdx());
    OP_TILING_CHECK(
        biasDesc != nullptr && inputParams_.biasDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "bias", ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
            "when the dtype of input is not INT4/INT8, the dtype of bias must be FLOAT"),
        return false);

    return true;
}

bool QuantMatmulActivationQuantChecker::CheckOutputDtype() const
{
    OP_TILING_CHECK(
        (inputParams_.aDtype == ge::DT_FLOAT8_E5M2 || inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN) &&
            inputParams_.cDtype == ge::DT_INT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
            "when the dtype of input is FLOAT8/FLOAT4, the dtype of output can not be INT8"),
        return false);
    bool isFp8 = inputParams_.aDtype == ge::DT_FLOAT8_E5M2 ||
                    inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN;
    if (context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
        context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr) {
        OP_TILING_CHECK(
            isFp8 && !(inputParams_.cDtype == ge::DT_FLOAT || inputParams_.cDtype == ge::DT_FLOAT16 ||
                                    inputParams_.cDtype == ge::DT_BF16),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                "when the dtype of input is FLOAT8/FLOAT4 and pertokenScale exists, the dtype of output must be FLOAT/FLOAT16/BFLOAT16"),
            return false);
    }
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckDtypesInRange() const
{
    static const std::vector<ge::DataType> legalInputDtypes = {
        ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
    static const std::vector<ge::DataType> legalOutputDtypes = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
    OP_TILING_CHECK(
        std::find(legalInputDtypes.begin(), legalInputDtypes.end(), inputParams_.aDtype) == legalInputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "x1", ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
            "the dtype of x1 must be FLOAT8_E4M3FN/FLOAT8_E5M2"),
        return false);
    OP_TILING_CHECK(
        std::find(legalInputDtypes.begin(), legalInputDtypes.end(), inputParams_.bDtype) == legalInputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "x2", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
            "the dtype of x2 must be FLOAT8_E4M3FN"),
        return false);
    OP_TILING_CHECK(
        std::find(legalOutputDtypes.begin(), legalOutputDtypes.end(), inputParams_.cDtype) == legalOutputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
            "the dtype of output must be FLOAT"),
        return false);
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckDtype4WeightNz() const
{
    bool isFp8E4M3Pair = IsFp8E4M3Pair(inputParams_.aDtype, inputParams_.bDtype);
    OP_TILING_CHECK(
        !(isFp8E4M3Pair),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "when the format of x2 is FRACTAL_NZ, the dtype of input must be INT8/FLOAT8_E4M3FN"),
        return false);
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckDtype() const
{
    if (!CheckDtypesInRange()) {
        return false;
    }
    if (!CheckABDtypes()) {
        return false;
    }
    if (inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ && !CheckDtype4WeightNz()) {
        return false;
    }
    if (!CheckScalesDtype()) {
        return false;
    }
    if (!CheckBiasDtype()) {
        return false;
    }
    if (!CheckOutputDtype()) {
        return false;
    }
    return true;
}

bool QuantMatmulActivationQuantChecker::MxPertokenScaleShapeCheck(const gert::StorageShape *pertokenShape) const
{
    auto &pertoken = pertokenShape->GetStorageShape();
    auto pertokenShapeLen = pertoken.GetDimNum();
    OP_TILING_CHECK(pertokenShapeLen != SCALE_THREE_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "pertokenScale", FormatString("%zuD", pertokenShapeLen).c_str(),
                        "when the quant mode is mx, the shape dim of pertokenScale must be 3"),
                    return false);
    auto mDimIdx = inputParams_.transA ? 1 : 0;
    auto kDimIdx = inputParams_.transA ? 0 : 1;
    OP_TILING_CHECK(
        static_cast<uint64_t>(pertoken.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            inputParams_.opName, "x1K, pertokenScaleK",
            FormatString("%lu, %ld", inputParams_.kSize, pertoken.GetDim(kDimIdx)).c_str(),
            "when the quant mode is mx, the k dimension of pertokenScale must be equal to the k dimension size of x1 ceildivided by 64"),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(mDimIdx)) != inputParams_.mSize,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "x1M, pertokenScaleM",
                        FormatString("%lu, %ld", inputParams_.mSize, pertoken.GetDim(mDimIdx)).c_str(),
                        "when the quant mode is mx, the m dimension of pertokenScale must be equal to the m dimension size of x1"),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(pertokenShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "pertokenScale last dimension",
                        std::to_string(pertoken.GetDim(pertokenShapeLen - 1)).c_str(),
                        "when the quant mode is mx, the last dimension of pertokenScale must be equal to 2"),
                    return false);
    return true;
}

bool QuantMatmulActivationQuantChecker::MxScaleShapeCheck(const gert::Shape &scaleShape) const
{
    auto scaleShapeLen = scaleShape.GetDimNum();
    OP_TILING_CHECK(
        scaleShapeLen != SCALE_THREE_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale", FormatString("%zuD", scaleShapeLen).c_str(),
            "when the quant mode is mx, the shape dim of scale must be 3"),
        return false);
    auto kDimIdx = inputParams_.transB ? 1 : 0;
    auto nDimIdx = inputParams_.transB ? 0 : 1;
    OP_TILING_CHECK(
        static_cast<uint64_t>(scaleShape.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            inputParams_.opName, "x2K, scaleK",
            FormatString("%lu, %ld", inputParams_.kSize, scaleShape.GetDim(kDimIdx)).c_str(),
            "when the quant mode is mx, the k dimension of scale must be equal to the k dimension size of x2 ceildivided by 64"),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(nDimIdx)) != inputParams_.nSize,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "x2N, scaleN",
                        FormatString("%lu, %ld", inputParams_.nSize, scaleShape.GetDim(nDimIdx)).c_str(),
                        "when the quant mode is mx, the n dimension of scale must be equal to the n dimension size of x2"),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(scaleShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "scale dimension 2",
                        std::to_string(scaleShape.GetDim(scaleShapeLen - 1)).c_str(),
                        "when the quant mode is mx, dimension 2 of scale must be equal to 2"),
                    return false);
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckInputValidInMxPerGroupMode(const gert::Shape& weightShape,
                                                                const gert::Shape& scaleShape,
                                                                const gert::StorageShape *pertokenShape,
                                                                const std::vector<int64_t> &dimValueOfMKN) const
{
    if (!inputParams_.isMxPerGroup) {
        return true;
    }
    OP_TILING_CHECK(inputParams_.groupSizeM != 1UL || inputParams_.groupSizeN != 1UL || inputParams_.groupSizeK != 32UL,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "groupSizeM, groupSizeN, groupSizeK",
                        FormatString("%lu, %lu, %lu", inputParams_.groupSizeM, inputParams_.groupSizeN,
                                     inputParams_.groupSizeK).c_str(),
                        "when the quant mode is mx, input or inferred [groupSizeM, groupSizeN, groupSizeK] must be [1, 1, 32], groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32"),
                    return false);
    if (pertokenShape == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            inputParams_.opName, "pertokenScale", "null",
            "when the quant mode is mx, pertokenScale can not be null");
        return false;
    }
    OP_TILING_CHECK(!MxPertokenScaleShapeCheck(pertokenShape),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The perTokenScale shape check failed."), return false);
    OP_TILING_CHECK(!MxScaleShapeCheck(scaleShape),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The scale shape check failed."), return false);
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckShapeInRangeForOptionalInputs(const gert::Shape & scaleShape,
                                                                   const gert::StorageShape *biasShape,
                                                                   const gert::StorageShape *pertokenShape,
                                                                   size_t outDimNum) const
{
    if (biasShape != nullptr) {
        auto biasDimNum = biasShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(!(biasDimNum == 1 || biasDimNum == BIAS_THREE_DIM),
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "bias", FormatString("%zuD", biasDimNum).c_str(),
                            "the shape dim of bias must be 1 or 3"),
                        return false);
        OP_TILING_CHECK(biasDimNum == BIAS_THREE_DIM && outDimNum != biasDimNum,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "output", FormatString("%zuD", outDimNum).c_str(),
                            "when the shape dim of bias is 3, the shape dim of output must be 3"),
                        return false);
    }
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckShapeInBoundary(const gert::Shape &shape, uint32_t shapeIdx) const
{
    int64_t mul = 1;
    int64_t mulBound = 1;
    const char* dimName = shapeIdx == GetX1Idx() ? "x1" : "x2";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t curDim = shape.GetDim(i);

        OP_TILING_CHECK(curDim <= 0 || curDim > static_cast<int64_t>(INT32_MAX),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            inputParams_.opName, FormatString("%s dimension %zu", dimName, i).c_str(),
                            std::to_string(curDim).c_str(),
                            FormatString("the dimension value of %s must be within the range of [1,%d]",
                                         dimName, INT32_MAX).c_str()),
                        return false);

        mulBound = curDim * mul;
        OP_TILING_CHECK(mulBound / curDim != mul,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            inputParams_.opName, dimName, Shape2String(shape).c_str(),
                            "the product of shape dimensions must be within the range of INT64_MAX"),
                        return false);
        mul = mulBound;
    }
    return true;
}

bool QuantMatmulActivationQuantChecker::BiasShapeCheck(const gert::Shape &biasShape, const gert::Shape &scaleShape,
                                               const gert::StorageShape *pertokenShape) const
{
    auto biasDimNum = biasShape.GetDimNum();
    // Validate the [batch, 1, n] bias layout.
    if (biasDimNum == BIAS_THREE_DIM) {
        auto biasFirstDim = static_cast<uint64_t>(biasShape.GetDim(0));
        auto biasSecondDim = static_cast<uint64_t>(biasShape.GetDim(1));
        auto biasThirdDim = static_cast<uint64_t>(biasShape.GetDim(2));
        OP_TILING_CHECK(biasFirstDim != inputParams_.batchC,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "biasFirstDim, batchC",
                            FormatString("%lu, %lu", biasFirstDim, inputParams_.batchC).c_str(),
                            "dimension 1 of bias must be equal to batchC"),
                        return false);
        OP_TILING_CHECK(biasSecondDim != 1UL,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            inputParams_.opName, "biasSecondDim", std::to_string(biasSecondDim).c_str(),
                            "dimension 2 of bias must be equal to 1"),
                        return false);
        OP_TILING_CHECK(biasThirdDim != inputParams_.nSize,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "biasThirdDim, n",
                            FormatString("%lu, %lu", biasThirdDim, inputParams_.nSize).c_str(),
                            "dimension 3 of bias must be equal to n"),
                        return false);
    }
    if (biasDimNum == 1) {
        OP_TILING_CHECK(static_cast<uint64_t>(biasShape.GetDim(0)) != inputParams_.nSize,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "biasDim, n",
                            FormatString("%ld, %lu", biasShape.GetDim(0), inputParams_.nSize).c_str(),
                            "dimension 1 of bias must be equal to n"),
                                               return false);
    }

    return true;
}

bool QuantMatmulActivationQuantChecker::ExtraInputCheck() const
{
    OP_TILING_CHECK(IsLowFloatInputType(inputParams_.aDtype) &&
                    context_->GetOptionalInputShape(GetOffsetIdx()) != nullptr,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "offset", "not null",
                        "when the dtype of input is FLOAT8_E4M3FN/FLOAT8_E5M2, offset must be null"),
                    return false);
    return true;
}

bool QuantMatmulActivationQuantChecker::CheckDimValue(const gert::Shape & scaleShape, const gert::StorageShape *biasShape,
                                              const gert::StorageShape *pertokenShape,
                                              const std::vector<int64_t> &dimValueOfMKN) const
{
    auto x1Inner = dimValueOfMKN[X1_INNER_IDX];
    auto x2Inner = dimValueOfMKN[X2_INNER_IDX];
    auto x2Outer = dimValueOfMKN[X2_OUTER_IDX];
    auto kBSize = static_cast<uint64_t>(inputParams_.transB ? x2Inner : x2Outer);
    OP_TILING_CHECK(inputParams_.kSize != kBSize,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "x1 K, x2 K",
                        FormatString("%lu, %lu", inputParams_.kSize, kBSize).c_str(),
                        "the K dimension of x1 must be equal to the K dimension of x2"), return false);
    if (biasShape != nullptr && !BiasShapeCheck(biasShape->GetStorageShape(), scaleShape, pertokenShape)) {
        return false;
    }

    return true;
}

bool QuantMatmulActivationQuantChecker::CheckShape(const std::vector<gert::Shape *> &mandatoryShape,
                                           const gert::StorageShape *biasShape,
                                           const gert::StorageShape *pertokenShape,
                                           const std::vector<int64_t> &dimValueOfMKN) const
{
    auto& x1Shape = *mandatoryShape[0];
    auto& x2Shape = *mandatoryShape[1];
    auto& scaleShape = *mandatoryShape[2];
    size_t outDimNum = std::max(x1Shape.GetDimNum(), x2Shape.GetDimNum());
    if (!CheckShapeInRangeForOptionalInputs(scaleShape, biasShape, pertokenShape, outDimNum) ||
        !CheckDimValue(scaleShape, biasShape, pertokenShape, dimValueOfMKN) ||
        !CheckShapeInBoundary(x1Shape, GetX1Idx()) || !CheckShapeInBoundary(x2Shape, GetX2Idx())){
        return false;
    }
    if (!CheckInputValidInMxPerGroupMode(x2Shape, scaleShape, pertokenShape, dimValueOfMKN)) {
        return false;
    }
    if (!ExtraInputCheck()) {
        return false;
    }
    return true;
}
}  // namespace optiling
