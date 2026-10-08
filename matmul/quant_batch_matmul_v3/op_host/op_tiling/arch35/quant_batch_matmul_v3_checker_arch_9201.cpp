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
 * \file quant_batch_matmul_v3_checker_arch_9201.cpp
 * \brief MX-only input checker for QuantBatchMatmulV3 on DAV_9201 (Ascend960).
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include "common/op_host/op_tiling/tiling_type_mm.h"
#include "error_util.h"
#include "log/log.h"
#include "quant_batch_matmul_v3_checker_arch_9201.h"

namespace {
constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;
constexpr size_t DIM_NUM_TWO = 2;
constexpr size_t SCALE_THREE_DIM = 3;
constexpr size_t MX_SCALE_MIN_DIM_WITH_BATCH = 3;
constexpr size_t BIAS_THREE_DIM = 3;

inline bool IsFp8Dtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2;
}

inline bool IsMxInputDtype(ge::DataType dtype)
{
    return IsFp8Dtype(dtype) || dtype == ge::DT_FLOAT4_E2M1;
}

inline constexpr bool IsFp4Pair(ge::DataType aDtype, ge::DataType bDtype)
{
    return aDtype == ge::DT_FLOAT4_E2M1 && bDtype == ge::DT_FLOAT4_E2M1;
}
} // namespace

namespace optiling {

bool QuantBatchMatmulV3CheckerArch9201::LogicXOR(bool cond1, bool cond2) const
{
    uint64_t result = static_cast<uint64_t>(cond1) ^ static_cast<uint64_t>(cond2);
    return static_cast<bool>(result);
}

bool QuantBatchMatmulV3CheckerArch9201::CheckDtype() const
{
    // MX-only gate: DAV_9201 in this batch only serves MXFP8/MXFP4 with FLOAT8_E8M0 per-group scale.
    const bool isMxfp8 = IsFp8Dtype(inputParams_.aDtype) && IsFp8Dtype(inputParams_.bDtype);
    const bool isMxfp4 = IsFp4Pair(inputParams_.aDtype, inputParams_.bDtype);
    OP_TILING_CHECK(!inputParams_.isMxPerGroup || inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0 ||
                        !(isMxfp8 || isMxfp4),
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName,
                        "DAV_9201 supports only MXFP8/MXFP4 with FLOAT8_E8M0 scale in per-group mode, "
                        "actual x1 is %s, x2 is %s, scale is %s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
                    return false);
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

bool QuantBatchMatmulV3CheckerArch9201::CheckABDtypes() const
{
    OP_TILING_CHECK(
        LogicXOR(IsFp8Dtype(inputParams_.aDtype), IsFp8Dtype(inputParams_.bDtype)),
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "When one input dtype is FLOAT8, then the other input dtype must be FLOAT8, actual x1 is %s, x2 is %s.",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()),
        return false);
    OP_TILING_CHECK(
        LogicXOR((inputParams_.aDtype == ge::DT_FLOAT4_E2M1), (inputParams_.bDtype == ge::DT_FLOAT4_E2M1)),
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "When one input dtype is FLOAT4_E2M1, then the other input dtype must be FLOAT4_E2M1, "
            "actual x1 is %s, x2 is %s.",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()),
        return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckScaleDtypeWithPertoken() const
{
    OP_TILING_CHECK(inputParams_.perTokenScaleDtype != inputParams_.scaleDtype,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "For MX input, pertokenScale and scale should have the same dtypes, "
                                          "actual pertokenScale is %s and scale is %s.",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str(),
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
                    return false);
    OP_TILING_CHECK(inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "For MX input with pertokenScale, scale must be FLOAT8_E8M0, actual is %s.",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckScalesDtype() const
{
    if (context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
        context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr) {
        OP_TILING_CHECK(!CheckScaleDtypeWithPertoken(),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Check scale dtype with pertoken failed"),
                        return false);
        return true;
    }
    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                          "For MX input, pertokenScale should not be null (scale dtype is %s).",
                          ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str());
    return false;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckBiasDtype() const
{
    auto biasDesc = context_->GetOptionalInputDesc(GetBiasIdx());
    OP_TILING_CHECK(biasDesc != nullptr && inputParams_.biasDtype != ge::DT_FLOAT,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "For MX input, bias dtype should be FLOAT, actual dtype is %s.",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str()),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckOutputDtype() const
{
    OP_TILING_CHECK(!(inputParams_.cDtype == ge::DT_FLOAT || inputParams_.cDtype == ge::DT_FLOAT16 ||
                      inputParams_.cDtype == ge::DT_BF16),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "For MX input, output dtype should be FLOAT/FLOAT16/BFLOAT16, actual is %s.",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str()),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckDtypesInRange() const
{
    static const std::vector<ge::DataType> legalInputDtypes = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2,
                                                               ge::DT_FLOAT4_E2M1};
    OP_TILING_CHECK(
        std::find(legalInputDtypes.begin(), legalInputDtypes.end(), inputParams_.aDtype) == legalInputDtypes.end(),
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "The x1 dtype must be FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1, actual is %s.",
                              ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str()),
        return false);
    OP_TILING_CHECK(
        std::find(legalInputDtypes.begin(), legalInputDtypes.end(), inputParams_.bDtype) == legalInputDtypes.end(),
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "The x2 dtype must be FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1, actual is %s.",
                              ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()),
        return false);
    OP_TILING_CHECK(!(inputParams_.cDtype == ge::DT_FLOAT || inputParams_.cDtype == ge::DT_FLOAT16 ||
                      inputParams_.cDtype == ge::DT_BF16),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "Output dtype must be FLOAT/FLOAT16/BFLOAT16, actual is %s.",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str()),
                    return false);
    OP_TILING_CHECK(
        !IsMxInputDtype(inputParams_.aDtype) || inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0 ||
            (context_->GetOptionalInputDesc(GetPertokenIdx()) == nullptr ||
             context_->GetOptionalInputShape(GetPertokenIdx()) == nullptr),
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid MX dtype combination: scale=%s, pertokenScale=%s.",
                              ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                              ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str()),
        return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckWeightNzAbDtypes() const
{
    bool isFp8E4M3Pair = inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN && inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN;
    bool isFp4Pair = IsFp4Pair(inputParams_.aDtype, inputParams_.bDtype);
    OP_TILING_CHECK(!(isFp8E4M3Pair || isFp4Pair),
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName,
                        "when the format of x2 is FRACTAL_NZ, the dtypes of x1 and x2 must be "
                        "FLOAT8_E4M3FN/FLOAT4_E2M1, actual x1 is %s, x2 is %s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckWeightNzDtype4Fp4() const
{
    bool hasPerTokenScale = context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
                            context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr;
    bool isE8M0ScalePair = inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 &&
                           inputParams_.perTokenScaleDtype == ge::DT_FLOAT8_E8M0;

    OP_TILING_CHECK(
        !(hasPerTokenScale && isE8M0ScalePair),
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "when the format of x2 is FRACTAL_NZ and input dtype is FLOAT4_E2M1, pertokenScale and scale must both "
            "be provided and be FLOAT8_E8M0, actual pertokenScale is %s, scale is %s.",
            hasPerTokenScale ? ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str() : "null",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
        return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckWeightNzDtype4Fp8E4M3() const
{
    bool hasPerTokenScale = context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
                            context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr;
    bool isE8M0ScalePair = inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 &&
                           inputParams_.perTokenScaleDtype == ge::DT_FLOAT8_E8M0;

    OP_TILING_CHECK(
        !(hasPerTokenScale && isE8M0ScalePair),
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "when the format of x2 is FRACTAL_NZ and input dtype is FLOAT8_E4M3FN, pertokenScale and scale must both "
            "be FLOAT8_E8M0, actual pertokenScale is %s, scale is %s.",
            hasPerTokenScale ? ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str() : "null",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
        return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckDtype4WeightNz() const
{
    if (!CheckWeightNzAbDtypes()) {
        return false;
    }
    if (IsFp4Pair(inputParams_.aDtype, inputParams_.bDtype)) {
        return CheckWeightNzDtype4Fp4();
    }
    return CheckWeightNzDtype4Fp8E4M3();
}

bool QuantBatchMatmulV3CheckerArch9201::MxPertokenScaleShapeCheck(const gert::StorageShape* pertokenShape) const
{
    auto& pertoken = pertokenShape->GetStorageShape();
    auto pertokenShapeLen = pertoken.GetDimNum();
    OP_TILING_CHECK(pertokenShapeLen < MX_SCALE_MIN_DIM_WITH_BATCH,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "In mx quantification, pertokenScale's dimension must be at least %zu, but it "
                                          "is %zu.",
                                          MX_SCALE_MIN_DIM_WITH_BATCH, pertokenShapeLen),
                    return false);
    size_t batchDimNum = pertokenShapeLen - SCALE_THREE_DIM;
    auto mDimIdx = batchDimNum + (inputParams_.transA ? 1 : 0);
    auto kDimIdx = batchDimNum + (inputParams_.transA ? 0 : 1);
    OP_TILING_CHECK(
        static_cast<uint64_t>(pertoken.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "In mx quantification, when x1's transposition is %s, pertokenScale's dimension %zu "
                              "shape should be equal to x1 k dimension size[%lu] ceil div 64, but actual is [%ld].",
                              inputParams_.transA ? "true" : "false", kDimIdx, inputParams_.kSize,
                              pertoken.GetDim(kDimIdx)),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(mDimIdx)) != inputParams_.mSize,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "In mx quantification, when x1's transposition is %s, pertokenScale's "
                                          "dimension %zu shape should be equal to x1 m dimension size[%lu], but actual "
                                          "is [%ld].",
                                          inputParams_.transA ? "true" : "false", mDimIdx, inputParams_.mSize,
                                          pertoken.GetDim(mDimIdx)),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(pertokenShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "In mx quantification, pertokenScale's last dimension should be equal to 2, "
                                          "but actual is [%ld].",
                                          pertoken.GetDim(pertokenShapeLen - 1)),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::MxScaleShapeCheck(const gert::Shape& scaleShape) const
{
    auto scaleShapeLen = scaleShape.GetDimNum();
    OP_TILING_CHECK(scaleShapeLen < MX_SCALE_MIN_DIM_WITH_BATCH,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "In mx quantification, scale's dimension must be at least %zu, but it is %zu.",
                                          MX_SCALE_MIN_DIM_WITH_BATCH, scaleShapeLen),
                    return false);
    size_t batchDimNum = scaleShapeLen - SCALE_THREE_DIM;
    auto kDimIdx = batchDimNum + (inputParams_.transB ? 1 : 0);
    auto nDimIdx = batchDimNum + (inputParams_.transB ? 0 : 1);
    OP_TILING_CHECK(
        static_cast<uint64_t>(scaleShape.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "In mx quantification, when x2's transposition is %s, scale's dimension %zu shape "
                              "should be equal to x2 k dimension size[%lu] ceil div 64, but actual is [%ld].",
                              inputParams_.transB ? "true" : "false", kDimIdx, inputParams_.kSize,
                              scaleShape.GetDim(kDimIdx)),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(nDimIdx)) != inputParams_.nSize,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "In mx quantification, when x2's transposition is %s, scale's dimension %zu "
                                          "shape should be equal to x2 n dimension size[%lu], but actual is [%ld].",
                                          inputParams_.transB ? "true" : "false", nDimIdx, inputParams_.nSize,
                                          scaleShape.GetDim(nDimIdx)),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(scaleShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "In mx quantification, scale's last dimension shape should be equal to 2, "
                                          "but actual is [%ld].",
                                          scaleShape.GetDim(scaleShapeLen - 1)),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckBatchValidInMxPerGroupMode(const gert::Shape& scaleShape,
                                                                        const gert::Shape& pertoken,
                                                                        const gert::Shape& x1Shape,
                                                                        const gert::Shape& x2Shape) const
{
    auto perGroupX1ShapeLen = x1Shape.GetDimNum();
    auto perGroupX2ShapeLen = x2Shape.GetDimNum();
    OP_TILING_CHECK(static_cast<int64_t>(scaleShape.GetDimNum()) < static_cast<int64_t>(SCALE_THREE_DIM) ||
                        static_cast<int64_t>(pertoken.GetDimNum()) < static_cast<int64_t>(SCALE_THREE_DIM),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "In mx quantification, scale and pertokenScale must have at least 3 dims."),
                    return false);
    auto perGroupX2ScaleBatchLen = scaleShape.GetDimNum() - SCALE_THREE_DIM;
    auto perGroupX1ScaleBatchLen = pertoken.GetDimNum() - SCALE_THREE_DIM;
    auto perGroupX1BatchLen = (perGroupX1ShapeLen > DIM_NUM_TWO) ? (perGroupX1ShapeLen - DIM_NUM_TWO) : 0;
    auto perGroupX2BatchLen = (perGroupX2ShapeLen > DIM_NUM_TWO) ? (perGroupX2ShapeLen - DIM_NUM_TWO) : 0;
    OP_TILING_CHECK(perGroupX2ScaleBatchLen != perGroupX2BatchLen,
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName,
                        "In mx quantification, the batch dimension num of scale must be equal to that of x2. "
                        "scaleBatchDimNum: %zu, x2BatchDimNum: %zu.",
                        perGroupX2ScaleBatchLen, perGroupX2BatchLen),
                    return false);
    OP_TILING_CHECK(perGroupX1ScaleBatchLen != perGroupX1BatchLen,
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName,
                        "In mx quantification, the batch dimension num of pertokenScale must be equal to that of x1. "
                        "pertokenBatchDimNum: %zu, x1BatchDimNum: %zu.",
                        perGroupX1ScaleBatchLen, perGroupX1BatchLen),
                    return false);
    for (size_t i = 0; i < perGroupX2BatchLen; ++i) {
        OP_TILING_CHECK(scaleShape.GetDim(i) != x2Shape.GetDim(i),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "In mx quantification, the batch dimension of scale must be equal to "
                                              "that of x2. dimIndex: %zu, scaleBatch: %ld, x2Batch: %ld.",
                                              i, scaleShape.GetDim(i), x2Shape.GetDim(i)),
                        return false);
    }
    for (size_t i = 0; i < perGroupX1BatchLen; ++i) {
        OP_TILING_CHECK(pertoken.GetDim(i) != x1Shape.GetDim(i),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "In mx quantification, the batch dimension of pertokenScale must be "
                                              "equal to that of x1. dimIndex: %zu, pertokenBatch: %ld, x1Batch: %ld.",
                                              i, pertoken.GetDim(i), x1Shape.GetDim(i)),
                        return false);
    }
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckInputValidInMxPerGroupMode(const gert::Shape& scaleShape,
                                                                       const gert::StorageShape* pertokenShape,
                                                                       const gert::Shape& x1Shape,
                                                                       const gert::Shape& x2Shape,
                                                                       const std::vector<int64_t>& dimValueOfMKN) const
{
    if (!inputParams_.isMxPerGroup) {
        return true;
    }
    OP_TILING_CHECK(inputParams_.groupSizeM != 1ULL || inputParams_.groupSizeN != 1ULL ||
                        inputParams_.groupSizeK != 32ULL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "When scale dtype is FLOAT8_E8M0, input or infered "
                                          "[groupSizeM, groupSizeN, groupSizeK] should be [1, 1, 32], but now "
                                          "[groupSizeM, groupSizeN, groupSizeK] is [%lu, %lu, %lu].",
                                          inputParams_.groupSizeM, inputParams_.groupSizeN, inputParams_.groupSizeK),
                    return false);
    if (pertokenShape == nullptr) {
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "The pertokenScale is required input when scale dtype is FLOAT8_E8M0, but pertoken is "
                              "null.");
        return false;
    }
    OP_TILING_CHECK(!MxPertokenScaleShapeCheck(pertokenShape),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The perTokenScale shape check failed."), return false);
    OP_TILING_CHECK(!MxScaleShapeCheck(scaleShape),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The scale shape check failed."), return false);
    OP_TILING_CHECK(!CheckBatchValidInMxPerGroupMode(scaleShape, pertokenShape->GetStorageShape(), x1Shape, x2Shape),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The mx batch check failed."), return false);
    bool isFp4Input = inputParams_.aDtype == ge::DT_FLOAT4_E2M1;
    OP_TILING_CHECK(isFp4Input && (dimValueOfMKN[2] <= 2 || dimValueOfMKN[0] <= 2),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "When the dtype of input is FLOAT4_E2M1, the K dimension must be greater "
                                          "than 2. Actual x1 inner axis shape is [%ld], x2 inner axis shape is [%ld].",
                                          dimValueOfMKN[0], dimValueOfMKN[2]),
                    return false);
    OP_TILING_CHECK(isFp4Input && (dimValueOfMKN[2] % 2 != 0 || dimValueOfMKN[0] % 2 != 0),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "When the dtype of input is FLOAT4_E2M1, the inner axis of x1 and x2 must "
                                          "be even numbers. Actual x1 inner axis shape is [%ld], x2 inner axis shape "
                                          "is [%ld].",
                                          dimValueOfMKN[0], dimValueOfMKN[2]),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckShapeInRangeForOptionalInputs(const gert::Shape& scaleShape,
                                                                          const gert::StorageShape* biasShape,
                                                                          const gert::StorageShape* pertokenShape,
                                                                          const gert::StorageShape* offsetShape,
                                                                          size_t outDimNum) const
{
    if (biasShape != nullptr) {
        auto biasDimNum = biasShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(!(biasDimNum == 1 || biasDimNum == BIAS_THREE_DIM),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "The bias dimension should equal to 1 or 3, but it is %zu.", biasDimNum),
                        return false);
        OP_TILING_CHECK(biasDimNum == BIAS_THREE_DIM && outDimNum != biasDimNum,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "When bias dimension equal to 3, output dimension must be 3, but it is "
                                              "%zu.",
                                              outDimNum),
                        return false);
    }
    OP_TILING_CHECK(offsetShape != nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "For MX input, offset must be null."), return false);
    if (pertokenShape != nullptr) {
        auto pertokenDimNum = pertokenShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(!inputParams_.isMxPerGroup && (pertokenDimNum != 1 || scaleShape.GetDimNum() != 1),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "When not G-B/B-B or mx quantification, dimNum of pertokenScale and "
                                              "scale must be 1, actual are [%zu] and [%zu].",
                                              pertokenDimNum, scaleShape.GetDimNum()),
                        return false);
    }
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckShapeInBoundary(const gert::Shape& shape, uint32_t shapeIdx) const
{
    int64_t mul = 1;
    int64_t mulBound = 1;
    const char* dimName = shapeIdx == GetX1Idx() ? "x1" : "x2";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t curDim = shape.GetDim(i);
        OP_TILING_CHECK(curDim <= 0 || curDim > static_cast<int64_t>(INT32_MAX),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "Input shape must be within the range of [1,%d], actual %zu dimension "
                                              "of %s is %ld.",
                                              INT32_MAX, i, dimName, curDim),
                        return false);
        mulBound = curDim * mul;
        OP_TILING_CHECK(mulBound / curDim != mul,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "Multiple of %s shape dims should be in boundary of INT64_MAX.", dimName),
                        return false);
        mul = mulBound;
    }
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::BiasShapeCheck(const gert::Shape& biasShape, const gert::Shape& scaleShape,
                                                       const gert::StorageShape* pertokenShape) const
{
    auto biasDimNum = biasShape.GetDimNum();
    if (biasDimNum == BIAS_THREE_DIM) {
        auto biasFirstDim = static_cast<uint64_t>(biasShape.GetDim(0));
        auto biasSecondDim = static_cast<uint64_t>(biasShape.GetDim(1));
        auto biasThirdDim = static_cast<uint64_t>(biasShape.GetDim(2));
        OP_TILING_CHECK(biasFirstDim != inputParams_.batchC,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "Input bias 1st dimension shape should equal to batchC[%lu], but it is "
                                              "%zu.",
                                              inputParams_.batchC, biasFirstDim),
                        return false);
        OP_TILING_CHECK(biasSecondDim != 1,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "Input bias 2nd dimension shape should equal to 1, but it is %zu.",
                                              biasSecondDim),
                        return false);
        OP_TILING_CHECK(biasThirdDim != inputParams_.nSize,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "Input bias 3rd dimension shape should equal to inputParams_.nSize, but "
                                              "it is %zu while n is %lu.",
                                              biasThirdDim, inputParams_.nSize),
                        return false);
    }
    if (biasDimNum == 1) {
        OP_TILING_CHECK(static_cast<uint64_t>(biasShape.GetDim(0)) != inputParams_.nSize,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "Input bias dimension shape should equal n, but it is %ld while n is "
                                              "%lu.",
                                              biasShape.GetDim(0), inputParams_.nSize),
                        return false);
    }
    OP_TILING_CHECK(IsFp8Dtype(inputParams_.aDtype) && inputParams_.scaleDtype == ge::DT_FLOAT &&
                        static_cast<uint64_t>(scaleShape.GetDim(0)) == inputParams_.nSize &&
                        inputParams_.nSize != 1UL && pertokenShape != nullptr &&
                        inputParams_.perTokenScaleDtype == ge::DT_FLOAT &&
                        pertokenShape->GetStorageShape().GetDim(0) == 1L && inputParams_.mSize != 1UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Input bias is unsupported."), return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::ExtraInputCheck() const
{
    OP_TILING_CHECK(context_->GetOptionalInputShape(GetOffsetIdx()) != nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Not support offset with MX input dtype(%s) yet.",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str()),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::PerTokenDimValueCheck(const gert::Shape& scaleShape,
                                                              const gert::StorageShape* pertokenShape) const
{
    auto& pertoken = pertokenShape->GetStorageShape();
    uint64_t perTokenDim0 = static_cast<uint64_t>(pertoken.GetDim(0));
    OP_TILING_CHECK(pertoken.GetDimNum() == 1 && perTokenDim0 == inputParams_.mSize && scaleShape.GetDimNum() == 1 &&
                        (scaleShape.GetDim(0) != 1 &&
                         static_cast<uint64_t>(scaleShape.GetDim(0)) != inputParams_.nSize),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "PerTokenScale dimension 0 size equal to m[%lu], scale dimension 0 size "
                                          "must be equal to 1 or n[%lu], actual is [%ld].",
                                          inputParams_.mSize, inputParams_.nSize, scaleShape.GetDim(0)),
                    return false);
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckDimValue(const gert::Shape& scaleShape,
                                                      const gert::StorageShape* biasShape,
                                                      const gert::StorageShape* pertokenShape,
                                                      const gert::StorageShape* offsetShape,
                                                      const std::vector<int64_t>& dimValueOfMKN) const
{
    auto x2Inner = dimValueOfMKN[2];
    auto x2Outer = dimValueOfMKN[3];
    auto kBSize = static_cast<uint64_t>(inputParams_.transB ? x2Inner : x2Outer);
    OP_TILING_CHECK(inputParams_.kSize != kBSize,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "The size of k dimension of x1[%lu] is not equal to the size of k dimension "
                                          "of x2[%lu]",
                                          inputParams_.kSize, kBSize),
                    return false);
    if (biasShape != nullptr && !BiasShapeCheck(biasShape->GetStorageShape(), scaleShape, pertokenShape)) {
        return false;
    }
    if (offsetShape != nullptr) {
        OP_TILING_CHECK(inputParams_.cDtype == ge::DT_INT8 &&
                            !(offsetShape->GetStorageShape().GetDim(0) == 1 ||
                              static_cast<uint64_t>(offsetShape->GetStorageShape().GetDim(0)) == inputParams_.nSize),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "The offset dimension value must be 1 or n[%lu], but it is %ld.",
                                              inputParams_.nSize, offsetShape->GetStorageShape().GetDim(0)),
                        return false);
    }
    auto scaleShapeLen = scaleShape.GetDimNum();
    OP_TILING_CHECK(
        scaleShapeLen != 1 && (inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64 ||
                               pertokenShape == nullptr),
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "When scaleDtype is UINT64 or INT64 or pertokenScale is None, scale's dimension must be "
                              "1, actually is : %zu",
                              scaleShapeLen),
        return false);
    if (pertokenShape != nullptr) {
        OP_TILING_CHECK(!PerTokenDimValueCheck(scaleShape, pertokenShape),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Check perTokenShape failed"), return false);
    }
    return true;
}

bool QuantBatchMatmulV3CheckerArch9201::CheckShape(const std::vector<gert::Shape*>& mandtoryShape,
                                                   const gert::StorageShape* biasShape,
                                                   const gert::StorageShape* pertokenShape,
                                                   const std::vector<int64_t>& dimValueOfMKN) const
{
    auto& x1Shape = *mandtoryShape[0];
    auto& x2Shape = *mandtoryShape[1];
    auto& scaleShape = *mandtoryShape[2];
    auto offsetShape = context_->GetOptionalInputShape(GetOffsetIdx());
    size_t outDimNum = std::max(x1Shape.GetDimNum(), x2Shape.GetDimNum());
    if (!CheckShapeInRangeForOptionalInputs(scaleShape, biasShape, pertokenShape, offsetShape, outDimNum) ||
        !CheckDimValue(scaleShape, biasShape, pertokenShape, offsetShape, dimValueOfMKN) ||
        !CheckShapeInBoundary(x1Shape, GetX1Idx()) || !CheckShapeInBoundary(x2Shape, GetX2Idx())) {
        return false;
    }
    if (!CheckInputValidInMxPerGroupMode(scaleShape, pertokenShape, x1Shape, x2Shape, dimValueOfMKN)) {
        return false;
    }
    if (!ExtraInputCheck()) {
        return false;
    }
    return true;
}
} // namespace optiling
