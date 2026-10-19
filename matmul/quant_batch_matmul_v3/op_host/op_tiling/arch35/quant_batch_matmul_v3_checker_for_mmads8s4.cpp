/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_checker_for_mmads8s4.cpp
 * \brief
 */

#include "quant_batch_matmul_v3_checker_for_mmads8s4.h"

#include "common/op_host/op_tiling/tiling_type_mm.h"
#include "error_util.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
// X2_PERGROUP_* constants live in qmmv3_tiling_const so that the gate and the checker share one source
#include "quant_batch_matmul_v3_tiling_util.h"

namespace {
constexpr size_t LAST_FIRST_DIM_INDEX = 1;
constexpr size_t LAST_SECOND_DIM_INDEX = 2;
constexpr size_t BIAS_THREE_DIM = 3;
// Lower bound on the rank of an X2 Per-Group scale, whose shape is [..., ceilDiv(K, G), N].
constexpr size_t X2_PERGROUP_SCALE_MIN_RANK = 2;
} // namespace

namespace optiling {

using Ops::NN::FormatString;

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckDtypesInRange() const
{
    static const std::vector<ge::DataType> legalInputX1Dtypes = {ge::DT_INT8, ge::DT_INT4};
    static const std::vector<ge::DataType> legalInputX2Dtypes = {ge::DT_INT8, ge::DT_INT4};
    static const std::vector<ge::DataType> legalOutputDtypes = {ge::DT_INT8, ge::DT_FLOAT16};
    // x1 supports INT8 and INT4.
    OP_TILING_CHECK(std::find(legalInputX1Dtypes.begin(), legalInputX1Dtypes.end(), inputParams_.aDtype) ==
                        legalInputX1Dtypes.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x1", ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        "the dtype of x1 must be INT8/INT4"),
                    return false);
    // x2 supports INT8, INT4.
    OP_TILING_CHECK(std::find(legalInputX2Dtypes.begin(), legalInputX2Dtypes.end(), inputParams_.bDtype) ==
                        legalInputX2Dtypes.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x2", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
                        "the dtype of x2 must be INT8/INT4"),
                    return false);
    // Output supports INT8 and FLOAT16.
    OP_TILING_CHECK(
        std::find(legalOutputDtypes.begin(), legalOutputDtypes.end(), inputParams_.cDtype) == legalOutputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(inputParams_.opName, "output",
                                              ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                                              "the dtype of output must be INT8/FLOAT16"),
        return false);
    // offset supports FLOAT only.
    auto offsetDesc = context_->GetOptionalInputDesc(GetOffsetIdx());
    OP_TILING_CHECK(
        (offsetDesc && context_->GetOptionalInputShape(GetOffsetIdx()) != nullptr) &&
            offsetDesc->GetDataType() != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(inputParams_.opName, "offset",
                                              ge::TypeUtils::DataTypeToSerialString(offsetDesc->GetDataType()).c_str(),
                                              "the dtype of offset must be FLOAT"),
        return false);
    // scale supports UINT64 and INT64 only.
    OP_TILING_CHECK(
        !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(inputParams_.opName, "scale",
                                              ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                                              "the dtype of scale must be UINT64/INT64"),
        return false);
    // A8W4 X2 Per-Group converts FP16 bias to FP32 for AIV post-add. A8W8 X2
    // Per-Group also accepts FP16 post-bias. Other S8S4 modes keep
    // the original INT32 requirement. isX2PerGroup is set after this dtype check,
    // so use the non-zero group_size attribute as the early per-group discriminator.
    const bool isA8W8PerGroup = inputParams_.groupSizeK != 0UL && inputParams_.aDtype == ge::DT_INT8 &&
                                inputParams_.bDtype == ge::DT_INT8;
    const bool isA8W4PerGroup = inputParams_.groupSizeK != 0UL && inputParams_.aDtype == ge::DT_INT8 &&
                                inputParams_.bDtype == ge::DT_INT4;
    const ge::DataType expectedBiasDtype = isA8W8PerGroup ? ge::DT_FLOAT16 :
                                          (isA8W4PerGroup ? ge::DT_FLOAT16 : ge::DT_INT32);
    const char* biasDtypeReason = isA8W8PerGroup ? "for A8W8 X2 Per-Group, bias must be FLOAT16" :
                                 (isA8W4PerGroup ? "for A8W4 X2 Per-Group, bias must be FLOAT16" :
                                                  "the dtype of bias must be INT32");
    OP_TILING_CHECK(
        (context_->GetOptionalInputDesc(GetBiasIdx()) != nullptr &&
         context_->GetOptionalInputShape(GetBiasIdx()) != nullptr) &&
            inputParams_.biasDtype != expectedBiasDtype,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(inputParams_.opName, "bias",
                                              ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
                                              biasDtypeReason),
        return false);
    // pertokenScale is not supported in the mmad S8S4 path.
    OP_TILING_CHECK((context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
                     context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "pertokenScale", "not null",
                                                          "pertokenScale must be null"),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckABDtypes() const
{
    // INT8 x1 accepts INT8 or INT4 x2.
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 &&
                        !(inputParams_.bDtype == ge::DT_INT8 || inputParams_.bDtype == ge::DT_INT4),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x2", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
                        "when the dtype of x1 is INT8, the dtype of x2 must be INT8/INT4"),
                    return false);

    // INT4 x1 accepts INT4 x2.
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && inputParams_.bDtype != ge::DT_INT4,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x2", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
                        "when the dtype of x1 is INT4, the dtype of x2 must be INT4"),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckDtype() const
{
    if (!CheckDtypesInRange()) {
        return false;
    }
    if (!CheckABDtypes()) {
        return false;
    }
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckBias(const gert::StorageShape* biasShape) const
{
    if (biasShape != nullptr) {
        auto biasDimNum = biasShape->GetStorageShape().GetDimNum();
        const bool isA8W4PerGroup = inputParams_.isX2PerGroup && inputParams_.aDtype == ge::DT_INT8 &&
                                    inputParams_.bDtype == ge::DT_INT4;
        const bool isValidBiasDim = biasDimNum == 1 || (isA8W4PerGroup && biasDimNum == BIAS_THREE_DIM);
        OP_TILING_CHECK(!isValidBiasDim,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(inputParams_.opName, "bias",
                                                                 FormatString("%zuD", biasDimNum).c_str(),
                                                                 isA8W4PerGroup
                                                                     ? "the shape dim of bias must be 1 or 3"
                                                                     : "the shape dim of bias must be 1"),
                        return false);
        auto outputShape = context_->GetOutputShape(0);
        const std::string outputDim =
            outputShape == nullptr ? "null" : FormatString("%zuD", outputShape->GetStorageShape().GetDimNum());
        OP_TILING_CHECK(
            biasDimNum == BIAS_THREE_DIM &&
                (outputShape == nullptr || outputShape->GetStorageShape().GetDimNum() != BIAS_THREE_DIM),
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                inputParams_.opName, "output", outputDim.c_str(),
                "when the shape dim of bias is 3, the shape dim of output must be 3"),
            return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckOffset(const gert::StorageShape* offsetShape) const
{
    if (offsetShape != nullptr) {
        // offset is only allowed when the output dtype is INT8.
        OP_TILING_CHECK(
            inputParams_.cDtype != ge::DT_INT8,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "offset", "not null",
                                                  "when the dtype of output is not INT8, offset must be null"),
            return false);
        // offset must be 1D.
        OP_TILING_CHECK(
            offsetShape->GetStorageShape().GetDimNum() != 1,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                inputParams_.opName, "offset", FormatString("%zuD", offsetShape->GetStorageShape().GetDimNum()).c_str(),
                "the shape dim of offset must be 1"),
            return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckShapeInRangeForOptionalInputs(const gert::StorageShape* biasShape,
                                                                            const gert::StorageShape* offsetShape) const
{
    return CheckBias(biasShape) && CheckOffset(offsetShape);
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckShapeInBoundary(const gert::Shape& shape, uint32_t shapeIdx) const
{
    int64_t mul = 1;
    int64_t mulBound = 1;
    const char* dimName = shapeIdx == GetX1Idx() ? "x1" : "x2";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t curDim = shape.GetDim(i);

        // Each x1/x2 dimension must stay within INT32 range.
        OP_TILING_CHECK(
            curDim <= 0 || curDim > static_cast<int64_t>(INT32_MAX),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                inputParams_.opName, FormatString("%s dimension %zu", dimName, i).c_str(),
                std::to_string(curDim).c_str(),
                FormatString("the dimension value of %s must be within the range of [1,%d]", dimName, INT32_MAX)
                    .c_str()),
            return false);
        // The total element count must stay within INT64 range.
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

bool QuantBatchMatmulV3Checker4MmadS8S4::ExtraInputCheck() const
{
    // INT4 x1 does not support transA.
    OP_TILING_CHECK(
        inputParams_.aDtype == ge::DT_INT4 && inputParams_.transA,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "trans_a", inputParams_.transA ? "true" : "false",
                                              "when the dtype of x1 is INT4, trans_a must be false"),
        return false);

    // x1 must use ND format.
    auto x1Desc = context_->GetInputDesc(GetX1Idx());
    auto x1Format = static_cast<ge::Format>(ge::GetPrimaryFormat(x1Desc->GetStorageFormat()));
    OP_TILING_CHECK(x1Format != ge::Format::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(inputParams_.opName, "x1",
                                               ge::TypeUtils::FormatToSerialString(x1Format).c_str(), "ND"),
                    return false);
    // INT4 x1 requires x2 to use FRACTAL_NZ.
    auto x2Desc = context_->GetInputDesc(GetX2Idx());
    auto x2Format = static_cast<ge::Format>(ge::GetPrimaryFormat(x2Desc->GetStorageFormat()));
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && x2Format != ge::Format::FORMAT_FRACTAL_NZ,
                    OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                        inputParams_.opName, "x2", ge::TypeUtils::FormatToSerialString(x2Format).c_str(),
                        "when the dtype of x1 is INT4, the format of x2 must be FRACTAL_NZ"),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckX2PerGroup(const gert::Shape& scaleShape,
                                                         const gert::Shape& x2Shape) const
{
    if (!inputParams_.isX2PerGroup) {
        return true;
    }
    // 1) groupSize must be [1, 1, G], where G is a multiple of C0 within [64, 65472]
    OP_TILING_CHECK(
        inputParams_.groupSizeM != 1UL || inputParams_.groupSizeN != 1UL,
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            inputParams_.opName, "groupSizeM, groupSizeN, groupSizeK",
            FormatString("%lu, %lu, %lu", inputParams_.groupSizeM, inputParams_.groupSizeN,
                         inputParams_.groupSizeK).c_str(),
            "for X2 Per-Group, [groupSizeM, groupSizeN, groupSizeK] must be [1, 1, G], "
            "groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32"),
        return false);
    OP_TILING_CHECK(
        inputParams_.groupSizeK % qmmv3_tiling_const::X2_PERGROUP_ALIGN_SIZE != 0UL ||
            inputParams_.groupSizeK < qmmv3_tiling_const::X2_PERGROUP_MIN_SIZE ||
            inputParams_.groupSizeK > qmmv3_tiling_const::X2_PERGROUP_MAX_SIZE,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            inputParams_.opName, "groupSizeK", std::to_string(inputParams_.groupSizeK).c_str(),
            FormatString("groupSizeK must be a multiple of %lu and within [%lu, %lu]",
                         qmmv3_tiling_const::X2_PERGROUP_ALIGN_SIZE, qmmv3_tiling_const::X2_PERGROUP_MIN_SIZE,
                         qmmv3_tiling_const::X2_PERGROUP_MAX_SIZE).c_str()),
        return false);
    // 2) dtype combination
    OP_TILING_CHECK(inputParams_.cDtype != ge::DT_FLOAT16,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "output",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                        "for X2 Per-Group, the dtype of output must be FLOAT16"),
                    return false);
    OP_TILING_CHECK(inputParams_.scaleDtype != ge::DT_UINT64,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "scale",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                        "for X2 Per-Group, the dtype of scale must be UINT64"),
                    return false);
    // A8W4 has its own per-group kernel; both weight types share this checker and host tiling.
    OP_TILING_CHECK(inputParams_.aDtype != ge::DT_INT8 ||
                        (inputParams_.bDtype != ge::DT_INT8 && inputParams_.bDtype != ge::DT_INT4),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x2", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
                        "for X2 Per-Group, x1 must be INT8 and x2 must be INT8/INT4"),
                    return false);
    // 3) layout and transpose. SRS 4.1.5 item 3 asks for an explicit error AND for IsCapable() to
    //    guard the same predicates, so that a malformed case can never fall through to another quant
    //    mode silently. IsCapable() cannot report anything and returning false there really does hand
    //    the case on, so the loud check lives here and IsCapable() keeps them only as a guard.
    OP_TILING_CHECK(inputParams_.transA,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "trans_a", "true",
                                                          "for X2 Per-Group, trans_a must be false"),
                    return false);
    auto x1PerGroupDesc = context_->GetInputDesc(GetX1Idx());
    auto x1PerGroupFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(x1PerGroupDesc->GetStorageFormat()));
    OP_TILING_CHECK(x1PerGroupFormat != ge::Format::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                        inputParams_.opName, "x1",
                        ge::TypeUtils::FormatToSerialString(x1PerGroupFormat).c_str(),
                        "for X2 Per-Group, the format of x1 must be ND"),
                    return false);
    auto x2PerGroupDesc = context_->GetInputDesc(GetX2Idx());
    auto x2PerGroupFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(x2PerGroupDesc->GetStorageFormat()));
    OP_TILING_CHECK(x2PerGroupFormat != ge::Format::FORMAT_FRACTAL_NZ,
                    OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                        inputParams_.opName, "x2",
                        ge::TypeUtils::FormatToSerialString(x2PerGroupFormat).c_str(),
                        "for X2 Per-Group, the format of x2 must be FRACTAL_NZ"),
                    return false);
    // 4) offset and pertokenScale must be null. A8W4 accepts FP16 bias [N]
    // or [batchC, 1, N] for 3D output; A8W8 accepts FP16 bias [N].
    OP_TILING_CHECK(inputParams_.isPertoken || context_->GetOptionalInputShape(GetOffsetIdx()) != nullptr,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "offset/pertokenScale", "not null",
                        "for X2 Per-Group, offset and pertokenScale must be null"),
                    return false);
    // 5) N must be even for INT4 weights (two elements per byte)
    OP_TILING_CHECK(inputParams_.bDtype == ge::DT_INT4 && (inputParams_.nSize & 1UL) != 0UL,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "n", std::to_string(inputParams_.nSize).c_str(),
                        "when the dtype of x2 is INT4, n must be an even number"),
                    return false);
    // 6) flat-vector invariants of the A8W8 kernel (SRS 4.1.5 item 5, N4): the m/n tails feed flat
    // Cast/Add repeat counts and the zone copies use whole 16/32-element units, so m must be a
    // multiple of 16 (MMAD row) and n a multiple of 32 (N0 column).
    OP_TILING_CHECK(inputParams_.bDtype == ge::DT_INT8 &&
                        inputParams_.mSize % qmmv3_tiling_const::CUBE_BLOCK != 0UL,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "m", std::to_string(inputParams_.mSize).c_str(),
                        "for X2 Per-Group A8W8, m must be a multiple of 16"),
                    return false);
    OP_TILING_CHECK(inputParams_.bDtype == ge::DT_INT8 &&
                        inputParams_.nSize % qmmv3_tiling_const::CUBE_REDUCE_BLOCK != 0UL,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "n", std::to_string(inputParams_.nSize).c_str(),
                        "for X2 Per-Group A8W8, n must be a multiple of 32"),
                    return false);
    // 7) scale shape: same rank as x2, last two dims are [ceilDiv(K, G), N], batch prefix equal to x2
    const auto scaleRank = scaleShape.GetDimNum();
    const auto x2Rank = x2Shape.GetDimNum();
    OP_TILING_CHECK(scaleRank < X2_PERGROUP_SCALE_MIN_RANK || scaleRank != x2Rank,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "scale", FormatString("%zuD", scaleRank).c_str(),
                        FormatString("for X2 Per-Group, the shape dim of scale must be at least 2 and the same "
                                     "as that of x2 (%zuD)", x2Rank).c_str()),
                    return false);
    // Keep the original A8W8 positive scale batch check.
    if (inputParams_.bDtype == ge::DT_INT8) {
        for (size_t i = 0UL; i + LAST_SECOND_DIM_INDEX < scaleRank; ++i) {
            const int64_t scaleBatch = scaleShape.GetDim(i);
            const int64_t x2Batch = x2Shape.GetDim(i);
            OP_TILING_CHECK(scaleBatch <= 0L || x2Batch <= 0L,
                            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                                inputParams_.opName, "scale batch, x2 batch",
                                FormatString("%ld, %ld", scaleBatch, x2Batch).c_str(),
                                "for A8W8 X2 Per-Group, scale and x2 batch dims must be positive"),
                            return false);
        }
    }
    // AnalyzeBatchInfo reads output C1..C4. Validate every broadcast coordinate before use.
    const auto& x1Shape = context_->GetInputShape(GetX1Idx())->GetOriginShape();
    const auto& yShape = context_->GetOutputShape(0)->GetStorageShape();
    const size_t x1Rank = x1Shape.GetDimNum();
    const size_t yRank = yShape.GetDimNum();
    const size_t expectedRank = x1Rank > x2Rank ? x1Rank : x2Rank;
    constexpr size_t maxRank = 6UL;
    OP_TILING_CHECK(x1Rank < X2_PERGROUP_SCALE_MIN_RANK || expectedRank > maxRank ||
                        yRank != expectedRank,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "output", FormatString("%zuD", yRank).c_str(),
                        FormatString("for X2 Per-Group, x1/x2 ranks must be 2..6 and output rank "
                                     "must be %zuD", expectedRank).c_str()),
                    return false);
    for (size_t i = 0UL; i + LAST_SECOND_DIM_INDEX < expectedRank; ++i) {
        const int64_t aDim = i < expectedRank - x1Rank ? 1 : x1Shape.GetDim(i - (expectedRank - x1Rank));
        const int64_t bDim = i < expectedRank - x2Rank ? 1 : x2Shape.GetDim(i - (expectedRank - x2Rank));
        const int64_t yDim = yShape.GetDim(i);
        const int64_t expectedDim = aDim > bDim ? aDim : bDim;
        OP_TILING_CHECK(aDim <= 0 || bDim <= 0 || yDim != expectedDim,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "output batch, expected broadcast batch",
                            FormatString("%ld, %ld", yDim, expectedDim).c_str(),
                            FormatString("for X2 Per-Group, output batch dim %zu must equal max(x1, x2)", i).c_str()),
                        return false);
    }
    OP_TILING_CHECK(yShape.GetDim(yRank - LAST_SECOND_DIM_INDEX) != static_cast<int64_t>(inputParams_.mSize) ||
                        yShape.GetDim(yRank - LAST_FIRST_DIM_INDEX) != static_cast<int64_t>(inputParams_.nSize),
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "output M, N",
                        FormatString("%ld, %ld", yShape.GetDim(yRank - LAST_SECOND_DIM_INDEX),
                                     yShape.GetDim(yRank - LAST_FIRST_DIM_INDEX)).c_str(),
                        FormatString("for X2 Per-Group, output last two dims must be [%lu, %lu]",
                                     inputParams_.mSize, inputParams_.nSize).c_str()),
                    return false);
    const uint64_t groupCnt = (inputParams_.kSize + inputParams_.groupSizeK - 1UL) / inputParams_.groupSizeK;
    const auto scaleGroupCnt = static_cast<uint64_t>(scaleShape.GetDim(scaleRank - LAST_SECOND_DIM_INDEX));
    const auto scaleN = static_cast<uint64_t>(scaleShape.GetDim(scaleRank - LAST_FIRST_DIM_INDEX));
    OP_TILING_CHECK(scaleGroupCnt != groupCnt || scaleN != inputParams_.nSize,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "scale last two dims",
                        FormatString("%lu, %lu", scaleGroupCnt, scaleN).c_str(),
                        FormatString("the last two dims of scale must be [ceilDiv(K, G), N] = [%lu, %lu], "
                                     "where K=%lu, G=%lu",
                                     groupCnt, inputParams_.nSize, inputParams_.kSize,
                                     inputParams_.groupSizeK).c_str()),
                    return false);
    for (size_t i = 0UL; i + LAST_SECOND_DIM_INDEX < scaleRank; ++i) {
        OP_TILING_CHECK(scaleShape.GetDim(i) != x2Shape.GetDim(i),
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "scale batch, x2 batch",
                            FormatString("%ld, %ld", scaleShape.GetDim(i), x2Shape.GetDim(i)).c_str(),
                            "for X2 Per-Group, the batch dims of scale must be the same as those of x2"),
                        return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckDimValue(const gert::Shape& scaleShape,
                                                       const gert::StorageShape* biasShape,
                                                       const gert::StorageShape* offsetShape,
                                                       const std::vector<int64_t>& dimValueOfMKN) const
{
    // dimValueOfMKN stores x1 inner, x1 outer, x2 inner, and x2 outer.
    auto x1Inner = dimValueOfMKN[0];
    auto x2Inner = dimValueOfMKN[2];
    auto x2Outer = dimValueOfMKN[3];
    auto kBSize = static_cast<uint64_t>(inputParams_.transB ? x2Inner : x2Outer);
    OP_TILING_CHECK(inputParams_.kSize != kBSize,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "x1 K, x2 K", FormatString("%lu, %lu", inputParams_.kSize, kBSize).c_str(),
                        "the K dimension of x1 must be equal to the K dimension of x2"),
                    return false);
    if (biasShape != nullptr) {
        const auto& bias = biasShape->GetStorageShape();
        if (bias.GetDimNum() == BIAS_THREE_DIM) {
            const auto biasBatch = static_cast<uint64_t>(bias.GetDim(0));
            const auto biasMiddle = static_cast<uint64_t>(bias.GetDim(1));
            const auto biasN = static_cast<uint64_t>(bias.GetDim(2));
            OP_TILING_CHECK(
                biasBatch != inputParams_.batchC || biasMiddle != 1UL || biasN != inputParams_.nSize,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    inputParams_.opName, "bias shape, expected bias shape",
                    FormatString("[%lu, %lu, %lu], [%lu, 1, %lu]", biasBatch, biasMiddle, biasN,
                                 inputParams_.batchC, inputParams_.nSize).c_str(),
                    "when bias is 3D, its shape must be [batchC, 1, N]"),
                return false);
        } else {
            OP_TILING_CHECK(
                static_cast<uint64_t>(bias.GetDim(0)) != inputParams_.nSize,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    inputParams_.opName, "biasDim, n",
                    FormatString("%ld, %lu", bias.GetDim(0), inputParams_.nSize).c_str(),
                    "dimension 0 of bias must be equal to n"),
                return false);
        }
    }
    // offset shape must be 1 or N.
    OP_TILING_CHECK(offsetShape != nullptr &&
                        !(offsetShape->GetStorageShape().GetDim(0) == 1 ||
                          static_cast<uint64_t>(offsetShape->GetStorageShape().GetDim(0)) == inputParams_.nSize),
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "n, offsetDim",
                        FormatString("%lu, %ld", inputParams_.nSize, offsetShape->GetStorageShape().GetDim(0)).c_str(),
                        "dimension 0 of offset must be 1 or n"),
                    return false);
    // scale must be 1D, except for X2 Per-Group whose scale is [..., ceilDiv(K, G), N].
    OP_TILING_CHECK(!inputParams_.isX2PerGroup && scaleShape.GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(inputParams_.opName, "scale",
                                                             FormatString("%zuD", scaleShape.GetDimNum()).c_str(),
                                                             "the shape dim of scale must be 1"),
                    return false);
    // INT8 x1 supports PerTensor, PerChannel and X2 Per-Group.
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 && !(inputParams_.isPerTensor || inputParams_.isPerChannel
                                                                                     || inputParams_.isX2PerGroup),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x1", ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        "when the dtype of x1 is INT8, the quantization mode must be PerTensor/PerChannel/PerGroup"),
                    return false);
    // INT4 x1 supports PerChannel only.
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && !inputParams_.isPerChannel,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x1", ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        "when the dtype of x1 is INT4, the quantization mode must be PerChannel"),
                    return false);
    // INT4 x1 requires an even inner axis.
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && (x1Inner < 0 || x1Inner % 2 != 0),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "x1 last axis", std::to_string(x1Inner).c_str(),
                        "when the dtype of x1 is INT4, the last axis of x1 must be a positive even number"),
                    return false);
    // INT4 x2 requires an even inner axis.
    OP_TILING_CHECK(inputParams_.bDtype == ge::DT_INT4 && (x2Inner < 0 || x2Inner % 2 != 0),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "x2 last axis", std::to_string(x2Inner).c_str(),
                        "when the dtype of x2 is INT4, the last axis of x2 must be a positive even number"),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckShape(const std::vector<gert::Shape*>& mandtoryShape,
                                                    const gert::StorageShape* biasShape,
                                                    const gert::StorageShape* /* pertokenShape */,
                                                    const std::vector<int64_t>& dimValueOfMKN) const
{
    auto& x1Shape = *mandtoryShape[0];
    auto& x2Shape = *mandtoryShape[1];
    auto& scaleShape = *mandtoryShape[2];
    auto offsetShape = context_->GetOptionalInputShape(GetOffsetIdx());
    if (!CheckShapeInRangeForOptionalInputs(biasShape, offsetShape) ||
        !CheckDimValue(scaleShape, biasShape, offsetShape, dimValueOfMKN) ||
        !CheckX2PerGroup(scaleShape, x2Shape) ||
        !CheckShapeInBoundary(x1Shape, GetX1Idx()) || !CheckShapeInBoundary(x2Shape, GetX2Idx())) {
        return false;
    }
    if (!ExtraInputCheck()) {
        return false;
    }
    return true;
}
} // namespace optiling
