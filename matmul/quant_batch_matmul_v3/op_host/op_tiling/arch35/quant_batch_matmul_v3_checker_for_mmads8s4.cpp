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

#include "common/op_host/op_tiling/tiling_type.h"
#include "error_util.h"
#include "log/log.h"
#include <string>

namespace {
constexpr size_t LAST_FIRST_DIM_INDEX = 1;
}  // namespace

namespace optiling {

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckDtypesInRange() const
{
    static const std::vector<ge::DataType> legalInputX1Dtypes = {ge::DT_INT8, ge::DT_INT4};
    static const std::vector<ge::DataType> legalInputX2Dtypes = {ge::DT_INT8, ge::DT_INT4, ge::DT_INT32};
    static const std::vector<ge::DataType> legalOutputDtypes = {ge::DT_INT8, ge::DT_FLOAT16};
    // x1可取INT8, INT4
    OP_TILING_CHECK(std::find(legalInputX1Dtypes.begin(), legalInputX1Dtypes.end(), inputParams_.aDtype) ==
                        legalInputX1Dtypes.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x1",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        "x1 dtype must be INT8 or INT4."),
                    return false);
    // x2可取INT8, INT4, INT32
    OP_TILING_CHECK(std::find(legalInputX2Dtypes.begin(), legalInputX2Dtypes.end(), inputParams_.bDtype) ==
                        legalInputX2Dtypes.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x2",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
                        "x2 dtype must be INT8, INT4 or INT32."),
                    return false);
    // output可取INT8, FLOAT16
    OP_TILING_CHECK(
        std::find(legalOutputDtypes.begin(), legalOutputDtypes.end(), inputParams_.cDtype) == legalOutputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "y",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
            "Output dtype must be INT8 or FLOAT16."),
        return false);
    // offset可取FLOAT
    auto offsetDesc = context_->GetOptionalInputDesc(GetOffsetIdx());
    OP_TILING_CHECK((offsetDesc && context_->GetOptionalInputShape(GetOffsetIdx()) != nullptr) &&
                        offsetDesc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "offset",
                        ge::TypeUtils::DataTypeToSerialString(offsetDesc->GetDataType()).c_str(),
                        "offset dtype must be FLOAT."),
                    return false);
    // scale可取UINT64, INT64
    OP_TILING_CHECK(
        !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "scale",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
            "Scale dtype must be UINT64 or INT64."),
        return false);
    // bias可取INT32
    OP_TILING_CHECK((context_->GetOptionalInputDesc(GetBiasIdx()) != nullptr &&
                     context_->GetOptionalInputShape(GetBiasIdx()) != nullptr) &&
                        inputParams_.biasDtype != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "bias",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
                        "Bias dtype must be INT32."),
                    return false);
    // pertokenScale不存在
    OP_TILING_CHECK((context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
                     context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "perTokenScale", "non-null", "perTokenScale must be null."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckABDtypes() const
{
    // 当x为INT8, x2必须是INT8, INT4, INT32
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 &&
                        !(inputParams_.bDtype == ge::DT_INT8 || inputParams_.bDtype == ge::DT_INT4 ||
                          inputParams_.bDtype == ge::DT_INT32),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        inputParams_.opName, "x1, x2",
                        (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) +
                         ", x2=" + ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
                        "When x1 dtype is INT8, x2 dtype must be INT8, INT4 or INT32."),
                    return false);

    // 当x为INT4, x2必须是INT4, INT32
    OP_TILING_CHECK(
        inputParams_.aDtype == ge::DT_INT4 &&
            !(inputParams_.bDtype == ge::DT_INT4 || inputParams_.bDtype == ge::DT_INT32),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", x2=" +
             ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
            "When x1 dtype is INT4, x2 dtype must be INT4 or INT32."),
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
    // bias维数只能是1维
    if (biasShape != nullptr) {
        auto biasDimNum = biasShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(
            biasDimNum != 1,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                inputParams_.opName, "bias", std::to_string(biasDimNum).c_str(),
                "bias rank must be 1."),
            return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckOffset(const gert::StorageShape *offsetShape) const
{
    if (offsetShape != nullptr) {
        // 当outDtype不为INT8时，offset不存在
        OP_TILING_CHECK(inputParams_.cDtype != ge::DT_INT8,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "y, offset",
                            (std::string("y=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype) +
                             ", offset=non-null").c_str(),
                            "When output dtype is not INT8, offset must be null."),
                        return false);
        // offset维数只能是1维
        OP_TILING_CHECK(
            offsetShape->GetStorageShape().GetDimNum() != 1,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                inputParams_.opName, "offset",
                std::to_string(offsetShape->GetStorageShape().GetDimNum()).c_str(),
                "offset rank must be 1."),
            return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckShapeInRangeForOptionalInputs(const gert::StorageShape *biasShape,
                                                                            const gert::StorageShape *offsetShape) const
{
    return CheckBias(biasShape) && CheckOffset(offsetShape);
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckShapeInBoundary(const gert::Shape &shape, uint32_t shapeIdx) const
{
    int64_t mul = 1;
    int64_t mulBound = 1;
    const char *dimName = shapeIdx == GetX1Idx() ? "x1" : "x2";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t curDim = shape.GetDim(i);

        // x1或x2的shape每一维元素数不超过INT32_MAX
        OP_TILING_CHECK(
            curDim <= 0 || curDim > static_cast<int64_t>(INT32_MAX),
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                inputParams_.opName, dimName, std::to_string(curDim).c_str(),
                (std::string("Each dimension of ") + dimName + " must be in range [1, " +
                 std::to_string(INT32_MAX) + "].").c_str()),
            return false);
        // x1或x2的shape总元素数不超过INT64_MAX
        mulBound = curDim * mul;
        OP_TILING_CHECK(mulBound / curDim != mul,
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                            inputParams_.opName, dimName, std::to_string(mulBound).c_str(),
                            (std::string("Multiple of ") + dimName +
                             " shape dims must be in boundary of INT64_MAX.").c_str()),
                        return false);
        mul = mulBound;
    }
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::ExtraInputCheck() const
{
    // 当x1为INT4, transA必须为false
    OP_TILING_CHECK(
        inputParams_.aDtype == ge::DT_INT4 && inputParams_.transA,
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            inputParams_.opName, "x1, transposeX1",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) +
             ", transposeX1=" + (inputParams_.transA ? "true" : "false")).c_str(),
            "When x1 dtype is INT4, transposeX1 must be false."),
        return false);

    // x1必须为ND
    auto x1Desc = context_->GetInputDesc(GetX1Idx());
    auto x1Format = static_cast<ge::Format>(ge::GetPrimaryFormat(x1Desc->GetStorageFormat()));
    OP_TILING_CHECK(x1Format != ge::Format::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(
                        inputParams_.opName, "x1", ge::TypeUtils::FormatToSerialString(x1Format).c_str(), "ND"),
                    return false);
    // 当x1为INT4时，x2必须是NZ
    auto x2Desc = context_->GetInputDesc(GetX2Idx());
    auto x2Format = static_cast<ge::Format>(ge::GetPrimaryFormat(x2Desc->GetStorageFormat()));
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && x2Format != ge::Format::FORMAT_FRACTAL_NZ,
                    OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                        inputParams_.opName, "x2", ge::TypeUtils::FormatToSerialString(x2Format).c_str(),
                        "When x1 dtype is INT4, x2 format must be FRACTAL_NZ."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckDimValue(const gert::Shape &scaleShape,
                                                       const gert::StorageShape *biasShape,
                                                       const gert::StorageShape *offsetShape,
                                                       const std::vector<int64_t> &dimValueOfMKN) const
{
    // x1,x2 shapeK必须相等
    auto x1Inner = dimValueOfMKN[0];  // using index 0 to get x1Inner
    auto x2Inner = dimValueOfMKN[2];  // using index 2 to get x2Inner
    auto x2Outer = dimValueOfMKN[3];  // using index 3 to get x2Outer
    auto kBSize = static_cast<uint64_t>(inputParams_.transB ? x2Inner : x2Outer);
    OP_TILING_CHECK(inputParams_.kSize != kBSize,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        inputParams_.opName, "x1, x2",
                        (std::string("x1.k=") + std::to_string(inputParams_.kSize) +
                         ", x2.k=" + std::to_string(kBSize)).c_str(),
                        "The k dimension of x1 and x2 must be equal."),
                    return false);
    // bias shape必须等于shapeN
    OP_TILING_CHECK(
        biasShape != nullptr && static_cast<uint64_t>(biasShape->GetStorageShape().GetDim(0)) != inputParams_.nSize,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            inputParams_.opName, "bias, x2",
            (std::string("bias[0]=") + std::to_string(biasShape->GetStorageShape().GetDim(0)) + ", n=" +
             std::to_string(inputParams_.nSize)).c_str(),
            "bias dimension 0 must be equal to n."),
        return false);
    // offset shape必须是1或shapeN
    OP_TILING_CHECK(
        offsetShape != nullptr &&
            !(offsetShape->GetStorageShape().GetDim(0) == 1 ||
              static_cast<uint64_t>(offsetShape->GetStorageShape().GetDim(0)) == inputParams_.nSize),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            inputParams_.opName, "offset, x2",
            (std::string("offset[0]=") + std::to_string(offsetShape->GetStorageShape().GetDim(0)) + ", n=" +
             std::to_string(inputParams_.nSize)).c_str(),
            "offset dimension 0 must be 1 or n."),
        return false);
    // scale维数必须是1维
    OP_TILING_CHECK(scaleShape.GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "scale", std::to_string(scaleShape.GetDimNum()).c_str(),
                        "Scale rank must be 1."),
                    return false);
    // 当x1为INT8时，支持pertensor和perchannel量化模式
    OP_TILING_CHECK(
        inputParams_.aDtype == ge::DT_INT8 && !(inputParams_.isPerTensor || inputParams_.isPerChannel),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            inputParams_.opName, "x1, quantMode",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", quantMode=" +
             (inputParams_.isPerTensor ? "PerTensor" : (inputParams_.isPerChannel ? "PerChannel" : "Unsupported")))
                .c_str(),
            "When x1 dtype is INT8, quant mode must be PerTensor or PerChannel."),
        return false);
    // 当x1为INT4时，支持perchannel量化模式
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && !inputParams_.isPerChannel,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "x1, quantMode",
                        (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) +
                         ", quantMode=" +
                         (inputParams_.isPerTensor ? "PerTensor" :
                                                     (inputParams_.isPerChannel ? "PerChannel" : "Unsupported")))
                            .c_str(),
                        "When x1 dtype is INT4, quant mode must be PerChannel."),
                    return false);
    // 当x1为int4时，x1内轴必须是偶数
    OP_TILING_CHECK(
        inputParams_.aDtype == ge::DT_INT4 && (x1Inner < 0 || x1Inner % 2 != 0),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "x1", std::to_string(x1Inner).c_str(),
            "When x1 dtype is INT4, the last axis of x1 must be a positive even number."),
        return false);
    // 当x2为int4时，x2内轴必须是偶数
    OP_TILING_CHECK(
        inputParams_.bDtype == ge::DT_INT4 && (x2Inner < 0 || x2Inner % 2 != 0),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "x2", std::to_string(x2Inner).c_str(),
            "When x2 dtype is INT4, the last axis of x2 must be a positive even number."),
        return false);
    return true;
}

bool QuantBatchMatmulV3Checker4MmadS8S4::CheckShape(
    const std::vector<gert::Shape*>& mandtoryShape, const gert::StorageShape* biasShape,
    const gert::StorageShape* /* pertokenShape */, const std::vector<int64_t>& dimValueOfMKN) const
{
    auto &x1Shape = *mandtoryShape[0];     // using index 0 to get x1Shape
    auto &x2Shape = *mandtoryShape[1];     // using index 1 to get x2Shape
    auto &scaleShape = *mandtoryShape[2];  // using index 2 to get scaleShape
    auto offsetShape = context_->GetOptionalInputShape(GetOffsetIdx());
    if (!CheckShapeInRangeForOptionalInputs(biasShape, offsetShape) ||
        !CheckDimValue(scaleShape, biasShape, offsetShape, dimValueOfMKN) ||
        !CheckShapeInBoundary(x1Shape, GetX1Idx()) || !CheckShapeInBoundary(x2Shape, GetX2Idx())) {
        return false;
    }
    if (!ExtraInputCheck()) {
        return false;
    }
    return true;
}
}  // namespace optiling
