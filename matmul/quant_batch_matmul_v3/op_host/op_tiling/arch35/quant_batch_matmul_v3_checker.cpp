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
 * \file quant_batch_matmul_v3_checker.cc
 * \brief
 */

#include "common/op_host/op_tiling/tiling_type.h"
#include "log/log.h"
#include "quant_batch_matmul_v3_checker.h"
#include "error_util.h"
#include <string>

namespace {
constexpr uint64_t MX_GROUP_SIZE = 32UL;
constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;
constexpr uint64_t PER_BLOCK_SIZE = 128UL;
constexpr size_t LAST_FIRST_DIM_INDEX = 1;
constexpr size_t DIM_NUM_TWO = 2;
constexpr size_t SCALE_THREE_DIM = 3;
constexpr size_t BIAS_THREE_DIM = 3;
constexpr size_t X1_INNER_IDX = 0;
constexpr size_t X1_OUTER_IDX = 1;
constexpr size_t X2_INNER_IDX = 2;
constexpr size_t X2_OUTER_IDX = 3;

inline constexpr bool IsLowFloatInputType(ge::DataType dtype)
{
    return dtype == ge::DT_HIFLOAT8 || dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2 ||
           dtype == ge::DT_FLOAT4_E2M1;
}

inline constexpr bool IsFp8E4M3Pair(ge::DataType aDtype, ge::DataType bDtype)
{
    return aDtype == ge::DT_FLOAT8_E4M3FN && bDtype == ge::DT_FLOAT8_E4M3FN;
}

inline constexpr bool IsHifloat8Pair(ge::DataType aDtype, ge::DataType bDtype)
{
    return aDtype == ge::DT_HIFLOAT8 && bDtype == ge::DT_HIFLOAT8;
}

inline constexpr bool IsFp4Pair(ge::DataType aDtype, ge::DataType bDtype)
{
    return aDtype == ge::DT_FLOAT4_E2M1 && bDtype == ge::DT_FLOAT4_E2M1;
}

std::string DtypeToString(ge::DataType dtype)
{
    return ge::TypeUtils::DataTypeToSerialString(dtype);
}

std::string DtypesToString(ge::DataType aDtype, ge::DataType bDtype)
{
    return std::string("x1=") + DtypeToString(aDtype) + ", x2=" + DtypeToString(bDtype);
}

std::string BoolToString(bool value)
{
    return value ? "true" : "false";
}

const std::vector<ge::DataType> AB_DTYPE_LIST = {
    ge::DT_INT4,
    ge::DT_INT8,
    ge::DT_HIFLOAT8,
    ge::DT_FLOAT8_E5M2,
    ge::DT_FLOAT8_E4M3FN
};
}

namespace optiling {

bool QuantBatchMatmulV3Checker::LogicXOR(bool cond1, bool cond2) const
{
    uint64_t result = static_cast<uint64_t>(cond1) ^ static_cast<uint64_t>(cond2);
    return static_cast<bool>(result);
}

bool QuantBatchMatmulV3Checker::CheckABDtypesSame() const
{
    OP_TILING_CHECK(
        LogicXOR(inputParams_.aDtype == ge::DT_INT4, inputParams_.bDtype == ge::DT_INT4),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", x2=" +
             ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
            "When one input dtype is INT4, the other input dtype must also be INT4."),
        return false);
    OP_TILING_CHECK(
        LogicXOR(inputParams_.aDtype == ge::DT_INT8, inputParams_.bDtype == ge::DT_INT8),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", x2=" +
             ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
            "When one input dtype is INT8, the other input dtype must also be INT8."),
        return false);
    OP_TILING_CHECK(
        LogicXOR(inputParams_.aDtype == ge::DT_HIFLOAT8, inputParams_.bDtype == ge::DT_HIFLOAT8),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", x2=" +
             ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
            "When one input dtype is HIFLOAT8, the other input dtype must also be HIFLOAT8."),
        return false);
    OP_TILING_CHECK(
        LogicXOR(inputParams_.aDtype == ge::DT_FLOAT4_E2M1, inputParams_.bDtype == ge::DT_FLOAT4_E2M1),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", x2=" +
             ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
            "When one input dtype is FLOAT4, the other input dtype must also be FLOAT4."),
        return false);
    OP_TILING_CHECK(
        LogicXOR((inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2),
                 (inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.bDtype == ge::DT_FLOAT8_E5M2)),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            (std::string("x1=") + ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype) + ", x2=" +
             ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)).c_str(),
            "When one input dtype is FLOAT8, the other input dtype must also be FLOAT8."),
        return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckABDtypes() const
{
    if (!CheckABDtypesSame()) {
        return false;
    }
    if (context_->GetOptionalInputDesc(GetPertokenIdx()) == nullptr ||
        context_->GetOptionalInputShape(GetPertokenIdx()) == nullptr) {
        OP_TILING_CHECK(
            std::find(AB_DTYPE_LIST.begin(), AB_DTYPE_LIST.end(), inputParams_.aDtype) == AB_DTYPE_LIST.end() ||
            std::find(AB_DTYPE_LIST.begin(), AB_DTYPE_LIST.end(), inputParams_.bDtype) == AB_DTYPE_LIST.end(),
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                inputParams_.opName, "x1, x2", DtypesToString(inputParams_.aDtype, inputParams_.bDtype),
                "Input dtypes must be INT4, INT8, FLOAT8_E4M3FN, FLOAT8_E5M2, or HIFLOAT8 when pertokenScale is absent."),
            return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker::CheckScaleDtypeWithPertoken() const
{
    bool isFp4 = inputParams_.aDtype == ge::DT_FLOAT4_E2M1;
    bool isFp8 = inputParams_.aDtype == ge::DT_FLOAT8_E5M2 || inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN;
    OP_TILING_CHECK(inputParams_.aDtype != ge::DT_INT4 && inputParams_.aDtype != ge::DT_INT8 &&
                    inputParams_.perTokenScaleDtype != inputParams_.scaleDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        inputParams_.opName, "pertokenScale, scale",
                        (std::string("pertokenScale=") + DtypeToString(inputParams_.perTokenScaleDtype) +
                         ", scale=" + DtypeToString(inputParams_.scaleDtype)),
                        "When input dtype is not INT4 or INT8, pertokenScale and scale must have the same dtype."),
                    return false);
    OP_TILING_CHECK(
        isFp4 && inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
            "When input dtype is FLOAT4 and pertokenScale exists, scale dtype must be FLOAT8_E8M0."),
        return false);
    OP_TILING_CHECK(isFp8 &&
                    (inputParams_.scaleDtype != ge::DT_FLOAT && inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
                        "When input dtype is FLOAT8 and pertokenScale exists, scale dtype must be FLOAT or FLOAT8_E8M0."),
                    return false);
    OP_TILING_CHECK(!(isFp4 || isFp8)  && inputParams_.perTokenScaleDtype != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "pertokenScale", DtypeToString(inputParams_.perTokenScaleDtype),
                        "When input dtype is INT8 or HIFLOAT8, pertokenScale dtype must be FLOAT."),
                    return false);

    OP_TILING_CHECK((inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_FLOAT16 && inputParams_.scaleDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
            "When input dtype is INT4 or INT8, output dtype is FLOAT16, and pertokenScale exists, scale dtype must be FLOAT."),
        return false);
    OP_TILING_CHECK((inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_BF16 &&
                    !(inputParams_.scaleDtype == ge::DT_FLOAT || inputParams_.scaleDtype == ge::DT_BF16),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
                        "When input dtype is INT4 or INT8, output dtype is BFLOAT16, and pertokenScale exists, scale dtype must be FLOAT or BFLOAT16."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckScalesDtype() const
{
    bool isFp4 = inputParams_.aDtype == ge::DT_FLOAT4_E2M1;
    if (context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
        context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr) {
        OP_TILING_CHECK(!CheckScaleDtypeWithPertoken(),
            CUBE_INNER_ERR_REPORT(inputParams_.opName, "Check scale dtype with pertoken failed"), return false);
    } else {
        OP_TILING_CHECK(
            isFp4,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                inputParams_.opName, "pertokenScale", "null",
                "When input dtype is FLOAT4, pertokenScale must not be null."),
            return false);
        OP_TILING_CHECK(
            inputParams_.aDtype != ge::DT_INT8 &&
            !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
                "When input dtype is not INT8 and pertokenScale is absent, scale dtype must be UINT64 or INT64."),
            return false);
        OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 &&
                            (inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16) &&
                            !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64),
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
                            "When input dtype is INT8, output dtype is INT8 or FLOAT16, and pertokenScale is absent, scale dtype must be UINT64 or INT64."),
                        return false);
        OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 && inputParams_.cDtype == ge::DT_BF16 &&
                            !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_FLOAT ||
                              inputParams_.scaleDtype == ge::DT_BF16 || inputParams_.scaleDtype == ge::DT_INT64),
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
                            "When input dtype is INT8, output dtype is BFLOAT16, and pertokenScale is absent, scale dtype must be UINT64, FLOAT, BFLOAT16, or INT64."),
                        return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker::CheckBiasDtype() const
{
    auto biasDesc = context_->GetOptionalInputDesc(GetBiasIdx());
    OP_TILING_CHECK(
        biasDesc != nullptr && inputParams_.biasDtype != ge::DT_FLOAT &&
        inputParams_.aDtype != ge::DT_INT4 && inputParams_.aDtype != ge::DT_INT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "bias", DtypeToString(inputParams_.biasDtype),
            "When input dtype is not INT4 or INT8, bias dtype must be FLOAT."),
        return false);

    OP_TILING_CHECK(
        biasDesc != nullptr && (inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
            (inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16 || inputParams_.cDtype == ge::DT_BF16) &&
            (inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64) &&
            inputParams_.biasDtype != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "bias", DtypeToString(inputParams_.biasDtype),
            "When input dtype is INT4 or INT8, output dtype is INT8, FLOAT16, or BFLOAT16, and scale dtype is UINT64 or INT64, bias dtype must be INT32."),
        return false);

    OP_TILING_CHECK(biasDesc != nullptr && (inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_FLOAT16 && inputParams_.scaleDtype == ge::DT_FLOAT &&
                    !(inputParams_.biasDtype == ge::DT_INT32 ||
                        inputParams_.biasDtype == ge::DT_FLOAT ||
                        inputParams_.biasDtype == ge::DT_FLOAT16),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "bias", DtypeToString(inputParams_.biasDtype),
                        "When input dtype is INT4 or INT8, output dtype is FLOAT16, and scale dtype is FLOAT, bias dtype must be INT32, FLOAT, or FLOAT16."),
                    return false);

    OP_TILING_CHECK(biasDesc != nullptr && (inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_BF16 &&
                    (inputParams_.scaleDtype == ge::DT_FLOAT || inputParams_.scaleDtype == ge::DT_BF16) &&
                    !(inputParams_.biasDtype == ge::DT_INT32 ||
                        inputParams_.biasDtype == ge::DT_FLOAT ||
                        inputParams_.biasDtype == ge::DT_BF16),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "bias", DtypeToString(inputParams_.biasDtype),
                        "When input dtype is INT4 or INT8, output dtype is BFLOAT16, and scale dtype is FLOAT or BFLOAT16, bias dtype must be INT32, FLOAT, or BFLOAT16."),
                    return false);

    return true;
}

bool QuantBatchMatmulV3Checker::CheckOutputDtype() const
{
    OP_TILING_CHECK(
        (inputParams_.aDtype == ge::DT_FLOAT8_E5M2 || inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN ||
            inputParams_.aDtype == ge::DT_FLOAT8_E8M0 || inputParams_.aDtype == ge::DT_FLOAT4_E2M1) &&
            inputParams_.cDtype == ge::DT_INT8,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, y",
            (std::string("x1=") + DtypeToString(inputParams_.aDtype) + ", y=" + DtypeToString(inputParams_.cDtype)),
            "When input dtype is FLOAT8 or FLOAT4, output dtype must not be INT8."),
        return false);
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_HIFLOAT8 && inputParams_.cDtype == ge::DT_INT8,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        inputParams_.opName, "x1, y",
                        (std::string("x1=") + DtypeToString(inputParams_.aDtype) + ", y=" +
                         DtypeToString(inputParams_.cDtype)),
                        "When input dtype is HIFLOAT8, output dtype must not be INT8."),
                    return false);
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && inputParams_.cDtype == ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        inputParams_.opName, "x1, y",
                        (std::string("x1=") + DtypeToString(inputParams_.aDtype) + ", y=" +
                         DtypeToString(inputParams_.cDtype)),
                        "When input dtype is INT4, output dtype must not be INT32."),
                    return false);
    bool isFp4 = inputParams_.aDtype == ge::DT_FLOAT4_E2M1;
    bool isFp8 = inputParams_.aDtype == ge::DT_HIFLOAT8 || inputParams_.aDtype == ge::DT_FLOAT8_E5M2 ||
                    inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E8M0;
    if (context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
        context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr) {
        OP_TILING_CHECK(
            (isFp8 || isFp4) && !(inputParams_.cDtype == ge::DT_FLOAT || inputParams_.cDtype == ge::DT_FLOAT16 ||
                                    inputParams_.cDtype == ge::DT_BF16),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "y", DtypeToString(inputParams_.cDtype),
                "When input dtype is FLOAT8 or FLOAT4 and pertokenScale exists, output dtype must be FLOAT, FLOAT16, or BFLOAT16."),
            return false);
        OP_TILING_CHECK(
            !(isFp8 || isFp4) && !(inputParams_.cDtype == ge::DT_FLOAT16 || inputParams_.cDtype == ge::DT_BF16),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "y", DtypeToString(inputParams_.cDtype),
                "When input dtype is INT4 or INT8 and pertokenScale exists, output dtype must be FLOAT16 or BFLOAT16."),
            return false);
        OP_TILING_CHECK(
            !(inputParams_.cDtype == ge::DT_FLOAT || inputParams_.cDtype == ge::DT_FLOAT16 ||
                inputParams_.cDtype == ge::DT_BF16),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "y", DtypeToString(inputParams_.cDtype),
                "When pertokenScale exists, output dtype must be FLOAT, FLOAT16, or BFLOAT16."),
            return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker::CheckDtypesInRange() const
{
    static const std::vector<ge::DataType> legalInputDtypes = {
        ge::DT_INT4, ge::DT_INT8, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_HIFLOAT8, ge::DT_FLOAT4_E2M1};
    static const std::vector<ge::DataType> legalOutputDtypes = {ge::DT_INT8,          ge::DT_FLOAT16,  ge::DT_BF16,
                                                                ge::DT_FLOAT, ge::DT_INT32};
    OP_TILING_CHECK(
        std::find(legalInputDtypes.begin(), legalInputDtypes.end(), inputParams_.aDtype) == legalInputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "x1", DtypeToString(inputParams_.aDtype),
            "x1 dtype must be INT4, INT8, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8, or FLOAT4_E2M1."),
        return false);
    OP_TILING_CHECK(
        std::find(legalInputDtypes.begin(), legalInputDtypes.end(), inputParams_.bDtype) == legalInputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "x2", DtypeToString(inputParams_.bDtype),
            "x2 dtype must be INT4, INT8, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8, or FLOAT4_E2M1."),
        return false);
    OP_TILING_CHECK(
        std::find(legalOutputDtypes.begin(), legalOutputDtypes.end(), inputParams_.cDtype) == legalOutputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "y", DtypeToString(inputParams_.cDtype),
            "Output dtype must be INT8, FLOAT16, BFLOAT16, FLOAT, or INT32."),
        return false);
    OP_TILING_CHECK(
        inputParams_.cDtype == ge::DT_INT32 && (inputParams_.aDtype != ge::DT_INT8 || inputParams_.bDtype != ge::DT_INT8),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2, y",
            (DtypesToString(inputParams_.aDtype, inputParams_.bDtype) + ", y=" + DtypeToString(inputParams_.cDtype)),
            "When output dtype is INT32, x1 and x2 dtype must both be INT8."),
        return false);
    auto offsetDesc = context_->GetOptionalInputDesc(GetOffsetIdx());
    OP_TILING_CHECK(offsetDesc != nullptr && offsetDesc->GetDataType() != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "offset", DtypeToString(offsetDesc->GetDataType()),
            "offset dtype must be FLOAT."),
        return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckDtype4WeightNz() const
{
    bool isInt8Pair = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT8;
    bool isHifloat8Pair = IsHifloat8Pair(inputParams_.aDtype, inputParams_.bDtype);
    bool isHifloat8Scale = inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64;
    bool isFp8E4M3Pair = IsFp8E4M3Pair(inputParams_.aDtype, inputParams_.bDtype);
    bool isFp4Pair = IsFp4Pair(inputParams_.aDtype, inputParams_.bDtype);
    OP_TILING_CHECK(
        !(isInt8Pair || isHifloat8Pair || isFp4Pair || isFp8E4M3Pair),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2", DtypesToString(inputParams_.aDtype, inputParams_.bDtype),
            "When x2 format is FRACTAL_NZ, input dtypes must be INT8, HIFLOAT8, FLOAT8_E4M3FN, or FLOAT4_E2M1 pairs."),
        return false);
    OP_TILING_CHECK(
        (isFp8E4M3Pair || isFp4Pair) &&
            !(inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 && inputParams_.perTokenScaleDtype == ge::DT_FLOAT8_E8M0),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "scale, pertokenScale",
            (std::string("scale=") + DtypeToString(inputParams_.scaleDtype) + ", pertokenScale=" +
             DtypeToString(inputParams_.perTokenScaleDtype)),
            "When x2 format is FRACTAL_NZ and input dtype is FLOAT8_E4M3FN or FLOAT4_E2M1, scale and pertokenScale dtype must both be FLOAT8_E8M0."),
        return false);
    OP_TILING_CHECK(
        isHifloat8Pair && !isHifloat8Scale,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "scale", DtypeToString(inputParams_.scaleDtype),
            "When x2 format is FRACTAL_NZ and input dtype is HIFLOAT8, scale dtype must be UINT64 or INT64."),
        return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckDtype() const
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

bool QuantBatchMatmulV3Checker::CheckInputValidInPerblockMode(const gert::Shape& scaleShape,
                                                              const gert::StorageShape *pertokenShape,
                                                              const gert::Shape& x1Shape,
                                                              const gert::Shape& x2Shape) const
{
    if (!inputParams_.isPerBlock) {
       return true;
    }
    OP_TILING_CHECK(inputParams_.hasBias,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "bias", "non-null",
                        "bias is not supported in perblock mode."),
                    return false);
    auto scaleShapeLen = scaleShape.GetDimNum();
    auto x2ShapeLen = x2Shape.GetDimNum();
    auto &pertoken = pertokenShape->GetStorageShape();
    auto pertokenShapeLen = pertoken.GetDimNum();
    auto x1ShapeLen = x1Shape.GetDimNum();
    if (!CheckDimValidInPerblockMode(x1ShapeLen, x2ShapeLen, pertokenShapeLen, scaleShapeLen)) {
        return false;
    }
    if (!CheckBatchValidInPerblockMode(scaleShape, pertoken, x1Shape, x2Shape)) {
        return false;
    }

    if (!CheckGroupValidInPerblockMode()) {
        return false;
    }

    if (!CheckShapeValidInPerblockMode(scaleShape, pertoken, x1Shape, x2Shape)) {
        return false;
    }

    return true;
}

bool QuantBatchMatmulV3Checker::CheckGroupValidInPerblockMode() const
{
    OP_TILING_CHECK(inputParams_.groupSizeM != PER_BLOCK_SIZE && inputParams_.groupSizeM != 1UL,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "groupSizeM", std::to_string(inputParams_.groupSizeM),
                        "When scale dtype is not FLOAT8_E8M0, groupSizeM must be 128 or 1."),
                    return false);
    OP_TILING_CHECK(inputParams_.groupSizeK != PER_BLOCK_SIZE,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "groupSizeK", std::to_string(inputParams_.groupSizeK),
                        "When scale dtype is not FLOAT8_E8M0, groupSizeK must be 128."),
                    return false);
    OP_TILING_CHECK(inputParams_.groupSizeN != PER_BLOCK_SIZE,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "groupSizeN", std::to_string(inputParams_.groupSizeN),
                        "When scale dtype is not FLOAT8_E8M0, groupSizeN must be 128."),
                    return false);
  return true;
}

bool QuantBatchMatmulV3Checker::CheckShapeValidInPerblockMode(const gert::Shape& scaleShape,
                                                              const gert::Shape& pertoken, const gert::Shape& x1Shape,
                                                              const gert::Shape& x2Shape) const
{
    auto  x1ShapeLen = x1Shape.GetDimNum();
    auto  x2ShapeLen = x2Shape.GetDimNum();
    OP_TILING_CHECK(
        (ops::CeilDiv(static_cast<uint64_t>(x2Shape.GetDim(x2ShapeLen - 2)), PER_BLOCK_SIZE) !=
             static_cast<uint64_t>(scaleShape.GetDim(x2ShapeLen - 2)) ||
         ops::CeilDiv(static_cast<uint64_t>(x2Shape.GetDim(x2ShapeLen - 1)), PER_BLOCK_SIZE) !=
             static_cast<uint64_t>(scaleShape.GetDim(x2ShapeLen - 1))),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "scale, x2",
            (std::string("scale[-1]=") + std::to_string(scaleShape.GetDim(x2ShapeLen - 1)) +
             ", x2[-1]=" + std::to_string(x2Shape.GetDim(x2ShapeLen - 1)) +
             ", scale[-2]=" + std::to_string(scaleShape.GetDim(x2ShapeLen - 2)) +
             ", x2[-2]=" + std::to_string(x2Shape.GetDim(x2ShapeLen - 2))),
            "In G-B or B-B quantification, the last two dimensions of scale must equal the last two dimensions of x2 ceildivided by groupSize 128."),
        return false);
    int64_t x1MIndex = inputParams_.transA ? (x1ShapeLen - 1) : (x1ShapeLen - 2);
    int64_t x1KIndex = inputParams_.transA ? (x1ShapeLen - 2) : (x1ShapeLen - 1);
    uint64_t x1M = x1Shape.GetDim(x1MIndex);
    uint64_t scaleX1M = pertoken.GetDim(x1MIndex);
    uint64_t x1K = x1Shape.GetDim(x1KIndex);
    uint64_t scaleX1K = pertoken.GetDim(x1KIndex);
    OP_TILING_CHECK(
        (ops::CeilDiv(x1M, inputParams_.groupSizeM) != scaleX1M),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "x1, pertokenScale, groupSizeM",
            (std::string("groupSizeM=") + std::to_string(inputParams_.groupSizeM) +
             ", pertokenScale_m=" + std::to_string(scaleX1M) + ", x1_m=" + std::to_string(x1M)),
            "In G-B or B-B quantification, x1 m dimension ceildivided by groupSizeM must equal pertokenScale m dimension."),
        return false);
    OP_TILING_CHECK(
        (ops::CeilDiv(x1K, inputParams_.groupSizeK) != scaleX1K),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "x1, pertokenScale, groupSizeK",
            (std::string("groupSizeK=") + std::to_string(inputParams_.groupSizeK) +
             ", pertokenScale_k=" + std::to_string(scaleX1K) + ", x1_k=" + std::to_string(x1K)),
            "In G-B or B-B quantification, x1 k dimension ceildivided by groupSizeK must equal pertokenScale k dimension."),
        return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckDimValidInPerblockMode(size_t x1ShapeLen, size_t x2ShapeLen,
                                                            size_t pertokenShapeLen, size_t scaleShapeLen) const
{
    OP_TILING_CHECK(scaleShapeLen != x2ShapeLen,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        inputParams_.opName, "x2, scale",
                        (std::string("x2_dim=") + std::to_string(x2ShapeLen) +
                         ", scale_dim=" + std::to_string(scaleShapeLen)),
                        "In G-B or B-B quantification, x2 rank and scale rank must be equal."),
                    return false);
    OP_TILING_CHECK(
        pertokenShapeLen != x1ShapeLen,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "x1, pertokenScale",
            (std::string("x1_dim=") + std::to_string(x1ShapeLen) +
             ", pertokenScale_dim=" + std::to_string(pertokenShapeLen)),
            "In G-B or B-B quantification, x1 rank and pertokenScale rank must be equal."),
        return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckBatchValidInPerblockMode(const gert::Shape& scaleShape,
                                                              const gert::Shape& pertoken, const gert::Shape& x1Shape,
                                                              const gert::Shape& x2Shape) const
{
    auto x2ShapeLen = x2Shape.GetDimNum();
    auto x1ShapeLen = x1Shape.GetDimNum();
    if (x2ShapeLen > DIM_NUM_TWO) {
        for (size_t i = 0; i < x2ShapeLen - DIM_NUM_TWO; ++i) {
            OP_TILING_CHECK(scaleShape.GetDim(i) != x2Shape.GetDim(i),
                            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                                inputParams_.opName, "x2, scale",
                                (std::string("dim=") + std::to_string(i) +
                                 ", x2_batch=" + std::to_string(x2Shape.GetDim(i)) +
                                 ", scale_batch=" + std::to_string(scaleShape.GetDim(i))),
                                "In G-B or B-B quantification, x2 batch and scale batch must be equal at each batch dimension."),
                            return false);
        }
    }
    if (x1ShapeLen > DIM_NUM_TWO) {
        for (size_t i = 0; i < x1ShapeLen - DIM_NUM_TWO; ++i) {
            OP_TILING_CHECK(pertoken.GetDim(i) != x1Shape.GetDim(i),
                            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                                inputParams_.opName, "x1, pertokenScale",
                                (std::string("dim=") + std::to_string(i) +
                                 ", x1_batch=" + std::to_string(x1Shape.GetDim(i)) +
                                 ", pertokenScale_batch=" + std::to_string(pertoken.GetDim(i))),
                                "In G-B or B-B quantification, x1 batch and pertokenScale batch must be equal at each batch dimension."),
                            return false);
        }
    }
    return true;
}

bool QuantBatchMatmulV3Checker::MxPertokenScaleShapeCheck(const gert::StorageShape *pertokenShape) const
{
    auto &pertoken = pertokenShape->GetStorageShape();
    auto pertokenShapeLen = pertoken.GetDimNum();
    OP_TILING_CHECK(pertokenShapeLen != SCALE_THREE_DIM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "pertokenScale", std::to_string(pertokenShapeLen),
                        "In mx quantification, pertokenScale rank must be 3."),
                    return false);
    auto mDimIdx = inputParams_.transA ? 1 : 0;
    auto kDimIdx = inputParams_.transA ? 0 : 1;
    OP_TILING_CHECK(
        static_cast<uint64_t>(pertoken.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "x1, pertokenScale, transposeX1",
            (std::string("transposeX1=") + BoolToString(inputParams_.transA) +
             ", pertokenScale_dim" + std::to_string(kDimIdx) + "=" + std::to_string(pertoken.GetDim(kDimIdx)) +
             ", x1_k=" + std::to_string(inputParams_.kSize)),
            "In mx quantification, pertokenScale k dimension must equal x1 k dimension ceildivided by 64 according to transposeX1."),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(mDimIdx)) != inputParams_.mSize,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        inputParams_.opName, "x1, pertokenScale, transposeX1",
                        (std::string("transposeX1=") + BoolToString(inputParams_.transA) +
                         ", pertokenScale_dim" + std::to_string(mDimIdx) + "=" +
                         std::to_string(pertoken.GetDim(mDimIdx)) + ", x1_m=" + std::to_string(inputParams_.mSize)),
                        "In mx quantification, pertokenScale m dimension must equal x1 m dimension according to transposeX1."),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(pertokenShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "pertokenScale",
                        std::to_string(pertoken.GetDim(pertokenShapeLen - 1)),
                        "In mx quantification, pertokenScale last dimension must be 2."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::MxScaleShapeCheck(const gert::Shape &scaleShape) const
{
    auto scaleShapeLen = scaleShape.GetDimNum();
    OP_TILING_CHECK(
        scaleShapeLen != SCALE_THREE_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale", std::to_string(scaleShapeLen),
            "In mx quantification, scale rank must be 3."),
        return false);
    auto kDimIdx = inputParams_.transB ? 1 : 0;
    auto nDimIdx = inputParams_.transB ? 0 : 1;
    OP_TILING_CHECK(
        static_cast<uint64_t>(scaleShape.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "x2, scale, transposeX2",
            (std::string("transposeX2=") + BoolToString(inputParams_.transB) +
             ", scale_dim" + std::to_string(kDimIdx) + "=" + std::to_string(scaleShape.GetDim(kDimIdx)) +
             ", x2_k=" + std::to_string(inputParams_.kSize)),
            "In mx quantification, scale k dimension must equal x2 k dimension ceildivided by 64 according to transposeX2."),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(nDimIdx)) != inputParams_.nSize,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        inputParams_.opName, "x2, scale, transposeX2",
                        (std::string("transposeX2=") + BoolToString(inputParams_.transB) +
                         ", scale_dim" + std::to_string(nDimIdx) + "=" + std::to_string(scaleShape.GetDim(nDimIdx)) +
                         ", x2_n=" + std::to_string(inputParams_.nSize)),
                        "In mx quantification, scale n dimension must equal x2 n dimension according to transposeX2."),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(scaleShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "scale", std::to_string(scaleShape.GetDim(scaleShapeLen - 1)),
                        "In mx quantification, scale last dimension must be 2."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckKAxisGreaterThanTwo() const
{
    if (inputParams_.kSize <= 2UL) { // k axis cannot be less than 2 in 4B case
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "x1", std::to_string(inputParams_.kSize),
            "When input dtype is FLOAT4_E2M1, k axis must be greater than 2.");
        return false;
    }
    return true;
}

bool QuantBatchMatmulV3Checker::CheckInnerAxisIsEven(const std::vector<int64_t> &dimValueOfMKN) const
{
    // mod by 2 to check if it is an even number
    OP_TILING_CHECK(dimValueOfMKN[X2_INNER_IDX] % 2 != 0 || dimValueOfMKN[X1_INNER_IDX] % 2 != 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        inputParams_.opName, "x1, x2",
                        (std::string("x1_inner=") + std::to_string(dimValueOfMKN[X1_INNER_IDX]) +
                         ", x2_inner=" + std::to_string(dimValueOfMKN[X2_INNER_IDX])),
                        "When input dtype is FLOAT4, x1 inner axis and x2 inner axis must be even numbers."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckMXFP4Constraints(const std::vector<int64_t> &dimValueOfMKN) const
{
    if (!CheckKAxisGreaterThanTwo()) {
        return false;
    }
    if (!CheckInnerAxisIsEven(dimValueOfMKN)) {
        return false;
    }

    return true;
}

bool QuantBatchMatmulV3Checker::CheckInputValidInMxPerGroupMode(const gert::Shape& weightShape,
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
                        (std::string("groupSizeM=") + std::to_string(inputParams_.groupSizeM) +
                         ", groupSizeN=" + std::to_string(inputParams_.groupSizeN) +
                         ", groupSizeK=" + std::to_string(inputParams_.groupSizeK)),
                        "When scale dtype is FLOAT8_E8M0, groupSizeM, groupSizeN, and groupSizeK must be 1, 1, and 32."),
                    return false);
    if (pertokenShape == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            inputParams_.opName, "pertokenScale", "null",
            "pertokenScale is required when scale dtype is FLOAT8_E8M0.");
        return false;
    }
    OP_TILING_CHECK(!MxPertokenScaleShapeCheck(pertokenShape),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The perTokenScale shape check failed."), return false);
    OP_TILING_CHECK(!MxScaleShapeCheck(scaleShape),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The scale shape check failed."), return false);
    bool isFp4Input = inputParams_.aDtype == ge::DT_FLOAT4_E2M1;
    if (isFp4Input) {
        OP_TILING_CHECK(!CheckMXFP4Constraints(dimValueOfMKN),
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckMXFP4Constraints failed."), return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker::CheckShapeInRangeForOptionalInputs(const gert::Shape & scaleShape,
                                                                   const gert::StorageShape *biasShape,
                                                                   const gert::StorageShape *pertokenShape,
                                                                   const gert::StorageShape *offsetShape,
                                                                   size_t outDimNum) const
{
    if (biasShape != nullptr) {
        auto biasDimNum = biasShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(!(biasDimNum == 1 || biasDimNum == BIAS_THREE_DIM),
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "bias", std::to_string(biasDimNum),
                            "bias rank must be 1 or 3."),
                        return false);
        OP_TILING_CHECK(biasDimNum == BIAS_THREE_DIM && outDimNum != biasDimNum,
                        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                            inputParams_.opName, "bias, y",
                            (std::string("bias_dim=") + std::to_string(biasDimNum) +
                             ", y_dim=" + std::to_string(outDimNum)),
                            "When bias rank is 3, output rank must also be 3."),
                        return false);
    }
    if (offsetShape != nullptr) {
        OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 && inputParams_.cDtype != ge::DT_INT8,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "x1, y, offset",
                            (std::string("x1=") + DtypeToString(inputParams_.aDtype) + ", y=" +
                             DtypeToString(inputParams_.cDtype) + ", offset=non-null"),
                            "When input dtype is INT8 and output dtype is not INT8, offset must be null."),
                        return false);
        OP_TILING_CHECK(inputParams_.cDtype == ge::DT_INT8 && offsetShape->GetStorageShape().GetDimNum() != 1,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "offset",
                            std::to_string(offsetShape->GetStorageShape().GetDimNum()),
                            "When output dtype is INT8, offset rank must be 1."),
                        return false);
        OP_TILING_CHECK(
            inputParams_.scaleDtype != ge::DT_UINT64 && inputParams_.scaleDtype != ge::DT_INT64,
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                inputParams_.opName, "scale, offset",
                (std::string("scale=") + DtypeToString(inputParams_.scaleDtype) + ", offset=non-null"),
                "When scale dtype is not UINT64 or INT64, offset must be null."),
            return false);
    }
    if (pertokenShape != nullptr) {
        auto pertokenDimNum = pertokenShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(
            !inputParams_.isPerBlock && !inputParams_.isMxPerGroup &&
            (pertokenDimNum != 1 || scaleShape.GetDimNum() != 1),
            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                inputParams_.opName, "pertokenScale, scale",
                (std::string("pertokenScale_dim=") + std::to_string(pertokenDimNum) +
                 ", scale_dim=" + std::to_string(scaleShape.GetDimNum())),
                "When not in G-B, B-B, or mx quantification, pertokenScale and scale rank must both be 1."),
            return false);
    }
    return true;
}

bool QuantBatchMatmulV3Checker::CheckShapeInBoundary(const gert::Shape &shape, uint32_t shapeIdx) const
{
    int64_t mul = 1;
    int64_t mulBound = 1;
    const char* dimName = shapeIdx == GetX1Idx() ? "x1" : "x2";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t curDim = shape.GetDim(i);

        OP_TILING_CHECK(curDim <= 0 || curDim > static_cast<int64_t>(INT32_MAX),
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, dimName,
                            (std::string("dim=") + std::to_string(i) + ", value=" + std::to_string(curDim)),
                            "Input shape dimensions must be in range [1, INT32_MAX]."),
                        return false);

        mulBound = curDim * mul;
        OP_TILING_CHECK(mulBound / curDim != mul,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            inputParams_.opName, dimName, Shape2String(shape),
                            "The product of input shape dimensions must be less than or equal to INT64_MAX."),
                        return false);
        mul = mulBound;
    }
    return true;
}

bool QuantBatchMatmulV3Checker::BiasShapeCheck(const gert::Shape &biasShape, const gert::Shape &scaleShape,
                                               const gert::StorageShape *pertokenShape) const
{
    auto biasDimNum = biasShape.GetDimNum();
    // 3 dim bias case
    if (biasDimNum == BIAS_THREE_DIM) {
        auto biasFirstDim = static_cast<uint64_t>(biasShape.GetDim(0)); // using index 0 to get bias first dim value
        auto biasSecondDim = static_cast<uint64_t>(biasShape.GetDim(1)); // using index 1 to get bias second dim value
        auto biasThirdDim = static_cast<uint64_t>(biasShape.GetDim(2)); // using index 2 to get bias third dim value
        OP_TILING_CHECK(biasFirstDim != inputParams_.batchC,
                        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                            inputParams_.opName, "bias, y",
                            (std::string("bias_dim0=") + std::to_string(biasFirstDim) +
                             ", batchC=" + std::to_string(inputParams_.batchC)),
                            "bias first dimension must equal output batchC."),
                        return false);
        OP_TILING_CHECK(biasSecondDim != 1UL,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "bias", std::to_string(biasSecondDim),
                            "bias second dimension must be 1."),
                        return false);
        OP_TILING_CHECK(biasThirdDim != inputParams_.nSize,
                        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                            inputParams_.opName, "bias, x2",
                            (std::string("bias_dim2=") + std::to_string(biasThirdDim) +
                             ", n=" + std::to_string(inputParams_.nSize)),
                            "bias third dimension must equal n."),
                        return false);
    }
    if (biasDimNum == 1) {
        OP_TILING_CHECK(static_cast<uint64_t>(biasShape.GetDim(0)) != inputParams_.nSize,
                        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                            inputParams_.opName, "bias, x2",
                            (std::string("bias_dim0=") + std::to_string(biasShape.GetDim(0)) +
                             ", n=" + std::to_string(inputParams_.nSize)),
                            "bias dimension must equal n."),
                                              return false);
    }
    OP_TILING_CHECK(
        (inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2 ||
         inputParams_.aDtype == ge::DT_HIFLOAT8) &&
            inputParams_.scaleDtype == ge::DT_FLOAT && static_cast<uint64_t>(scaleShape.GetDim(0)) == inputParams_.nSize &&
            inputParams_.nSize != 1UL && pertokenShape != nullptr && inputParams_.perTokenScaleDtype == ge::DT_FLOAT &&
            pertokenShape->GetStorageShape().GetDim(0) == 1L && inputParams_.mSize != 1UL,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            inputParams_.opName, "bias", "non-null",
            "bias is not supported when scale dtype is FLOAT, scale dimension equals n, pertokenScale dtype is FLOAT, pertokenScale dimension is 1, and m and n are not 1."),
        return false);

    return true;
}

bool QuantBatchMatmulV3Checker::ExtraInputCheck() const
{
    OP_TILING_CHECK(IsLowFloatInputType(inputParams_.aDtype) &&
                    context_->GetOptionalInputShape(GetOffsetIdx()) != nullptr,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "x1, offset",
                        (std::string("x1=") + DtypeToString(inputParams_.aDtype) + ", offset=non-null"),
                        "offset is not supported when input dtype is HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, or FLOAT4_E2M1."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::PerTokenDimValueCheck(const gert::Shape &scaleShape,
                                                      const gert::StorageShape *pertokenShape) const
{
    auto &pertoken = pertokenShape->GetStorageShape();
    bool isFp8HiF8 = inputParams_.aDtype == ge::DT_FLOAT8_E5M2 || inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN ||
                     inputParams_.aDtype == ge::DT_HIFLOAT8;
    uint64_t perTokenDim0 = static_cast<uint64_t>(pertoken.GetDim(0));
    OP_TILING_CHECK(
        isFp8HiF8 && !inputParams_.isMxPerGroup && (perTokenDim0 != 1UL && perTokenDim0 != inputParams_.mSize) &&
        pertoken.GetDimNum() == 1 && scaleShape.GetDimNum() == 1 && scaleShape.GetDim(0) == 1,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "pertokenScale, scale, x1",
            (std::string("pertokenScale_dim0=") + std::to_string(pertoken.GetDim(0)) +
             ", scale_dim0=" + std::to_string(scaleShape.GetDim(0)) + ", m=" + std::to_string(inputParams_.mSize)),
            "When quantization mode is not mx and scale dimension 0 is 1, pertokenScale dimension 0 must be 1 or m."),
        return false);
    OP_TILING_CHECK(
        isFp8HiF8 && !inputParams_.isMxPerGroup && inputParams_.mSize != 1UL && perTokenDim0 == 1UL &&
            pertoken.GetDimNum() == 1 && scaleShape.GetDimNum() == 1 &&
            (scaleShape.GetDim(0) != 1L && static_cast<uint64_t>(scaleShape.GetDim(0)) != inputParams_.nSize),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "pertokenScale, scale, x2",
            (std::string("pertokenScale_dim0=") + std::to_string(perTokenDim0) +
             ", scale_dim0=" + std::to_string(scaleShape.GetDim(0)) + ", n=" + std::to_string(inputParams_.nSize)),
            "When quantization mode is not mx, pertokenScale dimension 0 is 1, and m is not 1, scale dimension 0 must be 1 or n."),
        return false);
    OP_TILING_CHECK(
        pertoken.GetDimNum() == 1 && static_cast<uint64_t>(perTokenDim0) == inputParams_.mSize &&
        scaleShape.GetDimNum() == 1 &&
        (scaleShape.GetDim(0) != 1L && static_cast<uint64_t>(scaleShape.GetDim(0)) != inputParams_.nSize),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "pertokenScale, scale, x2",
            (std::string("pertokenScale_dim0=") + std::to_string(perTokenDim0) +
             ", scale_dim0=" + std::to_string(scaleShape.GetDim(0)) + ", n=" + std::to_string(inputParams_.nSize)),
            "When pertokenScale dimension 0 equals m, scale dimension 0 must be 1 or n."),
        return false);
    OP_TILING_CHECK(perTokenDim0 != inputParams_.mSize && inputParams_.aDtype == ge::DT_INT8,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        inputParams_.opName, "pertokenScale, x1",
                        (std::string("pertokenScale_dim0=") + std::to_string(pertoken.GetDim(0)) +
                         ", m=" + std::to_string(inputParams_.mSize)),
                        "When input dtype is INT8, pertokenScale dimension 0 must equal m."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckDimValue(const gert::Shape & scaleShape, const gert::StorageShape *biasShape,
                                              const gert::StorageShape *pertokenShape,
                                              const gert::StorageShape *offsetShape,
                                              const std::vector<int64_t> &dimValueOfMKN) const
{
    auto x1Inner = dimValueOfMKN[X1_INNER_IDX];
    auto x2Inner = dimValueOfMKN[X2_INNER_IDX];
    auto x2Outer = dimValueOfMKN[X2_OUTER_IDX];
    auto kBSize = static_cast<uint64_t>(inputParams_.transB ? x2Inner : x2Outer);
    OP_TILING_CHECK(inputParams_.kSize != kBSize,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        inputParams_.opName, "x1, x2",
                        (std::string("x1_k=") + std::to_string(inputParams_.kSize) +
                         ", x2_k=" + std::to_string(kBSize)),
                        "The k dimension of x1 and x2 must be equal."),
                    return false);
    if (biasShape != nullptr && !BiasShapeCheck(biasShape->GetStorageShape(), scaleShape, pertokenShape)) {
        return false;
    }
    if (offsetShape != nullptr) {
        OP_TILING_CHECK(inputParams_.cDtype == ge::DT_INT8 && !(offsetShape->GetStorageShape().GetDim(0) == 1L ||
                         static_cast<uint64_t>(offsetShape->GetStorageShape().GetDim(0)) == inputParams_.nSize),
                        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                            inputParams_.opName, "offset, x2",
                            (std::string("offset_dim0=") + std::to_string(offsetShape->GetStorageShape().GetDim(0)) +
                             ", n=" + std::to_string(inputParams_.nSize)),
                            "When output dtype is INT8, offset dimension 0 must be 1 or n."),
                        return false);
    }
    auto scaleShapeLen = scaleShape.GetDimNum();
    OP_TILING_CHECK(
        scaleShapeLen != 1 &&
            (inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64 || pertokenShape == nullptr),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale", std::to_string(scaleShapeLen),
            "When scale dtype is UINT64 or INT64 or pertokenScale is null, scale rank must be 1."),
        return false);
    if (pertokenShape != nullptr) {
        OP_TILING_CHECK(!PerTokenDimValueCheck(scaleShape, pertokenShape),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Check perTokenShape failed"), return false);
    }

    if (inputParams_.aDtype == ge::DT_INT4 && inputParams_.bDtype == ge::DT_INT4) {
        // remainder by 2 to check if it is a even number
        OP_TILING_CHECK(x1Inner < 0 || x1Inner % 2 != 0 || x2Inner < 0 || x2Inner % 2 != 0,
                        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                            inputParams_.opName, "x1, x2",
                            (std::string("x1_last_axis=") + std::to_string(x1Inner) +
                             ", x2_last_axis=" + std::to_string(x2Inner)),
                            "When input dtype is INT4, the last axes of x1 and x2 must be positive even numbers."),
                        return false);
        // 当输入为INT4, transA必须为false
        OP_TILING_CHECK(inputParams_.transA,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "x1, transposeX1",
                            (std::string("x1=") + DtypeToString(inputParams_.aDtype) + ", transposeX1=true"),
                            "When input dtype is INT4, transposeX1 must be false."),
                        return false);
    }
    
    return true;
}

bool QuantBatchMatmulV3Checker::CheckShape(const std::vector<gert::Shape *> &mandatoryShape,
                                           const gert::StorageShape *biasShape,
                                           const gert::StorageShape *pertokenShape,
                                           const std::vector<int64_t> &dimValueOfMKN) const
{
    auto &x1Shape = *mandatoryShape[0]; // using index 0 to get x1Shape
    auto &x2Shape = *mandatoryShape[1]; // using index 1 to get x2Shape
    auto &scaleShape = *mandatoryShape[2]; // using index 2 to get scaleShape
    auto offsetShape = context_->GetOptionalInputShape(GetOffsetIdx());
    size_t outDimNum = std::max(x1Shape.GetDimNum(), x2Shape.GetDimNum());
    if (!CheckShapeInRangeForOptionalInputs(scaleShape, biasShape, pertokenShape, offsetShape, outDimNum) ||
        !CheckDimValue(scaleShape, biasShape, pertokenShape, offsetShape, dimValueOfMKN) ||
        !CheckShapeInBoundary(x1Shape, GetX1Idx()) || !CheckShapeInBoundary(x2Shape, GetX2Idx())){
        return false;
    }
    if ((!CheckInputValidInPerblockMode(scaleShape, pertokenShape, x1Shape, x2Shape) ||
         !CheckInputValidInMxPerGroupMode(x2Shape, scaleShape, pertokenShape, dimValueOfMKN))) {
        return false;
    }
    if (!ExtraInputCheck()) {
        return false;
    }
    return true;
}
}  // namespace optiling
