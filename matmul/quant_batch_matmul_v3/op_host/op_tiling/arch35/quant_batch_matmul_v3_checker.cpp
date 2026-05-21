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
#include "matmul/common/op_host/log_format_util.h"
#include "quant_batch_matmul_v3_checker.h"
#include "error_util.h"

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

const std::vector<ge::DataType> AB_DTYPE_LIST = {
    ge::DT_INT4,
    ge::DT_INT8,
    ge::DT_HIFLOAT8,
    ge::DT_FLOAT8_E5M2,
    ge::DT_FLOAT8_E4M3FN
};
}

namespace optiling {

using Ops::NN::FormatString;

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
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "When the dtype of one input is INT4, the dtype of the other input must be INT4."),
        return false);
    OP_TILING_CHECK(
        LogicXOR(inputParams_.aDtype == ge::DT_INT8, inputParams_.bDtype == ge::DT_INT8),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "When the dtype of one input is INT8, the dtype of the other input must be INT8."),
        return false);
    OP_TILING_CHECK(
        LogicXOR(inputParams_.aDtype == ge::DT_HIFLOAT8, inputParams_.bDtype == ge::DT_HIFLOAT8),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "When the dtype of one input is HIFLOAT8, the dtype of the other input must be HIFLOAT8."),
        return false);
    OP_TILING_CHECK(
        LogicXOR(inputParams_.aDtype == ge::DT_FLOAT4_E2M1, inputParams_.bDtype == ge::DT_FLOAT4_E2M1),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "When the dtype of one input is FLOAT4, the dtype of the other input must be FLOAT4."),
        return false);
    OP_TILING_CHECK(
        LogicXOR((inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2),
                 (inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.bDtype == ge::DT_FLOAT8_E5M2)),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "When the dtype of one input is FLOAT8, the dtype of the other input must be FLOAT8."),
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
                inputParams_.opName, "x1, x2",
                FormatString(
                    "%s, %s",
                    ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                    ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
                "The dtypes of x1 and x2 must be INT4/INT8/FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8."),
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
                        FormatString(
                            "%s, %s",
                            ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str(),
                            ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()).c_str(),
                        "When the dtype of input is not INT4/INT8, the dtypes of pertokenScale and scale must be the same."),
                    return false);
    OP_TILING_CHECK(
        isFp4 && inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "scale", ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
            "When the dtype of input is FLOAT4 and pertokenScale exists, the dtype of scale must be FLOAT8_E8M0."),
        return false);
    OP_TILING_CHECK(isFp8 &&
                    (inputParams_.scaleDtype != ge::DT_FLOAT && inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "scale",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                        "When the dtype of input is FLOAT8 and pertokenScale exists, the dtype of scale must be FLOAT or FLOAT8_E8M0."),
                    return false);
    OP_TILING_CHECK(!(isFp4 || isFp8)  && inputParams_.perTokenScaleDtype != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "pertokenScale",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str(),
                        "When the dtype of input is INT8/HIFLOAT8, the dtype of pertokenScale must be FLOAT."),
                    return false);

    OP_TILING_CHECK((inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_FLOAT16 && inputParams_.scaleDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "scale", ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
            "When the dtype of input is INT4/INT8, the dtype of output is FLOAT16, and pertokenScale exists, the dtype of scale must be FLOAT."),
        return false);
    OP_TILING_CHECK((inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_BF16 &&
                    !(inputParams_.scaleDtype == ge::DT_FLOAT || inputParams_.scaleDtype == ge::DT_BF16),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "scale",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                        "When the dtype of input is INT4/INT8, the dtype of output is BFLOAT16, and pertokenScale exists, the dtype of scale must be FLOAT/BFLOAT16."),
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
                "When the dtype of input is FLOAT4, pertokenScale must not be null."),
            return false);
        OP_TILING_CHECK(
            inputParams_.aDtype != ge::DT_INT8 &&
            !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "scale",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                "When the dtype of input is not INT8 and pertokenScale does not exist, the dtype of scale must be UINT64/INT64."),
            return false);
        OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 &&
                            (inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16) &&
                            !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64),
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            inputParams_.opName, "scale",
                            ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                            "When the dtype of input is INT8, the dtype of output is INT8 or FLOAT16, and pertokenScale does not exist, the dtype of scale must be UINT64/INT64."),
                        return false);
        OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 && inputParams_.cDtype == ge::DT_BF16 &&
                            !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_FLOAT ||
                              inputParams_.scaleDtype == ge::DT_BF16 || inputParams_.scaleDtype == ge::DT_INT64),
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            inputParams_.opName, "scale",
                            ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                            "When the dtype of input is INT8, the dtype of output is BFLOAT16, and pertokenScale does not exist, the dtype of scale must be UINT64/FLOAT/BFLOAT16/INT64."),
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
            inputParams_.opName, "bias", ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
            "When the dtype of input is not INT4/INT8, the dtype of bias must be FLOAT."),
        return false);

    OP_TILING_CHECK(
        biasDesc != nullptr && (inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
            (inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16 || inputParams_.cDtype == ge::DT_BF16) &&
            (inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64) &&
            inputParams_.biasDtype != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "bias", ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
            "When the dtype of input is INT4/INT8, the dtype of output is INT8/FLOAT16/BFLOAT16, and the dtype of scale is UINT64/INT64, the dtype of bias must be INT32."),
        return false);

    OP_TILING_CHECK(biasDesc != nullptr && (inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_FLOAT16 && inputParams_.scaleDtype == ge::DT_FLOAT &&
                    !(inputParams_.biasDtype == ge::DT_INT32 ||
                        inputParams_.biasDtype == ge::DT_FLOAT ||
                        inputParams_.biasDtype == ge::DT_FLOAT16),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "bias",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
                        "When the dtype of input is INT4/INT8, the dtype of output is FLOAT16, and the dtype of scale is FLOAT, the dtype of bias must be INT32/FLOAT/FLOAT16."),
                    return false);

    OP_TILING_CHECK(biasDesc != nullptr && (inputParams_.aDtype == ge::DT_INT4 || inputParams_.aDtype == ge::DT_INT8) &&
                    inputParams_.cDtype == ge::DT_BF16 &&
                    (inputParams_.scaleDtype == ge::DT_FLOAT || inputParams_.scaleDtype == ge::DT_BF16) &&
                    !(inputParams_.biasDtype == ge::DT_INT32 ||
                        inputParams_.biasDtype == ge::DT_FLOAT ||
                        inputParams_.biasDtype == ge::DT_BF16),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "bias",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
                        "When the dtype of input is INT4/INT8, the dtype of output is BFLOAT16, and the dtype of scale is FLOAT/BFLOAT16, the dtype of bias must be INT32/FLOAT/BFLOAT16."),
                    return false);

    return true;
}

bool QuantBatchMatmulV3Checker::CheckOutputDtype() const
{
    OP_TILING_CHECK(
        (inputParams_.aDtype == ge::DT_FLOAT8_E5M2 || inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN ||
            inputParams_.aDtype == ge::DT_FLOAT8_E8M0 || inputParams_.aDtype == ge::DT_FLOAT4_E2M1) &&
            inputParams_.cDtype == ge::DT_INT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
            "When the dtype of input is FLOAT8/FLOAT4, the dtype of output must not be INT8."),
        return false);
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_HIFLOAT8 && inputParams_.cDtype == ge::DT_INT8,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "output",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                        "When the dtype of input is HIFLOAT8, the dtype of output must not be INT8."),
                    return false);
    OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT4 && inputParams_.cDtype == ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "output",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                        "When the dtype of input is INT4, the dtype of output must not be INT32."),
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
                inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                "When the dtype of input is FLOAT8/FLOAT4 and pertokenScale exists, the dtype of output must be FLOAT/FLOAT16/BFLOAT16."),
            return false);
        OP_TILING_CHECK(
            !(isFp8 || isFp4) && !(inputParams_.cDtype == ge::DT_FLOAT16 || inputParams_.cDtype == ge::DT_BF16),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                "When the dtype of input is INT4/INT8 and pertokenScale exists, the dtype of output must be FLOAT16/BFLOAT16."),
            return false);
        OP_TILING_CHECK(
            !(inputParams_.cDtype == ge::DT_FLOAT || inputParams_.cDtype == ge::DT_FLOAT16 ||
                inputParams_.cDtype == ge::DT_BF16),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                "When pertokenScale exists, the dtype of output must be FLOAT/FLOAT16/BFLOAT16."),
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
            inputParams_.opName, "x1", ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
            "The x1 dtype must be INT4/INT8/FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8/FLOAT4_E2M1."),
        return false);
    OP_TILING_CHECK(
        std::find(legalInputDtypes.begin(), legalInputDtypes.end(), inputParams_.bDtype) == legalInputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "x2", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
            "The x2 dtype must be INT4/INT8/FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8/FLOAT4_E2M1."),
        return false);
    OP_TILING_CHECK(
        std::find(legalOutputDtypes.begin(), legalOutputDtypes.end(), inputParams_.cDtype) == legalOutputDtypes.end(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "output", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
            "Output dtype must be INT8/FLOAT16/BFLOAT16/FLOAT."),
        return false);
    OP_TILING_CHECK(
        inputParams_.cDtype == ge::DT_INT32 && (inputParams_.aDtype != ge::DT_INT8 || inputParams_.bDtype != ge::DT_INT8),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "x1, x2",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "When the dtype of output is INT32, the dtypes of x1 and x2 must be INT8."),
        return false);
    auto offsetDesc = context_->GetOptionalInputDesc(GetOffsetIdx());
    OP_TILING_CHECK(offsetDesc != nullptr && offsetDesc->GetDataType() != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "offset", ge::TypeUtils::DataTypeToSerialString(offsetDesc->GetDataType()).c_str(),
            "The dtype of offset must be FLOAT."),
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
            inputParams_.opName, "x1, x2",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()).c_str(),
            "When the format of x2 is FRACTAL_NZ, the dtype of input must be INT8/HIFLOAT8/FLOAT8_E4M3FN/FLOAT4_E2M1."),
        return false);
    OP_TILING_CHECK(
        (isFp8E4M3Pair || isFp4Pair) &&
            !(inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 && inputParams_.perTokenScaleDtype == ge::DT_FLOAT8_E8M0),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            inputParams_.opName, "scale, pertokenScale",
            FormatString(
                "%s, %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str()).c_str(),
            "When the format of x2 is FRACTAL_NZ and the dtype of input is FLOAT8_E4M3FN/FLOAT4_E2M1, the dtypes of scale and pertokenScale must be FLOAT8_E8M0."),
        return false);
    OP_TILING_CHECK(
        isHifloat8Pair && !isHifloat8Scale,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            inputParams_.opName, "scale", ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
            "When the format of x2 is FRACTAL_NZ and the dtype of input is HIFLOAT8, the dtype of scale must be UINT64/INT64."),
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
                        inputParams_.opName, "bias", "not null", "In perblock mode, bias is not supported yet."),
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
                        inputParams_.opName, "groupSizeM", std::to_string(inputParams_.groupSizeM).c_str(),
                        "When the dtype of scale is not FLOAT8_E8M0, input or inferred groupSizeM must be 128 or 1, groupSizeM = (groupSize >> 32) & 0xFFFF."),
                    return false);
    OP_TILING_CHECK(inputParams_.groupSizeK != PER_BLOCK_SIZE,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "groupSizeK", std::to_string(inputParams_.groupSizeK).c_str(),
                        "When the dtype of scale is not FLOAT8_E8M0, input or inferred groupSizeK must be 128, groupSizeK = groupSize & 0xFFFF."),
                    return false);
    OP_TILING_CHECK(inputParams_.groupSizeN != PER_BLOCK_SIZE,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        inputParams_.opName, "groupSizeN", std::to_string(inputParams_.groupSizeN).c_str(),
                        "When the dtype of scale is not FLOAT8_E8M0, input or inferred groupSizeN must be 128, groupSizeN = (groupSize >> 16) & 0xFFFF."),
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
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            inputParams_.opName, "scale, x2",
            FormatString(
                "scaleShape[-1]=%ld, x2Shape[-1]=%ld, scaleShape[-2]=%ld, x2Shape[-2]=%ld",
                scaleShape.GetDim(x2ShapeLen - 1), x2Shape.GetDim(x2ShapeLen - 1),
                scaleShape.GetDim(x2ShapeLen - 2), x2Shape.GetDim(x2ShapeLen - 2)).c_str(),
            "In G-B or B-B quantification, the size of last two dimensions of scale should both equal the size of last two dimensions of x2 ceildivided by groupSize 128."),
        return false);
    int64_t x1MIndex = inputParams_.transA ? (x1ShapeLen - 1) : (x1ShapeLen - 2);
    int64_t x1KIndex = inputParams_.transA ? (x1ShapeLen - 2) : (x1ShapeLen - 1);
    uint64_t x1M = x1Shape.GetDim(x1MIndex);
    uint64_t scaleX1M = pertoken.GetDim(x1MIndex);
    uint64_t x1K = x1Shape.GetDim(x1KIndex);
    uint64_t scaleX1K = pertoken.GetDim(x1KIndex);
    OP_TILING_CHECK(
        (ops::CeilDiv(x1M, inputParams_.groupSizeM) != scaleX1M),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "pertokenScale",
            FormatString("groupSizeM=%lu, pertokenScaleM=%lu, x1M=%lu", inputParams_.groupSizeM, scaleX1M, x1M).c_str(),
            "In G-B or B-B quantification, the m dimension size of x1 ceildivided by groupSizeM should equal the m dimension size of pertokenScale."),
        return false);
    OP_TILING_CHECK(
        (ops::CeilDiv(x1K, inputParams_.groupSizeK) != scaleX1K),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "pertokenScale",
            FormatString("groupSizeK=%lu, pertokenScaleK=%lu, x1K=%lu", inputParams_.groupSizeK, scaleX1K, x1K).c_str(),
            "In G-B or B-B quantification, the k dimension size of x1 ceildivided by groupSizeK should equal the k dimension size of pertokenScale."),
        return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckDimValidInPerblockMode(size_t x1ShapeLen, size_t x2ShapeLen,
                                                            size_t pertokenShapeLen, size_t scaleShapeLen) const
{
    OP_TILING_CHECK(scaleShapeLen != x2ShapeLen,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        inputParams_.opName, "x2, scale",
                        FormatString("%zu, %zu", x2ShapeLen, scaleShapeLen).c_str(),
                        "When the quantification mode is G-B or B-B, x2 dimension and scale dimension must be equal."),
                    return false);
    OP_TILING_CHECK(
        pertokenShapeLen != x1ShapeLen,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            inputParams_.opName, "x1, pertokenScale",
            FormatString("%zu, %zu", x1ShapeLen, pertokenShapeLen).c_str(),
            "When the quantification mode is G-B or B-B, x1 dimension and pertokenScale dimension must be equal."),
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
                            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                                inputParams_.opName, "scale",
                                FormatString("dim=%zu, x2Batch=%ld, scaleBatch=%ld",
                                             i, x2Shape.GetDim(i), scaleShape.GetDim(i)).c_str(),
                                "When the quantification mode is G-B or B-B, x2 batch and scale batch must be equal."),
                            return false);
        }
    }
    if (x1ShapeLen > DIM_NUM_TWO) {
        for (size_t i = 0; i < x1ShapeLen - DIM_NUM_TWO; ++i) {
            OP_TILING_CHECK(pertoken.GetDim(i) != x1Shape.GetDim(i),
                            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                                inputParams_.opName, "pertokenScale",
                                FormatString("dim=%zu, x1Batch=%ld, pertokenBatch=%ld",
                                             i, x1Shape.GetDim(i), pertoken.GetDim(i)).c_str(),
                                "When the quantification mode is G-B or B-B, x1 batch and pertokenScale batch must be equal."),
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
                        inputParams_.opName, "pertokenScale", std::to_string(pertokenShapeLen).c_str(),
                        "In mx quantification, pertokenScale's dimension must be 3."),
                    return false);
    auto mDimIdx = inputParams_.transA ? 1 : 0;
    auto kDimIdx = inputParams_.transA ? 0 : 1;
    OP_TILING_CHECK(
        static_cast<uint64_t>(pertoken.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "pertokenScale",
            FormatString(
                "transX1=%s, dimIdx=%d, x1K=%lu, pertokenScaleK=%ld",
                inputParams_.transA ? "true" : "false", kDimIdx, inputParams_.kSize, pertoken.GetDim(kDimIdx)).c_str(),
            "In mx quantification, pertokenScale's k dimension should equal x1 k dimension size ceildivided by 64."),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(mDimIdx)) != inputParams_.mSize,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "pertokenScale",
                        FormatString(
                            "transX1=%s, dimIdx=%d, x1M=%lu, pertokenScaleM=%ld",
                            inputParams_.transA ? "true" : "false", mDimIdx, inputParams_.mSize,
                            pertoken.GetDim(mDimIdx)).c_str(),
                        "In mx quantification, pertokenScale's m dimension should equal x1 m dimension size."),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(pertoken.GetDim(pertokenShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "pertokenScale",
                        std::to_string(pertoken.GetDim(pertokenShapeLen - 1)).c_str(),
                        "When the quantification mode is mx, the last dimension of pertokenScale must be equal to 2."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::MxScaleShapeCheck(const gert::Shape &scaleShape) const
{
    auto scaleShapeLen = scaleShape.GetDimNum();
    OP_TILING_CHECK(
        scaleShapeLen != SCALE_THREE_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale", std::to_string(scaleShapeLen).c_str(),
            "In mx quantification, scale's dimension must be 3."),
        return false);
    auto kDimIdx = inputParams_.transB ? 1 : 0;
    auto nDimIdx = inputParams_.transB ? 0 : 1;
    OP_TILING_CHECK(
        static_cast<uint64_t>(scaleShape.GetDim(kDimIdx)) != ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale",
            FormatString(
                "transX2=%s, dimIdx=%d, x2K=%lu, scaleK=%ld",
                inputParams_.transB ? "true" : "false", kDimIdx, inputParams_.kSize,
                scaleShape.GetDim(kDimIdx)).c_str(),
            "In mx quantification, scale's k dimension should equal x2 k dimension size ceildivided by 64."),
        return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(nDimIdx)) != inputParams_.nSize,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "scale",
                        FormatString(
                            "transX2=%s, dimIdx=%d, x2N=%lu, scaleN=%ld",
                            inputParams_.transB ? "true" : "false", nDimIdx, inputParams_.nSize,
                            scaleShape.GetDim(nDimIdx)).c_str(),
                        "When the quantification mode is mx, the n dimension of scale must be equal to the n dimension size of x2."),
                    return false);
    OP_TILING_CHECK(static_cast<uint64_t>(scaleShape.GetDim(scaleShapeLen - 1)) != MXFP_MULTI_BASE_SIZE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "scale", std::to_string(scaleShape.GetDim(scaleShapeLen - 1)).c_str(),
                        "When the quantification mode is mx, dimension 2 of scale must be equal to 2."),
                    return false);
    return true;
}

bool QuantBatchMatmulV3Checker::CheckKAxisGreaterThanTwo() const
{
    if (inputParams_.kSize <= 2UL) { // k axis cannot be less than 2 in 4B case
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            inputParams_.opName, "k", std::to_string(inputParams_.kSize).c_str(),
            "When the dtype of input is FLOAT4_E2M1, k axis must be greater than 2.");
        return false;
    }
    return true;
}

bool QuantBatchMatmulV3Checker::CheckInnerAxisIsEven(const std::vector<int64_t> &dimValueOfMKN) const
{
    // mod by 2 to check if it is an even number
    OP_TILING_CHECK(dimValueOfMKN[X2_INNER_IDX] % 2 != 0 || dimValueOfMKN[X1_INNER_IDX] % 2 != 0,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        inputParams_.opName, "x1 inner, x2 inner",
                        FormatString("%ld, %ld", dimValueOfMKN[X1_INNER_IDX], dimValueOfMKN[X2_INNER_IDX]).c_str(),
                            "When the dtype of input is FLOAT4, the inner axis of x1 and x2 must be an even number."),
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
                        FormatString("%lu, %lu, %lu", inputParams_.groupSizeM, inputParams_.groupSizeN,
                                     inputParams_.groupSizeK).c_str(),
                        "When the dtype of scale is FLOAT8_E8M0, input or inferred [groupSizeM, groupSizeN, groupSizeK] must be [1, 1, 32], groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32."),
                    return false);
    if (pertokenShape == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            inputParams_.opName, "pertokenScale", "null",
            "When the dtype of scale is FLOAT8_E8M0, pertokenScale must not be null.");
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
                            inputParams_.opName, "bias", std::to_string(biasDimNum).c_str(),
                            "The bias dimension should equal to 1 or 3."),
                        return false);
        OP_TILING_CHECK(biasDimNum == BIAS_THREE_DIM && outDimNum != biasDimNum,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "output", std::to_string(outDimNum).c_str(),
                            "When bias dimension equal to 3, output dimension must be 3."),
                        return false);
    }
    if (offsetShape != nullptr) {
        OP_TILING_CHECK(inputParams_.aDtype == ge::DT_INT8 && inputParams_.cDtype != ge::DT_INT8,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            inputParams_.opName, "offset", "not null",
                            "When the dtype of input is INT8 and the dtype of output is not INT8, offset must be null."),
                        return false);
        OP_TILING_CHECK(inputParams_.cDtype == ge::DT_INT8 && offsetShape->GetStorageShape().GetDimNum() != 1,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "offset",
                            std::to_string(offsetShape->GetStorageShape().GetDimNum()).c_str(),
                            "The shape dimension of offset must be 1."),
                        return false);
        OP_TILING_CHECK(
            inputParams_.scaleDtype != ge::DT_UINT64 && inputParams_.scaleDtype != ge::DT_INT64,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                inputParams_.opName, "offset", "not null",
                "When the dtype of scale is not UINT64/INT64, offset must be null."),
            return false);
    }
    if (pertokenShape != nullptr) {
        auto pertokenDimNum = pertokenShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(
            !inputParams_.isPerBlock && !inputParams_.isMxPerGroup &&
            (pertokenDimNum != 1 || scaleShape.GetDimNum() != 1),
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                inputParams_.opName, "pertokenScale dimNum, scale dimNum",
                FormatString("%zu, %zu", pertokenDimNum, scaleShape.GetDimNum()).c_str(),
                "When the quantification mode is not G-B, B-B or mx, the dimNum of pertokenScale and scale must be 1."),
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
                            FormatString("dimIndex=%zu, dimValue=%ld", i, curDim).c_str(),
                            FormatString("The shape dim of %s must be within the range of [1,%d].",
                                         dimName, INT32_MAX).c_str()),
                        return false);

        mulBound = curDim * mul;
        OP_TILING_CHECK(mulBound / curDim != mul,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            inputParams_.opName, dimName, Shape2String(shape).c_str(),
                            "The product of shape dimensions must be within the range of INT64_MAX."),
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
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "bias",
                            FormatString("biasFirstDim=%zu, batchC=%lu", biasFirstDim, inputParams_.batchC).c_str(),
                            "Dimension 1 of bias must be equal to batchC."),
                        return false);
        OP_TILING_CHECK(biasSecondDim != 1UL,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "bias", std::to_string(biasSecondDim).c_str(),
                            "Dimension 2 of bias must be equal to 1."),
                        return false);
        OP_TILING_CHECK(biasThirdDim != inputParams_.nSize,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "bias",
                            FormatString("biasThirdDim=%zu, n=%lu", biasThirdDim, inputParams_.nSize).c_str(),
                            "Dimension 3 of bias must be equal to n."),
                        return false);
    }
    if (biasDimNum == 1) {
        OP_TILING_CHECK(static_cast<uint64_t>(biasShape.GetDim(0)) != inputParams_.nSize,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "bias",
                            FormatString("biasDim=%ld, n=%lu", biasShape.GetDim(0), inputParams_.nSize).c_str(),
                            "Dimension 1 of bias must be equal to n."),
                                               return false);
    }
    OP_TILING_CHECK(
        (inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2 ||
         inputParams_.aDtype == ge::DT_HIFLOAT8) &&
            inputParams_.scaleDtype == ge::DT_FLOAT && static_cast<uint64_t>(scaleShape.GetDim(0)) == inputParams_.nSize &&
            inputParams_.nSize != 1UL && pertokenShape != nullptr && inputParams_.perTokenScaleDtype == ge::DT_FLOAT &&
            pertokenShape->GetStorageShape().GetDim(0) == 1L && inputParams_.mSize != 1UL,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "bias", "not null", "Input bias is unsupported."),
        return false);

    return true;
}

bool QuantBatchMatmulV3Checker::ExtraInputCheck() const
{
    OP_TILING_CHECK(IsLowFloatInputType(inputParams_.aDtype) &&
                    context_->GetOptionalInputShape(GetOffsetIdx()) != nullptr,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x1",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        "Offset is not supported with this input dtype yet."),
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
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "pertokenScale",
            FormatString("m=%lu, pertokenScaleDim0=%ld", inputParams_.mSize, pertoken.GetDim(0)).c_str(),
            "When the quantization mode is not mx and scale's dimension 0 size equals 1, pertokenScale dimension 0 size must be equal to m or 1."),
        return false);
    OP_TILING_CHECK(
        isFp8HiF8 && !inputParams_.isMxPerGroup && inputParams_.mSize != 1UL && perTokenDim0 == 1UL &&
            pertoken.GetDimNum() == 1 && scaleShape.GetDimNum() == 1 &&
            (scaleShape.GetDim(0) != 1L && static_cast<uint64_t>(scaleShape.GetDim(0)) != inputParams_.nSize),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale",
            FormatString("n=%lu, scaleDim0=%ld", inputParams_.nSize, scaleShape.GetDim(0)).c_str(),
            "When the quantization mode is not mx, perTokenScale dimension 0 size equals 1, and m is not 1, scale dimension 0 size must be equal to 1 or n."),
        return false);
    OP_TILING_CHECK(
        pertoken.GetDimNum() == 1 && static_cast<uint64_t>(perTokenDim0) == inputParams_.mSize &&
        scaleShape.GetDimNum() == 1 &&
        (scaleShape.GetDim(0) != 1L && static_cast<uint64_t>(scaleShape.GetDim(0)) != inputParams_.nSize),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale",
            FormatString("m=%lu, n=%lu, scaleDim0=%ld",
                         inputParams_.mSize, inputParams_.nSize, scaleShape.GetDim(0)).c_str(),
            "When perTokenScale dimension 0 size equals m, scale dimension 0 size must be equal to 1 or n."),
        return false);
    OP_TILING_CHECK(perTokenDim0 != inputParams_.mSize && inputParams_.aDtype == ge::DT_INT8,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        inputParams_.opName, "pertokenScale",
                        FormatString("m=%lu, pertokenScaleDim0=%ld", inputParams_.mSize, pertoken.GetDim(0)).c_str(),
                        "Dimension 0 of pertokenScale must be equal to m."),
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
                        FormatString("x1 K=%lu, x2 K=%lu", inputParams_.kSize, kBSize).c_str(),
                        "The K dimension of x1 must be equal to the K dimension of x2."),
                    return false);
    if (biasShape != nullptr && !BiasShapeCheck(biasShape->GetStorageShape(), scaleShape, pertokenShape)) {
        return false;
    }
    if (offsetShape != nullptr) {
        OP_TILING_CHECK(inputParams_.cDtype == ge::DT_INT8 && !(offsetShape->GetStorageShape().GetDim(0) == 1L ||
                         static_cast<uint64_t>(offsetShape->GetStorageShape().GetDim(0)) == inputParams_.nSize),
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            inputParams_.opName, "offset",
                            FormatString("n=%lu, offsetDim=%ld",
                                         inputParams_.nSize, offsetShape->GetStorageShape().GetDim(0)).c_str(),
                            "The offset dimension value must be 1 or n."),
                        return false);
    }
    auto scaleShapeLen = scaleShape.GetDimNum();
    OP_TILING_CHECK(
        scaleShapeLen != 1 &&
            (inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64 || pertokenShape == nullptr),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            inputParams_.opName, "scale", std::to_string(scaleShapeLen).c_str(),
            "When the dtype of scale is UINT64/INT64 or pertokenScale does not exist, the dimension of scale must be 1."),
        return false);
    if (pertokenShape != nullptr) {
        OP_TILING_CHECK(!PerTokenDimValueCheck(scaleShape, pertokenShape),
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Check perTokenShape failed"), return false);
    }

    if (inputParams_.aDtype == ge::DT_INT4 && inputParams_.bDtype == ge::DT_INT4) {
        // remainder by 2 to check if it is a even number
        OP_TILING_CHECK(x1Inner < 0 || x1Inner % 2 != 0 || x2Inner < 0 || x2Inner % 2 != 0,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "x1 last axis, x2 last axis",
                            FormatString("%ld, %ld", x1Inner, x2Inner).c_str(),
                            "When the dtype of input is INT4, the last axis of x1 and x2 must be a positive even number."),
                        return false);
        // 当输入为INT4, transA必须为false
        OP_TILING_CHECK(inputParams_.transA,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            inputParams_.opName, "transposeX1", "true",
                            "When the dtype of input is INT4, transposeX1 must be false."),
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
