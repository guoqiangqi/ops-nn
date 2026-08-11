/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_REQUANT_GEIR_COMMON_H
#define ASCEND_REQUANT_GEIR_COMMON_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_error_codes.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

namespace geir_test {

// DType covers the float types used by the float-community standard plus the
// integer types required by integer-compute operators.  The framework keeps
// the enum generic so adapters for any operator can reuse it.
enum class DType { kF32, kF16, kBF16, kI64, kI32, kU64, kI8 };

inline bool ParseDType(const std::string &text, DType &dtype)
{
    if (text == "f32") {
        dtype = DType::kF32;
        return true;
    }
    if (text == "f16") {
        dtype = DType::kF16;
        return true;
    }
    if (text == "bf16") {
        dtype = DType::kBF16;
        return true;
    }
    if (text == "i64") {
        dtype = DType::kI64;
        return true;
    }
    if (text == "i32") {
        dtype = DType::kI32;
        return true;
    }
    if (text == "u64") {
        dtype = DType::kU64;
        return true;
    }
    if (text == "i8") {
        dtype = DType::kI8;
        return true;
    }
    return false;
}

inline ge::DataType ToGeType(DType dtype)
{
    switch (dtype) {
        case DType::kF32:
            return ge::DT_FLOAT;
        case DType::kF16:
            return ge::DT_FLOAT16;
        case DType::kBF16:
            return ge::DT_BF16;
        case DType::kI64:
            return ge::DT_INT64;
        case DType::kI32:
            return ge::DT_INT32;
        case DType::kU64:
            return ge::DT_UINT64;
        case DType::kI8:
            return ge::DT_INT8;
    }
    return ge::DT_UNDEFINED;
}

inline const char *GeTypeName(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:
            return "DT_FLOAT";
        case ge::DT_FLOAT16:
            return "DT_FLOAT16";
        case ge::DT_BF16:
            return "DT_BF16";
        case ge::DT_INT64:
            return "DT_INT64";
        case ge::DT_INT32:
            return "DT_INT32";
        case ge::DT_UINT64:
            return "DT_UINT64";
        case ge::DT_INT8:
            return "DT_INT8";
        case ge::DT_UNDEFINED:
            return "DT_UNDEFINED";
        default:
            return "DT_OTHER";
    }
}

inline size_t DTypeSize(DType dtype)
{
    switch (dtype) {
        case DType::kF32:
            return sizeof(float);
        case DType::kF16:
            return sizeof(uint16_t);
        case DType::kBF16:
            return sizeof(uint16_t);
        case DType::kI64:
            return sizeof(int64_t);
        case DType::kI32:
            return sizeof(int32_t);
        case DType::kU64:
            return sizeof(uint64_t);
        case DType::kI8:
            return sizeof(int8_t);
    }
    return 0;
}

inline uint16_t FloatToF16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const uint32_t exponent = (bits >> 23U) & 0xFFU;
    uint32_t mantissa = bits & 0x7FFFFFU;
    if (exponent == 0xFFU) {
        return static_cast<uint16_t>(
            sign | (mantissa == 0 ? 0x7C00U : 0x7E00U));
    }
    const int unbiased = static_cast<int>(exponent) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (unbiased < -14) {
        if (unbiased < -24) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x800000U;
        const int shift = -unbiased - 1;
        uint32_t rounded = mantissa >> shift;
        const uint32_t remainder = mantissa & ((1U << shift) - 1U);
        const uint32_t halfway = 1U << (shift - 1);
        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t result =
        (static_cast<uint32_t>(unbiased + 15) << 10U) | (mantissa >> 13U);
    const uint32_t remainder = mantissa & 0x1FFFU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (result & 1U) != 0U)) {
        ++result;
    }
    return static_cast<uint16_t>(sign | result);
}

inline float F16ToFloat(uint16_t bits)
{
    const float sign = (bits & 0x8000U) != 0U ? -1.0F : 1.0F;
    const uint32_t exponent = (bits >> 10U) & 0x1FU;
    const uint32_t mantissa = bits & 0x3FFU;
    float value = 0.0F;
    if (exponent == 0U) {
        value = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 31U) {
        value = mantissa == 0U
            ? std::numeric_limits<float>::infinity()
            : std::numeric_limits<float>::quiet_NaN();
    } else {
        value = std::ldexp(static_cast<float>(1024U + mantissa),
                           static_cast<int>(exponent) - 25);
    }
    return sign * value;
}

inline uint16_t FloatToBF16(float value)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000U) == 0x7F800000U &&
        (bits & 0x007FFFFFU) != 0U) {
        return static_cast<uint16_t>((bits >> 16U) | 0x0040U);
    }
    const uint32_t rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16U);
}

inline float BF16ToFloat(uint16_t bits)
{
    const uint32_t value = static_cast<uint32_t>(bits) << 16U;
    float result = 0.0F;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

inline std::string ShapeString(const std::vector<int64_t> &shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0U) {
            result += ",";
        }
        result += std::to_string(shape[i]);
    }
    result += "]";
    return result;
}

inline std::string ShapeString(const ge::Shape &shape)
{
    return ShapeString(shape.GetDims());
}

inline int64_t Numel(const std::vector<int64_t> &shape)
{
    int64_t count = 1;
    for (const int64_t dim : shape) {
        if (dim < 0) {
            return -1;
        }
        count *= dim;
    }
    return count;
}

inline bool IsUnknownRank(const ge::Shape &shape)
{
    return shape.GetDims() == ge::UNKNOWN_RANK;
}

inline ge::TensorDesc MakeDesc(const std::vector<int64_t> &shape,
                               ge::DataType dtype)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dtype);
    desc.SetRealDimCnt(static_cast<int64_t>(shape.size()));
    return desc;
}

inline ge::TensorDesc MakeUnknownRankDesc(ge::DataType dtype)
{
    return ge::TensorDesc(ge::Shape(ge::UNKNOWN_RANK), ge::FORMAT_ND, dtype);
}

inline std::vector<uint8_t> Encode(const std::vector<double> &values,
                                   DType dtype)
{
    std::vector<uint8_t> bytes(values.size() * DTypeSize(dtype));
    for (size_t i = 0; i < values.size(); ++i) {
        uint8_t *dst = bytes.data() + i * DTypeSize(dtype);
        switch (dtype) {
            case DType::kF32: {
                const float value = static_cast<float>(values[i]);
                std::memcpy(dst, &value, sizeof(value));
                break;
            }
            case DType::kF16: {
                const uint16_t value =
                    FloatToF16(static_cast<float>(values[i]));
                std::memcpy(dst, &value, sizeof(value));
                break;
            }
            case DType::kBF16: {
                const uint16_t value =
                    FloatToBF16(static_cast<float>(values[i]));
                std::memcpy(dst, &value, sizeof(value));
                break;
            }
            case DType::kI64: {
                const int64_t value = static_cast<int64_t>(values[i]);
                std::memcpy(dst, &value, sizeof(value));
                break;
            }
            case DType::kI32: {
                const int32_t value = static_cast<int32_t>(values[i]);
                std::memcpy(dst, &value, sizeof(value));
                break;
            }
            case DType::kU64: {
                const uint64_t value = static_cast<uint64_t>(values[i]);
                std::memcpy(dst, &value, sizeof(value));
                break;
            }
            case DType::kI8: {
                const int8_t value = static_cast<int8_t>(values[i]);
                std::memcpy(dst, &value, sizeof(value));
                break;
            }
        }
    }
    return bytes;
}

inline double Decode(const uint8_t *data, size_t index, DType dtype)
{
    switch (dtype) {
        case DType::kF32: {
            float value = 0.0F;
            std::memcpy(&value, data + index * sizeof(value), sizeof(value));
            return value;
        }
        case DType::kF16: {
            uint16_t value = 0U;
            std::memcpy(&value, data + index * sizeof(value), sizeof(value));
            return F16ToFloat(value);
        }
        case DType::kBF16: {
            uint16_t value = 0U;
            std::memcpy(&value, data + index * sizeof(value), sizeof(value));
            return BF16ToFloat(value);
        }
        case DType::kI64: {
            int64_t value = 0;
            std::memcpy(&value, data + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
        case DType::kI32: {
            int32_t value = 0;
            std::memcpy(&value, data + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
        case DType::kU64: {
            uint64_t value = 0U;
            std::memcpy(&value, data + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
        case DType::kI8: {
            int8_t value = 0;
            std::memcpy(&value, data + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
    }
    return 0.0;
}

inline ge::Tensor MakeFeed(const std::vector<int64_t> &shape, DType dtype,
                           const std::vector<double> &values)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ToGeType(dtype));
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(static_cast<int64_t>(shape.size()));
    std::vector<uint8_t> bytes = Encode(values, dtype);
    if (bytes.empty()) {
        bytes.resize(1U);
    }
    return ge::Tensor(desc, bytes.data(),
                      values.empty() ? 0U : bytes.size());
}

inline std::string SafeNodeName(const std::string &case_id)
{
    std::string name = "n_";
    for (const char ch : case_id) {
        const bool safe =
            (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_';
        name += safe ? ch : '_';
    }
    return name;
}

// Precision standard selection follows ops/ops-precision-standard/SKILL.md.
// Float-community uses the MERE/MARE dual threshold built into this file.
// Integer-compute uses bitwise-exact comparison (rtol=atol=0), matching the
// integer_compute.md reference which accepts binary-equal or abs-error-zero.
enum class PrecisionStandard { kFloatCommunity, kIntegerCompute };

inline bool ParsePrecisionStandard(const std::string &text,
                                   PrecisionStandard &standard)
{
    if (text == "float-community") {
        standard = PrecisionStandard::kFloatCommunity;
        return true;
    }
    if (text == "integer-compute") {
        standard = PrecisionStandard::kIntegerCompute;
        return true;
    }
    return false;
}

struct ExpectedOutput {
    std::vector<int64_t> shape;
    DType dtype = DType::kF32;
    PrecisionStandard precision = PrecisionStandard::kFloatCommunity;
    std::vector<double> values;
};

struct RunOutcome {
    bool pipeline_ok = false;
    bool value_ok = false;
    int64_t expected_numel = 0;
    int64_t actual_numel = -1;
    double max_error = 0.0;
};

struct PrecisionResult {
    bool pass = false;
    double max_error = 0.0;
    double mere = 0.0;
    double mare = 0.0;
    double threshold = 0.0;
};

inline double FloatCommunityThreshold(DType dtype)
{
    // Source: ops/ops-precision-standard/reference/float_compute_community.md
    // and ops/ops-precision-standard/scripts/mare_mere_threshold.py.
    switch (dtype) {
        case DType::kF16:
            return std::ldexp(1.0, -10);
        case DType::kBF16:
            return std::ldexp(1.0, -7);
        case DType::kF32:
            return std::ldexp(1.0, -13);
        case DType::kI64:
        case DType::kI32:
        case DType::kU64:
        case DType::kI8:
            return 0.0;
    }
    return 0.0;
}

inline PrecisionResult CheckPrecision(const uint8_t *actual,
                                      const ExpectedOutput &expected)
{
    PrecisionResult result;
    if (expected.precision == PrecisionStandard::kIntegerCompute) {
        // Source: ops/ops-precision-standard/reference/integer_compute.md
        // Pass when every element is bitwise-exact (absolute error == 0).
        for (size_t i = 0; i < expected.values.size(); ++i) {
            const double got = Decode(actual, i, expected.dtype);
            const double want = expected.values[i];
            const double error = std::fabs(got - want);
            result.max_error = std::max(result.max_error, error);
            if (error != 0.0) {
                return result;
            }
        }
        result.pass = true;
        return result;
    }

    result.threshold = FloatCommunityThreshold(expected.dtype);
    if (result.threshold <= 0.0) {
        return result;
    }
    double relative_error_sum = 0.0;
    for (size_t i = 0; i < expected.values.size(); ++i) {
        const double got = Decode(actual, i, expected.dtype);
        const double want = expected.values[i];
        if (!std::isfinite(got) || !std::isfinite(want)) {
            return result;
        }
        const double error = std::fabs(got - want);
        const double relative_error =
            error / (std::fabs(want) + 1.0e-7);
        result.max_error = std::max(result.max_error, error);
        result.mare = std::max(result.mare, relative_error);
        relative_error_sum += relative_error;
    }
    result.mere = expected.values.empty()
        ? 0.0
        : relative_error_sum /
              static_cast<double>(expected.values.size());
    result.pass =
        result.mere < result.threshold &&
        result.mare < 10.0 * result.threshold;
    return result;
}

inline void LogRunFailure(
    const char *mode, const std::string &case_id,
    const std::string &node_name, uint32_t graph_id,
    const std::string &feed_text, const ExpectedOutput &expected,
    const char *stage, long status)
{
    std::printf(
        "GRAPH-RUN mode=%s case=%s node=%s gid=%u feed={%s} "
        "stage=%s status=%ld expected_numel=%ld actual_numel=-1 value=FAIL\n",
        mode, case_id.c_str(), node_name.c_str(), graph_id,
        feed_text.c_str(), stage, status,
        static_cast<long>(Numel(expected.shape)));
}

inline const char *PrecisionLabel(PrecisionStandard standard)
{
    return standard == PrecisionStandard::kIntegerCompute
        ? "INTEGER_COMPUTE" : "FLOAT_COMMUNITY";
}

inline RunOutcome RunAndCheck(
    ge::Session *session, uint32_t graph_id, const char *mode,
    const std::string &case_id, const std::string &node_name,
    const std::string &feed_text, const std::vector<ge::Tensor> &feeds,
    const ExpectedOutput &expected)
{
    RunOutcome outcome;
    outcome.expected_numel = Numel(expected.shape);
    std::vector<ge::Tensor> outputs;
    const ge::Status status =
        session->RunGraph(graph_id, feeds, outputs);
    if (status != ge::SUCCESS || outputs.size() != 1U) {
        std::printf(
            "GRAPH-RUN mode=%s case=%s node=%s gid=%u feed={%s} "
            "rungraph_rc=%u outputs=%zu expected_numel=%ld "
            "actual_numel=-1 value=FAIL\n",
            mode, case_id.c_str(), node_name.c_str(), graph_id,
            feed_text.c_str(), status, outputs.size(),
            static_cast<long>(outcome.expected_numel));
        return outcome;
    }
    outcome.pipeline_ok = true;

    const ge::TensorDesc desc = outputs[0].GetTensorDesc();
    const std::vector<int64_t> actual_shape = desc.GetShape().GetDims();
    outcome.actual_numel = Numel(actual_shape);
    const size_t expected_bytes =
        static_cast<size_t>(std::max<int64_t>(0, outcome.expected_numel)) *
        DTypeSize(expected.dtype);
    const bool shape_ok = actual_shape == expected.shape;
    const bool dtype_ok = desc.GetDataType() == ToGeType(expected.dtype);
    const bool size_ok = outputs[0].GetSize() == expected_bytes;
    bool data_ok = shape_ok && dtype_ok && size_ok;
    PrecisionResult precision;
    if (data_ok) {
        const uint8_t *actual = outputs[0].GetData();
        precision = CheckPrecision(actual, expected);
        outcome.max_error = precision.max_error;
        data_ok = precision.pass;
    }
    outcome.value_ok = data_ok;
    std::printf(
        "GRAPH-RUN mode=%s case=%s node=%s gid=%u feed={%s} "
        "expected_shape=%s actual_shape=%s expected_dtype=%s "
        "actual_dtype=%s expected_numel=%ld actual_numel=%ld "
        "expected_bytes=%zu actual_bytes=%zu precision=%s "
        "max_err=%.6g mere=%.6g mare=%.6g threshold=%.6g value=%s\n",
        mode, case_id.c_str(), node_name.c_str(), graph_id,
        feed_text.c_str(), ShapeString(expected.shape).c_str(),
        ShapeString(actual_shape).c_str(),
        GeTypeName(ToGeType(expected.dtype)),
        GeTypeName(desc.GetDataType()), static_cast<long>(outcome.expected_numel),
        static_cast<long>(outcome.actual_numel), expected_bytes,
        outputs[0].GetSize(),
        PrecisionLabel(expected.precision),
        outcome.max_error, precision.mere, precision.mare,
        precision.threshold,
        outcome.value_ok ? "PASS" : "FAIL");
    return outcome;
}

inline bool LogShapeInit(const std::string &case_id,
                         const std::string &output_name,
                         ge::Operator &node,
                         ge::DataType expected_dtype)
{
    const ge::TensorDesc desc = node.GetOutputDesc(0);
    const bool unknown_rank = IsUnknownRank(desc.GetShape());
    std::printf(
        "SHAPE-INIT case=%s outputs={%s:{shape:%s,dtype:%s}}\n",
        case_id.c_str(), output_name.c_str(),
        unknown_rank ? "UNKNOWN_RANK" :
                       ShapeString(desc.GetShape()).c_str(),
        GeTypeName(desc.GetDataType()));
    return unknown_rank && desc.GetDataType() == expected_dtype;
}

inline bool InitializeGe()
{
    const std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    return ge::GEInitialize(options) == ge::SUCCESS;
}

}  // namespace geir_test

#endif
