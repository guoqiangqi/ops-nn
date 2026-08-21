#ifndef INPLACE_APPLY_ADAM_WITH_AMSGRAD_GEIR_COMMON_H
#define INPLACE_APPLY_ADAM_WITH_AMSGRAD_GEIR_COMMON_H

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

enum class DType { kF32, kF16, kBF16, kI64 };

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

// Multi-output support: each output has its own shape, dtype and values.
struct OutputSpec {
    std::vector<int64_t> shape;
    DType dtype = DType::kF32;
    std::vector<double> values;
};

struct ExpectedOutput {
    std::vector<OutputSpec> outputs;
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
            return 0.0;
    }
    return 0.0;
}

inline PrecisionResult CheckPrecision(const uint8_t *actual,
                                      const OutputSpec &spec)
{
    PrecisionResult result;
    result.threshold = FloatCommunityThreshold(spec.dtype);
    if (result.threshold <= 0.0) {
        return result;
    }
    double relative_error_sum = 0.0;
    for (size_t i = 0; i < spec.values.size(); ++i) {
        const double got = Decode(actual, i, spec.dtype);
        const double want = spec.values[i];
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
    result.mere = spec.values.empty()
        ? 0.0
        : relative_error_sum /
              static_cast<double>(spec.values.size());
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
    const int64_t first_numel =
        expected.outputs.empty()
            ? 0
            : Numel(expected.outputs[0].shape);
    std::printf(
        "GRAPH-RUN mode=%s case=%s node=%s gid=%u feed={%s} "
        "stage=%s status=%ld expected_numel=%ld actual_numel=-1 value=FAIL\n",
        mode, case_id.c_str(), node_name.c_str(), graph_id,
        feed_text.c_str(), stage, status,
        static_cast<long>(first_numel));
}

inline RunOutcome RunAndCheck(
    ge::Session *session, uint32_t graph_id, const char *mode,
    const std::string &case_id, const std::string &node_name,
    const std::string &feed_text, const std::vector<ge::Tensor> &feeds,
    const ExpectedOutput &expected)
{
    RunOutcome outcome;
    const size_t expected_count = expected.outputs.size();
    outcome.expected_numel =
        expected_count == 0U
            ? 0
            : Numel(expected.outputs[0].shape);
    std::vector<ge::Tensor> outputs;
    const ge::Status status =
        session->RunGraph(graph_id, feeds, outputs);
    if (status != ge::SUCCESS || outputs.size() != expected_count) {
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

    bool all_ok = true;
    double max_error = 0.0;
    double mere = 0.0;
    double mare = 0.0;
    double threshold = 0.0;
    for (size_t i = 0; i < expected_count; ++i) {
        const OutputSpec &spec = expected.outputs[i];
        const ge::TensorDesc desc = outputs[i].GetTensorDesc();
        const std::vector<int64_t> actual_shape = desc.GetShape().GetDims();
        if (i == 0U) {
            outcome.actual_numel = Numel(actual_shape);
        }
        const size_t expected_bytes =
            static_cast<size_t>(std::max<int64_t>(0, Numel(spec.shape))) *
            DTypeSize(spec.dtype);
        const bool shape_ok = actual_shape == spec.shape;
        const bool dtype_ok = desc.GetDataType() == ToGeType(spec.dtype);
        const bool size_ok = outputs[i].GetSize() == expected_bytes;
        if (!shape_ok || !dtype_ok || !size_ok) {
            all_ok = false;
            continue;
        }
        const PrecisionResult precision =
            CheckPrecision(outputs[i].GetData(), spec);
        max_error = std::max(max_error, precision.max_error);
        mere = std::max(mere, precision.mere);
        mare = std::max(mare, precision.mare);
        threshold = std::max(threshold, precision.threshold);
        if (!precision.pass) {
            all_ok = false;
        }
    }
    outcome.value_ok = all_ok;
    outcome.max_error = max_error;
    std::printf(
        "GRAPH-RUN mode=%s case=%s node=%s gid=%u feed={%s} "
        "expected_shape=%s actual_shape=%s expected_dtype=%s "
        "actual_dtype=%s expected_numel=%ld actual_numel=%ld "
        "expected_bytes=%zu actual_bytes=%zu precision=%s "
        "max_err=%.6g mere=%.6g mare=%.6g threshold=%.6g value=%s\n",
        mode, case_id.c_str(), node_name.c_str(), graph_id,
        feed_text.c_str(),
        expected_count == 0U
            ? "[]"
            : ShapeString(expected.outputs[0].shape).c_str(),
        expected_count == 0U
            ? "[]"
            : ShapeString(outputs[0].GetTensorDesc().GetShape()).c_str(),
        expected_count == 0U
            ? "DT_UNDEFINED"
            : GeTypeName(ToGeType(expected.outputs[0].dtype)),
        expected_count == 0U
            ? "DT_UNDEFINED"
            : GeTypeName(outputs[0].GetTensorDesc().GetDataType()),
        static_cast<long>(outcome.expected_numel),
        static_cast<long>(outcome.actual_numel),
        expected_count == 0U
            ? 0U
            : static_cast<size_t>(
                  std::max<int64_t>(0, Numel(expected.outputs[0].shape))) *
                  DTypeSize(expected.outputs[0].dtype),
        expected_count == 0U ? 0U : outputs[0].GetSize(),
        "FLOAT_COMMUNITY",
        max_error, mere, mare, threshold,
        outcome.value_ok ? "PASS" : "FAIL");
    return outcome;
}

inline bool LogShapeInit(const std::string &case_id,
                         const std::vector<std::string> &output_names,
                         ge::Operator &node,
                         ge::DataType expected_dtype)
{
    bool all_unknown = true;
    std::string output_info;
    for (size_t i = 0; i < output_names.size(); ++i) {
        const ge::TensorDesc desc =
            node.GetOutputDesc(static_cast<int32_t>(i));
        const bool unknown_rank = IsUnknownRank(desc.GetShape());
        if (!unknown_rank) {
            all_unknown = false;
        }
        if (desc.GetDataType() != expected_dtype) {
            all_unknown = false;
        }
        if (i != 0U) {
            output_info += ",";
        }
        output_info += output_names[i] + ":{shape:" +
            (unknown_rank ? "UNKNOWN_RANK" :
                            ShapeString(desc.GetShape()).c_str()) +
            ",dtype:" + GeTypeName(desc.GetDataType()) + "}";
    }
    std::printf(
        "SHAPE-INIT case=%s outputs={%s}\n",
        case_id.c_str(), output_info.c_str());
    return all_unknown;
}

inline bool InitializeGe()
{
    // ge.jit_compile=0 disables on-line TBE JIT compilation, which requires
    // a full Python scientific stack (scipy/sympy/...).  The vendor package
    // ships pre-compiled kernel binaries, so JIT is not needed for execution.
    const std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"},
        {"ge.jit_compile", "0"}};
    return ge::GEInitialize(options) == ge::SUCCESS;
}

}  // namespace geir_test

#endif
