/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_REQUANT_GEIR_ADAPTER_H
#define ASCEND_REQUANT_GEIR_ADAPTER_H

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "operator_factory.h"
#include "support/geir_common.h"
#include "support/geir_manifest.h"

namespace geir_test::adapter {

// Operator-specific adaptation surface for AscendRequant.
//
// Interface contract (docs/ascend_requant/develop/proto.md + DESIGN §2/§3):
//   INPUT  x         : REQUIRED, DT_INT32,  ND, rank ∈ [1, 8]
//   INPUT  req_scale : REQUIRED, DT_UINT64, ND, rank ∈ [0, 8], numpy-broadcast to x
//   OUTPUT y         : REQUIRED, DT_INT8,   ND, y.shape = x.shape, y.dtype fixed INT8
//   ATTR   relu_flag : OPTIONAL Bool (default false)
//
// The output dtype is fixed (promotion=fixed) and expressed directly by the
// REG_OP interface, so the V2 dtype is verified through RunGraph with the
// output declared DT_UNDEFINED (see suite_main.cpp RunStatic/RunDynamic).
inline constexpr const char *kOpType = "AscendRequant";
inline constexpr const char *kInputX = "x";
inline constexpr const char *kInputReqScale = "req_scale";
inline constexpr const char *kOutputY = "y";

struct Case {
    std::string id;
    DType x_dtype = DType::kI32;
    DType req_scale_dtype = DType::kU64;
    std::vector<int64_t> x_shape;
    std::vector<int64_t> req_scale_shape;
    std::vector<int64_t> expected_shape;
    DType expected_dtype = DType::kI8;
    bool relu_flag = false;
    PrecisionStandard precision = PrecisionStandard::kIntegerCompute;
};

struct GraphBinding {
    ge::Operator node;
    std::string node_name;
};

inline bool ParseReluFlag(const std::string &text, bool &value)
{
    if (text == "true" || text == "1") {
        value = true;
        return true;
    }
    if (text == "false" || text == "0") {
        value = false;
        return true;
    }
    return false;
}

inline Case FromManifest(const ManifestCase &source)
{
    Case result;
    result.id = source.id;
    result.x_dtype = source.input0_dtype;
    result.req_scale_dtype = source.input1_dtype;
    result.x_shape = source.input0_shape;
    result.req_scale_shape = source.input1_shape;
    result.expected_shape = source.expected_shape;
    result.expected_dtype = source.expected_dtype;

    const auto relu = source.fields.find("relu_flag");
    if (relu != source.fields.end() && relu->second != "-") {
        if (!ParseReluFlag(relu->second, result.relu_flag)) {
            throw std::invalid_argument("invalid relu_flag: " + relu->second);
        }
    }

    const auto precision = source.fields.find("precision");
    if (precision == source.fields.end() || precision->second == "-") {
        if (!source.expect_reject && source.mode != "dtype-callback") {
            throw std::invalid_argument(
                "accepted value case requires a precision standard");
        }
    } else if (!ParsePrecisionStandard(precision->second, result.precision)) {
        throw std::invalid_argument("unsupported precision standard: " +
                                    precision->second);
    }
    return result;
}

inline Case RouteCase()
{
    Case result;
    result.id = "route-target";
    result.x_shape = {4, 8};
    result.req_scale_shape = {8};
    result.expected_shape = {4, 8};
    return result;
}

// The route output is declared DT_UNDEFINED before RunGraph; this value is
// only used to complete the minimal execution and does not replace the dtype
// inference cases (output dtype is fixed INT8 by the interface).
inline ge::DataType RouteOutputDType()
{
    return ge::DT_UNDEFINED;
}

inline ge::DataType RejectOutputDType(const Case &)
{
    return ge::DT_INT8;
}

inline std::vector<DType> InputDTypes(const Case &test_case)
{
    return {test_case.x_dtype, test_case.req_scale_dtype};
}

inline std::vector<DType> ExpectedOutputDTypes(const Case &test_case)
{
    return {test_case.expected_dtype};
}

inline std::string DTypeSignature(const Case &test_case)
{
    return std::string(GeTypeName(ToGeType(test_case.x_dtype))) + "," +
        GeTypeName(ToGeType(test_case.req_scale_dtype)) + "->" +
        GeTypeName(ToGeType(test_case.expected_dtype));
}

inline GraphBinding BuildGraph(ge::Graph &graph, const Case &test_case,
                               bool dynamic_inputs,
                               ge::DataType output_decl_dtype)
{
    const std::string node_name = SafeNodeName(test_case.id);
    ge::Operator node =
        ge::OperatorFactory::CreateOperator(node_name.c_str(), kOpType);
    node.SetAttr("relu_flag", test_case.relu_flag);

    const ge::TensorDesc x_desc =
        dynamic_inputs
        ? MakeUnknownRankDesc(ToGeType(test_case.x_dtype))
        : MakeDesc(test_case.x_shape, ToGeType(test_case.x_dtype));
    const ge::TensorDesc req_scale_desc =
        dynamic_inputs
        ? MakeUnknownRankDesc(ToGeType(test_case.req_scale_dtype))
        : MakeDesc(test_case.req_scale_shape, ToGeType(test_case.req_scale_dtype));

    const std::string x_name = node_name + "_x";
    ge::Operator x =
        ge::OperatorFactory::CreateOperator(x_name.c_str(), "Data");
    x.SetAttr("index", static_cast<int64_t>(0));
    x.UpdateInputDesc("x", x_desc);
    x.UpdateOutputDesc("y", x_desc);
    graph.AddOp(x);
    node.SetInput(kInputX, x);

    const std::string s_name = node_name + "_req_scale";
    ge::Operator s =
        ge::OperatorFactory::CreateOperator(s_name.c_str(), "Data");
    s.SetAttr("index", static_cast<int64_t>(1));
    s.UpdateInputDesc("x", req_scale_desc);
    s.UpdateOutputDesc("y", req_scale_desc);
    graph.AddOp(s);
    node.SetInput(kInputReqScale, s);

    node.UpdateOutputDesc(
        kOutputY, MakeUnknownRankDesc(output_decl_dtype));
    graph.SetInputs(std::vector<ge::Operator>{x, s})
        .SetOutputs(std::vector<ge::Operator>{node});
    return {node, node_name};
}

// ---- Independent CPU reference (golden) -------------------------------------
//
// Mirrors docs/ascend_requant/develop/golden.py and spec.yaml math_semantics:
//   scale    = req_scale.astype(float32)      (DeqScale decode contract)
//   scaled   = x.astype(float32) * scale      (numpy broadcast req_scale -> x)
//   rounded  = rint(scaled)                    (round-to-nearest-even)
//   saturated = clip(rounded, -128, 127)
//   z        = int8(saturated)
//   y        = relu_flag ? max(z, 0) : z
//
// The reference never calls the kernel or GEIR inference.

inline std::vector<int64_t> StridesOf(const std::vector<int64_t> &shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size() - 1U; i-- > 0U;) {
        strides[i] = strides[i + 1U] * shape[i + 1U];
    }
    return strides;
}

inline int64_t BroadcastFlatIndex(int64_t flat,
                                  const std::vector<int64_t> &out_shape,
                                  const std::vector<int64_t> &in_shape)
{
    if (in_shape.empty()) {
        return 0;
    }
    const std::vector<int64_t> out_strides = StridesOf(out_shape);
    const size_t out_rank = out_shape.size();
    const size_t in_rank = in_shape.size();
    int64_t in_flat = 0;
    int64_t in_stride = 1;
    for (size_t offset = 1U; offset <= in_rank; ++offset) {
        const size_t out_axis = out_rank - offset;
        const size_t in_axis = in_rank - offset;
        const int64_t coord = flat / out_strides[out_axis];
        const int64_t dim_in = in_shape[in_axis];
        const int64_t in_coord = (dim_in == 1) ? 0 : (coord % dim_in);
        in_flat += in_coord * in_stride;
        in_stride *= dim_in;
    }
    return in_flat;
}

inline std::vector<double> InputValues(const std::vector<int64_t> &shape,
                                       int input_index)
{
    const int64_t count = Numel(shape);
    std::vector<double> values(
        static_cast<size_t>(std::max<int64_t>(0, count)));
    for (size_t i = 0; i < values.size(); ++i) {
        const int64_t signed_index = static_cast<int64_t>(i);
        if (input_index == 0) {
            // x (int32): small values in [-10, 10] so x*scale stays in int8.
            values[i] = static_cast<double>((signed_index % 21) - 10);
        } else {
            // req_scale (uint64): value 1 -> equivalent float scale 1.0
            // (spec DeqScale decode contract: scale = req_scale.astype(float32)).
            values[i] = 1.0;
        }
    }
    return values;
}

inline double SaturateInt8(double value)
{
    if (value > 127.0) {
        return 127.0;
    }
    if (value < -128.0) {
        return -128.0;
    }
    return value;
}

inline double RoundToNearestEven(double value)
{
    return std::nearbyint(value);
}

inline std::vector<ge::Tensor> MakeFeeds(const Case &test_case)
{
    return {
        MakeFeed(test_case.x_shape, test_case.x_dtype,
                 InputValues(test_case.x_shape, 0)),
        MakeFeed(test_case.req_scale_shape, test_case.req_scale_dtype,
                 InputValues(test_case.req_scale_shape, 1)),
    };
}

inline ExpectedOutput MakeExpected(const Case &test_case)
{
    ExpectedOutput expected;
    expected.shape = test_case.expected_shape;
    expected.dtype = test_case.expected_dtype;
    expected.precision = test_case.precision;

    const std::vector<double> x =
        InputValues(test_case.x_shape, 0);
    const std::vector<double> scale =
        InputValues(test_case.req_scale_shape, 1);
    expected.values.resize(
        static_cast<size_t>(std::max<int64_t>(0, Numel(expected.shape))));
    for (size_t i = 0; i < expected.values.size(); ++i) {
        const int64_t scale_idx = BroadcastFlatIndex(
            static_cast<int64_t>(i), test_case.x_shape,
            test_case.req_scale_shape);
        const double x_value = x[i];
        const double scale_value = scale[static_cast<size_t>(scale_idx)];
        const double scaled = x_value * scale_value;
        const double rounded = RoundToNearestEven(scaled);
        const double saturated = SaturateInt8(rounded);
        double y = saturated;
        if (test_case.relu_flag && y < 0.0) {
            y = 0.0;
        }
        expected.values[i] = y;
    }
    return expected;
}

inline std::string FeedText(const Case &test_case)
{
    return std::string(kInputX) + ":" + ShapeString(test_case.x_shape) +
        "/" + GeTypeName(ToGeType(test_case.x_dtype)) + "," +
        kInputReqScale + ":" + ShapeString(test_case.req_scale_shape) +
        "/" + GeTypeName(ToGeType(test_case.req_scale_dtype));
}

}  // namespace geir_test::adapter

#endif
