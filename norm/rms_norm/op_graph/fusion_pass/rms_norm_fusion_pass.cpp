/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "rms_norm_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"

namespace ops {
namespace {
using ge::GNode;
using ge::TensorDesc;
using ge::fusion::NodeIo;
using Dims = std::vector<int64_t>;
using ge::es::EsTensorHolder;
constexpr const char* kPassName = "RmsNormFusionPass";
constexpr size_t kMaxRank = 8U;
constexpr int64_t kMaxExactInteger = 1LL << 53;

std::string Name(const GNode& node)
{
    ge::AscendString name;
    return node.GetName(name) == ge::GRAPH_SUCCESS && name.GetString() != nullptr ? name.GetString() : "";
}

std::string Type(const GNode& node)
{
    ge::AscendString type;
    return node.GetType(type) == ge::GRAPH_SUCCESS && type.GetString() != nullptr ? type.GetString() : "";
}

bool Reject(const GNode& node, const char* reason)
{
    OPS_LOG_D(kPassName, "guard_rejected : node=%s, %s.", Name(node).c_str(), reason);
    return false;
}

NodeIo Source(const GNode& node, int32_t port)
{
    const auto peer = node.GetInDataNodesAndPortIndexs(port);
    return peer.first == nullptr ? NodeIo{GNode(), -1} : NodeIo{*peer.first, peer.second};
}

bool Same(const NodeIo& a, const NodeIo& b)
{
    return a.index >= 0 && a.index == b.index && !Name(a.node).empty() && Name(a.node) == Name(b.node);
}

bool Desc(const NodeIo& io, TensorDesc& desc)
{
    return io.index >= 0 && io.node.GetOutputDesc(static_cast<int32_t>(io.index), desc) == ge::GRAPH_SUCCESS;
}

bool Low(ge::DataType dtype) { return dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16; }
bool Floating(ge::DataType dtype) { return dtype == ge::DT_FLOAT || Low(dtype); }
bool Div(const std::string& type) { return type == "Div" || type == "RealDiv"; }
bool Reduce(const std::string& type)
{
    return type == "ReduceMean" || type == "ReduceMeanD" || type == "ReduceSum" || type == "ReduceSumD";
}
bool Adapter(const std::string& type)
{
    return type == "Reshape" || type == "Unsqueeze" || type == "UnsqueezeV2" || type == "ExpandDims";
}

template <typename T>
T Read(const uint8_t* data)
{
    T value;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

struct Scalar {
    double value = 0;
    ge::DataType dtype = ge::DT_UNDEFINED;
};

bool ReadScalar(const GNode& node, int32_t port, Scalar& scalar)
{
    ge::Tensor tensor;
    if (node.GetInputConstData(port, tensor) != ge::GRAPH_SUCCESS || tensor.GetData() == nullptr) {
        return false;
    }
    const auto dims = tensor.GetTensorDesc().GetShape().GetDims();
    if (dims.size() > kMaxRank || !std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d == 1; })) {
        return false;
    }
    scalar.dtype = tensor.GetTensorDesc().GetDataType();
    if (scalar.dtype == ge::DT_FLOAT && tensor.GetSize() == sizeof(float)) {
        scalar.value = Read<float>(tensor.GetData());
    } else if (Low(scalar.dtype) && tensor.GetSize() == sizeof(uint16_t)) {
        const uint16_t bits = Read<uint16_t>(tensor.GetData());
        if (scalar.dtype == ge::DT_BF16) {
            const uint32_t fp32 = static_cast<uint32_t>(bits) << 16;
            float value;
            std::memcpy(&value, &fp32, sizeof(value));
            scalar.value = value;
        } else {
            const int exponent = (bits >> 10) & 31;
            if (exponent == 31) {
                return false;
            }
            scalar.value = std::ldexp(static_cast<double>((bits & 1023) + (exponent == 0 ? 0 : 1024)),
                                      exponent == 0 ? -24 : exponent - 25);
            if ((bits & 0x8000U) != 0) {
                scalar.value = -scalar.value;
            }
        }
    } else {
        return false;
    }
    return std::isfinite(scalar.value);
}

bool Exact(const GNode& node, int32_t port, double expected)
{
    Scalar value;
    return ReadScalar(node, port, value) && value.value == expected;
}

bool ReadInts(const GNode& node, int32_t port, Dims& values)
{
    ge::Tensor tensor;
    if (node.GetInputConstData(port, tensor) != ge::GRAPH_SUCCESS || tensor.GetData() == nullptr) {
        return false;
    }
    const auto dtype = tensor.GetTensorDesc().GetDataType();
    const size_t width = dtype == ge::DT_INT32 ? sizeof(int32_t) : sizeof(int64_t);
    const auto dims = tensor.GetTensorDesc().GetShape().GetDims();
    if ((dtype != ge::DT_INT32 && dtype != ge::DT_INT64) || dims.size() > 1 || tensor.GetSize() == 0 ||
        tensor.GetSize() % width != 0 || tensor.GetSize() / width > kMaxRank ||
        (dims.empty() ? 1 : dims[0]) != static_cast<int64_t>(tensor.GetSize() / width)) {
        return false;
    }
    values.clear();
    for (size_t i = 0; i < tensor.GetSize(); i += width) {
        values.push_back(dtype == ge::DT_INT32 ? Read<int32_t>(tensor.GetData() + i) :
                                                 Read<int64_t>(tensor.GetData() + i));
    }
    return true;
}

// Compare with the correctly rounded reciprocal in the constant's dtype, never a tolerance.
double ReciprocalInType(int64_t count, ge::DataType dtype)
{
    const double value = 1.0 / static_cast<double>(count);
    if (dtype == ge::DT_FLOAT) {
        return static_cast<float>(value);
    }
    int exponent = 0;
    (void)std::frexp(value, &exponent);
    const int step = dtype == ge::DT_FLOAT16 ? std::max(exponent - 11, -24) : std::max(exponent - 8, -133);
    const double scaled = std::ldexp(value, -step);
    double rounded = std::floor(scaled);
    const double fraction = scaled - rounded;
    if (fraction > 0.5 || (fraction == 0.5 && std::fmod(rounded, 2.0) != 0.0)) {
        rounded += 1.0;
    }
    return std::ldexp(rounded, step);
}

bool SameDesc(const TensorDesc& a, const TensorDesc& b)
{
    return a.GetShape().GetDims() == b.GetShape().GetDims() && a.GetDataType() == b.GetDataType() &&
           a.GetFormat() == b.GetFormat();
}

bool Broadcast(const Dims& a, const Dims& b, const Dims& output)
{
    const size_t rank = std::max(a.size(), b.size());
    if (output.size() != rank) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        const auto x = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
        const auto y = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
        if (x != y && x != 1 && y != 1) {
            return false;
        }
        if (output[i] != (x == 1 ? y : x)) {
            return false;
        }
    }
    return true;
}

bool CheckCast(const GNode& node, ge::DataType& from, ge::DataType& to)
{
    TensorDesc input;
    TensorDesc output;
    int64_t destination = -1;
    bool truncate = false;
    (void)node.GetAttr("truncate", truncate);
    if (node.GetInputsSize() != 1 || node.GetInputDesc(0, input) != ge::GRAPH_SUCCESS ||
        node.GetOutputDesc(0, output) != ge::GRAPH_SUCCESS || truncate ||
        node.GetAttr("dst_type", destination) != ge::GRAPH_SUCCESS || destination != output.GetDataType() ||
        input.GetShape().GetDims() != output.GetShape().GetDims()) {
        return false;
    }
    from = input.GetDataType();
    to = output.GetDataType();
    return Floating(from) && Floating(to);
}

Dims WithoutOnes(Dims dims)
{
    dims.erase(std::remove(dims.begin(), dims.end(), 1), dims.end());
    return dims;
}

bool CheckAdapter(const GNode& node)
{
    TensorDesc input;
    TensorDesc output;
    if (node.GetInputDesc(0, input) != ge::GRAPH_SUCCESS || node.GetOutputDesc(0, output) != ge::GRAPH_SUCCESS) {
        return false;
    }
    auto in = input.GetShape().GetDims();
    const auto out = output.GetShape().GetDims();
    Dims axes;
    if (Type(node) == "Reshape") {
        int64_t axis = 0;
        int64_t numAxes = -1;
        (void)node.GetAttr("axis", axis);
        (void)node.GetAttr("num_axes", numAxes);
        return axis == 0 && numAxes == -1 && ReadInts(node, 1, axes) && axes == out &&
               std::all_of(out.begin(), out.end(), [](int64_t d) { return d > 0; }) &&
               WithoutOnes(in) == WithoutOnes(out);
    }
    if (Type(node) == "Unsqueeze") {
        if (node.GetAttr("axes", axes) != ge::GRAPH_SUCCESS) {
            return false;
        }
    } else if (!ReadInts(node, 1, axes)) {
        return false;
    }
    if (axes.empty() || (Type(node) == "ExpandDims" && axes.size() != 1) || in.size() + axes.size() != out.size()) {
        return false;
    }
    for (auto& axis : axes) {
        axis += axis < 0 ? static_cast<int64_t>(out.size()) : 0;
        if (axis < 0 || axis >= static_cast<int64_t>(out.size())) {
            return false;
        }
    }
    std::sort(axes.begin(), axes.end());
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) {
        return false;
    }
    for (const auto axis : axes) {
        in.insert(in.begin() + axis, 1);
    }
    return in == out;
}

struct Match {
    NodeIo x;
    NodeIo gamma;
    GNode output;
    GNode affine;
    GNode norm;
    GNode reduce;
    GNode square;
    NodeIo factor;
    std::map<std::string, GNode> nodes;
    TensorDesc xDesc;
    TensorDesc gammaDesc;
    TensorDesc yDesc;
    Dims normShape;
    Dims rstdShape;
    ge::DataType compute = ge::DT_UNDEFINED;
    ge::DataType targetX = ge::DT_UNDEFINED;
    float epsilon = 0;
    Scalar scale;
    bool sum = false;
    bool scaleDiv = false;
    bool beforeGammaCast = false;
    bool finalCast = false;
    bool outputCast = false;

    void Add(const GNode& node) { nodes.emplace(Name(node), node); }
};

bool StripAdapters(NodeIo& tensor, Match& match)
{
    for (size_t i = 0; Adapter(Type(tensor.node)); ++i) {
        if (i >= kMaxRank || tensor.index != 0 || !CheckAdapter(tensor.node)) {
            return Reject(tensor.node, "invalid keepdims restoration or too many adapters");
        }
        match.Add(tensor.node);
        tensor = Source(tensor.node, 0);
    }
    return tensor.index == 0;
}

bool ParseMean(NodeIo tensor, Match& match)
{
    if (!StripAdapters(tensor, match)) {
        return false;
    }
    auto type = Type(tensor.node);
    if (type == "Mul" || Div(type)) {
        match.sum = true;
        match.scaleDiv = Div(type);
        int scalarPort = 1;
        if (!ReadScalar(tensor.node, scalarPort, match.scale)) {
            scalarPort = 0;
            if (match.scaleDiv || !ReadScalar(tensor.node, scalarPort, match.scale)) {
                return Reject(tensor.node, "mean scale must be constant and division must use it as the divisor");
            }
        }
        match.Add(tensor.node);
        tensor = Source(tensor.node, 1 - scalarPort);
        if (!StripAdapters(tensor, match)) {
            return false;
        }
        type = Type(tensor.node);
    }
    if ((!match.sum && type != "ReduceMean" && type != "ReduceMeanD") ||
        (match.sum && type != "ReduceSum" && type != "ReduceSumD")) {
        return false;
    }
    match.reduce = tensor.node;
    match.Add(tensor.node);
    return true;
}

bool ParseEpsilon(NodeIo tensor, Match& match)
{
    if (!StripAdapters(tensor, match)) {
        return false;
    }
    const auto type = Type(tensor.node);
    Scalar epsilon;
    int meanPort = 0;
    if (type == "Adds") {
        float value = 0;
        if (tensor.node.GetAttr("value", value) != ge::GRAPH_SUCCESS) {
            return Reject(tensor.node, "cannot read scalar epsilon attribute");
        }
        epsilon.value = value;
    } else if (type == "Add" || type == "AddV2") {
        if (!ReadScalar(tensor.node, 1, epsilon)) {
            meanPort = 1;
            if (!ReadScalar(tensor.node, 0, epsilon)) {
                return Reject(tensor.node, "epsilon must be a finite scalar constant");
            }
        }
    } else {
        return false;
    }
    match.epsilon = static_cast<float>(epsilon.value);
    if (!std::isfinite(match.epsilon) || match.epsilon < 0 || static_cast<double>(match.epsilon) != epsilon.value) {
        return Reject(tensor.node, "epsilon must be nonnegative and exactly representable in FP32");
    }
    match.Add(tensor.node);
    return ParseMean(Source(tensor.node, meanPort), match);
}

bool ParseFactor(NodeIo tensor, bool rms, Match& match)
{
    match.factor = tensor;
    if (!StripAdapters(tensor, match)) {
        return false;
    }
    auto type = Type(tensor.node);
    if (!rms && (type == "Reciprocal" || Div(type))) {
        const int port = type == "Reciprocal" ? 0 : 1;
        if (port == 1 && !Exact(tensor.node, 0, 1.0)) {
            return Reject(tensor.node, "reciprocal numerator must be exactly one");
        }
        match.Add(tensor.node);
        tensor = Source(tensor.node, port);
        if (!StripAdapters(tensor, match) || Type(tensor.node) != "Sqrt") {
            return false;
        }
    } else if (type == "Pow") {
        if (!Exact(tensor.node, 1, rms ? 0.5 : -0.5)) {
            return Reject(tensor.node, "root exponent must be exactly 0.5 or -0.5 for the selected form");
        }
    } else if (type != (rms ? "Sqrt" : "Rsqrt")) {
        return false;
    }
    match.Add(tensor.node);
    return ParseEpsilon(Source(tensor.node, 0), match);
}

bool BaseX(NodeIo& tensor, Match& match)
{
    if (Type(tensor.node) == "Cast") {
        ge::DataType from;
        ge::DataType to;
        if (tensor.index != 0 || !CheckCast(tensor.node, from, to) || to != ge::DT_FLOAT) {
            return false;
        }
        match.Add(tensor.node);
        tensor = Source(tensor.node, 0);
    }
    return tensor.index >= 0;
}

bool ParseSquare(NodeIo normX, Match& match)
{
    const auto square = Source(match.reduce, 0);
    match.square = square.node;
    const auto type = Type(square.node);
    NodeIo squareX = Source(square.node, 0);
    if (square.index != 0 || (type != "Square" && type != "Mul" && type != "Pow") ||
        (type == "Mul" && !Same(squareX, Source(square.node, 1))) || (type == "Pow" && !Exact(square.node, 1, 2.0))) {
        return Reject(square.node, "square must use the same tensor twice or an exact exponent of two");
    }
    match.Add(square.node);
    if (!BaseX(normX, match) || !BaseX(squareX, match) || !Same(normX, squareX)) {
        return Reject(square.node, "square and normalization inputs must have the same source and output port");
    }
    match.x = normX;
    return Desc(match.x, match.xDesc) && Desc(match.gamma, match.gammaDesc) &&
           match.output.GetOutputDesc(0, match.yDesc) == ge::GRAPH_SUCCESS;
}

bool CheckAxes(Match& match)
{
    const auto x = match.xDesc.GetShape().GetDims();
    Dims axes;
    const auto type = Type(match.reduce);
    if (x.empty() || x.size() > kMaxRank ||
        (type.back() == 'D' ? match.reduce.GetAttr("axes", axes) != ge::GRAPH_SUCCESS :
                              !ReadInts(match.reduce, 1, axes)) ||
        axes.empty()) {
        return Reject(match.reduce, "input rank or nonempty constant reduction axes are unavailable");
    }
    for (auto& axis : axes) {
        axis += axis < 0 ? static_cast<int64_t>(x.size()) : 0;
        if (axis < 0 || axis >= static_cast<int64_t>(x.size())) {
            return Reject(match.reduce, "reduction axis is outside the input rank");
        }
    }
    std::sort(axes.begin(), axes.end());
    if (axes.size() > x.size()) {
        return Reject(match.reduce, "too many reduction axes");
    }
    const size_t begin = x.size() - axes.size();
    int64_t count = 1;
    for (size_t i = 0; i < axes.size(); ++i) {
        const auto dim = x[begin + i];
        if (axes[i] != static_cast<int64_t>(begin + i) || dim <= 0 || count > kMaxExactInteger / dim) {
            return Reject(match.reduce, "axes must be unique contiguous tail axes with a static representable size");
        }
        count *= dim;
    }
    if (std::any_of(x.begin(), x.end(), [](int64_t d) { return d == 0 || d < -1; })) {
        return Reject(match.reduce, "input has an empty or invalid dimension");
    }
    if (match.sum && (std::any_of(x.begin(), x.end(), [](int64_t d) { return d < 0; }) ||
                      match.scale.value !=
                          (match.scaleDiv ? static_cast<double>(count) : ReciprocalInType(count, match.scale.dtype)) ||
                      match.scale.value <= 0)) {
        return Reject(match.reduce, "ReduceSum requires static input shape and an exact normalization denominator");
    }
    match.normShape = Dims(x.begin() + begin, x.end());
    match.rstdShape = x;
    std::fill(match.rstdShape.begin() + begin, match.rstdShape.end(), 1);
    bool keep = false;
    (void)match.reduce.GetAttr("keep_dims", keep);
    TensorDesc reduced;
    TensorDesc factor;
    TensorDesc square;
    if (match.reduce.GetOutputDesc(0, reduced) != ge::GRAPH_SUCCESS || !Desc(match.factor, factor) ||
        match.square.GetOutputDesc(0, square) != ge::GRAPH_SUCCESS || square.GetShape().GetDims() != x ||
        reduced.GetShape().GetDims() != (keep ? match.rstdShape : Dims(x.begin(), x.begin() + begin))) {
        return Reject(match.reduce, "square or reduction output shape does not match the normalized axes");
    }
    // Right-aligned broadcasting must preserve the identity of every non-reduced axis.
    auto factorShape = factor.GetShape().GetDims();
    if (factorShape.size() > x.size()) {
        return Reject(match.factor.node, "normalization factor rank exceeds the input rank");
    }
    factorShape.insert(factorShape.begin(), x.size() - factorShape.size(), 1);
    if (factorShape != match.rstdShape) {
        return Reject(match.factor.node, "factor broadcasting does not preserve the non-reduced axes");
    }
    const auto gamma = match.gammaDesc.GetShape().GetDims();
    if (gamma.empty() || gamma.size() > x.size() ||
        !std::all_of(gamma.begin(), gamma.end(), [](int64_t d) { return d > 0; })) {
        return Reject(match.gamma.node, "gamma requires a nonempty static shape within the input rank");
    }
    Dims expected(x.size(), 1);
    std::copy(match.normShape.begin(), match.normShape.end(), expected.begin() + begin);
    auto paddedGamma = gamma;
    paddedGamma.insert(paddedGamma.begin(), x.size() - gamma.size(), 1);
    if (paddedGamma != expected || match.yDesc.GetShape().GetDims() != x) {
        return Reject(match.output, "gamma must cover only normalized axes and output shape must equal input shape");
    }
    return true;
}

bool CheckPrecision(Match& match, bool allowLow)
{
    TensorDesc normDesc;
    TensorDesc affineDesc;
    if (match.norm.GetOutputDesc(0, normDesc) != ge::GRAPH_SUCCESS ||
        match.affine.GetOutputDesc(0, affineDesc) != ge::GRAPH_SUCCESS ||
        normDesc.GetShape().GetDims() != match.xDesc.GetShape().GetDims() ||
        affineDesc.GetShape().GetDims() != match.xDesc.GetShape().GetDims()) {
        return false;
    }
    match.compute = normDesc.GetDataType();
    const auto x = match.xDesc.GetDataType();
    const auto gamma = match.gammaDesc.GetDataType();
    const auto y = match.yDesc.GetDataType();
    match.targetX = x;
    if (!Floating(x) || !Floating(gamma) || !Floating(y)) {
        return false;
    }
    if (Low(match.compute)) {
        return allowLow && match.compute == x && gamma == x && y == x && !match.beforeGammaCast && !match.finalCast;
    }
    if (match.compute != ge::DT_FLOAT) {
        return false;
    }
    if (match.beforeGammaCast) {
        // T2: cast(normalized_fp32) * gamma in the original input dtype.
        return Low(x) && gamma == x && y == x && !match.finalCast;
    }
    if (gamma != ge::DT_FLOAT) {
        return false;
    }
    if (y == ge::DT_FLOAT) {
        match.targetX = ge::DT_FLOAT; // Preserve FP32 output, including T4 without a downcast.
        return !match.finalCast;
    }
    if (!match.finalCast || (Low(x) && x != y)) {
        return false;
    }
    match.outputCast = x == ge::DT_FLOAT;
    return true;
}

bool CheckNodes(const Match& match)
{
    for (const auto& entry : match.nodes) {
        const auto& node = entry.second;
        const auto type = Type(node);
        TensorDesc output;
        if (entry.first.empty() || node.GetOutputsSize() != 1 || node.GetOutputDesc(0, output) != ge::GRAPH_SUCCESS ||
            output.GetFormat() != ge::FORMAT_ND || output.GetShape().GetDims().size() > kMaxRank ||
            !node.GetInControlNodes().empty() || !node.GetOutControlNodes().empty()) {
            return Reject(node, "invalid output descriptor or intermediate control dependency");
        }
        const bool cast = type == "Cast";
        const auto dtype = entry.first == Name(match.affine) ? match.gammaDesc.GetDataType() : match.compute;
        if (!cast && output.GetDataType() != dtype) {
            return false;
        }
        const size_t dataInputs = (Reduce(type) || Adapter(type)) ? 1 : node.GetInputsSize();
        std::vector<Dims> shapes;
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            TensorDesc input;
            TensorDesc producer;
            if (node.GetInputDesc(static_cast<int32_t>(i), input) != ge::GRAPH_SUCCESS ||
                !Desc(Source(node, static_cast<int32_t>(i)), producer) || !SameDesc(input, producer) ||
                input.GetFormat() != ge::FORMAT_ND) {
                return Reject(node, "input descriptor differs from its producer or uses an unsupported format");
            }
            if (i < dataInputs) {
                if (!cast && input.GetDataType() != dtype) {
                    return false;
                }
                shapes.push_back(input.GetShape().GetDims());
            }
        }
        if (!Reduce(type) && !Adapter(type)) {
            const auto out = output.GetShape().GetDims();
            if (shapes.empty() || (shapes.size() == 1 && shapes[0] != out) ||
                (shapes.size() == 2 && !Broadcast(shapes[0], shapes[1], out)) || shapes.size() > 2) {
                return false;
            }
        }
        if (entry.first != Name(match.output)) {
            for (const auto& peer : node.GetOutDataNodesAndPortIndexs(0)) {
                if (peer.first == nullptr || match.nodes.count(Name(*peer.first)) == 0) {
                    return Reject(node, "intermediate output has an external consumer");
                }
            }
        }
    }
    return match.nodes.count(Name(match.x.node)) == 0 && match.nodes.count(Name(match.gamma.node)) == 0 &&
           match.xDesc.GetFormat() == ge::FORMAT_ND && match.gammaDesc.GetFormat() == ge::FORMAT_ND;
}

bool Parse(const GNode& output, int gammaPort, int factorPort, bool allowLow, Match& match)
{
    match.output = output;
    match.affine = output;
    match.Add(output);
    if (Type(output) == "Cast") {
        ge::DataType from;
        ge::DataType to;
        if (!CheckCast(output, from, to) || from != ge::DT_FLOAT || !Low(to)) {
            return Reject(output, "final Cast is not a supported FP32 to FP16/BF16 conversion");
        }
        match.finalCast = true;
        const auto affine = Source(output, 0);
        if (affine.index != 0) {
            return false;
        }
        match.affine = affine.node;
        match.Add(match.affine);
    }
    if (Type(match.affine) != "Mul") {
        return false;
    }
    for (const auto& peer : output.GetOutDataNodesAndPortIndexs(0)) {
        if (peer.first == nullptr) {
            return false;
        }
        const auto type = Type(*peer.first);
        if (type == "Add" || type == "AddV2" || type == "Adds" || (Type(output) == "Mul" && type == "Cast")) {
            return Reject(output, "beta is unsupported and a trailing Cast must be matched as a complete candidate");
        }
    }
    match.gamma = Source(match.affine, gammaPort);
    auto norm = Source(match.affine, 1 - gammaPort);
    if (Type(norm.node) == "Cast") {
        ge::DataType from;
        ge::DataType to;
        if (norm.index != 0 || !CheckCast(norm.node, from, to) || from != ge::DT_FLOAT || !Low(to)) {
            return Reject(norm.node, "Cast before gamma does not match the supported mixed precision path");
        }
        match.beforeGammaCast = true;
        match.Add(norm.node);
        norm = Source(norm.node, 0);
    }
    const auto type = Type(norm.node);
    if (norm.index != 0 || (type != "Mul" && !Div(type)) || (Div(type) && factorPort != 1)) {
        return false;
    }
    match.norm = norm.node;
    match.Add(norm.node);
    if (!ParseFactor(Source(norm.node, factorPort), Div(type), match) ||
        !ParseSquare(Source(norm.node, 1 - factorPort), match) || !CheckAxes(match)) {
        return false;
    }
    if (!CheckPrecision(match, allowLow)) {
        OPS_LOG_D(kPassName,
                  "guard_rejected : node=%s, unsupported precision/Cast mapping, x=%d, gamma=%d, "
                  "y=%d, compute=%d, allow_low=%d.",
                  Name(output).c_str(), static_cast<int>(match.xDesc.GetDataType()),
                  static_cast<int>(match.gammaDesc.GetDataType()), static_cast<int>(match.yDesc.GetDataType()),
                  static_cast<int>(match.compute), static_cast<int>(allowLow));
        return false;
    }
    if (!CheckNodes(match)) {
        return Reject(output, "matched nodes have inconsistent dtype, broadcasting or external dependencies");
    }
    return true;
}

struct Boundary {
    std::vector<NodeIo> sources;
    std::vector<ge::fusion::SubgraphInput> inputs;
    size_t x = std::numeric_limits<size_t>::max();
    size_t gamma = std::numeric_limits<size_t>::max();
};

ge::Status MakeBoundary(const Match& match, Boundary& boundary)
{
    for (const auto& entry : match.nodes) {
        const auto& node = entry.second;
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            const auto source = Source(node, static_cast<int32_t>(i));
            if (match.nodes.count(Name(source.node)) != 0) {
                continue;
            }
            size_t slot = 0;
            while (slot < boundary.sources.size() && !Same(source, boundary.sources[slot])) {
                ++slot;
            }
            if (slot == boundary.sources.size()) {
                boundary.sources.push_back(source);
                boundary.inputs.emplace_back();
            }
            const auto status = boundary.inputs[slot].AddInput({node, static_cast<int64_t>(i)});
            if (status != ge::SUCCESS) {
                OPS_LOG_E(kPassName, "Cannot add boundary input: node=%s, port=%zu, slot=%zu, status=%u.",
                          Name(node).c_str(), i, slot, static_cast<unsigned int>(status));
                return status;
            }
            if (Same(source, match.x)) {
                boundary.x = slot;
            }
            if (Same(source, match.gamma)) {
                boundary.gamma = slot;
            }
        }
    }
    if (boundary.x >= boundary.sources.size() || boundary.gamma >= boundary.sources.size()) {
        OPS_LOG_E(kPassName, "Cannot locate x or gamma in boundary: output=%s.", Name(match.output).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::SUCCESS;
}

bool SetDesc(const EsTensorHolder& tensor, const TensorDesc& desc)
{
    return tensor.GetProducer() != nullptr &&
           tensor.GetProducer()->UpdateOutputDesc(tensor.GetProducerOutIndex(), desc) == ge::GRAPH_SUCCESS;
}

std::unique_ptr<ge::Graph> Replacement(const Match& match, const Boundary& boundary, GNode& target)
{
    ge::es::EsGraphBuilder builder("RmsNormFusion");
    std::vector<EsTensorHolder> inputs;
    std::vector<ge::Shape> shapes;
    for (size_t i = 0; i < boundary.sources.size(); ++i) {
        TensorDesc desc;
        if (!Desc(boundary.sources[i], desc)) {
            OPS_LOG_E(kPassName, "Cannot read replacement input descriptor: slot=%zu.", i);
            return nullptr;
        }
        const std::string name = "rms_input_" + std::to_string(i);
        const auto data = builder.CreateInput(static_cast<int64_t>(i), name.c_str(), desc.GetDataType(),
                                              desc.GetFormat(), desc.GetShape().GetDims());
        if (!SetDesc(data, desc) || data.GetProducer()->UpdateInputDesc(0, desc) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName, "Cannot initialize replacement Data descriptor: slot=%zu.", i);
            return nullptr;
        }
        inputs.push_back(data);
        shapes.push_back(desc.GetShape());
    }
    auto x = inputs[boundary.x];
    auto gamma = inputs[boundary.gamma];
    if (match.xDesc.GetDataType() != match.targetX) {
        x = ge::es::Cast(x, match.targetX);
        auto desc = match.xDesc;
        desc.SetDataType(match.targetX);
        if (!SetDesc(x, desc)) {
            OPS_LOG_E(kPassName, "Cannot initialize input Cast descriptor.");
            return nullptr;
        }
    }
    if (match.gammaDesc.GetShape().GetDims() != match.normShape) {
        gamma = ge::es::Reshape(gamma, builder.CreateVector(match.normShape));
        auto desc = match.gammaDesc;
        desc.SetShape(ge::Shape(match.normShape));
        desc.SetOriginShape(ge::Shape(match.normShape));
        if (!SetDesc(gamma, desc)) {
            OPS_LOG_E(kPassName, "Cannot initialize gamma Reshape descriptor.");
            return nullptr;
        }
    }
    auto rms = ge::es::RmsNorm(x, gamma, match.epsilon);
    if (rms.y.GetProducer() == nullptr) {
        OPS_LOG_E(kPassName, "Cannot create replacement RmsNorm.");
        return nullptr;
    }
    target = *rms.y.GetProducer();
    auto yDesc = match.yDesc;
    yDesc.SetDataType(match.targetX);
    if (!SetDesc(rms.y, yDesc) ||
        !SetDesc(rms.rstd, TensorDesc(ge::Shape(match.rstdShape), ge::FORMAT_ND, ge::DT_FLOAT))) {
        OPS_LOG_E(kPassName, "Cannot initialize RmsNorm output descriptors.");
        return nullptr;
    }
    auto y = match.outputCast ? ge::es::Cast(rms.y, match.yDesc.GetDataType()) : rms.y;
    if (!SetDesc(y, match.yDesc)) {
        OPS_LOG_E(kPassName, "Cannot initialize replacement output descriptor.");
        return nullptr;
    }
    // Constants/shape operands may be shared outside this fusion. Keep them at the boundary.
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i != boundary.x && i != boundary.gamma && y.AddControlEdge({inputs[i]}) != ge::SUCCESS) {
            OPS_LOG_E(kPassName, "Cannot preserve replacement boundary dependency: slot=%zu.", i);
            return nullptr;
        }
    }
    const auto output = *y.GetProducer();
    const auto outputIndex = y.GetProducerOutIndex();
    auto graph = builder.BuildAndReset({y});
    if (graph == nullptr) {
        OPS_LOG_E(kPassName, "Cannot build replacement graph.");
        return nullptr;
    }
    const auto status = ge::GeUtils::InferShape(*graph, shapes);
    if (status != ge::SUCCESS) {
        OPS_LOG_D(kPassName, "guard_rejected : replacement InferShape failed, output=%s, status=%u.",
                  Name(match.output).c_str(), static_cast<unsigned int>(status));
        return nullptr;
    }
    TensorDesc actual;
    if (output.GetOutputDesc(outputIndex, actual) != ge::GRAPH_SUCCESS || !SameDesc(actual, match.yDesc)) {
        OPS_LOG_D(kPassName, "guard_rejected : replacement output contract differs, output=%s.",
                  Name(match.output).c_str());
        return nullptr;
    }
    return graph;
}
} // namespace

bool RmsNormFusionPass::CheckTarget(const GNode& node) const
{
    bool supported = false;
    ge::AscendString reason;
    const auto status = ge::GeUtils::CheckNodeSupportOnAicore(node, supported, reason);
    if (status != ge::SUCCESS || !supported) {
        OPS_LOG_D(kPassName, "guard_rejected : target checker, status=%u, supported=%d, reason=%s.",
                  static_cast<unsigned int>(status), static_cast<int>(supported),
                  reason.GetString() != nullptr ? reason.GetString() : "unavailable");
        return false;
    }
    return true;
}

ge::Status RmsNormFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (graph == nullptr) {
        OPS_LOG_E(kPassName, "Cannot run fusion on a null graph.");
        context.SetErrorMessage("RmsNorm fusion received a null graph");
        return ge::GRAPH_FAILED;
    }
    bool changed = false;
    bool again = true;
    while (again) {
        again = false;
        // Cast roots first: T3 must not be prematurely reduced to an FP32 sub-fusion.
        auto nodes = graph->GetDirectNode();
        std::stable_sort(nodes.begin(), nodes.end(),
                         [](const GNode& a, const GNode& b) { return Type(a) == "Cast" && Type(b) != "Cast"; });
        for (const auto& node : nodes) {
            if (Type(node) != "Mul" && Type(node) != "Cast") {
                continue;
            }
            bool fused = false;
            for (int order = 0; order < 4 && !fused; ++order) {
                Match match;
                if (!Parse(node, order / 2, order % 2, AllowLowPrecision(), match)) {
                    continue;
                }
                OPS_LOG_D(kPassName, "guard_accepted : output=%s, nodes=%zu, gamma_port=%d, factor_port=%d.",
                          Name(match.output).c_str(), match.nodes.size(), order / 2, order % 2);
                Boundary boundary;
                const auto boundaryStatus = MakeBoundary(match, boundary);
                if (boundaryStatus != ge::SUCCESS) {
                    context.SetErrorMessage("RmsNorm boundary construction failed");
                    return boundaryStatus;
                }
                GNode target;
                auto replacement = Replacement(match, boundary, target);
                if (replacement == nullptr || !CheckTarget(target)) {
                    continue;
                }
                const auto outputName = Name(match.output);
                const ge::fusion::SubgraphBoundary subgraph(boundary.inputs,
                                                            {ge::fusion::SubgraphOutput({match.output, 0})});
                const auto status = ge::fusion::SubgraphRewriter::Replace(subgraph, std::move(*replacement), context);
                if (status != ge::SUCCESS && status != ge::GRAPH_NOT_CHANGED) {
                    OPS_LOG_E(kPassName, "Cannot replace subgraph: output=%s, status=%u.", outputName.c_str(),
                              static_cast<unsigned int>(status));
                    context.SetErrorMessage("RmsNorm subgraph replacement failed");
                    return status;
                }
                fused = status == ge::SUCCESS;
                OPS_LOG_D(kPassName, "replacement_%s : output=%s.", fused ? "done" : "unchanged", outputName.c_str());
            }
            if (fused) {
                changed = true;
                again = true;
                break; // Refresh handles after each rewrite.
            }
        }
    }
    return changed ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}

REG_FUSION_PASS(RmsNormFusionPass).Stage(ge::CustomPassStage::kAfterInferShape);
REG_FUSION_PASS(RmsNormLowPrecisionFusionPass)
    .Stage(ge::CustomPassStage::kAfterInferShape)
    .DefaultSwitch(ge::PassSwitch::kOff);
} // namespace ops
