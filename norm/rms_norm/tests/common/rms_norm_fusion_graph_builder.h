/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef RMS_NORM_FUSION_GRAPH_BUILDER_H_
#define RMS_NORM_FUSION_GRAPH_BUILDER_H_
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "es_math_ops.h"
#include "es_nn_ops.h"
namespace rms_norm_test {
using Dims = std::vector<int64_t>;
using Tensor = ge::es::EsTensorHolder;

struct Case {
    std::string name = "canonical";
    int square = 0;
    int mean = 0;
    int epsilon = 0;
    int root = 0;
    int restore = 0;
    int casts = 0;
    int swaps = 0;
    int tail = 1;
    int repeat = 0;
    int gammaMode = 1;
    int gammaSource = 0;
    int restoreDepth = 1;
    int outputCasts = 0;
    bool realDiv = false;
    bool axesInt32 = false;
    bool reverseMean = false;
    bool reverseNormalize = false;
    bool typedConstants = false;
    bool device = false;
    bool wrongRestore = false;
    std::string coverage;
    bool restoreAtRoot = false;
    bool splitRestore = false;
    bool inferSource = false;
    bool keep = true;
    bool noopWithEmptyAxes = true;
    bool side = false;
    bool beta = false;
    bool betaAdds = false;
    bool residual = false;
    bool residualSwap = false;
    bool residualAddV2 = false;
    bool residualAlsoBeta = false;
    bool differentX = false;
    bool wrongOutput = false;
    bool control = false;
    // 1/2: external incoming/outgoing root-Cast controls; 3: duplicate data dependency.
    // 4/5: nonredundant gamma -> square / square -> gamma controls.
    int rootControl = 0;
    bool rootStream = false;
    bool sharedConstant = false;
    bool sharedCast = false;
    bool downcastScale = false;
    bool wrongNormalizedType = false;
    bool valid = true;
    bool dynamicEpsilon = false;
    // 0: absent; 1: true; 2: false; 3: wrong attribute type.
    int lowPrecision = 0;
    float eps = 1e-5F;
    float exponent = 2.0F;
    float rootExponent = -0.5F;
    float divisor = 64.0F;
    float rootNumerator = 1.0F;
    Dims dims{2, 64};
    Dims gamma{64};
    Dims axes{-1};
    Dims epsilonShape{};
    Dims runtimeDims{};
    Dims runtimeGamma{};
    Dims outputDims{};
    Dims residualShape{};
    ge::DataType dtype = ge::DT_FLOAT;
    // Independent JD boundaries; undefined preserves the legacy fixture layout.
    ge::DataType gammaDtype = ge::DT_UNDEFINED;
    ge::DataType normalizedCastType = ge::DT_UNDEFINED;
};

inline ge::DataType GammaDtype(const Case& c)
{
    return c.gammaDtype != ge::DT_UNDEFINED ? c.gammaDtype : (c.casts == 3 ? ge::DT_FLOAT : c.dtype);
}

inline ge::DataType NormalizedCastDtype(const Case& c)
{
    return c.wrongNormalizedType                    ? ge::DT_BF16 :
           c.normalizedCastType != ge::DT_UNDEFINED ? c.normalizedCastType :
                                                      c.dtype;
}

inline ge::DataType GammaMulDtype(const Case& c)
{
    if (c.gammaMode != 1) {
        return c.casts == 3 ? ge::DT_FLOAT : c.dtype;
    }
    const auto normalized = (c.casts == 1 || c.casts == 2) && !c.downcastScale ? NormalizedCastDtype(c) :
                            c.downcastScale || c.casts == 0                    ? c.dtype :
                                                                                 ge::DT_FLOAT;
    return normalized == GammaDtype(c) ? normalized : ge::DT_FLOAT;
}

inline ge::DataType OutputDtype(const Case& c)
{
    if (c.outputCasts != 0) {
        return c.outputCasts % 2 == 1 ? ge::DT_FLOAT : c.dtype;
    }
    return c.casts == 3 ? c.dtype : GammaMulDtype(c);
}

// Test constants use the same storage dtype as the arithmetic graph. Explicit
// IEEE conversion keeps T1 fixtures valid without an implicit promotion to FP32.
inline uint16_t Encode16(float value, ge::DataType dtype)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if (dtype == ge::DT_BF16) {
        return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const int exponent = static_cast<int>((bits >> 23) & 255U) - 127;
    if (exponent > 15)
        return sign | 0x7c00U | ((bits & 0x7fffffU) != 0 && exponent == 128 ? 0x0200U : 0U);
    if (exponent < -25)
        return sign;
    const double magnitude = std::abs(static_cast<double>(value));
    const int step = std::max(exponent - 10, -24);
    const auto rounded = static_cast<uint32_t>(std::nearbyint(std::ldexp(magnitude, -step)));
    if (exponent < -14)
        return sign | static_cast<uint16_t>(rounded);
    return sign | static_cast<uint16_t>(((exponent + 14) << 10) + rounded);
}

inline std::string Type(const ge::GNode& node)
{
    ge::AscendString type;
    node.GetType(type);
    return type.GetString() == nullptr ? "" : type.GetString();
}

inline void Describe(const Tensor& tensor, const Dims& dims, ge::DataType dtype)
{
    auto* node = tensor.GetProducer();
    if (node == nullptr)
        throw std::runtime_error("null fixture node");
    ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, dtype);
    desc.SetOriginShape(ge::Shape(dims));
    desc.SetOriginFormat(ge::FORMAT_ND);
    if ((Type(*node) == "Data" && node->UpdateInputDesc(0, desc) != ge::GRAPH_SUCCESS) ||
        node->UpdateOutputDesc(tensor.GetProducerOutIndex(), desc) != ge::GRAPH_SUCCESS) {
        throw std::runtime_error("fixture descriptor update failed");
    }
}

inline Tensor Scalar(ge::es::EsGraphBuilder& builder, float value, ge::DataType dtype, const Dims& dims = {})
{
    auto tensor = builder.CreateConst(std::vector<float>{value}, dims);
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        const uint16_t bits = Encode16(value, dtype);
        ge::Tensor constant(ge::TensorDesc(ge::Shape(dims), ge::FORMAT_ND, dtype),
                            reinterpret_cast<const uint8_t*>(&bits), sizeof(bits));
        if (tensor.GetProducer()->SetAttr("value", constant) != ge::GRAPH_SUCCESS)
            throw std::runtime_error("constant dtype update failed");
        Describe(tensor, dims, dtype);
    }
    return tensor;
}

inline Tensor Divide(const Tensor& lhs, const Tensor& rhs, bool realDiv)
{
    return realDiv ? ge::es::RealDiv(lhs, rhs) : ge::es::Div(lhs, rhs);
}

inline Tensor Restore(ge::es::EsGraphBuilder& builder, const Tensor& input, int kind, const Dims& keep)
{
    switch (kind) {
        case 1:
            return ge::es::Reshape(input, builder.CreateVector(keep));
        case 2:
            return ge::es::Unsqueeze(input, {-1});
        case 3:
            return ge::es::ExpandDims(input, builder.CreateScalar(int64_t{-1}));
        case 4:
            return ge::es::UnsqueezeV2(input, {-1});
        default:
            return input;
    }
}

inline ge::GraphPtr Build(const Case& c)
{
    ge::es::EsGraphBuilder builder(c.name.c_str());
    auto x = builder.CreateInput(0, "x", c.dtype, ge::FORMAT_ND, c.dims);
    auto gamma = builder.CreateInput(1, "gamma", GammaDtype(c), ge::FORMAT_ND, c.gamma);
    Describe(x, c.dims, c.dtype);
    Describe(gamma, c.gamma, GammaDtype(c));
    auto computeX = c.casts != 0 ? ge::es::Cast(x, ge::DT_FLOAT) : x;
    const auto computeType = c.casts != 0 ? ge::DT_FLOAT : c.dtype;
    const auto constantType = c.typedConstants ? computeType : ge::DT_FLOAT;
    Describe(computeX, c.dims, computeType);
    auto squareX = c.casts == 2 ? ge::es::Cast(x, ge::DT_FLOAT) : computeX;
    Describe(squareX, c.dims, computeType);
    if (c.differentX) {
        squareX = builder.CreateInput(2, "other_x", computeType, ge::FORMAT_ND, c.dims);
    }
    auto square = c.square == 0 ? ge::es::Square(squareX) :
                  c.square == 1 ? ge::es::Mul(squareX, squareX) :
                                  ge::es::Pow(squareX, Scalar(builder, c.exponent, constantType));
    Describe(square, c.dims, computeType);
    Dims keep = c.dims;
    Dims reductionAxes = c.axes;
    if (reductionAxes.empty() && !c.noopWithEmptyAxes) {
        for (size_t i = 0; i < c.dims.size(); ++i)
            reductionAxes.push_back(static_cast<int64_t>(i));
    }
    bool legalAxes = !reductionAxes.empty();
    for (auto& axis : reductionAxes) {
        if (axis < 0)
            axis += static_cast<int64_t>(c.dims.size());
        legalAxes = legalAxes && axis >= 0 && axis < static_cast<int64_t>(c.dims.size());
    }
    if (legalAxes) {
        for (auto axis : reductionAxes)
            keep[axis] = 1;
    } else {
        for (int i = 0; i < c.tail; ++i)
            keep[keep.size() - 1 - i] = 1;
    }
    Dims reduced;
    for (size_t i = 0; i < c.dims.size(); ++i) {
        const bool isReduced = legalAxes ?
                                   std::find(reductionAxes.begin(), reductionAxes.end(), i) != reductionAxes.end() :
                                   i >= c.dims.size() - c.tail;
        if (!isReduced)
            reduced.push_back(c.dims[i]);
    }
    const bool keepdims = c.restore == 0 && c.keep;
    Dims statisticShape = keepdims ? keep : reduced;
    const auto axes = c.axesInt32 ? builder.CreateVector(std::vector<int32_t>(c.axes.begin(), c.axes.end())) :
                                    builder.CreateVector(c.axes.empty() ? Dims{-1} : c.axes);
    if (c.axes.empty()) {
        ge::Tensor empty(ge::TensorDesc(ge::Shape({0}), ge::FORMAT_ND, ge::DT_INT64));
        axes.GetProducer()->SetAttr("value", empty);
        Describe(axes, {0}, ge::DT_INT64);
    }
    Tensor mean = c.mean == 0 ? ge::es::ReduceMean(square, axes, keepdims) : ge::es::ReduceSum(square, axes, keepdims);
    bool noop = c.noopWithEmptyAxes;
    if (mean.GetProducer()->SetAttr("noop_with_empty_axes", noop) != ge::GRAPH_SUCCESS)
        return nullptr;
    Describe(mean, statisticShape, computeType);
    if (c.mean != 0) {
        auto factor = Scalar(builder, c.mean == 1 ? 1.0F / c.divisor : c.divisor, constantType);
        mean = c.mean == 1 ? ((c.swaps & 1) ? ge::es::Mul(factor, mean) : ge::es::Mul(mean, factor)) :
                             (c.reverseMean ? Divide(factor, mean, c.realDiv) : Divide(mean, factor, c.realDiv));
        Describe(mean, statisticShape, computeType);
    }
    if (c.restore != 0 && !c.restoreAtRoot) {
        const int steps = c.splitRestore ? 1 : c.restoreDepth;
        for (int i = 0; i < steps; ++i) {
            mean = Restore(builder, mean, c.restore, keep);
            // An insertion restores one axis per node; only Reshape restores all
            // axes at once. Keep descriptors faithful to the actual primitives.
            if (c.restore == 1)
                statisticShape = keep;
            else
                statisticShape.push_back(1);
            if (c.wrongRestore)
                statisticShape = {1, c.dims.front()};
            Describe(mean, statisticShape, computeType);
        }
    }
    auto epsilon = c.dynamicEpsilon ? builder.CreateInput(2, "epsilon", ge::DT_FLOAT, ge::FORMAT_ND, {}) :
                                      Scalar(builder, c.eps, constantType, c.epsilonShape);
    const auto left = (c.swaps & 2) ? epsilon : mean;
    const auto right = (c.swaps & 2) ? mean : epsilon;
    auto stable = c.epsilon == 0 ? ge::es::Add(left, right) :
                  c.epsilon == 1 ? ge::es::AddV2(left, right) :
                                   ge::es::Adds(mean, c.eps);
    // Preserve small, nonzero E3 values even when the ES builder omits float
    // attributes near the default. The input graph must match the test case.
    float requestedEpsilon = c.eps;
    if (c.epsilon == 2 && (stable.GetProducer() == nullptr ||
                           stable.GetProducer()->SetAttr("value", requestedEpsilon) != ge::GRAPH_SUCCESS)) {
        return nullptr;
    }
    Describe(stable, statisticShape, computeType);
    Tensor scale;
    switch (c.root) {
        case 0:
            scale = ge::es::Rsqrt(stable);
            break;
        case 1: {
            auto rms = ge::es::Sqrt(stable);
            Describe(rms, statisticShape, computeType);
            scale = ge::es::Reciprocal(rms);
            break;
        }
        case 2: {
            auto rms = ge::es::Sqrt(stable);
            Describe(rms, statisticShape, computeType);
            scale = Divide(Scalar(builder, c.rootNumerator, constantType), rms, c.realDiv);
            break;
        }
        case 3:
            scale = ge::es::Pow(stable, Scalar(builder, c.rootExponent, constantType));
            break;
        case 4:
            scale = ge::es::Sqrt(stable);
            break;
        default:
            scale = ge::es::Pow(stable, Scalar(builder, -c.rootExponent, constantType));
            break;
    }
    Describe(scale, statisticShape, computeType);
    if (c.restore != 0 && (c.restoreAtRoot || c.splitRestore)) {
        const int steps = c.splitRestore ? c.restoreDepth - 1 : c.restoreDepth;
        for (int i = 0; i < steps; ++i) {
            scale = Restore(builder, scale, c.restore, keep);
            if (c.restore == 1)
                statisticShape = keep;
            else
                statisticShape.push_back(1);
            if (c.wrongRestore)
                statisticShape = {1, c.dims.front()};
            Describe(scale, statisticShape, computeType);
        }
    }
    if (c.downcastScale) {
        scale = ge::es::Cast(scale, c.dtype);
        Describe(scale, statisticShape, c.dtype);
    }
    auto normalizedX = c.downcastScale ? x : computeX;
    const auto normalizedDtype = c.downcastScale ? c.dtype : computeType;
    if (c.gammaMode == 2) {
        normalizedX = ge::es::Mul(normalizedX, gamma);
        Describe(normalizedX, c.dims, normalizedDtype);
    }
    auto normalized = c.root >= 4   ? (c.reverseNormalize ? Divide(scale, normalizedX, c.realDiv) :
                                                            Divide(normalizedX, scale, c.realDiv)) :
                      (c.swaps & 4) ? ge::es::Mul(scale, normalizedX) :
                                      ge::es::Mul(normalizedX, scale);
    Describe(normalized, c.dims, normalizedDtype);
    if ((c.casts == 1 || c.casts == 2) && !c.downcastScale) {
        const auto normalizedType = NormalizedCastDtype(c);
        normalized = ge::es::Cast(normalized, normalizedType);
        Describe(normalized, c.dims, normalizedType);
    }
    const auto originalGamma = gamma;
    if (c.gammaSource != 0)
        gamma = c.gammaSource == 1 ? scale : c.gammaSource == 2 ? normalized : computeX;
    auto y = c.gammaMode == 1 ? ((c.swaps & 8) ? ge::es::Mul(gamma, normalized) : ge::es::Mul(normalized, gamma)) :
                                normalized;
    if (c.gammaMode == 3) {
        auto weightedScale = ge::es::Mul(scale, gamma);
        Describe(weightedScale, c.dims, computeType);
        y = ge::es::Mul(computeX, weightedScale);
    }
    Describe(y, c.outputDims.empty() ? c.dims : c.outputDims, GammaMulDtype(c));
    if (c.lowPrecision != 0) {
        ge::graphStatus status;
        if (c.lowPrecision == 3) {
            int64_t enabled = 1;
            status = y.GetProducer()->SetAttr("_rms_norm_fusion_low_precision", enabled);
        } else {
            bool enabled = c.lowPrecision == 1;
            status = y.GetProducer()->SetAttr("_rms_norm_fusion_low_precision", enabled);
        }
        if (status != ge::GRAPH_SUCCESS)
            throw std::runtime_error("fixture low-precision attribute update failed");
    }
    if (c.wrongOutput)
        Describe(y, {1, 64}, c.dtype);
    if (c.casts == 3) {
        y = ge::es::Cast(y, c.dtype);
        Describe(y, c.dims, c.dtype);
    }
    for (int i = 0; i < c.outputCasts; ++i) {
        const auto dtype = i % 2 == 0 ? ge::DT_FLOAT : c.dtype;
        y = ge::es::Cast(y, dtype);
        Describe(y, c.dims, dtype);
    }
    const auto normOutput = y;
    const auto outputDtype = OutputDtype(c);
    if (c.residual) {
        const auto shape = c.residualShape.empty() ? c.dims : c.residualShape;
        auto residual = builder.CreateInput(2, "residual", outputDtype, ge::FORMAT_ND, shape);
        Describe(residual, shape, outputDtype);
        const auto left = c.residualSwap ? residual : y;
        const auto right = c.residualSwap ? y : residual;
        y = c.residualAddV2 ? ge::es::AddV2(left, right) : ge::es::Add(left, right);
        Describe(y, c.dims, outputDtype);
    }
    if (c.beta) {
        y = c.betaAdds ? ge::es::Adds(y, 1.0F) : ge::es::Add(y, Scalar(builder, 1.0F, outputDtype));
        Describe(y, c.dims, outputDtype);
    }
    std::vector<Tensor> outputs{y};
    if (c.gammaSource != 0)
        outputs.push_back(originalGamma);
    if (c.residualAlsoBeta) {
        auto beta = ge::es::Add(normOutput, Scalar(builder, 1.0F, outputDtype));
        Describe(beta, c.dims, outputDtype);
        outputs.push_back(beta);
    }
    if (c.repeat != 0) {
        auto input = c.repeat == 2 ? y : x;
        auto q = ge::es::Square(input);
        Describe(q, c.dims, c.dtype);
        auto m = ge::es::ReduceMean(q, builder.CreateVector(Dims{-1}), true);
        Describe(m, keep, c.dtype);
        auto s = ge::es::Add(m, builder.CreateScalar(c.eps));
        Describe(s, keep, c.dtype);
        auto r = ge::es::Rsqrt(s);
        Describe(r, keep, c.dtype);
        auto n = ge::es::Mul(input, r);
        Describe(n, c.dims, c.dtype);
        auto y2 = ge::es::Mul(n, gamma);
        Describe(y2, c.dims, c.dtype);
        if (c.repeat == 2)
            outputs = {y2};
        else
            outputs.push_back(y2);
    }
    if (c.side)
        outputs.push_back(scale);
    if (c.sharedCast)
        outputs.push_back(computeX);
    if (c.sharedConstant)
        outputs.push_back(epsilon);
    auto squareNode = *square.GetProducer();
    auto meanNode = *mean.GetProducer();
    auto rootCastNode = *computeX.GetProducer();
    auto gammaNode = *originalGamma.GetProducer();
    if (c.rootStream) {
        ge::AscendString label("retained_root_stream");
        if (rootCastNode.SetAttr("_user_stream_label", label) != ge::GRAPH_SUCCESS)
            return nullptr;
    }
    ge::GraphPtr graph = builder.BuildAndReset(outputs);
    if (!graph)
        return nullptr;
    for (auto node : graph->GetAllNodes()) {
        for (int i = 0; i < static_cast<int>(node.GetInputsSize()); ++i) {
            auto source = node.GetInDataNodesAndPortIndexs(i);
            if (source.first) {
                ge::TensorDesc desc;
                if (source.first->GetOutputDesc(source.second, desc) != ge::GRAPH_SUCCESS ||
                    node.UpdateInputDesc(i, desc) != ge::GRAPH_SUCCESS)
                    return nullptr;
            }
        }
    }
    if (c.control && graph->AddControlEdge(squareNode, meanNode) != ge::GRAPH_SUCCESS)
        return nullptr;
    if (c.rootControl != 0) {
        auto from = c.rootControl == 1 || c.rootControl == 4 ? gammaNode :
                    c.rootControl == 5                       ? squareNode :
                                                               rootCastNode;
        auto to = c.rootControl == 1 ? rootCastNode : c.rootControl == 2 || c.rootControl == 5 ? gammaNode : squareNode;
        if (graph->AddControlEdge(from, to) != ge::GRAPH_SUCCESS)
            return nullptr;
    }
    return graph;
}

} // namespace rms_norm_test
#endif
