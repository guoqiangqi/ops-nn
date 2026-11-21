/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <dlfcn.h>

#include <gtest/gtest.h>
#include "../../../op_graph/fusion_pass/rms_norm_fusion_pass.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/ge_api.h"
#include "ge/ge_utils.h"
#include "version/ge-compiler_version.h"

// CANN 8.5 declares an inline context destructor with an incomplete Impl.
// That SDK is exercised through GE's own callback in integration tests.
#if defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= 90000000U
namespace {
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
    bool exposeRstd = false;
    bool exposedReciprocal = false;
    bool duplicateRstd = false;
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
    ge::DataType factorType = ge::DT_UNDEFINED;
    float rootNumerator = 1.0F;
    float exposedNumerator = 1.0F;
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
    // A low root Cast can feed a Pow/Mul chain that promotes to FP32.
    ge::DataType rootCastType = ge::DT_UNDEFINED;
};

ge::DataType GammaDtype(const Case& c)
{
    return c.gammaDtype != ge::DT_UNDEFINED ? c.gammaDtype : (c.casts == 3 ? ge::DT_FLOAT : c.dtype);
}

ge::DataType NormalizedCastDtype(const Case& c)
{
    return c.wrongNormalizedType                    ? ge::DT_BF16 :
           c.normalizedCastType != ge::DT_UNDEFINED ? c.normalizedCastType :
                                                      c.dtype;
}

ge::DataType GammaMulDtype(const Case& c)
{
    if (c.gammaMode != 1) {
        return c.casts == 3 ? ge::DT_FLOAT : c.dtype;
    }
    const auto normalized = (c.casts == 1 || c.casts == 2) && !c.downcastScale ? NormalizedCastDtype(c) :
                            c.downcastScale || c.casts == 0                    ? c.dtype :
                                                                                 ge::DT_FLOAT;
    return normalized == GammaDtype(c) ? normalized : ge::DT_FLOAT;
}

ge::DataType OutputDtype(const Case& c)
{
    if (c.outputCasts != 0) {
        return c.outputCasts % 2 == 1 ? ge::DT_FLOAT : c.dtype;
    }
    return c.casts == 3 ? c.dtype : GammaMulDtype(c);
}

// Test constants use the same storage dtype as the arithmetic graph. Explicit
// IEEE conversion keeps T1 fixtures valid without an implicit promotion to FP32.
uint16_t Encode16(float value, ge::DataType dtype)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if (dtype == ge::DT_BF16) {
        return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const int exponent = static_cast<int>((bits >> 23) & 255U) - 127;
    if (exponent > 15) {
        return sign | 0x7c00U | ((bits & 0x7fffffU) != 0 && exponent == 128 ? 0x0200U : 0U);
    }
    if (exponent < -25) {
        return sign;
    }
    const double magnitude = std::abs(static_cast<double>(value));
    const int step = std::max(exponent - 10, -24);
    const auto rounded = static_cast<uint32_t>(std::nearbyint(std::ldexp(magnitude, -step)));
    if (exponent < -14) {
        return sign | static_cast<uint16_t>(rounded);
    }
    return sign | static_cast<uint16_t>(((exponent + 14) << 10) + rounded);
}

std::string Type(const ge::GNode& node)
{
    ge::AscendString type;
    node.GetType(type);
    return type.GetString() == nullptr ? "" : type.GetString();
}

void Describe(const Tensor& tensor, const Dims& dims, ge::DataType dtype)
{
    auto* node = tensor.GetProducer();
    if (node == nullptr) {
        throw std::runtime_error("null fixture node");
    }
    ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, dtype);
    desc.SetOriginShape(ge::Shape(dims));
    desc.SetOriginFormat(ge::FORMAT_ND);
    if ((Type(*node) == "Data" && node->UpdateInputDesc(0, desc) != ge::GRAPH_SUCCESS) ||
        node->UpdateOutputDesc(tensor.GetProducerOutIndex(), desc) != ge::GRAPH_SUCCESS) {
        throw std::runtime_error("fixture descriptor update failed");
    }
}

Tensor Scalar(ge::es::EsGraphBuilder& builder, float value, ge::DataType dtype, const Dims& dims = {})
{
    auto tensor = builder.CreateConst(std::vector<float>{value}, dims);
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        const uint16_t bits = Encode16(value, dtype);
        ge::Tensor constant(ge::TensorDesc(ge::Shape(dims), ge::FORMAT_ND, dtype),
                            reinterpret_cast<const uint8_t*>(&bits), sizeof(bits));
        if (tensor.GetProducer()->SetAttr("value", constant) != ge::GRAPH_SUCCESS) {
            throw std::runtime_error("constant dtype update failed");
        }
        Describe(tensor, dims, dtype);
    }
    return tensor;
}

Tensor Divide(const Tensor& lhs, const Tensor& rhs, bool realDiv)
{
    return realDiv ? ge::es::RealDiv(lhs, rhs) : ge::es::Div(lhs, rhs);
}

Tensor Restore(ge::es::EsGraphBuilder& builder, const Tensor& input, int kind, const Dims& keep)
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

ge::GraphPtr Build(const Case& c)
{
    ge::es::EsGraphBuilder builder(c.name.c_str());
    auto x = builder.CreateInput(0, "x", c.dtype, ge::FORMAT_ND, c.dims);
    auto gamma = builder.CreateInput(1, "gamma", GammaDtype(c), ge::FORMAT_ND, c.gamma);
    Describe(x, c.dims, c.dtype);
    Describe(gamma, c.gamma, GammaDtype(c));
    const auto computeType = c.casts != 0 ? ge::DT_FLOAT : c.dtype;
    const auto rootType = c.rootCastType == ge::DT_UNDEFINED ? computeType : c.rootCastType;
    auto computeX = c.casts != 0 ? ge::es::Cast(x, rootType) : x;
    const auto constantType = c.typedConstants ? computeType : ge::DT_FLOAT;
    Describe(computeX, c.dims, rootType);
    auto squareX = c.casts == 2 ? ge::es::Cast(x, rootType) : computeX;
    Describe(squareX, c.dims, rootType);
    if (c.differentX) {
        squareX = builder.CreateInput(2, "other_x", rootType, ge::FORMAT_ND, c.dims);
    }
    auto square = c.square == 0 ? ge::es::Square(squareX) :
                  c.square == 1 ? ge::es::Mul(squareX, squareX) :
                                  ge::es::Pow(squareX, Scalar(builder, c.exponent, constantType));
    Describe(square, c.dims, computeType);
    Dims keep = c.dims;
    Dims reductionAxes = c.axes;
    if (reductionAxes.empty() && !c.noopWithEmptyAxes) {
        for (size_t i = 0; i < c.dims.size(); ++i) {
            reductionAxes.push_back(static_cast<int64_t>(i));
        }
    }
    bool legalAxes = !reductionAxes.empty();
    for (auto& axis : reductionAxes) {
        if (axis < 0) {
            axis += static_cast<int64_t>(c.dims.size());
        }
        legalAxes = legalAxes && axis >= 0 && axis < static_cast<int64_t>(c.dims.size());
    }
    if (legalAxes) {
        for (auto axis : reductionAxes) {
            keep[axis] = 1;
        }
    } else {
        for (int i = 0; i < c.tail; ++i) {
            keep[keep.size() - 1 - i] = 1;
        }
    }
    Dims reduced;
    for (size_t i = 0; i < c.dims.size(); ++i) {
        const bool isReduced = legalAxes ?
                                   std::find(reductionAxes.begin(), reductionAxes.end(), i) != reductionAxes.end() :
                                   i >= c.dims.size() - c.tail;
        if (!isReduced) {
            reduced.push_back(c.dims[i]);
        }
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
    if (mean.GetProducer()->SetAttr("noop_with_empty_axes", noop) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    Describe(mean, statisticShape, computeType);
    if (c.mean != 0) {
        const auto factorType = c.factorType == ge::DT_UNDEFINED ? constantType : c.factorType;
        auto factor = Scalar(builder, c.mean == 1 ? 1.0F / c.divisor : c.divisor, factorType);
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
            if (c.restore == 1) {
                statisticShape = keep;
            } else {
                statisticShape.push_back(1);
            }
            if (c.wrongRestore) {
                statisticShape = {1, c.dims.front()};
            }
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
            if (c.restore == 1) {
                statisticShape = keep;
            } else {
                statisticShape.push_back(1);
            }
            if (c.wrongRestore) {
                statisticShape = {1, c.dims.front()};
            }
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
    if (c.gammaSource != 0) {
        gamma = c.gammaSource == 1 ? scale : c.gammaSource == 2 ? normalized : computeX;
    }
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
        if (status != ge::GRAPH_SUCCESS) {
            throw std::runtime_error("fixture low-precision attribute update failed");
        }
    }
    if (c.wrongOutput) {
        Describe(y, {1, 64}, c.dtype);
    }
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
    if (c.gammaSource != 0) {
        outputs.push_back(originalGamma);
    }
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
        if (c.repeat == 2) {
            outputs = {y2};
        } else {
            outputs.push_back(y2);
        }
    }
    if (c.side) {
        // Shared statistics used by another operation remain outside the scope.
        auto side = ge::es::Add(scale, Scalar(builder, 0.0F, computeType));
        Describe(side, statisticShape, computeType);
        outputs.push_back(side);
    }
    if (c.exposeRstd) {
        auto rstd = scale;
        if (c.root >= 4) {
            rstd = c.exposedReciprocal ? ge::es::Reciprocal(scale) :
                                         Divide(Scalar(builder, c.exposedNumerator, computeType), scale, c.realDiv);
        }
        Describe(rstd, statisticShape, computeType);
        outputs.push_back(rstd);
        if (c.duplicateRstd) {
            outputs.push_back(rstd);
        }
    }
    if (c.sharedCast) {
        outputs.push_back(computeX);
    }
    if (c.sharedConstant) {
        outputs.push_back(epsilon);
    }
    auto squareNode = *square.GetProducer();
    auto meanNode = *mean.GetProducer();
    auto rootCastNode = *computeX.GetProducer();
    auto gammaNode = *originalGamma.GetProducer();
    if (c.rootStream) {
        ge::AscendString label("retained_root_stream");
        if (rootCastNode.SetAttr("_user_stream_label", label) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
    }
    ge::GraphPtr graph = builder.BuildAndReset(outputs);
    if (!graph) {
        return nullptr;
    }
    for (auto node : graph->GetAllNodes()) {
        for (int i = 0; i < static_cast<int>(node.GetInputsSize()); ++i) {
            auto source = node.GetInDataNodesAndPortIndexs(i);
            if (source.first) {
                ge::TensorDesc desc;
                if (source.first->GetOutputDesc(source.second, desc) != ge::GRAPH_SUCCESS ||
                    node.UpdateInputDesc(i, desc) != ge::GRAPH_SUCCESS) {
                    return nullptr;
                }
            }
        }
    }
    if (c.control && graph->AddControlEdge(squareNode, meanNode) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    if (c.rootControl != 0) {
        auto from = c.rootControl == 1 || c.rootControl == 4 ? gammaNode :
                    c.rootControl == 5                       ? squareNode :
                                                               rootCastNode;
        auto to = c.rootControl == 1 ? rootCastNode : c.rootControl == 2 || c.rootControl == 5 ? gammaNode : squareNode;
        if (graph->AddControlEdge(from, to) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
    }
    return graph;
}

void ApplyKnownPrecisionRestrictions(std::vector<Case>& cases)
{
    for (auto& c : cases) {
        // Scope exclusions remain negative tests, not fusion coverage.
        if (c.epsilon != 0 || c.gammaMode != 1 || c.downcastScale || !c.keep || c.restore != 0) {
            c.valid = false;
            c.coverage = "out_of_scope/rejected/" + c.coverage;
        }
        const bool lowType = c.dtype == ge::DT_FLOAT16 || c.dtype == ge::DT_BF16;
        if ((c.casts == 0 && lowType) || c.eps < 0.0F || (c.eps > 0.0F && c.eps < std::numeric_limits<float>::min())) {
            c.valid = false;
            c.coverage = "unsupported_precision/rejected/" + c.coverage;
        }
        // An unrestricted residual can magnify a statistics rounding change.
        // These remain rejection regressions, not successful fusion coverage.
        if (c.residual) {
            c.valid = false;
            c.coverage = "residual_precision/rejected/" + c.coverage;
        }
    }
}

// JD leaves axes and keep_dims unrestricted, but this pass only accepts true.
// Keep legal false-broadcast graphs as rejection regressions: they must remain
// unchanged even when real SDK inference succeeds or dimensions are dynamic.
std::vector<Case> JdAxisCases()
{
    std::vector<Case> cases;
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int root : {2, 4}) {
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0) {
                    continue;
                }
                auto add = [&](const std::string& suffix, auto change, bool valid = true) {
                    Case c;
                    c.name = "jd_axes_d" + std::to_string(dtype) + "r" + std::to_string(root) + "s" +
                             std::to_string(swaps) + "_" + suffix;
                    c.dtype = dtype;
                    c.casts = 1;
                    c.square = 2;
                    c.root = root;
                    c.swaps = swaps;
                    c.realDiv = true;
                    c.inferSource = true;
                    c.valid = valid;
                    c.coverage = "JD/axes/keepdims/control/" + suffix;
                    change(c);
                    cases.push_back(std::move(c));
                };
                add("duplicate", [](Case& c) { c.axes = {-1, -1}; });
                add("duplicate_alias", [](Case& c) { c.axes = {1, -1}; });
                add("duplicate_long", [](Case& c) { c.axes = Dims(70, -1); });
                for (bool keep : {true, false}) {
                    add(keep ? "empty_all_keep" : "empty_all_no_keep", [=](Case& c) {
                        c.axes = {};
                        c.noopWithEmptyAxes = false;
                        c.keep = keep;
                    });
                }
                add("singleton_end", [](Case& c) {
                    c.dims = {2, 4, 1};
                    c.gamma = {1};
                    c.axes = {1};
                });
                add("singleton_gap", [](Case& c) {
                    c.dims = {2, 1, 4};
                    c.gamma = {4};
                    c.axes = {0, 2};
                });
                for (int kind = 0; kind < 3; ++kind) {
                    add("false_" + std::to_string(kind), [=](Case& c) {
                        c.dims = kind == 2 ? Dims{-1, 4, 4} : Dims{4, 4, 4};
                        c.runtimeDims = {4, 4, 4};
                        c.gamma = {4};
                        c.axes = kind == 1 ? Dims{-2, -1} : Dims{-1};
                        c.keep = false;
                    });
                }
                for (int kind = 0; kind < 3; ++kind) {
                    add("expanded_" + std::to_string(kind), [=](Case& c) {
                        c.dims = kind == 0 ? Dims{2, 1} : kind == 1 ? Dims{2, 2, 1} : Dims{2, 1, 1};
                        c.outputDims = kind == 0 ? Dims{2, 2} : kind == 1 ? Dims{2, 2, 2} : Dims{2, 1, 2};
                        c.gamma = {2};
                        c.axes = kind == 2 ? Dims{-2, -1} : Dims{-1};
                        c.keep = false;
                    });
                }
                add(
                    "false_residual",
                    [](Case& c) {
                        c.dims = {4, 4};
                        c.gamma = {4};
                        c.keep = false;
                        c.residual = true;
                    },
                    false);
                add("duplicate_internal_control", [](Case& c) { c.control = true; });
                for (int direction = 1; direction <= 5; ++direction) {
                    add(
                        "root_control" + std::to_string(direction), [=](Case& c) { c.rootControl = direction; },
                        direction <= 3);
                }
                for (bool rootControl : {false, true}) {
                    add(rootControl ? "dynamic_root_control" : "dynamic_internal_control", [=](Case& c) {
                        c.dims = {2, -1};
                        c.gamma = {-1};
                        c.runtimeDims = {2, 64};
                        c.runtimeGamma = {64};
                        c.rootControl = rootControl ? 3 : 0;
                        c.control = !rootControl;
                    });
                }
                add("root_stream", [](Case& c) { c.rootStream = true; });
                add("empty_noop", [](Case& c) { c.axes = {}; }, false);
                add(
                    "nonsingleton_gap",
                    [](Case& c) {
                        c.dims = {2, 3, 4};
                        c.gamma = {4};
                        c.axes = {0, 2};
                    },
                    false);
                add("false_two_unknown", [](Case& c) {
                    c.dims = {-1, -1, 4, 4};
                    c.runtimeDims = {4, 4, 4, 4};
                    c.gamma = {4};
                    c.keep = false;
                });
                add("false_three_unknown", [](Case& c) {
                    c.dims = {-1, -1, -1, 4};
                    c.runtimeDims = {4, 4, 4, 4};
                    c.gamma = {4};
                    c.keep = false;
                });
                add("false_dynamic_singleton", [](Case& c) {
                    c.dims = {-1, -1, 4, 4};
                    c.runtimeDims = {1, 4, 4, 4};
                    c.gamma = {4};
                    c.keep = false;
                });
                add("false_dynamic_multi_axis", [](Case& c) {
                    c.dims = {-1, -1, 4, 4, 4};
                    c.runtimeDims = {4, 4, 4, 4, 4};
                    c.gamma = {4};
                    c.axes = {-2, -1};
                    c.keep = false;
                });
            }
        }
    }
    for (int mean : {1, 2}) {
        for (bool empty : {false, true}) {
            Case c;
            c.name = "jd_axes_sum" + std::to_string(mean) + (empty ? "_empty" : "_duplicate");
            c.dims = {2, 4};
            c.gamma = {4};
            c.axes = empty ? Dims{} : Dims{-1, -1};
            c.noopWithEmptyAxes = false;
            c.divisor = empty ? 8 : 4;
            c.mean = mean;
            c.inferSource = true;
            cases.push_back(c);
        }
    }
    return cases;
}

std::vector<Case> ExtendedCases()
{
    std::vector<Case> cases;
    // Exhaustive in-scope core: 3 Q x 3 A x E1 x 6 R x 16 operand orders.
    for (int q = 0; q < 3; ++q) {
        for (int a = 0; a < 3; ++a) {
            for (int r = 0; r < 6; ++r) {
                for (int swap = 0; swap < 16; ++swap) {
                    Case c;
                    c.name = "grid_q" + std::to_string(q) + "a" + std::to_string(a) + "e0r" + std::to_string(r) + "s" +
                             std::to_string(swap);
                    c.square = q;
                    c.mean = a;
                    c.root = r;
                    c.swaps = swap;
                    c.coverage = "Q/A/E1/R/G1/K0/T0/orders";
                    c.device = swap == (q * 6 + a * 2 + r) % 16;
                    cases.push_back(c);
                }
            }
        }
    }
    auto add = [&](std::string name, auto change, bool valid = true, bool device = true) {
        Case c;
        c.name = std::move(name);
        c.valid = valid;
        c.device = device;
        c.coverage = c.name;
        change(c);
        cases.push_back(std::move(c));
    };
    // JD checks the normalized Cast's FP32 input, not equality of X, its
    // destination and gamma. Cover the three dtype boundaries independently.
    for (auto xType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto castType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            for (auto gammaType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
                for (int root : {2, 4}) {
                    for (int swaps : {0, 4, 8, 12}) {
                        if (root == 4 && (swaps & 4) != 0) {
                            continue;
                        }
                        add("jd_x" + std::to_string(xType) + "c" + std::to_string(castType) + "g" +
                                std::to_string(gammaType) + "r" + std::to_string(root + 1) + "s" +
                                std::to_string(swaps),
                            [=](Case& c) {
                                c.dtype = xType;
                                c.gammaDtype = gammaType;
                                c.normalizedCastType = castType;
                                c.casts = 1;
                                c.square = 2;
                                c.root = root;
                                c.swaps = swaps;
                                c.realDiv = true;
                                c.inferSource = true;
                            });
                        // Dynamic A1 must preserve all three independent dtype
                        // boundaries and operand orders, including dynamic gamma.
                        Case residual = cases.back();
                        Case dynamic = cases.back();
                        dynamic.name += "_dynamic_tail";
                        dynamic.coverage = dynamic.name;
                        dynamic.dims = {2, -1};
                        dynamic.gamma = {-1};
                        dynamic.runtimeDims = {2, 64};
                        dynamic.runtimeGamma = {64};
                        cases.push_back(std::move(dynamic));
                        // Exercise the same 162 JD dtype/port combinations with
                        // an external full-shape residual. Precision protection
                        // must preserve the original graph for each layout.
                        residual.name += "_residual";
                        residual.coverage = residual.name;
                        residual.residual = true;
                        cases.push_back(std::move(residual));
                    }
                }
            }
        }
    }
    // Both signs of zero are accepted across independent X/Cast/gamma dtypes.
    for (auto xType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto castType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            for (auto gammaType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
                for (int root : {2, 4}) {
                    for (int swaps : {0, 4, 8, 12}) {
                        if (root == 4 && (swaps & 4) != 0) {
                            continue;
                        }
                        for (int negative = 0; negative < 2; ++negative) {
                            add("zero_jd_x" + std::to_string(xType) + "c" + std::to_string(castType) + "g" +
                                    std::to_string(gammaType) + "r" + std::to_string(root + 1) + "s" +
                                    std::to_string(swaps) + "n" + std::to_string(negative),
                                [=](Case& c) {
                                    c.dtype = xType;
                                    c.gammaDtype = gammaType;
                                    c.normalizedCastType = castType;
                                    c.casts = 1;
                                    c.square = 2;
                                    c.root = root;
                                    c.swaps = swaps;
                                    c.eps = negative ? -0.0F : 0.0F;
                                    c.realDiv = true;
                                    c.inferSource = true;
                                });
                        }
                    }
                }
            }
        }
    }
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int q = 0; q < 3; ++q) {
            for (int a = 0; a < 3; ++a) {
                for (int r = 0; r < 6; ++r) {
                    add("zero_d" + std::to_string(dtype) + "q" + std::to_string(q) + "a" + std::to_string(a) + "r" +
                            std::to_string(r),
                        [=](Case& c) {
                            c.dtype = dtype;
                            c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                            c.eps = 0.0F;
                            c.square = q;
                            c.mean = a;
                            c.root = r;
                        });
                }
            }
        }
    }
    for (int q = 0; q < 3; ++q) {
        for (int a = 0; a < 3; ++a) {
            for (int r = 0; r < 6; ++r) {
                add("realdiv_q" + std::to_string(q) + "a" + std::to_string(a) + "r" + std::to_string(r), [&](Case& c) {
                    c.square = q;
                    c.mean = a;
                    c.root = r;
                    c.epsilon = (q + a + r) % 3;
                    c.realDiv = true;
                    c.swaps = (q + a + r) % 16;
                });
            }
        }
    }
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const std::string d = dtype == ge::DT_FLOAT16 ? "fp16" : "bf16";
        for (int casts = 1; casts <= 3; ++casts) {
            for (int a = 0; a < 3; ++a) {
                for (int r = 0; r < 6; ++r) {
                    add(d + "_mixed" + std::to_string(casts) + "a" + std::to_string(a) + "r" + std::to_string(r),
                        [&](Case& c) {
                            c.dtype = dtype;
                            c.casts = casts;
                            c.mean = a;
                            c.root = r;
                            c.square = (a + r) % 3;
                            c.epsilon = (a + casts) % 3;
                            c.swaps = (r * 5 + a + casts) % 16;
                            c.realDiv = r % 2 == 1;
                        });
                }
            }
        }
        for (int q = 0; q < 3; ++q) {
            for (int a = 0; a < 3; ++a) {
                for (int r = 0; r < 6; ++r) {
                    add(d + "_t1_q" + std::to_string(q) + "a" + std::to_string(a) + "r" + std::to_string(r),
                        [&](Case& c) {
                            c.dtype = dtype;
                            c.square = q;
                            c.mean = a;
                            c.root = r;
                            c.epsilon = (q + a + r) % 3;
                            c.swaps = (q * 3 + a + r) % 16;
                            c.eps = 0.125F;
                            c.typedConstants = true;
                        });
                }
            }
        }
        add(
            d + "_t1_default_off",
            [&](Case& c) {
                c.dtype = dtype;
                c.typedConstants = true;
                c.eps = 0.125F;
            },
            false);
        add(
            d + "_t5",
            [&](Case& c) {
                c.dtype = dtype;
                c.casts = 1;
                c.downcastScale = true;
            },
            false);
        add(
            d + "_beta_t3",
            [&](Case& c) {
                c.dtype = dtype;
                c.casts = 3;
                c.beta = true;
            },
            false);
    }
    // All 16 fixed tail patterns, including both low dtypes for cast patterns.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int kind = 0; kind < 4; ++kind) {
            for (int gammaSwap = 0; gammaSwap < 2; ++gammaSwap) {
                add("tail_d" + std::to_string(dtype) + "k" + std::to_string(kind) + "g" + std::to_string(gammaSwap),
                    [&](Case& c) {
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                        c.root = kind >= 2 ? 4 : 0;
                        c.realDiv = kind == 3;
                        c.swaps = (kind == 1 ? 4 : 0) + gammaSwap * 8;
                    });
            }
        }
    }
    for (int restore = 1; restore <= 4; ++restore) {
        for (bool atRoot : {false, true}) {
            for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
                add("k1_" + std::to_string(restore) + (atRoot ? "_root_d" : "_mean_d") + std::to_string(dtype),
                    [&](Case& c) {
                        c.restore = restore;
                        c.restoreAtRoot = atRoot;
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                    });
            }
        }
    }
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        const std::string d = std::to_string(dtype);
        for (int64_t width : {1, 7, 65, 127, 1025, 4097}) {
            add("width_" + std::to_string(width) + "_d" + d, [&](Case& c) {
                c.dtype = dtype;
                c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                c.dims = {3, width};
                c.gamma = {width};
                c.divisor = width;
                c.mean = width % 3;
                c.root = width % 6;
            });
        }
        for (bool restore : {false, true}) {
            add("multi_axis_d" + d + (restore ? "_k1" : "_k0"), [&](Case& c) {
                c.dtype = dtype;
                c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                c.dims = {2, 4, 16};
                c.gamma = {4, 16};
                c.axes = {-1, -2};
                c.tail = 2;
                c.restore = restore ? 1 : 0;
            });
        }
    }
    add("k2_rank1", [](Case& c) {
        c.dims = {64};
        c.keep = false;
        c.inferSource = true;
    });
    add("k2_rank3_ones", [](Case& c) {
        c.dims = {1, 1, 64};
        c.keep = false;
        c.inferSource = true;
    });
    add("gamma_leading_ones", [](Case& c) { c.gamma = {1, 64}; });
    add("gamma_trailing_one", [](Case& c) {
        c.dims = {2, 64, 1};
        c.gamma = {64, 1};
        c.axes = {-2, -1};
        c.tail = 2;
    });
    add("multi_axis_sum", [](Case& c) {
        c.dims = {2, 4, 16};
        c.gamma = {4, 16};
        c.axes = {1, 2};
        c.tail = 2;
        c.mean = 1;
    });
    add("axes_int32", [](Case& c) { c.axesInt32 = true; });
    add("axis_positive", [](Case& c) { c.axes = {1}; });
    add("epsilon_one", [](Case& c) { c.epsilonShape = {1}; });
    add("epsilon_all_ones", [](Case& c) { c.epsilonShape = {1, 1}; });
    add("epsilon_zero", [](Case& c) { c.eps = 0; });
    add("epsilon_large", [](Case& c) { c.eps = 1.0F; });
    // Epsilon must survive ES construction and inference exactly, including
    // adjacent FP32 values around the IR default and the observed regression.
    const std::vector<float> epsilonValues{0.0F,
                                           std::numeric_limits<float>::denorm_min(),
                                           std::nextafter(std::numeric_limits<float>::min(), 0.0F),
                                           std::numeric_limits<float>::min(),
                                           std::nextafter(std::numeric_limits<float>::min(), 1.0F),
                                           1e-8F,
                                           1e-7F,
                                           std::nextafter(1e-6F, 0.0F),
                                           1e-6F,
                                           std::nextafter(1e-6F, 1.0F),
                                           1.013278961181640625e-6F,
                                           1.25e-6F,
                                           2e-6F,
                                           1.0013580322265625e-5F};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int casts = dtype == ge::DT_FLOAT ? 0 : 1; casts <= (dtype == ge::DT_FLOAT ? 0 : 3); ++casts) {
            for (int expression = 0; expression < 3; ++expression) {
                for (size_t index = 0; index < epsilonValues.size(); ++index) {
                    add("epsilon_exact_d" + std::to_string(dtype) + "t" + std::to_string(casts) + "e" +
                            std::to_string(expression) + "v" + std::to_string(index),
                        [&](Case& c) {
                            c.dtype = dtype;
                            c.casts = casts;
                            c.epsilon = expression;
                            c.eps = epsilonValues[index];
                            c.coverage = "epsilon/exact_attribute/E1/E2/E3/T0/T2/T3/T4";
                        });
                }
            }
        }
    }
    add("independent_candidates", [](Case& c) { c.repeat = 1; });
    add("chained_candidates", [](Case& c) { c.repeat = 2; });
    add("shared_constant", [](Case& c) { c.sharedConstant = true; });
    add("dynamic_prefix", [](Case& c) {
        c.dims = {-1, 64};
        c.runtimeDims = {3, 64};
    });
    for (int mode : {0, 2, 3}) {
        add("g" + std::to_string(mode) + "_disabled", [&](Case& c) { c.gammaMode = mode; }, false);
    }
    add("beta", [](Case& c) { c.beta = true; }, false);
    add("shared_statistics", [](Case& c) { c.side = true; }, false);
    add("runtime_epsilon", [](Case& c) { c.dynamicEpsilon = true; }, false);
    add("negative_epsilon", [](Case& c) { c.eps = -1e-5F; }, false);
    add(
        "near_square",
        [](Case& c) {
            c.square = 2;
            c.exponent = 1.9999F;
        },
        false);
    add(
        "near_rsqrt",
        [](Case& c) {
            c.root = 3;
            c.rootExponent = -0.4999F;
        },
        false);
    add(
        "near_sqrt",
        [](Case& c) {
            c.root = 5;
            c.rootExponent = -0.4999F;
        },
        false);
    add(
        "wrong_root_numerator",
        [](Case& c) {
            c.root = 2;
            c.rootNumerator = 2;
        },
        false);
    add(
        "wrong_reciprocal",
        [](Case& c) {
            c.mean = 1;
            c.divisor = 128;
        },
        false);
    add(
        "wrong_divisor",
        [](Case& c) {
            c.mean = 2;
            c.divisor = 128;
        },
        false);
    add(
        "reverse_mean",
        [](Case& c) {
            c.mean = 2;
            c.reverseMean = true;
        },
        false);
    add(
        "reverse_normalize",
        [](Case& c) {
            c.root = 4;
            c.reverseNormalize = true;
        },
        false);
    add("non_tail_axis", [](Case& c) { c.axes = {0}; }, false);
    add("batch_gamma", [](Case& c) { c.gamma = {2, 64}; });
    add("unrelated_square", [](Case& c) { c.differentX = true; }, false);
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (bool addV2 : {false, true}) {
            for (bool swap : {false, true}) {
                for (int casts : {1, 2, 3}) {
                    if (dtype == ge::DT_FLOAT && casts != 1) {
                        continue;
                    }
                    const auto name = "residual_d" + std::to_string(dtype) + "v" + std::to_string(addV2) + "s" +
                                      std::to_string(swap) + "c" + std::to_string(casts);
                    auto configure = [&](Case& c) {
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : casts;
                        c.residual = true;
                        c.residualSwap = swap;
                        c.residualAddV2 = addV2;
                    };
                    add(name, configure);
                    add(
                        name + "_channel_beta",
                        [&](Case& c) {
                            configure(c);
                            c.residualShape = {64};
                        },
                        false);
                }
            }
        }
    }
    // Cancellation is not specific to division or low Casts: cover every root,
    // Add alias, operand order and external Cast chain as a rejection regression.
    for (int root : {0, 1, 2, 3, 4, 5}) {
        for (bool realDiv : {false, true}) {
            for (bool addV2 : {false, true}) {
                for (bool swap : {false, true}) {
                    for (int outputCasts : {0, 2}) {
                        const auto name = "residual_division_r" + std::to_string(root) + "d" + std::to_string(realDiv) +
                                          "a" + std::to_string(addV2) + "s" + std::to_string(swap) + "c" +
                                          std::to_string(outputCasts);
                        add(
                            name,
                            [&](Case& c) {
                                c.square = 2;
                                c.root = root;
                                c.casts = 1;
                                c.realDiv = realDiv;
                                c.residual = true;
                                c.residualAddV2 = addV2;
                                c.residualSwap = swap;
                                c.outputCasts = outputCasts;
                            },
                            true);
                    }
                }
            }
        }
    }
    add("residual_multi_axis", [](Case& c) {
        c.residual = true;
        c.dims = {2, 4, 16};
        c.gamma = {4, 16};
        c.axes = {-2, -1};
        c.tail = 2;
    });
    for (bool beta : {false, true}) {
        add(
            beta ? "beta_after_two_casts" : "residual_after_two_casts",
            [&](Case& c) {
                c.dtype = ge::DT_FLOAT16;
                c.casts = 3;
                c.outputCasts = 1;
                c.beta = beta;
                c.residual = !beta;
            },
            !beta);
    }
    add(
        "residual_and_beta_consumers",
        [](Case& c) {
            c.residual = true;
            c.residualAlsoBeta = true;
        },
        false);
    for (const auto& dims : {Dims{64}, Dims{1, 64}, Dims{1, 1, 64}}) {
        add(
            "residual_ambiguous_rank" + std::to_string(dims.size()),
            [&](Case& c) {
                c.residual = true;
                c.dims = dims;
            },
            false);
    }
    add(
        "residual_dynamic_prefix",
        [](Case& c) {
            c.residual = true;
            c.dims = {-1, 64};
            c.runtimeDims = {3, 64};
        },
        false, false);
    add(
        "residual_broadcast_prefix",
        [](Case& c) {
            c.residual = true;
            c.residualShape = {1, 64};
        },
        false);
    for (int rank : {8, 9, 64}) {
        add(
            "rank_" + std::to_string(rank),
            [&](Case& c) {
                c.dims = Dims(rank, 1);
                c.dims.front() = 2;
                c.dims.back() = 64;
            },
            rank == 8, rank == 8);
    }
    add(
        "four_restore_nodes",
        [](Case& c) {
            c.restore = 1;
            c.restoreDepth = 4;
        },
        true, false);
    add(
        "wrong_restore_shape",
        [](Case& c) {
            c.restore = 1;
            c.wrongRestore = true;
        },
        false, false);
    add(
        "zero_normalized_dimension",
        [](Case& c) {
            c.dims = {2, 0};
            c.gamma = {0};
        },
        false, false);
    add("zero_prefix_dimension", [](Case& c) { c.dims = {0, 64}; }, false, false);
    add(
        "unknown_tail",
        [](Case& c) {
            c.dims = {2, -1};
            c.gamma = {-1};
            c.runtimeDims = {2, 64};
            c.runtimeGamma = {64};
            c.inferSource = true;
        },
        true, false);
    add("unknown_rank", [](Case& c) { c.dims = {-2}; }, false, false);
    add(
        "rank_above_limit",
        [](Case& c) {
            c.dims = Dims(65, 1);
            c.dims.back() = 64;
        },
        false, false);
    add("gamma_rank_above_input", [](Case& c) {
        c.gamma = {1, 1, 64};
        c.outputDims = {1, 2, 64};
        c.inferSource = true;
    });
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const std::string d = dtype == ge::DT_FLOAT16 ? "fp16" : "bf16";
        auto configure = [&](Case& c) {
            c.dtype = dtype;
            c.typedConstants = true;
            // Exactly representable in both low dtypes; subnormal in FP16.
            c.eps = 0.000010013580322265625F;
        };
        add(d + "_t1_typical_epsilon", configure);
        for (int mean : {1, 2}) {
            add(d + "_t1_n7_a" + std::to_string(mean), [&](Case& c) {
                configure(c);
                c.dims = {3, 7};
                c.gamma = {7};
                c.divisor = 7;
                c.mean = mean;
            });
        }
    }
    for (int rank = 1; rank <= 8; ++rank) {
        for (int tail = 1; tail <= rank; ++tail) {
            for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
                add("shape_rank" + std::to_string(rank) + "_tail" + std::to_string(tail) + "_d" + std::to_string(dtype),
                    [&](Case& c) {
                        c.dims = Dims(rank, 2);
                        c.dims.back() = 7;
                        c.gamma = Dims(c.dims.end() - tail, c.dims.end());
                        c.axes.clear();
                        c.divisor = 1;
                        for (int axis = rank - tail; axis < rank; ++axis) {
                            c.axes.push_back(axis);
                            c.divisor *= c.dims[axis];
                        }
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : 3;
                        c.mean = (rank + tail) % 3;
                        c.root = (rank + tail) % 6;
                        c.coverage = "rank/tail/odd_reduction/T0/T3";
                    });
            }
        }
    }
    // Keep former K1 chains as rejection regressions, including valid dynamic
    // graphs with restoration split across scalar epsilon/root operations.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int casts = dtype == ge::DT_FLOAT ? 0 : 1; casts <= (dtype == ge::DT_FLOAT ? 0 : 3); ++casts) {
            const std::string mode = "d" + std::to_string(dtype) + "c" + std::to_string(casts);
            for (int dynamic = 0; dynamic < 3; ++dynamic) {
                for (int restore = 1; restore <= 4; ++restore) {
                    // A constant Reshape can infer only one unknown dimension.
                    if (dynamic == 2 && restore == 1) {
                        continue;
                    }
                    for (int placement = 0; placement < 3; ++placement) {
                        add("k1_chain_" + mode + "_dynamic" + std::to_string(dynamic) + "_restore" +
                                std::to_string(restore) + "_place" + std::to_string(placement),
                            [&](Case& c) {
                                c.dtype = dtype;
                                c.casts = casts;
                                c.dims = dynamic == 0 ? Dims{2, 4, 16} :
                                         dynamic == 1 ? Dims{-1, 4, 16} :
                                                        Dims{-1, -1, 4, 16};
                                c.runtimeDims = dynamic == 2 ? Dims{2, 3, 4, 16} : Dims{2, 4, 16};
                                c.gamma = {4, 16};
                                c.axes = {-2, -1};
                                c.tail = 2;
                                c.restore = restore;
                                c.restoreDepth = 2;
                                c.restoreAtRoot = placement == 1;
                                c.splitRestore = placement == 2;
                                c.epsilon = placement;
                                c.root = (restore + placement) % 6;
                                c.inferSource = true;
                            });
                    }
                }
            }
            for (int castsAfter = 0; castsAfter < 3; ++castsAfter) {
                add(
                    "beta_adds_" + mode + "_casts" + std::to_string(castsAfter),
                    [&](Case& c) {
                        c.dtype = dtype;
                        c.casts = casts;
                        c.beta = true;
                        c.betaAdds = true;
                        c.outputCasts = castsAfter;
                        c.inferSource = true;
                    },
                    false);
            }
        }
    }
    for (auto& c : cases) {
        // The builder uses keep_dims=false for every restoration fixture.
        // Restoration nodes are still a separate, unsupported topology.
        if (c.restore != 0) {
            c.valid = false;
            c.coverage = "keep_dims=false/rejected/" + c.coverage;
        }
        if ((c.dtype == ge::DT_FLOAT16 || c.dtype == ge::DT_BF16) && c.casts == 0) {
            c.valid = false;
        }
    }
    // Keep opt-in counterexamples as rejection tests. A compatibility request
    // must not bypass the target's inability to preserve low-dtype statistics.
    const auto original = cases;
    for (const auto& c : original) {
        if (c.name.find("_t1_") == std::string::npos || c.name.find("default_off") != std::string::npos) {
            continue;
        }
        Case enabled = c;
        enabled.name = "compat_" + c.name;
        enabled.coverage = "T1/unsupported_precision/rejected_opt_in/" + c.coverage;
        enabled.lowPrecision = 1;
        enabled.valid = false;
        cases.push_back(std::move(enabled));
    }
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const auto prefix = "compat_d" + std::to_string(dtype);
        auto configure = [&](Case& c) {
            c.dtype = dtype;
            c.typedConstants = true;
            c.eps = 0.125F;
            c.lowPrecision = 1;
            c.valid = false;
        };
        for (int setting : {2, 3}) {
            add(
                prefix + "_setting" + std::to_string(setting),
                [&](Case& c) {
                    configure(c);
                    c.lowPrecision = setting;
                },
                false);
        }
        add(
            prefix + "_residual",
            [&](Case& c) {
                configure(c);
                c.residual = true;
            },
            false);
        add(
            prefix + "_beta",
            [&](Case& c) {
                configure(c);
                c.beta = true;
            },
            false);
        add(
            prefix + "_t5",
            [&](Case& c) {
                configure(c);
                c.casts = 1;
                c.downcastScale = true;
            },
            false);
        add(
            prefix + "_side",
            [&](Case& c) {
                configure(c);
                c.side = true;
            },
            false);
        add(
            prefix + "_wrong_square",
            [&](Case& c) {
                configure(c);
                c.square = 2;
                c.exponent = 3;
            },
            false);
        add(prefix + "_multi_axis", [&](Case& c) {
            configure(c);
            c.dims = {2, 4, 16};
            c.gamma = {4, 16};
            c.axes = {-2, -1};
            c.tail = 2;
        });
        for (int restore = 1; restore <= 4; ++restore) {
            add(prefix + "_restore" + std::to_string(restore), [&](Case& c) {
                configure(c);
                c.restore = restore;
            });
        }
    }
    // JD does not restrict gamma shape or the original X dtype. Keep its Cast
    // and gamma Mul boundaries rather than passing unsupported inputs to RmsNorm.
    const std::vector<Dims> gammaShapes{{}, {1}, {2, 1}, {2, 64}, {-1}, {1, 2, 64}};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int root : {2, 4}) {
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0) {
                    continue;
                }
                const auto prefix = "jd_scope_d" + std::to_string(dtype) + "r" + std::to_string(root) + "s" +
                                    std::to_string(swaps);
                auto configure = [=](Case& c) {
                    c.dtype = dtype;
                    c.casts = 1;
                    c.square = 2;
                    c.root = root;
                    c.swaps = swaps;
                    c.realDiv = true;
                    c.inferSource = true;
                };
                for (size_t index = 0; index < gammaShapes.size(); ++index) {
                    add(prefix + "_gamma" + std::to_string(index), [=](Case& c) {
                        configure(c);
                        c.gamma = gammaShapes[index];
                        if (index == 4) {
                            c.runtimeGamma = {64};
                        }
                        if (index == 5) {
                            c.outputDims = {1, 2, 64};
                        }
                    });
                }
                add(prefix + "_shared_cast", [=](Case& c) {
                    configure(c);
                    c.sharedCast = true;
                });
                for (int rank : {1, 2, 3}) {
                    add(prefix + "_no_keep_rank" + std::to_string(rank), [=](Case& c) {
                        configure(c);
                        c.dims = Dims(rank, 1);
                        c.dims.back() = 64;
                        c.keep = false;
                    });
                }
                add(prefix + "_no_keep_cross_row", [=](Case& c) {
                    configure(c);
                    c.dims = {2, 2};
                    c.gamma = {2};
                    c.keep = false;
                });
            }
        }
    }
    for (auto dtype : {ge::DT_INT32, ge::DT_INT64, ge::DT_DOUBLE}) {
        for (int root : {2, 4}) {
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0) {
                    continue;
                }
                add("jd_source_d" + std::to_string(dtype) + "r" + std::to_string(root) + "s" + std::to_string(swaps),
                    [=](Case& c) {
                        c.dtype = dtype;
                        c.gammaDtype = ge::DT_FLOAT;
                        c.normalizedCastType = ge::DT_FLOAT;
                        c.casts = 1;
                        c.square = 2;
                        c.root = root;
                        c.swaps = swaps;
                        c.realDiv = true;
                        c.inferSource = true;
                    });
            }
        }
    }
    // Runtime unit gamma follows the normalized suffix, independent of the
    // external gamma. Cover rank, singleton axes and multi-axis statistics.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int root : {2, 4}) {
            for (int kind = 0; kind < 16; ++kind) {
                add(
                    "dynamic_tail_d" + std::to_string(dtype) + "r" + std::to_string(root + 1) + "k" +
                        std::to_string(kind),
                    [=](Case& c) {
                        c.dtype = dtype;
                        c.casts = 1;
                        c.square = 2;
                        c.root = root;
                        c.realDiv = true;
                        c.inferSource = true;
                        c.dims = {2, -1};
                        c.gamma = {-1};
                        c.runtimeDims = {2, 64};
                        c.runtimeGamma = {64};
                        switch (kind) {
                            case 0:
                                c.gamma = {64};
                                break;
                            case 1:
                                c.dims = {-1, -1};
                                break;
                            case 2:
                                c.dims = {2, 4, -1};
                                c.gamma = {4, -1};
                                c.axes = {-2, -1};
                                c.runtimeDims = {2, 4, 16};
                                c.runtimeGamma = {4, 16};
                                break;
                            case 3:
                                c.dims = {-1, -1, -1};
                                c.gamma = {-1, -1};
                                c.axes = {-2, -1};
                                c.runtimeDims = {2, 4, 16};
                                c.runtimeGamma = {4, 16};
                                break;
                            case 4:
                                c.dims = {-1};
                                c.runtimeDims = {64};
                                break;
                            case 5:
                                c.axes = {};
                                c.noopWithEmptyAxes = false;
                                break;
                            case 6:
                                c.dims = {2, -1, 1};
                                c.axes = {1};
                                c.gamma = {-1, 1};
                                c.runtimeDims = {2, 64, 1};
                                c.runtimeGamma = {64, 1};
                                break;
                            case 7:
                                c.gamma = {};
                                c.runtimeGamma = {};
                                break;
                            case 8:
                                c.epsilonShape = {1};
                                break;
                            case 9:
                                c.epsilonShape = {1, 1};
                                break;
                            case 10:
                                c.mean = 1;
                                break;
                            case 11:
                                c.mean = 2;
                                break;
                            case 12:
                                c.eps = 0.0F;
                                break;
                            case 13:
                                c.eps = std::numeric_limits<float>::denorm_min();
                                break;
                            case 14:
                                c.side = true;
                                break;
                            case 15:
                                c.beta = true;
                                c.betaAdds = true;
                                break;
                        }
                    },
                    kind < 10 || kind == 12);
            }
        }
    }
    const auto axisCases = JdAxisCases();
    cases.insert(cases.end(), axisCases.begin(), axisCases.end());
    ApplyKnownPrecisionRestrictions(cases);
    return cases;
}

std::vector<Case> ExtendedUtCases() { return ExtendedCases(); }

ge::Status RunPass(ops::RmsNormFusionPass& pass, ge::GraphPtr& graph)
{
    ge::CustomPassContext context;
    context.SetPassName("RmsNormFusionPass");
    // Exercise the framework entry and its reporting path, including reruns.
    return pass.Run(graph, context);
}

std::string Snapshot(const ge::Graph& graph)
{
    std::ostringstream stream;
    for (const auto& node : graph.GetAllNodes()) {
        ge::AscendString name;
        node.GetName(name);
        stream << name.GetString() << ':' << Type(node) << ';';
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            const auto source = node.GetInDataNodesAndPortIndexs(i);
            if (source.first != nullptr) {
                source.first->GetName(name);
                stream << i << '<' << name.GetString() << ':' << source.second << ';';
            }
            ge::TensorDesc desc;
            node.GetInputDesc(i, desc);
            for (auto dim : desc.GetShape().GetDims()) {
                stream << dim << ',';
            }
            stream << desc.GetDataType() << ':' << desc.GetFormat() << ';';
        }
        for (size_t i = 0; i < node.GetOutputsSize(); ++i) {
            ge::TensorDesc desc;
            node.GetOutputDesc(i, desc);
            for (auto dim : desc.GetShape().GetDims()) {
                stream << dim << ',';
            }
            stream << desc.GetDataType() << ':' << desc.GetFormat() << ';';
        }
        for (const auto& control : node.GetInControlNodes()) {
            control->GetName(name);
            stream << '^' << name.GetString() << ';';
        }
    }
    return stream.str();
}
std::set<std::pair<std::string, std::string>> ControlEdges(const ge::Graph& graph)
{
    std::set<std::pair<std::string, std::string>> edges;
    for (const auto& node : graph.GetAllNodes()) {
        ge::AscendString target;
        node.GetName(target);
        for (const auto& source : node.GetInControlNodes()) {
            ge::AscendString name;
            source->GetName(name);
            edges.emplace(name.GetString(), target.GetString());
        }
    }
    return edges;
}

std::map<std::string, std::string> StreamLabels(const ge::Graph& graph)
{
    std::map<std::string, std::string> labels;
    for (auto node : graph.GetAllNodes()) {
        if (!node.HasAttr("_user_stream_label")) {
            continue;
        }
        ge::AscendString name;
        ge::AscendString label;
        node.GetName(name);
        if (node.GetAttr("_user_stream_label", label) == ge::GRAPH_SUCCESS) {
            labels.emplace(name.GetString(), label.GetString());
        }
    }
    return labels;
}

class RmsNormFusionPassTest : public testing::TestWithParam<Case> {
protected:
    static void SetUpTestSuite()
    {
        // Exercise the real GE infer-shape registry and target capability checker.
        // The repository generates a subset ES library. GEInitialize also loads
        // installed passes, which require the full SDK's ES symbol set.
        const char* cann = std::getenv("ASCEND_HOME_PATH");
        ASSERT_NE(cann, nullptr);
        for (const char* library : {"libes_math.so", "libes_nn.so"}) {
            const std::string path = std::string(cann) + "/lib64/" + library;
            // Older SDKs ship only es_math; missing builders come from this SDK's gen_esb.
            if (!std::ifstream(path).good() && std::string(library) == "libes_nn.so") {
                continue;
            }
            ASSERT_NE(dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL), nullptr) << dlerror();
        }
        const char* soc = std::getenv("RMSNORM_TEST_SOC");
        const std::map<ge::AscendString, ge::AscendString> options{
            {"ge.socVersion", soc == nullptr ? "Ascend950PR_9579" : soc}};
        ASSERT_EQ(ge::GEInitialize(options), ge::SUCCESS);
    }

    static void TearDownTestSuite() { EXPECT_EQ(ge::GEFinalize(), ge::SUCCESS); }
};

bool ExpectedPlatformEnabled()
{
    const char* expected = std::getenv("RMSNORM_TEST_EXPECT_PLATFORM_ENABLED");
    return expected == nullptr || std::string(expected) == "1";
}

void CheckInterleavedCallbacks()
{
    Case a;
    a.name = "base_a";
    Case b;
    b.name = "base_b";
    b.dims = {3, 32};
    b.gamma = {32};
    b.eps = 0.125F;
    auto graphA = Build(a);
    auto graphB = Build(b);
    ASSERT_NE(graphA, nullptr);
    ASSERT_NE(graphB, nullptr);
    ops::RmsNormFusionPass pass;

    for (int index : {0, 1, 0}) {
        auto& graph = index == 0 ? graphA : graphB;
        const auto status = RunPass(pass, graph);
        EXPECT_TRUE(status == ge::SUCCESS || status == ge::GRAPH_NOT_CHANGED);
        size_t count = 0;
        for (const auto& node : graph->GetAllNodes()) {
            if (Type(node) != "RmsNorm") {
                continue;
            }
            ++count;
            float epsilon = -1;
            ASSERT_EQ(node.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
            EXPECT_EQ(epsilon, index == 0 ? a.eps : b.eps);
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetOutputDesc(0, desc), ge::GRAPH_SUCCESS);
            EXPECT_EQ(desc.GetShape().GetDims(), index == 0 ? a.dims : b.dims);
        }
        EXPECT_EQ(count, ExpectedPlatformEnabled() ? 1U : 0U);
    }
}

void CheckExecutionAttributes(const std::string& name, ge::DataType dtype)
{
    Case c;
    c.dtype = dtype;
    c.lowPrecision = 1;
    c.typedConstants = true;
    c.eps = 0.125F;
    auto graph = Build(c);
    ASSERT_NE(graph, nullptr);
    int index = 0;
    for (auto node : graph->GetAllNodes()) {
        const auto type = Type(node);
        if (type == "Data" || type == "NetOutput" || type == "Const" || type == "Constant") {
            continue;
        }
        if (name == "stream_partial" && index++ != 0) {
            continue;
        }
        if (name == "stream_wrong_type") {
            int64_t invalid = 1;
            ASSERT_EQ(node.SetAttr("_user_stream_label", invalid), ge::GRAPH_SUCCESS);
        } else {
            const char* label = name == "stream_conflict" && index++ % 2 ? "stream_b" : "stream_a";
            ge::AscendString value(label);
            ASSERT_EQ(node.SetAttr("_user_stream_label", value), ge::GRAPH_SUCCESS);
        }
    }
    const auto before = Snapshot(*graph);
    ops::RmsNormFusionPass pass;
    const bool valid = name == "stream_same" && dtype == ge::DT_FLOAT && ExpectedPlatformEnabled();
    ASSERT_EQ(RunPass(pass, graph), valid ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
    if (!valid) {
        EXPECT_EQ(Snapshot(*graph), before);
    } else {
        size_t norms = 0;
        size_t arithmetic = 0;
        for (const auto& node : graph->GetAllNodes()) {
            const auto type = Type(node);
            if (type != "RmsNorm" && type != "Cast" && type != "Mul") {
                continue;
            }
            ge::AscendString label;
            ASSERT_EQ(node.GetAttr("_user_stream_label", label), ge::GRAPH_SUCCESS);
            EXPECT_STREQ(label.GetString(), "stream_a");
            norms += type == "RmsNorm";
            ++arithmetic;
        }
        EXPECT_EQ(norms, 1U);
        EXPECT_EQ(arithmetic, 1U);
    }
    EXPECT_EQ(RunPass(pass, graph), ge::GRAPH_NOT_CHANGED);
}

void CheckKeepdimsAttributes(const Case& c)
{
    auto graph = Build(c);
    ASSERT_NE(graph, nullptr);
    bool changed = false;
    for (auto node : graph->GetAllNodes()) {
        const auto type = Type(node);
        if (type != "ReduceMean" && type != "ReduceSum" && type != "ReduceMeanD" && type != "ReduceSumD") {
            continue;
        }
        if (c.name.find("wrong_type") != std::string::npos) {
            int64_t value = 1;
            ASSERT_EQ(node.SetAttr("keep_dims", value), ge::GRAPH_SUCCESS);
        } else {
            bool value = false;
            ASSERT_EQ(node.SetAttr("keep_dims", value), ge::GRAPH_SUCCESS);
        }
        changed = true;
    }
    ASSERT_TRUE(changed);
    // Keep the original descriptors: shape alone must not bypass the attribute.
    const auto before = Snapshot(*graph);
    ops::RmsNormFusionPass pass;
    EXPECT_EQ(RunPass(pass, graph), ge::GRAPH_NOT_CHANGED);
    EXPECT_EQ(Snapshot(*graph), before);
}

void CheckZeroMeanFactor()
{
    // 1 / 2^25 rounds to zero in FP16. Merely checking FP16 X is insufficient:
    // this valid mixed-dtype graph no longer computes a nonzero mean for X != 0.
    constexpr int64_t width = int64_t{1} << 25;
    ge::es::EsGraphBuilder builder("zero_mean_factor");
    auto x = builder.CreateInput(0, "x", ge::DT_FLOAT16, ge::FORMAT_ND, Dims{2, width});
    auto gamma = builder.CreateInput(1, "gamma", ge::DT_FLOAT16, ge::FORMAT_ND, Dims{width});
    auto compute = ge::es::Cast(x, ge::DT_FLOAT);
    auto sum = ge::es::ReduceSum(ge::es::Square(compute), builder.CreateVector(Dims{-1}), true);
    auto mean = ge::es::Mul(sum, Scalar(builder, 0.0F, ge::DT_FLOAT16));
    auto stable = ge::es::Add(mean, builder.CreateScalar(0.0F));
    auto normalized = ge::es::RealDiv(compute, ge::es::Sqrt(stable));
    auto y = ge::es::Mul(ge::es::Cast(normalized, ge::DT_FLOAT16), gamma);
    ge::GraphPtr graph = builder.BuildAndReset({y});
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(ge::GeUtils::InferShape(*graph, {ge::Shape({2, width}), ge::Shape({width})}), ge::SUCCESS);
    const auto before = Snapshot(*graph);
    ops::RmsNormFusionPass pass;
    EXPECT_EQ(RunPass(pass, graph), ge::GRAPH_NOT_CHANGED);
    EXPECT_EQ(Snapshot(*graph), before);
}

void UseAttributeAxes(ge::Graph& graph, const Case& c)
{
    // Use the same node builder as the LayerNorm UT for unsupported IR forms.
    // Keep a valid graph so rejection exercises the operator-type guard.
    for (auto node : graph.GetAllNodes()) {
        if (Type(node) != (c.mean == 0 ? "ReduceMean" : "ReduceSum")) {
            continue;
        }
        auto source = node.GetInDataNodesAndPortIndexs(0);
        ASSERT_NE(source.first, nullptr);
        auto replacement = ge::es::CompliantNodeBuilder(&graph)
                               .OpType(c.mean == 0 ? "ReduceMeanD" : "ReduceSumD")
                               .Name("attribute_axes_reduction")
                               .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                               .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                               .Build();
        auto axes = c.axes;
        bool keepdims = true;
        ASSERT_EQ(replacement.SetAttr("axes", axes), ge::GRAPH_SUCCESS);
        ASSERT_EQ(replacement.SetAttr("keep_dims", keepdims), ge::GRAPH_SUCCESS);
        ge::TensorDesc desc;
        ASSERT_EQ(node.GetOutputDesc(0, desc), ge::GRAPH_SUCCESS);
        ASSERT_EQ(replacement.UpdateOutputDesc(0, desc), ge::GRAPH_SUCCESS);
        ASSERT_EQ(ge::es::AddEdgeAndUpdatePeerDesc(graph, *source.first, source.second, replacement, 0),
                  ge::GRAPH_SUCCESS);
        for (auto consumer : node.GetOutDataNodesAndPortIndexs(0)) {
            ASSERT_NE(consumer.first, nullptr);
            ASSERT_EQ(graph.RemoveEdge(node, 0, *consumer.first, consumer.second), ge::GRAPH_SUCCESS);
            ASSERT_EQ(ge::es::AddEdgeAndUpdatePeerDesc(graph, replacement, 0, *consumer.first, consumer.second),
                      ge::GRAPH_SUCCESS);
        }
        ASSERT_EQ(graph.RemoveNode(node), ge::GRAPH_SUCCESS);
        return;
    }
    FAIL() << "fixture has no reduction";
}

void CheckScheduledCandidates(const Case& c)
{
    ge::es::EsGraphBuilder builder(c.name.c_str());
    auto x = builder.CreateInput(0, "x", ge::DT_FLOAT, ge::FORMAT_ND, {2, 64});
    auto gamma = builder.CreateInput(1, "gamma", ge::DT_FLOAT, ge::FORMAT_ND, {64});
    auto axes = builder.CreateVector(Dims{-1});
    auto factor = builder.CreateScalar(1.0F / 64.0F);
    auto epsilon = builder.CreateScalar(1e-5F);
    std::vector<Tensor> outputs;
    if (c.coverage == "prefix") {
        // These share X/gamma with every valid candidate, but cannot match.
        // Replacing another candidate must not invalidate their opaque inputs.
        for (int i = 0; i < 128; ++i) {
            outputs.push_back(ge::es::Mul(x, gamma));
        }
    }
    auto previous = x;
    size_t expectedNorms = 0;
    for (int i = 0; i < c.repeat; ++i) {
        auto input = c.coverage == "chain" ? previous : x;
        // Several Mul anchors belong to one candidate. Some are removed before
        // the scheduler reaches them, including in the dual-output boundary.
        auto square = ge::es::Mul(input, input);
        auto mean = ge::es::Mul(ge::es::ReduceSum(square, axes, true), factor);
        auto rstd = ge::es::Rsqrt(ge::es::Add(mean, epsilon));
        auto normalized = ge::es::Mul(input, rstd);
        auto y = ge::es::Mul(normalized, gamma);
        previous = y;
        if (c.coverage == "rejected" || (c.coverage == "mixed" && i % 2 == 0)) {
            outputs.push_back(ge::es::Add(y, builder.CreateScalar(0.125F)));
        } else if (c.coverage == "shared" && i % 2 == 0) {
            // Shared normalization cannot be consumed by either replacement.
            outputs.push_back(y);
            outputs.push_back(ge::es::Mul(normalized, builder.CreateScalar(2.0F)));
        } else {
            ++expectedNorms;
            outputs.push_back(y);
            if (c.coverage == "dual") {
                outputs.push_back(rstd);
            } else if (c.coverage == "duplicate") {
                outputs.push_back(y);
            }
        }
    }
    ge::GraphPtr graph = builder.BuildAndReset(outputs);
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(ge::GeUtils::InferShape(*graph, {ge::Shape({2, 64}), ge::Shape({64})}), ge::SUCCESS);
    std::vector<ge::TensorDesc> outputDescs;
    for (const auto& node : graph->GetDirectNode()) {
        if (Type(node) == "NetOutput") {
            for (size_t i = 0; i < node.GetInputsSize(); ++i) {
                ge::TensorDesc desc;
                ASSERT_EQ(node.GetInputDesc(i, desc), ge::GRAPH_SUCCESS);
                outputDescs.push_back(desc);
            }
        }
    }
    ASSERT_EQ(outputDescs.size(), outputs.size());
    const auto before = Snapshot(*graph);
    expectedNorms = ExpectedPlatformEnabled() ? expectedNorms : 0U;
    ops::RmsNormFusionPass pass;
    EXPECT_EQ(RunPass(pass, graph), expectedNorms == 0 ? ge::GRAPH_NOT_CHANGED : ge::SUCCESS);
    size_t norms = 0;
    for (const auto& node : graph->GetDirectNode()) {
        norms += Type(node) == "RmsNorm" ? 1U : 0U;
        if (Type(node) == "NetOutput") {
            ASSERT_EQ(node.GetInputsSize(), outputDescs.size());
            for (size_t i = 0; i < outputDescs.size(); ++i) {
                ge::TensorDesc desc;
                ASSERT_EQ(node.GetInputDesc(i, desc), ge::GRAPH_SUCCESS);
                EXPECT_EQ(desc.GetShape().GetDims(), outputDescs[i].GetShape().GetDims());
                EXPECT_EQ(desc.GetDataType(), outputDescs[i].GetDataType());
                EXPECT_EQ(desc.GetFormat(), outputDescs[i].GetFormat());
                EXPECT_NE(node.GetInDataNodesAndPortIndexs(i).first, nullptr);
            }
        }
    }
    EXPECT_EQ(norms, expectedNorms);
    const auto after = Snapshot(*graph);
    if (expectedNorms == 0) {
        EXPECT_EQ(after, before);
    }
    EXPECT_EQ(RunPass(pass, graph), ge::GRAPH_NOT_CHANGED);
    EXPECT_EQ(Snapshot(*graph), after);
}

TEST_P(RmsNormFusionPassTest, Contract)
{
    const auto& c = GetParam();
    if (c.name.rfind("schedule_", 0) == 0) {
        CheckScheduledCandidates(c);
        return;
    }
    if (c.name.rfind("keepdims_attr_", 0) == 0) {
        CheckKeepdimsAttributes(c);
        return;
    }
    if (c.name.rfind("stream_", 0) == 0) {
        for (const auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            SCOPED_TRACE(dtype);
            CheckExecutionAttributes(c.name, dtype);
        }
        return;
    }
    if (c.name == "null_graph") {
        ge::GraphPtr graph;
        ops::RmsNormFusionPass pass;
        EXPECT_EQ(RunPass(pass, graph), ge::FAILED);
        return;
    }
    if (c.name == "interleaved_callbacks") {
        CheckInterleavedCallbacks();
        return;
    }
    if (c.name == "zero_mean_factor") {
        CheckZeroMeanFactor();
        return;
    }
    auto graph = Build(c);
    ASSERT_NE(graph, nullptr);
    if (c.name.rfind("excluded_reduce_d_", 0) == 0) {
        ASSERT_NO_FATAL_FAILURE(UseAttributeAxes(*graph, c));
    }
    if (c.inferSource) {
        // These regression graphs must be valid according to the real SDK,
        // rather than passing solely because the fixture populated descriptors.
        std::vector<ge::Shape> inputs{ge::Shape(c.dims), ge::Shape(c.gamma)};
        if (c.residual) {
            inputs.emplace_back(c.residualShape.empty() ? c.dims : c.residualShape);
        }
        ASSERT_EQ(ge::GeUtils::InferShape(*graph, inputs), ge::GRAPH_SUCCESS);
    }
    const auto originalCount = graph->GetAllNodes().size();
    const auto originalGraph = Snapshot(*graph);
    const auto originalControls = ControlEdges(*graph);
    const auto originalStreams = StreamLabels(*graph);
    std::vector<ge::TensorDesc> originalOutputs;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "NetOutput") {
            continue;
        }
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetInputDesc(i, desc), ge::GRAPH_SUCCESS);
            originalOutputs.push_back(desc);
        }
    }

    bool sourceReducesAll = true;
    if (c.inferSource && c.mean != 0 && c.axes.empty() && !c.noopWithEmptyAxes) {
        for (const auto& node : graph->GetAllNodes()) {
            if (Type(node) != "ReduceSum") {
                continue;
            }
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetOutputDesc(0, desc), ge::GRAPH_SUCCESS);
            sourceReducesAll = desc.GetShape().GetDims() == Dims(c.dims.size(), 1);
            // Older SDKs infer empty-axis ReduceSum as a no-op. Such a graph
            // must remain unchanged; it is not a valid all-axis RMSNorm chain.
            ASSERT_TRUE(sourceReducesAll || desc.GetShape().GetDims() == c.dims);
        }
    }
    const bool expectedFusion = c.valid && sourceReducesAll && ExpectedPlatformEnabled();
    ops::RmsNormFusionPass pass;
    ASSERT_EQ(RunPass(pass, graph), expectedFusion ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
    size_t norms = 0;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "RmsNorm") {
            continue;
        }
        ++norms;
        float epsilon = -1;
        ASSERT_EQ(node.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
        EXPECT_EQ(epsilon, c.eps);
        ge::TensorDesc y;
        ASSERT_EQ(node.GetOutputDesc(0, y), ge::GRAPH_SUCCESS);
        EXPECT_EQ(y.GetShape().GetDims(), c.dims);
        EXPECT_EQ(y.GetDataType(), ge::DT_FLOAT);
        EXPECT_EQ(y.GetFormat(), ge::FORMAT_ND);
        size_t begin = c.axes.empty() ? 0 : c.dims.size();
        for (auto axis : c.axes) {
            begin = std::min(begin, static_cast<size_t>(axis < 0 ? axis + c.dims.size() : axis));
        }
        if (std::find(c.dims.begin() + begin, c.dims.end(), -1) != c.dims.end()) {
            // Runtime gamma must be derived from X, never from external gamma:
            // its shape defines the normalized axes of the native RmsNorm.
            const auto gamma = node.GetInDataNodesAndPortIndexs(1);
            ASSERT_NE(gamma.first, nullptr);
            ASSERT_EQ(Type(*gamma.first), "Fill");
            const auto slice = gamma.first->GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(slice.first, nullptr);
            ASSERT_EQ(Type(*slice.first), "Slice");
            const auto shape = slice.first->GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(shape.first, nullptr);
            ASSERT_EQ(Type(*shape.first), "Shape");
            const auto shapeInput = shape.first->GetInDataNodesAndPortIndexs(0);
            const auto normInput = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(shapeInput.first, nullptr);
            ASSERT_NE(normInput.first, nullptr);
            ge::AscendString shapeSource;
            ge::AscendString normSource;
            ASSERT_EQ(shapeInput.first->GetName(shapeSource), ge::GRAPH_SUCCESS);
            ASSERT_EQ(normInput.first->GetName(normSource), ge::GRAPH_SUCCESS);
            EXPECT_EQ(shapeSource, normSource);
            EXPECT_EQ(shapeInput.second, normInput.second);
        }
    }
    EXPECT_EQ(norms, expectedFusion ? (c.repeat == 0 ? 1U : 2U) : 0U);
    size_t rstdOutputBegin = originalOutputs.size();
    size_t rstdOutputEnd = originalOutputs.size();
    if (c.exposeRstd) {
        // The builder appends rstd before any shared Cast or constant outputs.
        rstdOutputEnd -= (c.sharedCast ? 1U : 0U) + (c.sharedConstant ? 1U : 0U);
        const size_t rstdOutputs = c.duplicateRstd ? 2U : 1U;
        ASSERT_GE(rstdOutputEnd, rstdOutputs);
        rstdOutputBegin = rstdOutputEnd - rstdOutputs;
    }
    size_t outputIndex = 0;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "NetOutput") {
            continue;
        }
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            ASSERT_LT(outputIndex, originalOutputs.size());
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetInputDesc(i, desc), ge::GRAPH_SUCCESS);
            EXPECT_EQ(desc.GetDataType(), originalOutputs[outputIndex].GetDataType());
            EXPECT_EQ(desc.GetShape().GetDims(), originalOutputs[outputIndex].GetShape().GetDims());
            EXPECT_EQ(desc.GetFormat(), originalOutputs[outputIndex].GetFormat());
            if (expectedFusion && outputIndex >= rstdOutputBegin && outputIndex < rstdOutputEnd) {
                const auto producer = node.GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
                ASSERT_NE(producer.first, nullptr);
                EXPECT_EQ(Type(*producer.first), "RmsNorm");
                EXPECT_EQ(producer.second, 1);
            }
            ++outputIndex;
        }
    }
    EXPECT_EQ(outputIndex, originalOutputs.size());
    if (c.exposeRstd && c.control && expectedFusion) {
        // Both ends of this redundant internal control edge were replaced.
        EXPECT_TRUE(ControlEdges(*graph).empty());
    } else {
        EXPECT_EQ(ControlEdges(*graph), originalControls);
    }
    if (c.rootStream) {
        ASSERT_EQ(originalStreams.size(), 1U);
        EXPECT_EQ(StreamLabels(*graph), originalStreams);
    }
    if (!expectedFusion) {
        EXPECT_EQ(graph->GetAllNodes().size(), originalCount);
        EXPECT_EQ(Snapshot(*graph), originalGraph);
    }
    // A second invocation must not duplicate a successful fusion.
    EXPECT_EQ(RunPass(pass, graph), ge::GRAPH_NOT_CHANGED);
}

std::vector<Case> Cases()
{
    std::vector<Case> cases;
    for (int q = 0; q < 3; ++q) {
        for (int a = 0; a < 3; ++a) {
            for (int r = 0; r < 6; ++r) {
                Case c;
                c.square = q;
                c.mean = a;
                c.root = r;
                c.epsilon = 0;
                c.swaps = (q * 6 + a * 2 + r) % 16;
                c.name = "q" + std::to_string(q) + "a" + std::to_string(a) + "r" + std::to_string(r);
                cases.push_back(c);
            }
        }
    }
    for (int swap = 0; swap < 16; ++swap) {
        Case c;
        c.name = "swap" + std::to_string(swap);
        c.swaps = swap;
        c.mean = 1;
        cases.push_back(c);
    }
    for (int restore = 1; restore < 5; ++restore) {
        for (bool atRoot : {false, true}) {
            Case c;
            c.name = "restore" + std::to_string(restore) + (atRoot ? "root" : "mean");
            c.restore = restore;
            c.restoreAtRoot = atRoot;
            c.valid = false;
            cases.push_back(c);
        }
    }
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int casts = 1; casts < 4; ++casts) {
            Case c;
            c.name = "dtype" + std::to_string(dtype) + "casts" + std::to_string(casts);
            c.dtype = dtype;
            c.casts = casts;
            cases.push_back(c);
        }
    }
    auto add = [&](std::string name, auto change, bool valid = true) {
        Case c;
        c.name = std::move(name);
        change(c);
        c.valid = valid;
        cases.push_back(std::move(c));
    };
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int root = 0; root < 6; ++root) {
            for (int mean = 0; mean < 3; ++mean) {
                for (int casts = 0; casts < 4; ++casts) {
                    if (dtype == ge::DT_FLOAT && casts != 0) {
                        continue;
                    }
                    add(
                        "dual_output_d" + std::to_string(dtype) + "r" + std::to_string(root) + "m" +
                            std::to_string(mean) + "c" + std::to_string(casts),
                        [=](Case& c) {
                            c.dtype = dtype;
                            c.root = root;
                            c.mean = mean;
                            c.casts = casts;
                            c.exposeRstd = true;
                            c.typedConstants = true;
                            c.realDiv = true;
                            c.inferSource = true;
                        },
                        dtype == ge::DT_FLOAT || casts != 0);
                }
            }
        }
    }
    for (int root : {2, 4}) {
        for (int kind = 0; kind < 8; ++kind) {
            add("dual_sharing_r" + std::to_string(root) + "k" + std::to_string(kind), [=](Case& c) {
                c.root = root;
                c.exposeRstd = true;
                c.realDiv = true;
                c.inferSource = true;
                if (kind == 0) {
                    c.sharedConstant = true;
                } else if (kind <= 3) {
                    c.dtype = ge::DT_FLOAT16;
                    c.casts = 1;
                    c.sharedCast = true;
                    c.rootControl = kind == 1 ? 0 : kind - 1;
                    c.rootStream = true;
                } else if (kind == 4) {
                    c.gammaSource = 3;
                } else if (kind == 5) {
                    c.exposedReciprocal = true;
                } else if (kind == 6) {
                    c.duplicateRstd = true;
                } else {
                    c.control = true;
                }
            });
        }
        for (int kind = 0; kind < 5; ++kind) {
            add(
                "dual_boundary_r" + std::to_string(root) + "k" + std::to_string(kind),
                [=](Case& c) {
                    c.root = root;
                    c.exposeRstd = true;
                    c.realDiv = true;
                    c.inferSource = true;
                    if (kind == 0) {
                        c.dims = {-1, 64};
                    } else if (kind == 1) {
                        c.dims = {2, 4, 16};
                        c.gamma = {4, 16};
                        c.axes = {-2, -1};
                    } else if (kind == 2) {
                        c.gamma = {2, 64};
                    } else if (kind == 3) {
                        c.side = true;
                    } else {
                        c.exposedNumerator = 2.0F;
                    }
                },
                kind != 3 && (root < 4 || kind != 4));
        }
    }
    for (int mean = 0; mean < 3; ++mean) {
        for (int root = 0; root < 6; ++root) {
            add(
                "excluded_reduce_d_mean" + std::to_string(mean) + "root" + std::to_string(root),
                [=](Case& c) {
                    c.mean = mean;
                    c.root = root;
                    c.inferSource = true;
                },
                false);
        }
    }
    // E2/E3 are deliberately outside the updated scope. Exercise rejection
    // across every root and both AddV2 input orders without weakening E1 tests.
    for (int epsilon : {1, 2}) {
        for (int root = 0; root < 6; ++root) {
            for (int swaps : {0, 2}) {
                add(
                    "excluded_e" + std::to_string(epsilon + 1) + "r" + std::to_string(root) + "s" +
                        std::to_string(swaps),
                    [=](Case& c) {
                        c.epsilon = epsilon;
                        c.root = root;
                        c.swaps = swaps;
                        c.inferSource = true;
                    },
                    false);
            }
        }
    }
    add("interleaved_callbacks", [](Case&) {});
    for (const auto* mode : {"independent", "chain", "prefix", "mixed", "shared", "dual", "duplicate", "rejected"}) {
        for (int count : {1, 8, 32}) {
            add("schedule_" + std::string(mode) + "_" + std::to_string(count), [=](Case& c) {
                c.coverage = mode;
                c.repeat = count;
            });
        }
    }
    add("zero_mean_factor", [](Case&) {});
    for (const auto* name : {"stream_same", "stream_conflict", "stream_partial", "stream_wrong_type", "null_graph"}) {
        add(name, [](Case&) {});
    }
    add("multi_axis", [](Case& c) {
        c.dims = {2, 4, 16};
        c.gamma = {4, 16};
        c.axes = {-1, -2};
        c.tail = 2;
    });
    add("independent_candidates", [](Case& c) { c.repeat = 1; });
    add("chained_candidates", [](Case& c) { c.repeat = 2; });
    add("fp64", [](Case& c) { c.dtype = ge::DT_DOUBLE; }, false);
    add("integer", [](Case& c) { c.dtype = ge::DT_INT32; }, false);
    add("gamma_leading_one", [](Case& c) { c.gamma = {1, 64}; });
    add("dynamic_prefix", [](Case& c) { c.dims = {-1, 64}; });
    add("positive_axis", [](Case& c) { c.axes = {1}; });
    add("scalar_reduction", [](Case& c) {
        c.dims = {64};
        c.keep = false;
        c.inferSource = true;
    });
    add("provable_no_restore", [](Case& c) {
        c.dims = {1, 64};
        c.keep = false;
        c.inferSource = true;
    });
    add("shared_constant", [](Case& c) { c.sharedConstant = true; });
    for (int source : {1, 2, 3}) {
        add(
            "gamma_dependency_" + std::to_string(source),
            [=](Case& c) {
                c.casts = 1;
                c.square = 2;
                c.root = 2;
                c.realDiv = true;
                c.gammaSource = source;
                c.inferSource = true;
            },
            source == 3);
    }
    add("epsilon_ones", [](Case& c) { c.epsilonShape = {1, 1}; });
    add("zero_epsilon", [](Case& c) { c.eps = 0; });
    add("negative_epsilon", [](Case& c) { c.eps = -1e-5F; }, false);
    add("infinite_epsilon", [](Case& c) { c.eps = std::numeric_limits<float>::infinity(); }, false);
    add("nan_epsilon", [](Case& c) { c.eps = std::numeric_limits<float>::quiet_NaN(); }, false);
    add("runtime_epsilon", [](Case& c) { c.dynamicEpsilon = true; }, false);
    add(
        "near_square",
        [](Case& c) {
            c.square = 2;
            c.exponent = 1.9999F;
        },
        false);
    add(
        "near_rsqrt",
        [](Case& c) {
            c.root = 3;
            c.rootExponent = -0.4999F;
        },
        false);
    for (auto dtype : {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT}) {
        const int roundedDivisor = dtype == ge::DT_BF16 ? 257 : (dtype == ge::DT_FLOAT16 ? 2049 : 16777217);
        for (int mean : {1, 2}) {
            for (int width : {7, 8, roundedDivisor}) {
                const bool valid = mean == 1 ? (width == 8 || dtype == ge::DT_FLOAT) : width != roundedDivisor;
                add(
                    "mean_factor_" + std::to_string(dtype) + "_" + std::to_string(mean) + "_" + std::to_string(width),
                    [&](Case& c) {
                        c.dims = {2, width};
                        c.gamma = {width};
                        c.divisor = static_cast<float>(width);
                        c.mean = mean;
                        c.factorType = dtype;
                    },
                    valid);
            }
        }
    }
    add(
        "wrong_denominator",
        [](Case& c) {
            c.mean = 2;
            c.divisor = 128;
        },
        false);
    add(
        "wrong_reciprocal",
        [](Case& c) {
            c.mean = 1;
            c.divisor = 128;
        },
        false);
    add(
        "dynamic_sum",
        [](Case& c) {
            c.mean = 1;
            c.dims = {-1, 64};
        },
        false);
    add("non_tail_axis", [](Case& c) { c.axes = {0}; }, false);
    add("duplicate_axis", [](Case& c) {
        c.axes = {-1, -1};
        c.inferSource = true;
    });
    add("out_of_range_axis", [](Case& c) { c.axes = {2}; }, false);
    add("empty_axes", [](Case& c) { c.axes = {}; }, false);
    add("unproven_broadcast", [](Case& c) { c.keep = false; }, false);
    add("batch_gamma", [](Case& c) { c.gamma = {2, 64}; });
    add("wrong_gamma", [](Case& c) { c.gamma = {32}; }, false);
    add("wrong_gamma_prefix", [](Case& c) { c.gamma = {3, 64}; }, false);
    add("wrong_gamma_extra_rank", [](Case& c) { c.gamma = {1, 2, 32}; }, false);
    add("all_half_default_off", [](Case& c) { c.dtype = ge::DT_FLOAT16; }, false);
    add("all_bf16_default_off", [](Case& c) { c.dtype = ge::DT_BF16; }, false);
    add(
        "early_rstd_cast",
        [](Case& c) {
            c.dtype = ge::DT_FLOAT16;
            c.casts = 1;
            c.downcastScale = true;
        },
        false);
    add("unrelated_square_input", [](Case& c) { c.differentX = true; }, false);
    add("output_shape_change", [](Case& c) { c.wrongOutput = true; }, false);
    add("shared_statistics", [](Case& c) { c.side = true; }, false);
    add("duplicate_control_edge", [](Case& c) { c.control = true; });
    add("beta", [](Case& c) { c.beta = true; }, false);
    add(
        "beta_after_cast",
        [](Case& c) {
            c.dtype = ge::DT_FLOAT16;
            c.casts = 3;
            c.beta = true;
        },
        false);
    add(
        "independent_cast_target",
        [](Case& c) {
            c.dtype = ge::DT_FLOAT16;
            c.casts = 1;
            c.wrongNormalizedType = true;
        },
        true);
    for (int mean = 0; mean < 3; ++mean) {
        for (const auto* attr : {"false", "wrong_type"}) {
            add(
                "keepdims_attr_" + std::string(attr) + "_mean" + std::to_string(mean), [=](Case& c) { c.mean = mean; },
                false);
        }
    }
    // JD uses a shared FP32 Cast, Pow(2), ReduceMean, Add and R3/R5 RealDiv.
    // Even a single-row false graph with legal broadcasting is out of scope.
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int root : {2, 4}) {
            for (int gammaSwap : {0, 8}) {
                for (int normalizeSwap : {0, 4}) {
                    if (root == 4 && normalizeSwap != 0) {
                        continue;
                    }
                    for (bool keep : {true, false}) {
                        add(
                            "jd_r" + std::to_string(root + 1) + "_d" + std::to_string(dtype) + "_s" +
                                std::to_string(gammaSwap + normalizeSwap) + (keep ? "_keep" : "_no_keep"),
                            [=](Case& c) {
                                c.dtype = dtype;
                                c.dims = {1, 64};
                                c.square = 2;
                                c.root = root;
                                c.casts = 1;
                                c.realDiv = true;
                                c.swaps = gammaSwap + normalizeSwap;
                                c.keep = keep;
                                c.inferSource = true;
                            },
                            keep);
                    }
                }
            }
        }
    }
    // T2/T4 retain the rounding point before gamma. E1 accepts zero epsilon for
    // both low input dtypes; E2/E3 remain rejection regressions.
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int casts : {1, 2}) {
            for (int root = 0; root < 6; ++root) {
                for (int epsilon = 0; epsilon < 3; ++epsilon) {
                    for (int nonzero : {0, 1}) {
                        add(
                            "precision_guard_d" + std::to_string(dtype) + "c" + std::to_string(casts) + "r" +
                                std::to_string(root) + "e" + std::to_string(epsilon) + "p" + std::to_string(nonzero),
                            [=](Case& c) {
                                c.dtype = dtype;
                                c.casts = casts;
                                c.root = root;
                                c.epsilon = epsilon;
                                c.eps = nonzero ? 1e-5F : 0.0F;
                                c.realDiv = true;
                                c.inferSource = true;
                            },
                            true);
                    }
                }
            }
        }
    }
    // Zero epsilon does not depend on the source or output dtype.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int root = 0; root < 6; ++root) {
            for (int epsilon = 0; epsilon < 3; ++epsilon) {
                for (int nonzero : {0, 1}) {
                    add(
                        "zero_epsilon_guard_d" + std::to_string(dtype) + "r" + std::to_string(root) + "e" +
                            std::to_string(epsilon) + "p" + std::to_string(nonzero),
                        [=](Case& c) {
                            c.dtype = dtype;
                            c.casts = dtype == ge::DT_FLOAT ? 0 : 3;
                            c.root = root;
                            c.epsilon = epsilon;
                            c.eps = nonzero ? 1e-5F : -0.0F;
                            c.realDiv = true;
                            c.inferSource = true;
                        },
                        true);
                }
            }
        }
    }
    // IEEE boundaries, rather than a failing shape or runtime value, define
    // the epsilon guard. Keep normal-epsilon T0/T3 candidates fusible.
    const std::vector<float> epsilonBoundaries{
        std::numeric_limits<float>::denorm_min(), std::nextafter(std::numeric_limits<float>::min(), 0.0F),
        std::numeric_limits<float>::min(), std::nextafter(std::numeric_limits<float>::min(), 1.0F)};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int root = 0; root < 6; ++root) {
            for (int epsilon = 0; epsilon < 3; ++epsilon) {
                for (size_t index = 0; index < epsilonBoundaries.size(); ++index) {
                    add(
                        "epsilon_boundary_d" + std::to_string(dtype) + "r" + std::to_string(root) + "e" +
                            std::to_string(epsilon) + "v" + std::to_string(index),
                        [=](Case& c) {
                            c.dtype = dtype;
                            c.casts = dtype == ge::DT_FLOAT ? 0 : 3;
                            c.root = root;
                            c.epsilon = epsilon;
                            c.eps = epsilonBoundaries[index];
                            c.realDiv = true;
                            c.inferSource = true;
                        },
                        index >= 2);
                }
            }
        }
    }
    for (int casts : {1, 2}) {
        for (int root : {2, 4}) {
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0) {
                    continue;
                }
                add("fp32_identity_c" + std::to_string(casts) + "r" + std::to_string(root) + "s" +
                        std::to_string(swaps),
                    [=](Case& c) {
                        c.casts = casts;
                        c.square = 2;
                        c.root = root;
                        c.swaps = swaps;
                        c.realDiv = true;
                        c.inferSource = true;
                    });
            }
        }
    }
    auto extended = ExtendedUtCases();
    for (auto& c : extended) {
        c.name = "extended_" + c.name;
        cases.push_back(std::move(c));
    }
    ApplyKnownPrecisionRestrictions(cases);
    return cases;
}
INSTANTIATE_TEST_SUITE_P(Variants, RmsNormFusionPassTest, testing::ValuesIn(Cases()),
                         [](const testing::TestParamInfo<Case>& info) { return info.param.name; });
} // namespace

#else
TEST(RmsNormFusionPassTest, RequiresConstructiblePassContext)
{
    GTEST_SKIP() << "CANN 8.5 context construction requires the GE framework callback";
}
#endif
