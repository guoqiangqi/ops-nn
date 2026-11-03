/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <map>
#include <sstream>
#include "es_math_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/fusion/subgraph_boundary.h"
#include "../../../op_graph/fusion_pass/rms_norm_fusion_pass.h"

namespace {
thread_local int boundaryFailureCountdown = -1;
thread_local bool boundaryFailureTriggered = false;

class ScopedBoundaryFailure {
public:
    explicit ScopedBoundaryFailure(int successfulCalls)
    {
        boundaryFailureCountdown = successfulCalls;
        boundaryFailureTriggered = false;
    }
    ~ScopedBoundaryFailure()
    {
        boundaryFailureCountdown = -1;
        boundaryFailureTriggered = false;
    }
};
} // namespace

namespace ge::fusion {
// Interpose only in the UT executable, following the graph UT framework's RTLD_NEXT convention.
// Outside the scoped failure, every call delegates to the actual GE boundary implementation.
Status SubgraphInput::AddInput(const NodeIo& input)
{
    if (boundaryFailureCountdown == 0) {
        boundaryFailureTriggered = true;
        boundaryFailureCountdown = -1;
        return ge::GRAPH_FAILED;
    }
    if (boundaryFailureCountdown > 0) {
        --boundaryFailureCountdown;
    }
    using AddInputFn = Status (*)(SubgraphInput*, const NodeIo&);
    static const auto realAddInput = reinterpret_cast<AddInputFn>(
        dlsym(RTLD_NEXT, "_ZN2ge6fusion13SubgraphInput8AddInputERKNS0_6NodeIoE"));
    if (realAddInput == nullptr) {
        ADD_FAILURE() << "Cannot resolve the real GE SubgraphInput::AddInput";
        return ge::GRAPH_FAILED;
    }
    return realAddInput(this, input);
}
} // namespace ge::fusion

namespace {
using Dims = std::vector<int64_t>;
using ge::es::EsGraphBuilder;
using ge::es::EsTensorHolder;

struct Options {
    int square = 0;
    int mean = 0;
    int reciprocal = 0;
    int epsilonForm = 0;
    int adapter = 0;
    int precision = 0;
    int swap = 0;
    bool keep = true;
    ge::DataType low = ge::DT_FLOAT16;
    Dims shape{2, 3, 64};
    Dims gamma{64};
    Dims axes{-1};
    Dims epsilonShape{};
    float epsilon = 1e-5f;
    float exponent = 2.0f;
    float rootExponent = -0.5f;
    float denominator = 0.0f;
    bool dynamicEpsilon = false;
    bool sharedIntermediate = false;
    bool sharedScalar = false;
    bool beta = false;
    bool distinctX = false;
    bool reverseDiv = false;
};

std::string Type(const ge::GNode& node)
{
    ge::AscendString value;
    node.GetType(value);
    return value.GetString() == nullptr ? "" : value.GetString();
}

void Describe(const EsTensorHolder& tensor, ge::DataType dtype, const Dims& dims)
{
    ASSERT_NE(tensor.GetProducer(), nullptr);
    ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, dtype);
    desc.SetOriginShape(ge::Shape(dims));
    ASSERT_EQ(tensor.GetProducer()->UpdateOutputDesc(tensor.GetProducerOutIndex(), desc), ge::GRAPH_SUCCESS);
}

EsTensorHolder Constant(EsGraphBuilder& builder, float value, ge::DataType dtype, const Dims& dims = {})
{
    if (dtype == ge::DT_FLOAT) {
        return builder.CreateConstV2(std::vector<float>{value}, dims, dtype);
    }
    uint16_t bits = 0;
    if (dtype == ge::DT_FLOAT16) {
        const _Float16 half = static_cast<_Float16>(value);
        std::memcpy(&bits, &half, sizeof(bits));
    } else {
        uint32_t fp32;
        std::memcpy(&fp32, &value, sizeof(fp32));
        bits = static_cast<uint16_t>((fp32 + 0x7fffU + ((fp32 >> 16) & 1U)) >> 16);
    }
    return builder.CreateConstV2(std::vector<uint16_t>{bits}, dims, dtype);
}

struct Built {
    ge::GraphPtr graph;
    ge::GNode square;
    ge::GNode factor;
    ge::GNode mean;
    ge::GNode affine;
    ge::GNode input;
};

Built Build(const Options& o)
{
    using namespace ge::es;
    EsGraphBuilder builder("RmsNormFusionUT");
    const auto inputType = o.precision == 0 ? ge::DT_FLOAT : o.low;
    const auto computeType = o.precision == 1 ? o.low : ge::DT_FLOAT;
    const auto gammaType = (o.precision == 1 || o.precision == 2 || o.precision == 4) ? o.low : ge::DT_FLOAT;
    auto x = builder.CreateInput(0, "x", inputType, ge::FORMAT_ND, o.shape);
    auto gamma = builder.CreateInput(1, "gamma", gammaType, ge::FORMAT_ND, o.gamma);
    auto work = x;
    if (o.precision >= 2) {
        work = Cast(x, ge::DT_FLOAT);
        Describe(work, ge::DT_FLOAT, o.shape);
    }
    auto squareX = work;
    if (o.precision == 4 || o.distinctX) {
        auto source = o.distinctX ? builder.CreateInput(2, "different_x", inputType, ge::FORMAT_ND, o.shape) : x;
        squareX = o.precision == 0 ? source : Cast(source, ge::DT_FLOAT);
        Describe(squareX, computeType, o.shape);
    }
    auto q = o.square == 0 ? Square(squareX) :
             o.square == 1 ? Mul(squareX, squareX) :
                             Pow(squareX, Constant(builder, o.exponent, computeType));
    Describe(q, computeType, o.shape);
    Dims reduced;
    Dims restored = o.shape;
    int64_t count = 1;
    for (size_t i = 0; i < o.shape.size(); ++i) {
        bool reduce = false;
        for (auto axis : o.axes) {
            axis += axis < 0 ? static_cast<int64_t>(o.shape.size()) : 0;
            reduce = reduce || axis == static_cast<int64_t>(i);
        }
        if (reduce) {
            count *= o.shape[i];
            restored[i] = 1;
        }
        if (!reduce || o.keep) {
            reduced.push_back(reduce ? 1 : o.shape[i]);
        }
    }
    auto axes = builder.CreateVector(o.axes);
    auto mean = o.mean == 0 ? ReduceMean(q, axes, o.keep) : ReduceSum(q, axes, o.keep);
    Describe(mean, computeType, reduced);
    const auto reduceNode = *mean.GetProducer();
    if (o.mean != 0) {
        const float scale = o.denominator == 0 ? (o.mean == 1 ? 1.0f / count : static_cast<float>(count)) :
                                                 o.denominator;
        const auto c = Constant(builder, scale, computeType);
        mean = o.mean == 1 ? ((o.swap & 8) ? Mul(c, mean) : Mul(mean, c)) :
                             (o.reverseDiv ? RealDiv(c, mean) : RealDiv(mean, c));
        Describe(mean, computeType, reduced);
    }
    auto epsilon = o.dynamicEpsilon ? builder.CreateInput(2, "epsilon", computeType, ge::FORMAT_ND, {}) :
                                      Constant(builder, o.epsilon, computeType, o.epsilonShape);
    auto stable = o.epsilonForm == 2 ? Adds(mean, o.epsilon) :
                  o.epsilonForm == 1 ? AddV2(mean, epsilon) :
                                       ((o.swap & 1) ? Add(epsilon, mean) : Add(mean, epsilon));
    Describe(stable, computeType, reduced);
    auto factor = stable;
    if (o.reciprocal == 0) {
        factor = Rsqrt(stable);
    } else if (o.reciprocal == 3 || o.reciprocal == 5) {
        factor = Pow(stable, Constant(builder, o.reciprocal == 5 ? 0.5f : o.rootExponent, computeType));
    } else {
        factor = Sqrt(stable);
        Describe(factor, computeType, reduced);
        if (o.reciprocal == 1) {
            factor = Reciprocal(factor);
        } else if (o.reciprocal == 2) {
            factor = RealDiv(Constant(builder, 1.0f, computeType), factor);
        }
    }
    Describe(factor, computeType, reduced);
    if (o.adapter == 1) {
        factor = Reshape(factor, builder.CreateVector(restored));
        Describe(factor, computeType, restored);
    } else if (o.adapter == 2) {
        factor = Unsqueeze(factor, o.axes);
        Describe(factor, computeType, restored);
    } else if (o.adapter == 3) {
        factor = ExpandDims(factor, builder.CreateScalar(int64_t{-1}));
        Describe(factor, computeType, restored);
    }
    auto normalized = o.reciprocal >= 4 ? RealDiv(work, factor) :
                                          ((o.swap & 2) ? Mul(factor, work) : Mul(work, factor));
    Describe(normalized, computeType, o.shape);
    if (o.precision == 2 || o.precision == 4) {
        normalized = Cast(normalized, o.low);
        Describe(normalized, o.low, o.shape);
    }
    auto affine = (o.swap & 4) ? Mul(gamma, normalized) : Mul(normalized, gamma);
    Describe(affine, gammaType, o.shape);
    auto y = affine;
    if (o.precision == 3) {
        y = Cast(y, o.low);
        Describe(y, o.low, o.shape);
    }
    if (o.beta) {
        y = Add(y, Constant(builder, 0.5f, inputType));
        Describe(y, inputType, o.shape);
    }
    std::vector<EsTensorHolder> outputs{y};
    if (o.sharedIntermediate) {
        outputs.push_back(q);
    }
    if (o.sharedScalar) {
        outputs.push_back(epsilon);
    }
    Built built{nullptr, *q.GetProducer(), *factor.GetProducer(), reduceNode, *affine.GetProducer(), *x.GetProducer()};
    built.graph = builder.BuildAndReset(outputs);
    for (auto node : built.graph->GetAllNodes()) {
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            const auto source = node.GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
            if (source.first != nullptr) {
                ge::TensorDesc desc;
                EXPECT_EQ(source.first->GetOutputDesc(source.second, desc), ge::GRAPH_SUCCESS);
                EXPECT_EQ(node.UpdateInputDesc(static_cast<int32_t>(i), desc), ge::GRAPH_SUCCESS);
            }
        }
    }
    return built;
}

class TestPass : public ops::RmsNormFusionPass {
public:
    bool supported = true;
    bool low = false;
    mutable int checks = 0;
    mutable ge::GNode target;

protected:
    bool CheckTarget(const ge::GNode& node) const override
    {
        ++checks;
        target = node;
        return supported;
    }
    bool AllowLowPrecision() const override { return low; }
};

// Snapshot includes data/control edges, output descriptors and all original node identities.
std::string Snapshot(const ge::GraphPtr& graph)
{
    std::ostringstream out;
    for (const auto& node : graph->GetAllNodes()) {
        ge::AscendString name;
        node.GetName(name);
        out << name.GetString() << ':' << Type(node);
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            const auto src = node.GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
            if (src.first != nullptr) {
                src.first->GetName(name);
                out << '<' << i << ':' << name.GetString() << ':' << src.second;
            }
        }
        for (const auto& src : node.GetInControlNodes()) {
            src->GetName(name);
            out << '^' << name.GetString();
        }
        for (size_t i = 0; i < node.GetOutputsSize(); ++i) {
            ge::TensorDesc desc;
            node.GetOutputDesc(static_cast<int32_t>(i), desc);
            out << '>' << desc.GetDataType() << ':' << desc.GetFormat();
            for (auto dim : desc.GetShape().GetDims()) {
                out << ',' << dim;
            }
        }
        out << '\n';
    }
    return out.str();
}

void Check(Built built, bool fuse, bool compatible = false, bool supported = true)
{
    ASSERT_NE(built.graph, nullptr);
    const auto before = Snapshot(built.graph);
    ge::TensorDesc expected;
    for (const auto& node : built.graph->GetAllNodes()) {
        if (Type(node) == "NetOutput") {
            const auto source = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(source.first, nullptr);
            ASSERT_EQ(source.first->GetOutputDesc(source.second, expected), ge::GRAPH_SUCCESS);
        }
    }
    TestPass pass;
    pass.low = compatible;
    pass.supported = supported;
    ge::CustomPassContext context;
    context.SetPassName("RmsNormFusionPassUT");
    ASSERT_EQ(pass.Run(built.graph, context), fuse ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
    const auto error = context.GetErrorMessage();
    EXPECT_TRUE(error.GetString() == nullptr || error.GetString()[0] == '\0');
    size_t count = 0;
    for (const auto& node : built.graph->GetAllNodes()) {
        count += Type(node) == "RmsNorm";
        if (Type(node) == "NetOutput") {
            const auto src = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(src.first, nullptr);
            ge::TensorDesc actual;
            ASSERT_EQ(src.first->GetOutputDesc(src.second, actual), ge::GRAPH_SUCCESS);
            EXPECT_EQ(actual.GetShape().GetDims(), expected.GetShape().GetDims());
            EXPECT_EQ(actual.GetDataType(), expected.GetDataType());
            EXPECT_EQ(actual.GetFormat(), expected.GetFormat());
        }
    }
    EXPECT_EQ(count, fuse ? 1U : 0U);
    if (!fuse) {
        EXPECT_EQ(Snapshot(built.graph), before);
    } else {
        EXPECT_GT(pass.checks, 0);
        // Re-running must be a no-op.
        EXPECT_EQ(pass.Run(built.graph, context), ge::GRAPH_NOT_CHANGED);
    }
}

TEST(RmsNormFusionPassTest, FormulaVariantsAndCommutativeInputs)
{
    for (int q = 0; q < 3; ++q) {
        for (int a = 0; a < 3; ++a) {
            for (int r = 0; r < 6; ++r) {
                for (int swap : {0, 15}) {
                    SCOPED_TRACE(::testing::Message() << q << '/' << a << '/' << r << '/' << swap);
                    Options o;
                    o.square = q;
                    o.mean = a;
                    o.reciprocal = r;
                    o.swap = swap;
                    Check(Build(o), true);
                }
            }
        }
    }
}

TEST(RmsNormFusionPassTest, EpsilonForms)
{
    for (int form = 0; form < 3; ++form) {
        Options o;
        o.epsilonForm = form;
        o.epsilonShape = {1, 1, 1};
        Check(Build(o), true);
    }
    Options zero;
    zero.epsilon = 0;
    Check(Build(zero), true);
}

TEST(RmsNormFusionPassTest, TailAxesAndGammaReshape)
{
    for (const Dims& axes : {Dims{-2, -1}, Dims{2, 1}}) {
        Options o;
        o.axes = axes;
        o.gamma = {1, 3, 64};
        Check(Build(o), true);
    }
    Options o;
    o.gamma = {1, 1, 64};
    Check(Build(o), true);
    o.shape = {2, 3, 64, 1};
    o.axes = {-2, -1};
    o.gamma = {64, 1};
    Check(Build(o), true);
}

TEST(RmsNormFusionPassTest, KeepDimsRestoration)
{
    for (int adapter = 1; adapter <= 3; ++adapter) {
        SCOPED_TRACE(::testing::Message() << "adapter=" << adapter);
        Options o;
        o.keep = false;
        o.adapter = adapter;
        Check(Build(o), true);
    }
    Options scalar;
    scalar.shape = {64};
    scalar.keep = false;
    {
        SCOPED_TRACE("scalar");
        Check(Build(scalar), true);
    }
    Options ambiguous;
    ambiguous.keep = false;
    Check(Build(ambiguous), false);
}

TEST(RmsNormFusionPassTest, MixedPrecision)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int precision : {2, 3, 4}) {
            Options o;
            o.low = dtype;
            o.precision = precision;
            Check(Build(o), true);
        }
        Options low;
        low.low = dtype;
        low.precision = 1;
        Check(Build(low), false);
        Check(Build(low), true, true);
    }
}

TEST(RmsNormFusionPassTest, DynamicBatchOnlyForMean)
{
    Options o;
    o.shape = {-1, 3, 64};
    Check(Build(o), true);
    o.mean = 1;
    Check(Build(o), false);
    o.mean = 2;
    Check(Build(o), false);
}

TEST(RmsNormFusionPassTest, RejectUnprovableConstants)
{
    for (float eps : {-1e-5f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        Options o;
        o.epsilon = eps;
        Check(Build(o), false);
    }
    Options dynamic;
    dynamic.dynamicEpsilon = true;
    Check(Build(dynamic), false);
    Options power;
    power.square = 2;
    power.exponent = 1.9999f;
    Check(Build(power), false);
    power.exponent = 2.0f;
    power.reciprocal = 3;
    power.rootExponent = -0.4999f;
    Check(Build(power), false);
    Options denominator;
    denominator.mean = 2;
    denominator.denominator = 2 * 3 * 64;
    Check(Build(denominator), false);
    denominator.denominator = std::nextafter(64.0f, 65.0f);
    Check(Build(denominator), false);
    denominator.denominator = 64.0f;
    denominator.reverseDiv = true;
    Check(Build(denominator), false);
    denominator.mean = 1;
    denominator.denominator = std::nextafter(1.0f / 64, 1.0f);
    Check(Build(denominator), false);
}

TEST(RmsNormFusionPassTest, RejectInvalidAxesGammaAndShape)
{
    for (const auto& axes : {Dims{}, Dims{-1, -1}, Dims{3}, Dims{-4}, Dims{0, 2}, Dims{1}}) {
        Options o;
        o.axes = axes;
        Check(Build(o), false);
    }
    for (const auto& gamma : {Dims{2, 3, 64}, Dims{3, 64}, Dims{1}, Dims{32}, Dims{64, 1}}) {
        Options o;
        o.gamma = gamma;
        Check(Build(o), false);
    }
    Options empty;
    empty.shape = {0, 3, 64};
    Check(Build(empty), false);
    Options dynamic;
    dynamic.shape = {2, 3, -1};
    dynamic.gamma = {-1};
    Check(Build(dynamic), false);
}

TEST(RmsNormFusionPassTest, RejectOtherSourceAndLiveIntermediateAndBeta)
{
    Options o;
    o.distinctX = true;
    Check(Build(o), false);
    o.distinctX = false;
    o.sharedIntermediate = true;
    Check(Build(o), false);
    o.sharedIntermediate = false;
    o.beta = true;
    Check(Build(o), false);
}

TEST(RmsNormFusionPassTest, TargetCheckerCanVetoWithoutMutatingGraph) { Check(Build(Options{}), false, false, false); }

TEST(RmsNormFusionPassTest, PreserveSharedConstant)
{
    Options options;
    options.sharedScalar = true;
    auto built = Build(options);
    Check(built, true);
    for (const auto& node : built.graph->GetAllNodes()) {
        if (Type(node) == "NetOutput") {
            ASSERT_EQ(node.GetInputsSize(), 2U);
            const auto source = node.GetInDataNodesAndPortIndexs(1);
            ASSERT_NE(source.first, nullptr);
            EXPECT_EQ(Type(*source.first), "Const");
            ge::Tensor value;
            ASSERT_EQ(node.GetInputConstData(1, value), ge::GRAPH_SUCCESS);
            ASSERT_EQ(value.GetSize(), sizeof(float));
            float scalar;
            std::memcpy(&scalar, value.GetData(), sizeof(scalar));
            EXPECT_FLOAT_EQ(scalar, options.epsilon);
        }
    }
}

TEST(RmsNormFusionPassTest, RejectControlDependencies)
{
    auto built = Build(Options{});
    ASSERT_EQ(built.graph->AddControlEdge(built.input, built.square), ge::GRAPH_SUCCESS);
    Check(built, false);
}

TEST(RmsNormFusionPassTest, NullGraph)
{
    TestPass pass;
    ge::GraphPtr graph;
    ge::CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), ge::GRAPH_FAILED);
    ASSERT_NE(context.GetErrorMessage().GetString(), nullptr);
    EXPECT_STREQ(context.GetErrorMessage().GetString(), "RmsNorm fusion received a null graph");
}

TEST(RmsNormFusionPassTest, BoundaryInputFailureLeavesGraphUnchanged)
{
    // Exercise failure at the first edge and after a boundary has been partially populated.
    for (int successfulCalls : {0, 2}) {
        SCOPED_TRACE(successfulCalls);
        auto built = Build(Options{});
        const auto before = Snapshot(built.graph);
        TestPass pass;
        ge::CustomPassContext context;
        context.SetPassName("RmsNormBoundaryFailureUT");
        {
            ScopedBoundaryFailure failure(successfulCalls);
            EXPECT_EQ(pass.Run(built.graph, context), ge::GRAPH_FAILED);
            EXPECT_TRUE(boundaryFailureTriggered);
            EXPECT_EQ(pass.checks, 0);
            EXPECT_EQ(Snapshot(built.graph), before);
            ASSERT_NE(context.GetErrorMessage().GetString(), nullptr);
            EXPECT_STREQ(context.GetErrorMessage().GetString(), "RmsNorm boundary construction failed");
        }
        // Removing the injected failure must leave a usable, still-fusible original graph.
        Check(built, true);
    }
}

void Connect(ge::Graph& graph, ge::GNode source, int output, ge::GNode destination, int input)
{
    const auto old = destination.GetInDataNodesAndPortIndexs(input);
    if (old.first != nullptr) {
        ASSERT_EQ(graph.RemoveEdge(*old.first, old.second, destination, input), ge::GRAPH_SUCCESS);
    }
    ASSERT_EQ(graph.AddDataEdge(source, output, destination, input), ge::GRAPH_SUCCESS);
    ge::TensorDesc desc;
    ASSERT_EQ(source.GetOutputDesc(output, desc), ge::GRAPH_SUCCESS);
    ASSERT_EQ(destination.UpdateInputDesc(input, desc), ge::GRAPH_SUCCESS);
}

TEST(RmsNormFusionPassTest, RejectDifferentOutputPortsOfSameProducer)
{
    Options o;
    o.square = 1;
    auto built = Build(o);
    using Builder = ge::es::CompliantNodeBuilder;
    auto pair = Builder(built.graph.get())
                    .OpType("IdentityN")
                    .Name("two_outputs")
                    .IrDefInputsV2({{"x", Builder::kEsIrInputRequired, ""}})
                    .IrDefOutputsV2({{"a", Builder::kEsIrOutputRequired, ""}, {"b", Builder::kEsIrOutputRequired, ""}})
                    .Build();
    ge::TensorDesc desc;
    ASSERT_EQ(built.input.GetOutputDesc(0, desc), ge::GRAPH_SUCCESS);
    ASSERT_EQ(pair.UpdateOutputDesc(0, desc), ge::GRAPH_SUCCESS);
    ASSERT_EQ(pair.UpdateOutputDesc(1, desc), ge::GRAPH_SUCCESS);
    Connect(*built.graph, built.input, 0, pair, 0);
    Connect(*built.graph, pair, 0, built.square, 0);
    Connect(*built.graph, pair, 1, built.square, 1);
    Check(built, false);
}

TEST(RmsNormFusionPassTest, RejectReassociation)
{
    for (int form : {2, 3}) {
        auto built = Build(Options{});
        auto norm = *built.affine.GetInDataNodesAndPortIndexs(0).first;
        auto gamma = *built.affine.GetInDataNodesAndPortIndexs(1).first;
        if (form == 2) {
            Connect(*built.graph, gamma, 0, norm, 1);
            Connect(*built.graph, built.factor, 0, built.affine, 1);
        } else {
            Connect(*built.graph, built.factor, 0, norm, 0);
            Connect(*built.graph, gamma, 0, norm, 1);
            Connect(*built.graph, built.input, 0, built.affine, 1);
        }
        Check(built, false);
    }
}

TEST(RmsNormFusionPassTest, RejectRstdDowncast)
{
    Options o;
    o.precision = 2;
    auto built = Build(o);
    auto normCast = *built.affine.GetInDataNodesAndPortIndexs(0).first;
    auto norm = *normCast.GetInDataNodesAndPortIndexs(0).first;
    using Builder = ge::es::CompliantNodeBuilder;
    ge::AttrValue destination;
    destination.SetAttrValue(static_cast<int64_t>(ge::DT_FLOAT16));
    auto cast = Builder(built.graph.get())
                    .OpType("Cast")
                    .Name("rstd_downcast")
                    .IrDefInputsV2({{"x", Builder::kEsIrInputRequired, ""}})
                    .IrDefOutputsV2({{"y", Builder::kEsIrOutputRequired, ""}})
                    .IrDefAttrsV2({{"dst_type", Builder::kEsAttrRequired, "VT_INT", destination}})
                    .Build();
    ge::TensorDesc factor;
    ASSERT_EQ(built.factor.GetOutputDesc(0, factor), ge::GRAPH_SUCCESS);
    factor.SetDataType(ge::DT_FLOAT16);
    ASSERT_EQ(cast.UpdateOutputDesc(0, factor), ge::GRAPH_SUCCESS);
    Connect(*built.graph, built.factor, 0, cast, 0);
    Connect(*built.graph, cast, 0, norm, 1);
    Connect(*built.graph, built.input, 0, norm, 0);
    ge::TensorDesc low;
    ASSERT_EQ(built.input.GetOutputDesc(0, low), ge::GRAPH_SUCCESS);
    ASSERT_EQ(norm.UpdateOutputDesc(0, low), ge::GRAPH_SUCCESS);
    Connect(*built.graph, norm, 0, normCast, 0);
    Check(built, false);
}

TEST(RmsNormFusionPassTest, ExactNonPowerOfTwoReciprocal)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        Options o;
        o.precision = 1;
        o.low = dtype;
        o.shape = {2, 3, 63};
        o.gamma = {63};
        o.mean = 1;
        Check(Build(o), true, true);
    }
    Options o;
    o.shape = {2, 3, 63};
    o.gamma = {63};
    o.mean = 1;
    Check(Build(o), true);
}

TEST(RmsNormFusionPassTest, RejectUnsupportedDtypesAndFormat)
{
    for (const auto dtype : {ge::DT_DOUBLE, ge::DT_INT32}) {
        auto built = Build(Options{});
        for (auto node : built.graph->GetAllNodes()) {
            for (size_t i = 0; i < node.GetOutputsSize(); ++i) {
                ge::TensorDesc desc;
                node.GetOutputDesc(static_cast<int32_t>(i), desc);
                if (desc.GetDataType() == ge::DT_FLOAT) {
                    desc.SetDataType(dtype);
                    node.UpdateOutputDesc(static_cast<int32_t>(i), desc);
                }
            }
        }
        Check(built, false);
    }
    auto built = Build(Options{});
    ge::TensorDesc desc;
    built.input.GetOutputDesc(0, desc);
    desc.SetFormat(ge::FORMAT_NCHW);
    built.input.UpdateOutputDesc(0, desc);
    Check(built, false);
}
} // namespace
