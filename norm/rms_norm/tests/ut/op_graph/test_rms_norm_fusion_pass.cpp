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
#include "../../../op_graph/fusion_pass/rms_norm_fusion_pass.h"

#include <cmath>
#include <limits>
#include <cstdlib>
#include <dlfcn.h>
#include <sstream>
#include <set>
#include <fstream>
#include "ge/ge_api.h"
#include "ge/ge_utils.h"
#include "../../common/rms_norm_fusion_cases.h"

namespace {
using namespace rms_norm_test;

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
            for (auto dim : desc.GetShape().GetDims())
                stream << dim << ',';
            stream << desc.GetDataType() << ':' << desc.GetFormat() << ';';
        }
        for (size_t i = 0; i < node.GetOutputsSize(); ++i) {
            ge::TensorDesc desc;
            node.GetOutputDesc(i, desc);
            for (auto dim : desc.GetShape().GetDims())
                stream << dim << ',';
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
        if (!node.HasAttr("_user_stream_label"))
            continue;
        ge::AscendString name;
        ge::AscendString label;
        node.GetName(name);
        if (node.GetAttr("_user_stream_label", label) == ge::GRAPH_SUCCESS)
            labels.emplace(name.GetString(), label.GetString());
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
            if (!std::ifstream(path).good() && std::string(library) == "libes_nn.so")
                continue;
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
        const auto status = pass.RunGraph(graph);
        EXPECT_TRUE(status == ge::SUCCESS || status == ge::GRAPH_NOT_CHANGED);
        size_t count = 0;
        for (const auto& node : graph->GetAllNodes()) {
            if (Type(node) != "RmsNorm")
                continue;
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
    ASSERT_EQ(pass.RunGraph(graph), valid ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
    if (!valid) {
        EXPECT_EQ(Snapshot(*graph), before);
    } else {
        size_t norms = 0;
        size_t arithmetic = 0;
        for (const auto& node : graph->GetAllNodes()) {
            const auto type = Type(node);
            if (type != "RmsNorm" && type != "Cast" && type != "Mul")
                continue;
            ge::AscendString label;
            ASSERT_EQ(node.GetAttr("_user_stream_label", label), ge::GRAPH_SUCCESS);
            EXPECT_STREQ(label.GetString(), "stream_a");
            norms += type == "RmsNorm";
            ++arithmetic;
        }
        EXPECT_EQ(norms, 1U);
        EXPECT_EQ(arithmetic, 1U);
    }
    EXPECT_EQ(pass.RunGraph(graph), ge::GRAPH_NOT_CHANGED);
}

void CheckKeepdimsAttributes(const Case& c)
{
    auto graph = Build(c);
    ASSERT_NE(graph, nullptr);
    bool changed = false;
    for (auto node : graph->GetAllNodes()) {
        const auto type = Type(node);
        if (type != "ReduceMean" && type != "ReduceSum" && type != "ReduceMeanD" && type != "ReduceSumD")
            continue;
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
    EXPECT_EQ(pass.RunGraph(graph), ge::GRAPH_NOT_CHANGED);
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
    EXPECT_EQ(pass.RunGraph(graph), ge::GRAPH_NOT_CHANGED);
    EXPECT_EQ(Snapshot(*graph), before);
}

TEST_P(RmsNormFusionPassTest, Contract)
{
    const auto& c = GetParam();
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
        EXPECT_EQ(pass.RunGraph(graph), ge::FAILED);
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
    if (c.inferSource) {
        // These regression graphs must be valid according to the real SDK,
        // rather than passing solely because the fixture populated descriptors.
        std::vector<ge::Shape> inputs{ge::Shape(c.dims), ge::Shape(c.gamma)};
        if (c.residual)
            inputs.emplace_back(c.residualShape.empty() ? c.dims : c.residualShape);
        ASSERT_EQ(ge::GeUtils::InferShape(*graph, inputs), ge::GRAPH_SUCCESS);
    }
    const auto originalCount = graph->GetAllNodes().size();
    const auto originalGraph = Snapshot(*graph);
    const auto originalControls = ControlEdges(*graph);
    const auto originalStreams = StreamLabels(*graph);
    std::vector<ge::TensorDesc> originalOutputs;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "NetOutput")
            continue;
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetInputDesc(i, desc), ge::GRAPH_SUCCESS);
            originalOutputs.push_back(desc);
        }
    }

    const bool expectedFusion = c.valid && ExpectedPlatformEnabled();
    ops::RmsNormFusionPass pass;
    ASSERT_EQ(pass.RunGraph(graph), expectedFusion ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
    size_t norms = 0;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "RmsNorm")
            continue;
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
    size_t outputIndex = 0;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "NetOutput")
            continue;
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            ASSERT_LT(outputIndex, originalOutputs.size());
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetInputDesc(i, desc), ge::GRAPH_SUCCESS);
            EXPECT_EQ(desc.GetDataType(), originalOutputs[outputIndex].GetDataType());
            EXPECT_EQ(desc.GetShape().GetDims(), originalOutputs[outputIndex].GetShape().GetDims());
            EXPECT_EQ(desc.GetFormat(), originalOutputs[outputIndex].GetFormat());
            ++outputIndex;
        }
    }
    EXPECT_EQ(outputIndex, originalOutputs.size());
    EXPECT_EQ(ControlEdges(*graph), originalControls);
    if (c.rootStream) {
        ASSERT_EQ(originalStreams.size(), 1U);
        EXPECT_EQ(StreamLabels(*graph), originalStreams);
    }
    if (!expectedFusion) {
        EXPECT_EQ(graph->GetAllNodes().size(), originalCount);
        EXPECT_EQ(Snapshot(*graph), originalGraph);
    }
    // A second invocation must not duplicate a successful fusion.
    EXPECT_EQ(pass.RunGraph(graph), ge::GRAPH_NOT_CHANGED);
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
    // E2/E3 are deliberately outside the updated scope. Exercise rejection
    // across every root and both AddV2 input orders without weakening E1 tests.
    for (int epsilon : {1, 2})
        for (int root = 0; root < 6; ++root)
            for (int swaps : {0, 2})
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
    add("interleaved_callbacks", [](Case&) {});
    add("zero_mean_factor", [](Case&) {});
    for (const auto* name : {"stream_same", "stream_conflict", "stream_partial", "stream_wrong_type", "null_graph"})
        add(name, [](Case&) {});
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
    for (int source : {1, 2, 3})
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
    for (int mean = 0; mean < 3; ++mean)
        for (const auto* attr : {"false", "wrong_type"})
            add(
                "keepdims_attr_" + std::string(attr) + "_mean" + std::to_string(mean), [=](Case& c) { c.mean = mean; },
                false);
    // JD uses a shared FP32 Cast, Pow(2), ReduceMean, Add and R3/R5 RealDiv.
    // Even a single-row false graph with legal broadcasting is out of scope.
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16})
        for (int root : {2, 4})
            for (int gammaSwap : {0, 8})
                for (int normalizeSwap : {0, 4}) {
                    if (root == 4 && normalizeSwap != 0)
                        continue;
                    for (bool keep : {true, false})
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
    // T2/T4 retain the rounding point before gamma. E1 also accepts zero
    // epsilon for FP16 input; BF16 zero and E2/E3 remain rejection regressions.
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16})
        for (int casts : {1, 2})
            for (int root = 0; root < 6; ++root)
                for (int epsilon = 0; epsilon < 3; ++epsilon)
                    for (int nonzero : {0, 1})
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
                            nonzero != 0 || dtype == ge::DT_FLOAT16);
    // Input dtype, rather than output dtype, controls the zero-epsilon exception.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (int root = 0; root < 6; ++root)
            for (int epsilon = 0; epsilon < 3; ++epsilon)
                for (int nonzero : {0, 1})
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
                        nonzero != 0 || dtype == ge::DT_FLOAT16);
    // IEEE boundaries, rather than a failing shape or runtime value, define
    // the epsilon guard. Keep normal-epsilon T0/T3 candidates fusible.
    const std::vector<float> epsilonBoundaries{
        std::numeric_limits<float>::denorm_min(), std::nextafter(std::numeric_limits<float>::min(), 0.0F),
        std::numeric_limits<float>::min(), std::nextafter(std::numeric_limits<float>::min(), 1.0F)};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (int root = 0; root < 6; ++root)
            for (int epsilon = 0; epsilon < 3; ++epsilon)
                for (size_t index = 0; index < epsilonBoundaries.size(); ++index)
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
    for (int casts : {1, 2})
        for (int root : {2, 4})
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0)
                    continue;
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
