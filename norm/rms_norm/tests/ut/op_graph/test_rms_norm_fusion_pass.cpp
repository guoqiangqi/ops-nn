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

void CheckRestoreAttributes(const Case& c)
{
    auto graph = Build(c);
    ASSERT_NE(graph, nullptr);
    bool changed = false;
    for (auto node : graph->GetAllNodes()) {
        const auto type = Type(node);
        if (type == "Reshape" && c.name == "restore_guard_partial_reshape") {
            int64_t axis = 1;
            ASSERT_EQ(node.SetAttr("axis", axis), ge::GRAPH_SUCCESS);
        } else if (type == "Reshape" && c.name == "restore_guard_num_axes") {
            int64_t numAxes = 1;
            ASSERT_EQ(node.SetAttr("num_axes", numAxes), ge::GRAPH_SUCCESS);
        } else if (type == "Reshape" || type == "ExpandDims") {
            auto source = node.GetInDataNodesAndPortIndexs(1).first;
            ASSERT_NE(source, nullptr);
            ge::Tensor value;
            ASSERT_EQ(source->GetAttr("value", value), ge::GRAPH_SUCCESS);
            Dims bad = type == "ExpandDims" ? Dims{0} : Dims{1, 2};
            if (c.name == "restore_guard_two_inferred")
                bad = {-1, -1};
            ge::Tensor replacement(value.GetTensorDesc(), reinterpret_cast<const uint8_t*>(bad.data()),
                                   bad.size() * sizeof(int64_t));
            ASSERT_EQ(source->SetAttr("value", replacement), ge::GRAPH_SUCCESS);
        } else if (type == "Unsqueeze" || type == "UnsqueezeV2") {
            Dims bad{0};
            ASSERT_EQ(node.SetAttr(type == "Unsqueeze" ? "axes" : "axis", bad), ge::GRAPH_SUCCESS);
        } else {
            continue;
        }
        changed = true;
    }
    ASSERT_TRUE(changed);
    // Descriptors still look like keepdims. The pass must also prove the actual
    // operator attributes/constant arguments, without changing a rejected graph.
    const auto before = Snapshot(*graph);
    ops::RmsNormFusionPass pass;
    EXPECT_EQ(pass.RunGraph(graph), ge::GRAPH_NOT_CHANGED);
    EXPECT_EQ(Snapshot(*graph), before);
}

TEST_P(RmsNormFusionPassTest, Contract)
{
    const auto& c = GetParam();
    if (c.name.rfind("restore_guard_", 0) == 0) {
        CheckRestoreAttributes(c);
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
    auto graph = Build(c);
    ASSERT_NE(graph, nullptr);
    if (c.inferSource) {
        // These regression graphs must be valid according to the real SDK,
        // rather than passing solely because the fixture populated descriptors.
        const std::vector<ge::Shape> inputs{ge::Shape(c.dims), ge::Shape(c.gamma)};
        ASSERT_EQ(ge::GeUtils::InferShape(*graph, inputs), ge::GRAPH_SUCCESS);
    }
    const auto originalCount = graph->GetAllNodes().size();
    const auto originalGraph = Snapshot(*graph);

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
        EXPECT_EQ(y.GetDataType(), c.casts == 3 ? ge::DT_FLOAT : c.dtype);
        EXPECT_EQ(y.GetFormat(), ge::FORMAT_ND);
    }
    EXPECT_EQ(norms, expectedFusion ? (c.repeat == 0 ? 1U : 2U) : 0U);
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
                c.epsilon = (q + a + r) % 3;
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
    add("interleaved_callbacks", [](Case&) {});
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
    });
    add("provable_no_restore", [](Case& c) {
        c.dims = {1, 64};
        c.keep = false;
    });
    add("shared_constant", [](Case& c) { c.sharedConstant = true; });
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
    add("duplicate_axis", [](Case& c) { c.axes = {-1, -1}; }, false);
    add("out_of_range_axis", [](Case& c) { c.axes = {2}; }, false);
    add("empty_axes", [](Case& c) { c.axes = {}; }, false);
    add("unproven_broadcast", [](Case& c) { c.keep = false; }, false);
    add("batch_gamma", [](Case& c) { c.gamma = {2, 64}; }, false);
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
    add("control_edge", [](Case& c) { c.control = true; }, false);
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
        "different_cast_target",
        [](Case& c) {
            c.dtype = ge::DT_FLOAT16;
            c.casts = 1;
            c.wrongNormalizedType = true;
        },
        false);
    for (const auto& name : {"partial_reshape", "num_axes", "reshape_target", "two_inferred"})
        add(std::string("restore_guard_") + name, [](Case& c) { c.restore = 1; }, false);
    for (int restore = 2; restore <= 4; ++restore)
        add("restore_guard_axes_" + std::to_string(restore), [=](Case& c) { c.restore = restore; }, false);
    auto extended = ExtendedUtCases();
    for (auto& c : extended) {
        c.name = "extended_" + c.name;
        cases.push_back(std::move(c));
    }
    return cases;
}
INSTANTIATE_TEST_SUITE_P(Variants, RmsNormFusionPassTest, testing::ValuesIn(Cases()),
                         [](const testing::TestParamInfo<Case>& info) { return info.param.name; });
} // namespace
