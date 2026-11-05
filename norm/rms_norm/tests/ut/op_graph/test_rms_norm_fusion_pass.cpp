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

#if defined(GE_COMPILER_VERSION_NUM) && (GE_COMPILER_VERSION_NUM >= 90100000U)
#include <cmath>
#include <limits>
#include <cstdlib>
#include <dlfcn.h>
#include <sstream>
#include "ge/ge_api.h"
#include "ge/fusion/pattern_matcher.h"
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
            ASSERT_NE(dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL), nullptr) << dlerror();
        }
        const char* soc = std::getenv("RMSNORM_TEST_SOC");
        const std::map<ge::AscendString, ge::AscendString> options{
            {"ge.socVersion", soc == nullptr ? "Ascend950PR_9579" : soc}};
        ASSERT_EQ(ge::GEInitialize(options), ge::SUCCESS);
    }

    static void TearDownTestSuite() { EXPECT_EQ(ge::GEFinalize(), ge::SUCCESS); }
};

class ExposedRmsNormPass : public ops::RmsNormFusionPass {
public:
    using ops::RmsNormFusionPass::MeetRequirements;
    using ops::RmsNormFusionPass::Patterns;
    using ops::RmsNormFusionPass::Replacement;
};

void CheckInterleavedCallbacks()
{
    Case a;
    a.name = "interleaved_a";
    Case b;
    b.name = "interleaved_b";
    b.dims = {3, 32};
    b.gamma = {32};
    b.eps = 0.125F;
    auto graphA = Build(a);
    auto graphB = Build(b);
    ASSERT_NE(graphA, nullptr);
    ASSERT_NE(graphB, nullptr);
    const auto beforeA = Snapshot(*graphA);
    const auto beforeB = Snapshot(*graphB);
    ExposedRmsNormPass pass;
    auto patternsA = pass.Patterns();
    auto patternsB = pass.Patterns();
    ASSERT_FALSE(patternsA.empty());
    ASSERT_FALSE(patternsB.empty());
    ge::fusion::PatternMatcher matcherA(std::move(patternsA[0]), graphA);
    ge::fusion::PatternMatcher matcherB(std::move(patternsB[0]), graphB);
    auto matchA = matcherA.MatchNext();
    auto matchB = matcherB.MatchNext();
    ASSERT_NE(matchA, nullptr);
    ASSERT_NE(matchB, nullptr);
    ge::CustomPassContext context;
    ASSERT_TRUE(pass.MeetRequirements(matchA, context));
    ASSERT_TRUE(pass.MeetRequirements(matchB, context));
    EXPECT_FALSE(pass.MeetRequirements(nullptr, context));
    for (int index : {0, 1, 0}) {
        auto replacement = pass.Replacement(index == 0 ? matchA : matchB, context);
        ASSERT_NE(replacement, nullptr);
        size_t count = 0;
        for (const auto& node : replacement->GetAllNodes()) {
            if (Type(node) != "RmsNorm")
                continue;
            ++count;
            float epsilon = -1;
            ASSERT_EQ(node.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
            EXPECT_FLOAT_EQ(epsilon, index == 0 ? a.eps : b.eps);
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetOutputDesc(0, desc), ge::GRAPH_SUCCESS);
            EXPECT_EQ(desc.GetShape().GetDims(), index == 0 ? a.dims : b.dims);
        }
        EXPECT_EQ(count, 1U);
    }
    EXPECT_EQ(Snapshot(*graphA), beforeA);
    EXPECT_EQ(Snapshot(*graphB), beforeB);
}

TEST_P(RmsNormFusionPassTest, Contract)
{
    const auto& c = GetParam();
    if (c.name == "interleaved_callbacks") {
        CheckInterleavedCallbacks();
        return;
    }
    auto graph = Build(c);
    ASSERT_NE(graph, nullptr);
    const auto originalCount = graph->GetAllNodes().size();
    const auto originalGraph = Snapshot(*graph);
    ge::CustomPassContext context;
    context.SetPassName("RmsNormFusionPass");
    ops::RmsNormFusionPass pass;
    ASSERT_EQ(pass.Run(graph, context), c.valid ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
    size_t norms = 0;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "RmsNorm")
            continue;
        ++norms;
        float epsilon = -1;
        ASSERT_EQ(node.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
        EXPECT_FLOAT_EQ(epsilon, c.eps);
        ge::TensorDesc y;
        ASSERT_EQ(node.GetOutputDesc(0, y), ge::GRAPH_SUCCESS);
        EXPECT_EQ(y.GetShape().GetDims(), c.dims);
        EXPECT_EQ(y.GetDataType(), c.casts == 3 ? ge::DT_FLOAT : c.dtype);
        EXPECT_EQ(y.GetFormat(), ge::FORMAT_ND);
    }
    EXPECT_EQ(norms, c.valid ? (c.repeat == 0 ? 1U : 2U) : 0U);
    if (!c.valid) {
        EXPECT_EQ(graph->GetAllNodes().size(), originalCount);
        EXPECT_EQ(Snapshot(*graph), originalGraph);
    }
    // A second invocation must not duplicate a successful fusion.
    EXPECT_EQ(pass.Run(graph, context), ge::GRAPH_NOT_CHANGED);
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
#else
TEST(RmsNormFusionPassTest, RequiresPatternFusionPassV2)
{
    GTEST_SKIP() << "RmsNormFusionPass requires GE compiler 9.1 or newer";
}
#endif // GE_COMPILER_VERSION_NUM >= 90100000U
