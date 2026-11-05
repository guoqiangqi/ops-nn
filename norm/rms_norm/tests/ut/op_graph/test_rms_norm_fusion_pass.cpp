/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 图合约 UT：检验 pass 对真实 GE 图的改写、拒绝和幂等行为，不运行 NPU 数值计算。
// 数值等价性由 tests/st/fusion_pass 的 TTK 链路验证。详见 test_rms_norm_fusion_pass.cpp.guide.md。
#include <gtest/gtest.h>
#include "../../../op_graph/fusion_pass/rms_norm_fusion_pass.h"

#include <cmath>
#include <limits>
#include <cstdlib>
#include <dlfcn.h>
#include <sstream>
#include <fstream>
#include "ge/ge_api.h"
#include "../../common/rms_norm_fusion_cases.h"

namespace {
using namespace rms_norm_test;

// 把节点、连线、描述符和控制依赖序列化，拒绝融合时逐项比较，防止图被悄悄改坏。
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
// 全部参数化用例共用一次 GE 初始化，使用真实 registry 和目标能力检查器。
class RmsNormFusionPassTest : public testing::TestWithParam<Case> {
protected:
    static void SetUpTestSuite()
    {
        // Exercise the real GE infer-shape registry and target capability checker.
        // The repository generates a subset ES library. GEInitialize also loads
        // installed passes, which require the full SDK's ES symbol set.
        // 先加载 SDK 完整 ES 库，避免仓库 UT 的裁剪版接口缺少 GE 内置插件需要的符号。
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

// 同一基类实例跨图调用，检查 shape/epsilon 不串用，不在测试端构造 context。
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
            EXPECT_FLOAT_EQ(epsilon, index == 0 ? a.eps : b.eps);
            ge::TensorDesc desc;
            ASSERT_EQ(node.GetOutputDesc(0, desc), ge::GRAPH_SUCCESS);
            EXPECT_EQ(desc.GetShape().GetDims(), index == 0 ? a.dims : b.dims);
        }
        EXPECT_EQ(count, 1U);
    }
}

void CheckExecutionAttributes(const std::string& name)
{
    Case c;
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
    const bool valid = name == "stream_same";
    ASSERT_EQ(pass.RunGraph(graph), valid ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
    if (!valid) {
        EXPECT_EQ(Snapshot(*graph), before);
    } else {
        size_t norms = 0;
        for (const auto& node : graph->GetAllNodes()) {
            if (Type(node) != "RmsNorm")
                continue;
            ge::AscendString label;
            ASSERT_EQ(node.GetAttr("_user_stream_label", label), ge::GRAPH_SUCCESS);
            EXPECT_STREQ(label.GetString(), "stream_a");
            ++norms;
        }
        EXPECT_EQ(norms, 1U);
    }
    EXPECT_EQ(pass.RunGraph(graph), ge::GRAPH_NOT_CHANGED);
}

// 每个 Case 都检查是否改图、RmsNorm 数量及属性；拒绝图必须原样保留，第二次运行不得重复融合。
TEST_P(RmsNormFusionPassTest, Contract)
{
    const auto& c = GetParam();
    if (c.name.rfind("stream_", 0) == 0) {
        CheckExecutionAttributes(c.name);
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
    const auto originalCount = graph->GetAllNodes().size();
    const auto originalGraph = Snapshot(*graph);

    ops::RmsNormFusionPass pass;
    ASSERT_EQ(pass.RunGraph(graph), c.valid ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED);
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
    EXPECT_EQ(pass.RunGraph(graph), ge::GRAPH_NOT_CHANGED);
}

// 基础定向用例与公共扩展矩阵汇总到同一个测试套件，覆盖正例、反例和边界形态。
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
    auto extended = ExtendedUtCases();
    for (auto& c : extended) {
        c.name = "extended_" + c.name;
        cases.push_back(std::move(c));
    }
    return cases;
}
// 用 Case.name 生成可读的测试名，失败日志可直接反查具体图形态。
INSTANTIATE_TEST_SUITE_P(Variants, RmsNormFusionPassTest, testing::ValuesIn(Cases()),
                         [](const testing::TestParamInfo<Case>& info) { return info.param.name; });
} // namespace
