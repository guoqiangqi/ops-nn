/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "es_nn_ops.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"

// 必须放在其它头之后：该头 include guard 含连字符，会污染宏 GE（详见被测 .h 的说明）。
#include "version/ge-compiler_version.h"

#include "../../../op_graph/fusion_pass/inplace_add_layer_norm_fusion_pass.h"

#if GE_COMPILER_VERSION_NUM >= 90100000

using namespace fe;
using namespace ge;
using namespace ops;

namespace {
constexpr float kEpsilon = 0.00001f;

// 与被测 pass 的 MakePattern 中 CreateInputs 的声明顺序保持一致
constexpr int64_t kX1InputIdx = 0;
constexpr int64_t kX2InputIdx = 1;
constexpr int64_t kGammaInputIdx = 2;
constexpr int64_t kBetaInputIdx = 3;
constexpr int64_t kBiasInputIdx = 4;

// 32MB，使 IsShapeSupport 的 L2 判据有确定的参照
constexpr int64_t kL2Size = 33554432;

class ZInplaceAddLayerNormFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetPlatform("Ascend950"); }

    // mock 平台：short soc 供 IsSupportedPlatform，l2_size 供 IsShapeSupport
    static void SetPlatform(const std::string& soc, int64_t l2_size = kL2Size)
    {
        PlatformInfo platform_info;
        OptionalInfo optional_info;
        platform_info.soc_info.ai_core_cnt = 64;
        platform_info.str_info.short_soc_version = soc;
        optional_info.soc_version = soc;
        PlatformInfoManager::Instance().platform_info_map_[soc] = platform_info;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optional_info);

        // PlatFormInfos 这一路供 IsShapeSupport 取 l2_size。
        // 注意 PlatFormInfos / OptionalInfos 都是 pimpl，必须先 Init() 再用，
        // 且 OptionalInfos 要带上 soc_version，否则 GetPlatformInfoWithOutSocVersion 查不到对应条目。
        PlatFormInfos platform_infos;
        platform_infos.Init();
        std::map<std::string, std::string> soc_infos = {{"l2_size", std::to_string(l2_size)}};
        platform_infos.SetPlatformRes("SoCInfo", soc_infos);
        PlatformInfoManager::Instance().platform_infos_map_[soc] = platform_infos;

        OptionalInfos optional_infos;
        optional_infos.Init();
        optional_infos.SetSocVersion(soc);
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optional_infos);
    }

    // 构造一张含 AddLayerNorm 节点的图。with_bias 控制是否带可选的 bias 输入。
    static std::shared_ptr<Graph> BuildGraph(const std::vector<int64_t>& x_shape,
                                             const std::vector<int64_t>& gamma_shape, bool with_bias = false,
                                             DataType x_dtype = DT_FLOAT16, DataType gamma_dtype = DT_FLOAT16,
                                             bool additional_output = false, float epsilon = kEpsilon)
    {
        auto graph_builder = es::EsGraphBuilder("inplace_add_layer_norm_fusion_test");
        auto x1 = graph_builder.CreateInput(kX1InputIdx, "x1", x_dtype, FORMAT_ND, x_shape);
        auto x2 = graph_builder.CreateInput(kX2InputIdx, "x2", x_dtype, FORMAT_ND, x_shape);
        auto gamma = graph_builder.CreateInput(kGammaInputIdx, "gamma", gamma_dtype, FORMAT_ND, gamma_shape);
        auto beta = graph_builder.CreateInput(kBetaInputIdx, "beta", gamma_dtype, FORMAT_ND, gamma_shape);

        es::AddLayerNormOutput add_ln;
        if (with_bias) {
            auto bias = graph_builder.CreateInput(kBiasInputIdx, "bias", gamma_dtype, FORMAT_ND, gamma_shape);
            add_ln = es::AddLayerNorm(x1, x2, gamma, beta, bias, epsilon, additional_output);
            UpdateInputDesc(add_ln.y, 4, gamma_dtype, gamma_shape);
        } else {
            add_ln = es::AddLayerNorm(x1, x2, gamma, beta, nullptr, epsilon, additional_output);
        }

        // es 建图不会填 desc，需显式补齐 dtype/shape，否则准入校验取不到正确信息
        UpdateInputDesc(add_ln.y, 0, x_dtype, x_shape);
        UpdateInputDesc(add_ln.y, 1, x_dtype, x_shape);
        UpdateInputDesc(add_ln.y, 2, gamma_dtype, gamma_shape);
        UpdateInputDesc(add_ln.y, 3, gamma_dtype, gamma_shape);
        UpdateOutputDesc(add_ln.y, 0, x_dtype, x_shape);
        UpdateOutputDesc(add_ln.mean, 1, DT_FLOAT, x_shape);
        UpdateOutputDesc(add_ln.rstd, 2, DT_FLOAT, x_shape);
        UpdateOutputDesc(add_ln.x, 3, x_dtype, x_shape);

        return graph_builder.BuildAndReset({add_ln.y, add_ln.mean, add_ln.rstd, add_ln.x});
    }

    // 构造 x1 被 AddLayerNorm 之外的节点也消费的图，用于验证"输入独占性"校验的拒绝方向。
    // x1 同时喂给 AddLayerNorm 和一个 Abs，此时对 x1 原地写回会踩踏 Abs 的输入。
    static std::shared_ptr<Graph> BuildGraphWithSharedX1(const std::vector<int64_t>& x_shape,
                                                         const std::vector<int64_t>& gamma_shape,
                                                         DataType x_dtype = DT_FLOAT16,
                                                         DataType gamma_dtype = DT_FLOAT16)
    {
        auto graph_builder = es::EsGraphBuilder("inplace_add_layer_norm_shared_x1_test");
        auto x1 = graph_builder.CreateInput(kX1InputIdx, "x1", x_dtype, FORMAT_ND, x_shape);
        auto x2 = graph_builder.CreateInput(kX2InputIdx, "x2", x_dtype, FORMAT_ND, x_shape);
        auto gamma = graph_builder.CreateInput(kGammaInputIdx, "gamma", gamma_dtype, FORMAT_ND, gamma_shape);
        auto beta = graph_builder.CreateInput(kBetaInputIdx, "beta", gamma_dtype, FORMAT_ND, gamma_shape);

        auto add_ln = es::AddLayerNorm(x1, x2, gamma, beta, nullptr, kEpsilon, false);
        // 第二个消费者：x1 同时喂给一个 LayerNorm，使 x1 的消费者数 > 1
        auto other_ln = es::LayerNorm(x1, gamma, beta, 0, 0, kEpsilon);

        UpdateInputDesc(add_ln.y, 0, x_dtype, x_shape);
        UpdateInputDesc(add_ln.y, 1, x_dtype, x_shape);
        UpdateInputDesc(add_ln.y, 2, gamma_dtype, gamma_shape);
        UpdateInputDesc(add_ln.y, 3, gamma_dtype, gamma_shape);
        UpdateOutputDesc(add_ln.y, 0, x_dtype, x_shape);
        UpdateOutputDesc(add_ln.mean, 1, DT_FLOAT, x_shape);
        UpdateOutputDesc(add_ln.rstd, 2, DT_FLOAT, x_shape);
        UpdateOutputDesc(add_ln.x, 3, x_dtype, x_shape);
        UpdateInputDesc(other_ln.y, 0, x_dtype, x_shape);
        UpdateInputDesc(other_ln.y, 1, gamma_dtype, gamma_shape);
        UpdateInputDesc(other_ln.y, 2, gamma_dtype, gamma_shape);
        UpdateOutputDesc(other_ln.y, 0, x_dtype, x_shape);

        return graph_builder.BuildAndReset({add_ln.y, add_ln.mean, add_ln.rstd, add_ln.x, other_ln.y});
    }

    // 构造 x1 由“多输出上游节点”产出的图：LayerNorm 有 y/mean/rstd 三个输出，其 y 单独喂给 AddLayerNorm。
    // 配合在 AddLayerNorm 上打 continuous_output 属性，用于验证“上游多输出且内存连续”时拒绝原地。
    static std::shared_ptr<Graph> BuildGraphWithMultiOutputProducer(const std::vector<int64_t>& x_shape,
                                                                    const std::vector<int64_t>& gamma_shape,
                                                                    bool continuous_output,
                                                                    DataType x_dtype = DT_FLOAT16,
                                                                    DataType gamma_dtype = DT_FLOAT16)
    {
        auto graph_builder = es::EsGraphBuilder("inplace_add_layer_norm_multi_output_producer_test");
        auto src = graph_builder.CreateInput(kX1InputIdx, "src", x_dtype, FORMAT_ND, x_shape);
        auto x2 = graph_builder.CreateInput(kX2InputIdx, "x2", x_dtype, FORMAT_ND, x_shape);
        auto gamma = graph_builder.CreateInput(kGammaInputIdx, "gamma", gamma_dtype, FORMAT_ND, gamma_shape);
        auto beta = graph_builder.CreateInput(kBetaInputIdx, "beta", gamma_dtype, FORMAT_ND, gamma_shape);

        // 上游：三输出节点，仅 y 被下游消费（保证该端口消费者数为 1，从而走到多输出判据而非独占判据）
        auto up_ln = es::LayerNorm(src, gamma, beta, 0, 0, kEpsilon);
        auto add_ln = es::AddLayerNorm(up_ln.y, x2, gamma, beta, nullptr, kEpsilon, false);

        UpdateInputDesc(up_ln.y, 0, x_dtype, x_shape);
        UpdateInputDesc(up_ln.y, 1, gamma_dtype, gamma_shape);
        UpdateInputDesc(up_ln.y, 2, gamma_dtype, gamma_shape);
        UpdateOutputDesc(up_ln.y, 0, x_dtype, x_shape);

        UpdateInputDesc(add_ln.y, 0, x_dtype, x_shape);
        UpdateInputDesc(add_ln.y, 1, x_dtype, x_shape);
        UpdateInputDesc(add_ln.y, 2, gamma_dtype, gamma_shape);
        UpdateInputDesc(add_ln.y, 3, gamma_dtype, gamma_shape);
        UpdateOutputDesc(add_ln.y, 0, x_dtype, x_shape);
        UpdateOutputDesc(add_ln.mean, 1, DT_FLOAT, x_shape);
        UpdateOutputDesc(add_ln.rstd, 2, DT_FLOAT, x_shape);
        UpdateOutputDesc(add_ln.x, 3, x_dtype, x_shape);

        add_ln.y.GetProducer()->SetAttr(AscendString("continuous_output"), continuous_output);

        return graph_builder.BuildAndReset({add_ln.y, add_ln.mean, add_ln.rstd, add_ln.x});
    }

    static void UpdateInputDesc(const es::EsTensorHolder& tensor, int32_t index, DataType dtype,
                                const std::vector<int64_t>& shape)
    {
        TensorDesc desc;
        tensor.GetProducer()->GetInputDesc(index, desc);
        desc.SetDataType(dtype);
        desc.SetFormat(FORMAT_ND);
        desc.SetShape(Shape(shape));
        tensor.GetProducer()->UpdateInputDesc(index, desc);
    }

    static void UpdateOutputDesc(const es::EsTensorHolder& tensor, int32_t index, DataType dtype,
                                 const std::vector<int64_t>& shape)
    {
        TensorDesc desc;
        tensor.GetProducer()->GetOutputDesc(index, desc);
        desc.SetDataType(dtype);
        desc.SetFormat(FORMAT_ND);
        desc.SetShape(Shape(shape));
        tensor.GetProducer()->UpdateOutputDesc(index, desc);
    }

    static Status RunPass(std::shared_ptr<Graph>& graph)
    {
        CustomPassContext pass_context;
        ZInplaceAddLayerNormFusionPass pass;
        return pass.Run(graph, pass_context);
    }

    static int CountOpType(const std::shared_ptr<Graph>& graph, const std::string& op_type)
    {
        int count = 0;
        for (auto node : graph->GetAllNodes()) {
            AscendString type;
            node.GetType(type);
            if (type == op_type.c_str()) {
                ++count;
            }
        }
        return count;
    }

    static bool FindNodeByType(const std::shared_ptr<Graph>& graph, const std::string& op_type, GNode& out_node)
    {
        for (auto node : graph->GetAllNodes()) {
            AscendString type;
            node.GetType(type);
            if (type == op_type.c_str()) {
                out_node = node;
                return true;
            }
        }
        return false;
    }
};
} // namespace

// ============ 正向用例：应当融合 ============

// 基本场景：无 bias，x1/x2/gamma dtype 一致，shape 落在 L2 收益区间内
TEST_F(ZInplaceAddLayerNormFusionPassTest, fusion_success_without_bias)
{
    // x1 大小 = 2*1024*1024*2B = 4MB，落在 (L2/8, 2*L2) = (4MB, 64MB) 区间内
    auto graph = BuildGraph({2, 1024, 1024}, {1024});

    EXPECT_EQ(RunPass(graph), SUCCESS);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 0);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 1);
}

// 带 bias 的场景：验证 MakePattern(true) 那条 pattern 能命中
TEST_F(ZInplaceAddLayerNormFusionPassTest, fusion_success_with_bias)
{
    auto graph = BuildGraph({2, 1024, 1024}, {1024}, true);

    EXPECT_EQ(RunPass(graph), SUCCESS);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 0);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 1);
}

// 属性应当被原样拷贝到新节点。
// 注意：这里刻意用【非 IR 默认值】的 epsilon（IR 默认是 1e-5），
// 因为 es 建图对等于默认值的属性可能不落盘，用默认值测不出"是否真的拷贝过来了"。
TEST_F(ZInplaceAddLayerNormFusionPassTest, attrs_are_copied_to_new_node)
{
    constexpr float kCustomEpsilon = 0.001f;
    auto graph = BuildGraph({2, 1024, 1024}, {1024}, false, DT_FLOAT16, DT_FLOAT16, false, kCustomEpsilon);

    EXPECT_EQ(RunPass(graph), SUCCESS);

    GNode inplace_node;
    ASSERT_TRUE(FindNodeByType(graph, "InplaceAddLayerNorm", inplace_node));
    float32_t epsilon = 0.0f;
    EXPECT_EQ(inplace_node.GetAttr(AscendString("epsilon"), epsilon), GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, kCustomEpsilon);
}

// ============ 负向用例：每条各打掉一个准入条件 ============

// 平台不支持
TEST_F(ZInplaceAddLayerNormFusionPassTest, unsupported_platform_not_fuse)
{
    SetPlatform("Ascend310P");
    auto graph = BuildGraph({2, 1024, 1024}, {1024});

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

// dtype 不一致（gamma 与 x1/x2 不同）→ 混合精度不融合
TEST_F(ZInplaceAddLayerNormFusionPassTest, mixed_input_dtype_not_fuse)
{
    auto graph = BuildGraph({2, 1024, 1024}, {1024}, false, DT_FLOAT16, DT_FLOAT);

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

// 静态 shape 过大：x1 > 2 * L2 → 原地无收益
TEST_F(ZInplaceAddLayerNormFusionPassTest, shape_too_large_not_fuse)
{
    // 128*1024*1024*2B = 256MB > 2*32MB
    auto graph = BuildGraph({128, 1024, 1024}, {1024});

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

// 静态 shape 过小：x1 * 4 < L2 / 2 → 本来就装得下，不必原地
TEST_F(ZInplaceAddLayerNormFusionPassTest, shape_too_small_not_fuse)
{
    // 16*128*2B = 4KB，4KB*4 远小于 16MB
    auto graph = BuildGraph({16, 128}, {128});

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

// 动态 shape 且末维不等于 5120 → 不融合
TEST_F(ZInplaceAddLayerNormFusionPassTest, dynamic_shape_not_reduce_axis_not_fuse)
{
    auto graph = BuildGraph({-1, 1024}, {1024});

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

// 动态 shape 且末维等于 5120 → 认为原地有收益，应当融合
TEST_F(ZInplaceAddLayerNormFusionPassTest, dynamic_shape_reduce_axis_fuse)
{
    auto graph = BuildGraph({-1, 5120}, {5120});

    EXPECT_EQ(RunPass(graph), SUCCESS);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 0);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 1);
}

// x1 还被 AddLayerNorm 之外的节点消费 → 原地写回会踩踏该消费者，必须拒绝融合。
// 与 fusion_success_without_bias 同 shape/dtype/平台，仅多了一个消费者，属单变量差分。
TEST_F(ZInplaceAddLayerNormFusionPassTest, input_shared_by_other_node_not_fuse)
{
    auto graph = BuildGraphWithSharedX1({2, 1024, 1024}, {1024});

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

// L2 区分性：完全相同的图，仅改变 mock 的 l2_size，融合结论应当翻转。
// 用于证明判据真的在使用取回来的 l2 数值，而不是碰巧落在某个固定阈值区间。
TEST_F(ZInplaceAddLayerNormFusionPassTest, same_shape_different_l2_flips_decision)
{
    // x1 = 2*1024*1024*2B = 4MB
    // L2 = 32MB：4MB <= 2*32MB 且 4MB*4=16MB >= 32MB/2=16MB → 落在区间内，应融合
    {
        SetPlatform("Ascend950", 33554432);
        auto graph = BuildGraph({2, 1024, 1024}, {1024});
        EXPECT_EQ(RunPass(graph), SUCCESS);
        EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 1);
    }
    // L2 = 1MB：4MB > 2*1MB → 超上限，应拒绝
    {
        SetPlatform("Ascend950", 1048576);
        auto graph = BuildGraph({2, 1024, 1024}, {1024});
        RunPass(graph);
        EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
        EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
    }
}

// 平台取不到有效 l2_size（l2_size <= 0）时，L2 收益判据无从计算，应保守拒绝融合而不是继续用 0 参与比较。
// 与 fusion_success_without_bias 同图，仅 mock 的 l2_size 不同，属单变量差分。
TEST_F(ZInplaceAddLayerNormFusionPassTest, invalid_l2_size_not_fuse)
{
    SetPlatform("Ascend950", 0);
    auto graph = BuildGraph({2, 1024, 1024}, {1024});

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

// 上游是多输出节点且本节点标了 continuous_output：多个输出在内存上连续排布，
// 单独对其中一块做原地写回会破坏连续性，必须拒绝。
// 对照组 continuous_output=false 走同一张图，应当正常融合，用以证明是该属性起的作用。
TEST_F(ZInplaceAddLayerNormFusionPassTest, continuous_multi_output_producer_not_fuse)
{
    auto graph = BuildGraphWithMultiOutputProducer({2, 1024, 1024}, {1024}, true);

    RunPass(graph);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 1);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 0);
}

TEST_F(ZInplaceAddLayerNormFusionPassTest, non_continuous_multi_output_producer_fuse)
{
    auto graph = BuildGraphWithMultiOutputProducer({2, 1024, 1024}, {1024}, false);

    EXPECT_EQ(RunPass(graph), SUCCESS);
    EXPECT_EQ(CountOpType(graph, "AddLayerNorm"), 0);
    EXPECT_EQ(CountOpType(graph, "InplaceAddLayerNorm"), 1);
}

#endif // GE_COMPILER_VERSION_NUM >= 90100000
