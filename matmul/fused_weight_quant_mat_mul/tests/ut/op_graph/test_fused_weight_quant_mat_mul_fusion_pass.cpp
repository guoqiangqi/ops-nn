/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You should obtain a copy of the License at
 *
 * http://www.hiascend.com/hiascend/cann_open_source
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "ge/ge_utils.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/fused_weight_quant_mat_mul_fusion_pass.h"
#include "register/register_custom_pass.h"
#include "ut_op_util.h"
#include "platform/soc_spec.h"

using namespace ut_util;
using namespace ge;
using namespace fe;
using namespace ops;

namespace {
constexpr int64_t DIM_M = 64;
constexpr int64_t DIM_K = 128;
constexpr int64_t DIM_N = 256;

struct FusedResult {
    bool hasFused = false;
    bool hasWqbmm = false;
    bool hasRelu = false;
    bool transX = false;
    bool transWeight = false;
    int64_t groupSize = -1;
    std::string fusedOpType;
    int64_t fusedInputNum = 0;
};

FusedResult CheckFusionResult(std::shared_ptr<Graph> graph)
{
    FusedResult result;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        if (node.GetType(type) != GRAPH_SUCCESS) {
            continue;
        }
        std::string typeStr(type.GetString());
        if (typeStr == "FusedWeightQuantMatMul") {
            result.hasFused = true;
            (void)node.GetAttr("transpose_x", result.transX);
            (void)node.GetAttr("transpose_weight", result.transWeight);
            (void)node.GetAttr("antiquant_group_size", result.groupSize);
            AscendString fusedOpType;
            if (node.GetAttr("fused_op_type", fusedOpType) == GRAPH_SUCCESS) {
                result.fusedOpType = fusedOpType.GetString();
            }
            result.fusedInputNum = static_cast<int64_t>(node.GetInputsSize());
        } else if (typeStr == "WeightQuantBatchMatmulV2") {
            result.hasWqbmm = true;
        } else if (typeStr == "Relu") {
            result.hasRelu = true;
        }
    }
    return result;
}


static TensorDesc MakeTD(const std::vector<int64_t>& shape, DataType dtype)
{
    TensorDesc desc;
    desc.SetDataType(dtype);
    desc.SetShape(Shape(shape));
    desc.SetOriginShape(Shape(shape));
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    return desc;
}

// es 建点仅连边不落输入 desc/attr，需显式 UpdateInputDesc + SetAttr
// （对齐 anti_quant/transpose UT 做法；生产图中 pass 运行于 inferShape 后，desc/attr 必已物化）
static void SetWqbmmInputDescs(const es::EsTensorHolder& wq, bool hasBias, DataType biasDtype,
                               const std::vector<int64_t>& xShape, const std::vector<int64_t>& wShape,
                               const std::vector<int64_t>& sShape, int64_t nDim, bool transX = false,
                               bool transWeight = false)
{
    auto* node = wq.GetProducer();
    node->UpdateInputDesc(0, MakeTD(xShape, DT_FLOAT16));
    node->UpdateInputDesc(1, MakeTD(wShape, DT_INT8));
    node->UpdateInputDesc(2, MakeTD(sShape, DT_UINT64));
    if (hasBias) {
        node->UpdateInputDesc(6, MakeTD({nDim}, biasDtype));
    }
    node->UpdateOutputDesc(0, MakeTD({xShape[0], nDim}, DT_FLOAT16));
    bool tx = transX;
    node->SetAttr("transpose_x", tx);
    bool tw = transWeight;
    node->SetAttr("transpose_weight", tw);
    int64_t groupSize = 0;
    node->SetAttr("antiquant_group_size", groupSize);
}
} // namespace

class FusedWeightQuantMatMulFusionPassTest : public testing::Test {
protected:
    class TestablePass : public ops::FusedWeightQuantMatMulFusionPass {};

    static void SetUpTestCase()
    {
        // 平台门槛：arch_type = DAV_RESV（1952/5102）
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.arch_type = static_cast<int32_t>(NpuArch::DAV_RESV);
        optiCompilationInfo.soc_version = "soc_version";
        fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    static void TearDownTestCase() { fe::PlatformInfoManager::Instance().platform_info_map_.clear(); }
};

// 基本融合：WQBMMV2(A16W8 PerChannel) + Relu → FusedWeightQuantMatMul
TEST_F(FusedWeightQuantMatMulFusionPassTest, BasicFusion)
{
    es::EsGraphBuilder gb("fwqm_basic_fusion");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasWqbmm);
    EXPECT_FALSE(r.hasRelu);
    EXPECT_EQ(r.fusedOpType, "relu");
    EXPECT_EQ(r.groupSize, 0);
    EXPECT_EQ(r.fusedInputNum, 3); // x/weight/antiquant_scale，无 bias
}

// 带 bias（fp16）融合：fused 节点 4 输入
TEST_F(FusedWeightQuantMatMulFusionPassTest, FusionWithBias)
{
    es::EsGraphBuilder gb("fwqm_fusion_with_bias");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto b = gb.CreateInput(3, "bias", DT_FLOAT16, FORMAT_ND, {DIM_N});
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, b, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);

    SetWqbmmInputDescs(wq, true, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasWqbmm);
    EXPECT_EQ(r.fusedInputNum, 4);
}

// WQBMMV2 输出非单一 consumer（直连 Relu 与另一节点）：不融合
// （Relu 自身输出扇出不限，融合边界以 Relu 输出为准）
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionWhenReluNotSoleConsumer)
{
    es::EsGraphBuilder gb("fwqm_wqbmm_multi_consumer");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    // WQBMMV2 输出另接一个 Relu（两个 consumer）
    auto relu0 = es::Relu(wq);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    relu0.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu, relu0});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    auto r = CheckFusionResult(graph);
    EXPECT_FALSE(r.hasFused);
    EXPECT_TRUE(r.hasWqbmm);
}

// WQBMMV2 带 antiquant_offset：不融合（底座 mc62 checker 要求为空，pass 预判双保险）
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionWhenOffsetPresent)
{
    es::EsGraphBuilder gb("fwqm_offset_present");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto o = gb.CreateInput(3, "antiquant_offset", DT_FLOAT, FORMAT_ND, {DIM_N});
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, o, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    auto r = CheckFusionResult(graph);
    EXPECT_FALSE(r.hasFused);
    EXPECT_TRUE(r.hasWqbmm);
}

// per-tensor scale（shape (1,)）：不融合（一期仅 PerChannel）
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionWhenPerTensorScale)
{
    es::EsGraphBuilder gb("fwqm_per_tensor_scale");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {1});
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {1}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    auto r = CheckFusionResult(graph);
    EXPECT_FALSE(r.hasFused);
    EXPECT_TRUE(r.hasWqbmm);
}

// y 为 INT8（输出量化场景）：不融合
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionWhenYInt8)
{
    es::EsGraphBuilder gb("fwqm_y_int8");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    wq.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    auto r = CheckFusionResult(graph);
    EXPECT_FALSE(r.hasFused);
    EXPECT_TRUE(r.hasWqbmm);
}

// 非 1952 平台（arch_type=2201）：pass 直接跳过
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionOnOtherArch)
{
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.arch_type = 2201;
    optiCompilationInfo.soc_version = "soc_version";
    fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    es::EsGraphBuilder gb("fwqm_other_arch");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    auto r = CheckFusionResult(graph);
    EXPECT_FALSE(r.hasFused);
    EXPECT_TRUE(r.hasWqbmm);
    EXPECT_TRUE(r.hasRelu);
}
