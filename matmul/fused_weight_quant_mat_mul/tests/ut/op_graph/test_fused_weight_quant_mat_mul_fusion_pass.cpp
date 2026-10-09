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
#include <cstring>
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
    bool hasQuant = false;
    bool transX = false;
    bool transWeight = false;
    int64_t groupSize = -1;
    std::string fusedOpType;
    int64_t fusedInputNum = 0;
    DataType fusedYDtype = DT_UNDEFINED;
    DataType fusedScaleDtype = DT_UNDEFINED;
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
            TensorDesc yDesc;
            if (node.GetOutputDesc(0, yDesc) == GRAPH_SUCCESS) {
                result.fusedYDtype = yDesc.GetDataType();
            }
            TensorDesc scaleDesc;
            if (node.GetInputDesc(2, scaleDesc) == GRAPH_SUCCESS) {
                result.fusedScaleDtype = scaleDesc.GetDataType();
            }
        } else if (typeStr == "WeightQuantBatchMatmulV2") {
            result.hasWqbmm = true;
        } else if (typeStr == "Relu") {
            result.hasRelu = true;
        } else if (typeStr == "AscendQuant" || typeStr == "AscendQuantV2") {
            result.hasQuant = true;
        }
    }
    return result;
}

// ===== 子模式 b（y INT8 输出量化）折叠参考实现（独立于 pass 重算，交叉验证） =====

static float RefDecodeDeqScale(uint64_t encoded)
{
    uint32_t bits = static_cast<uint32_t>(encoded & 0xFFFFFFFFULL);
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint64_t RefEncodeDeqScale(float value)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint64_t>(bits & 0xFFFFE000ULL);
}

// 读取融合节点 antiquant_scale 输入的 Const 数据（子模式 b 为 pass 折叠生成的新 Const）
static bool ReadFusedScaleConst(std::shared_ptr<Graph> graph, std::vector<uint64_t>& data)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        if (node.GetType(type) != GRAPH_SUCCESS || std::string(type.GetString()) != "FusedWeightQuantMatMul") {
            continue;
        }
        auto peer = node.GetInDataNodesAndPortIndexs(2);
        if (peer.first == nullptr) {
            return false;
        }
        Tensor tensor;
        if (peer.first->GetAttr(AscendString("value"), tensor) != GRAPH_SUCCESS || tensor.GetData() == nullptr) {
            return false;
        }
        if (tensor.GetSize() % sizeof(uint64_t) != 0UL) {
            return false;
        }
        const uint64_t* ptr = reinterpret_cast<const uint64_t*>(tensor.GetData());
        data.assign(ptr, ptr + tensor.GetSize() / sizeof(uint64_t));
        return true;
    }
    return false;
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

    // 每个用例前重置平台 mock 为 DAV_RESV：NoFusionOnOtherArch 等用例会改写/清空
    // platform_info_map_，防止用例间状态泄漏（仅靠 SetUpTestCase 一次性初始化不够）
    void SetUp() override
    {
        MockDavResvPlatform();
    }

    static void MockDavResvPlatform()
    {
        fe::PlatformInfoManager::Instance().platform_info_map_.clear();
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.arch_type = static_cast<int32_t>(NpuArch::DAV_RESV);
        optiCompilationInfo.soc_version = "soc_version";
        fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    static void SetUpTestCase()
    {
        // 平台门槛：arch_type = DAV_RESV（1952/5102）
        MockDavResvPlatform();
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

// ===== 子模式 b（y INT8 输出量化，2026-10-09 增补） =====

// 生成 n 个编码合法的反量化 scale：s_w[i] = 0.01 * (i + 1)
static std::vector<uint64_t> GenAntiScaleConst(int64_t n)
{
    std::vector<uint64_t> data(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        data[static_cast<size_t>(i)] = RefEncodeDeqScale(0.01F * static_cast<float>(i + 1));
    }
    return data;
}

// V2 + per-tensor Const scale（fp32 标量）：三算子融合，y INT8，折叠值逐元素校验
TEST_F(FusedWeightQuantMatMulFusionPassTest, QuantFusionV2PerTensorScale)
{
    es::EsGraphBuilder gb("fwqm_quant_v2_per_tensor");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    auto s = gb.CreateConst(antiScaleData, {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto quant = es::AscendQuantV2(relu, qScale, nullptr, false, "round", 2, -1);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateInputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({quant});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasWqbmm);
    EXPECT_FALSE(r.hasRelu);
    EXPECT_FALSE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_INT8);
    EXPECT_EQ(r.fusedScaleDtype, DT_UINT64);
    EXPECT_EQ(r.fusedOpType, "relu");
    EXPECT_EQ(r.fusedInputNum, 3); // x/weight/antiquant_scale(Const)，无 bias

    // 折叠值逐元素断言：combined[i] = encode(decode(anti[i]) / s_q)，per-tensor s_q 广播
    std::vector<uint64_t> folded;
    ASSERT_TRUE(ReadFusedScaleConst(graph, folded));
    ASSERT_EQ(folded.size(), static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        float sW = RefDecodeDeqScale(antiScaleData[static_cast<size_t>(i)]);
        uint64_t expected = RefEncodeDeqScale(sW / 0.005F);
        EXPECT_EQ(folded[static_cast<size_t>(i)], expected) << "idx " << i;
    }
}

// V2 + per-channel Const scale（fp32 (n,)）：per-channel 折叠 + bias 透传
TEST_F(FusedWeightQuantMatMulFusionPassTest, QuantFusionV2PerChannelScaleWithBias)
{
    es::EsGraphBuilder gb("fwqm_quant_v2_per_channel");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    auto s = gb.CreateConst(antiScaleData, {DIM_N}, DT_UINT64, FORMAT_ND);
    auto b = gb.CreateInput(2, "bias", DT_FLOAT16, FORMAT_ND, {DIM_N}); // 索引连续（x=0/weight=1/bias=2）
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, b, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    std::vector<float> qScaleData(static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        qScaleData[static_cast<size_t>(i)] = 0.002F + 0.001F * static_cast<float>(i % 8);
    }
    auto qScale = gb.CreateConst(qScaleData, {DIM_N}, DT_FLOAT, FORMAT_ND);
    auto quant = es::AscendQuantV2(relu, qScale, nullptr, false, "round", 2, -1);

    SetWqbmmInputDescs(wq, true, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateInputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({quant});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasWqbmm);
    EXPECT_FALSE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_INT8);
    EXPECT_EQ(r.fusedInputNum, 4); // x/weight/antiquant_scale(Const)/bias

    std::vector<uint64_t> folded;
    ASSERT_TRUE(ReadFusedScaleConst(graph, folded));
    ASSERT_EQ(folded.size(), static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        float sW = RefDecodeDeqScale(antiScaleData[static_cast<size_t>(i)]);
        uint64_t expected = RefEncodeDeqScale(sW / qScaleData[static_cast<size_t>(i)]);
        EXPECT_EQ(folded[static_cast<size_t>(i)], expected) << "idx " << i;
    }
}

// V1（AscendQuant，scale/offset 为标量属性）+ uint64 编码 Const scale：属性折叠 + 解码通路
TEST_F(FusedWeightQuantMatMulFusionPassTest, QuantFusionV1AttrScale)
{
    es::EsGraphBuilder gb("fwqm_quant_v1_attr");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    auto s = gb.CreateConst(antiScaleData, {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto quant = es::AscendQuant(relu, 0.125F, 0.0F, false, "Round", 2);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({quant});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_INT8);

    std::vector<uint64_t> folded;
    ASSERT_TRUE(ReadFusedScaleConst(graph, folded));
    ASSERT_EQ(folded.size(), static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        float sW = RefDecodeDeqScale(antiScaleData[static_cast<size_t>(i)]);
        uint64_t expected = RefEncodeDeqScale(sW / 0.125F);
        EXPECT_EQ(folded[static_cast<size_t>(i)], expected) << "idx " << i;
    }
}

// V2 scale 非 Const（子图输入）：子模式 b 不满足 → fallback 子模式 a（量化节点保留）
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenScaleNotConst)
{
    es::EsGraphBuilder gb("fwqm_quant_scale_not_const");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateInput(2, "quant_scale", DT_FLOAT, FORMAT_ND, {1}); // 非 Const；索引连续
    auto quant = es::AscendQuantV2(relu, qScale, nullptr, false, "round", 2, -1);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateInputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({quant});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    // fallback a：WQBMMV2+Relu 融合（y FP16），AscendQuantV2 保留为独立节点
    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasWqbmm);
    EXPECT_FALSE(r.hasRelu);
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}

// V2 offset 非零 Const（非对称量化）：fallback 子模式 a
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenOffsetNonZero)
{
    es::EsGraphBuilder gb("fwqm_quant_offset_nonzero");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto qOffset = gb.CreateConst(std::vector<float>{1.0F}, {1}, DT_FLOAT, FORMAT_ND); // 非零 offset
    auto quant = es::AscendQuantV2(relu, qScale, qOffset, false, "round", 2, -1);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateInputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({quant});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasRelu);
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}

// V2 sqrt_mode=true：数值语义与 fixpipe requant 不一致，fallback 子模式 a
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenSqrtMode)
{
    es::EsGraphBuilder gb("fwqm_quant_sqrt_mode");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto quant = es::AscendQuantV2(relu, qScale, nullptr, true, "round", 2, -1); // sqrt_mode

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateInputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quant.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));

    std::shared_ptr<Graph> graph = gb.BuildAndReset({quant});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}
