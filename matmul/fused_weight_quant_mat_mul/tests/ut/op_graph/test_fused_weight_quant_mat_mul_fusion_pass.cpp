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
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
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

// ===== rtGetSocSpec 可控桩（平台注入，手法对齐 batch_mat_mul_v3 UT 的 BmmUtRtGetSocSpec 先例） =====
// 官方 opgraph UT（nn_op_graph_ut）为全算子单一可执行文件，其余算子用例（如 anti_quant pass UT）
// 依赖真实 rtGetSocSpec 行为，故桩默认**透传**（dlsym RTLD_NEXT 委托真实运行时），仅本套件用例
// 在 SetUp 中显式开启拦截，TearDown 恢复透传，对同进程其他用例零影响：
//   mode=0（默认）透传真实运行时；mode=1 返回 g_utNpuArchValue（默认 "5102"）；
//   mode=2 查询失败（非 0，CheckPlatform 回退 PlatformInfoManager 路径，UT 可 mock）。
// 拦截动机：本机/CI 环境该查询可能解析到真实运行时（本机实测返回 "3510"）或失败，平台门槛随
// 环境走不可控分支（曾致整批用例回归），桩化后本套件行为确定。其他 label/key 透传真实运行时。
namespace {
constexpr int kSocSpecDelegatate = 0;
constexpr int kSocSpecOverride = 1;
constexpr int kSocSpecFail = 2;
int g_utSocSpecMode = kSocSpecDelegatate;
std::string g_utNpuArchValue = "5102";
} // namespace

extern "C" std::uint32_t rtGetSocSpec(const char* label, const char* key, char* val, const std::uint32_t maxLen)
{
    if (g_utSocSpecMode == kSocSpecDelegatate || std::strcmp(label != nullptr ? label : "", "version") != 0 ||
        std::strcmp(key != nullptr ? key : "", "NpuArch") != 0) {
        using RtGetSocSpecFn = std::uint32_t (*)(const char*, const char*, char*, const std::uint32_t);
        static auto realFn = reinterpret_cast<RtGetSocSpecFn>(dlsym(RTLD_NEXT, "rtGetSocSpec"));
        if (realFn != nullptr) {
            return realFn(label, key, val, maxLen);
        }
        return 1U; // 无真实实现可委托，按查询失败处理
    }
    if (g_utSocSpecMode == kSocSpecFail) {
        return 1U;
    }
    if (val == nullptr || maxLen == 0U) {
        return 2U;
    }
    const int n = std::snprintf(val, maxLen, "%s", g_utNpuArchValue.c_str());
    return (n > 0 && static_cast<std::uint32_t>(n) < maxLen) ? 0U : 3U;
}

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

// 非对称量化 offset 高位编码参考实现（独立于 pass 重算，交叉验证）：
// 值（整型补码低 8 bit）左移 37 + 负数置 bit45 符号 + bit46 signed 恒置；offset 为 0 时高位全零
static uint64_t RefEncodeDeqScaleWithOffset(float scale, float offset)
{
    uint64_t encoded = RefEncodeDeqScale(scale);
    if (offset == 0.0F) {
        return encoded;
    }
    auto offsetInt = static_cast<int64_t>(offset);
    encoded |= (static_cast<uint64_t>(offsetInt) << 37) & 0x00001FE000000000ULL;
    if (offsetInt < 0) {
        encoded |= 0x0000200000000000ULL;
    }
    encoded |= 0x0000400000000000ULL;
    return encoded;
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
        // rtGetSocSpec 桩开启拦截（默认 "5102"），本套件行为确定
        g_utSocSpecMode = kSocSpecOverride;
        g_utNpuArchValue = "5102";
    }

    // 用例后恢复桩透传：nn_op_graph_ut 为全算子单进程，避免影响后续其他算子用例
    void TearDown() override { g_utSocSpecMode = kSocSpecDelegatate; }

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
        // 平台门槛：arch_type = DAV_RESV（NpuArch 5102）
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

// WQBMMV2 带 antiquant_offset：不融合（底座 checker 要求为空，pass 预判双保险）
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

// 非目标平台（arch_type=2201）：pass 直接跳过。
// rtGetSocSpec 桩置为查询失败 → 走 PlatformInfoManager 回退路径（mock arch_type=2201 拒绝）
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionOnOtherArch)
{
    g_utSocSpecMode = kSocSpecFail; // rtGetSocSpec 查询失败 → 回退 PlatformInfoManager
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

// rtGetSocSpec 查询成功但返回非 5102 的 NpuArch（如本机真实环境实测 "3510"）：
// 平台门槛第一级即拒绝，优先于 PlatformInfoManager（即便其 mock 为 DAV_RESV）
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionWhenRtArchMismatch)
{
    g_utSocSpecMode = kSocSpecOverride;
    g_utNpuArchValue = "3510"; // rtGetSocSpec 成功返回非目标平台的 arch
    es::EsGraphBuilder gb("fwqm_rt_arch_mismatch");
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

// ===== 非对称量化（offset 高位编码，2026-10-20 增补） =====

// V2 + per-tensor 整数 offset（负零点）：offset 编入高位，折叠值逐元素校验（低 32 位 scale +
// bits 37-44 值 + bit45 符号 + bit46 signed）
TEST_F(FusedWeightQuantMatMulFusionPassTest, QuantFusionV2PerTensorOffset)
{
    es::EsGraphBuilder gb("fwqm_quant_v2_per_tensor_offset");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    auto s = gb.CreateConst(antiScaleData, {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto qOffset = gb.CreateConst(std::vector<float>{-8.0F}, {1}, DT_FLOAT, FORMAT_ND); // 负零点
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
    EXPECT_FALSE(r.hasWqbmm);
    EXPECT_FALSE(r.hasRelu);
    EXPECT_FALSE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_INT8);

    // 折叠值逐元素断言：combined[i] = encode(s_w[i] / s_q) 高位编入 offset（per-tensor 广播）
    std::vector<uint64_t> folded;
    ASSERT_TRUE(ReadFusedScaleConst(graph, folded));
    ASSERT_EQ(folded.size(), static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        float sW = RefDecodeDeqScale(antiScaleData[static_cast<size_t>(i)]);
        uint64_t expected = RefEncodeDeqScaleWithOffset(sW / 0.005F, -8.0F);
        EXPECT_EQ(folded[static_cast<size_t>(i)], expected) << "idx " << i;
    }
    // 高位字段抽查：offset=-8 → 值字段 = 补码 0xF8（bits 37-44），bit45 符号置位，bit46 置位
    EXPECT_EQ(folded[0] & 0x00001FE000000000ULL, 0x00001F0000000000ULL);
    EXPECT_NE(folded[0] & 0x0000200000000000ULL, 0ULL); // bit45
    EXPECT_NE(folded[0] & 0x0000400000000000ULL, 0ULL); // bit46
}

// V2 + per-channel offset（(n,)，含正/负/值域边界）：逐通道编码
TEST_F(FusedWeightQuantMatMulFusionPassTest, QuantFusionV2PerChannelOffset)
{
    es::EsGraphBuilder gb("fwqm_quant_v2_per_channel_offset");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    auto s = gb.CreateConst(antiScaleData, {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    // per-channel offset：值域边界（-128/127）与小值负零点混合
    std::vector<float> qOffsetData(static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        qOffsetData[static_cast<size_t>(i)] = (i % 3 == 0) ? -128.0F : ((i % 3 == 1) ? 127.0F : -1.0F);
    }
    auto qOffset = gb.CreateConst(qOffsetData, {DIM_N}, DT_FLOAT, FORMAT_ND);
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
    EXPECT_FALSE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_INT8);

    std::vector<uint64_t> folded;
    ASSERT_TRUE(ReadFusedScaleConst(graph, folded));
    ASSERT_EQ(folded.size(), static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        float sW = RefDecodeDeqScale(antiScaleData[static_cast<size_t>(i)]);
        uint64_t expected = RefEncodeDeqScaleWithOffset(sW / 0.005F, qOffsetData[static_cast<size_t>(i)]);
        EXPECT_EQ(folded[static_cast<size_t>(i)], expected) << "idx " << i;
    }
}

// V1（AscendQuant）+ 非零 offset 属性（正零点）：属性式 offset 折叠
TEST_F(FusedWeightQuantMatMulFusionPassTest, QuantFusionV1AttrOffset)
{
    es::EsGraphBuilder gb("fwqm_quant_v1_attr_offset");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    auto s = gb.CreateConst(antiScaleData, {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto quant = es::AscendQuant(relu, 0.125F, 3.0F, false, "Round", 2); // offset 属性 = 3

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
        uint64_t expected = RefEncodeDeqScaleWithOffset(sW / 0.125F, 3.0F);
        EXPECT_EQ(folded[static_cast<size_t>(i)], expected) << "idx " << i;
    }
    // 高位字段抽查：offset=3 → 值字段 = 3（bits 38,37），无符号位，bit46 置位
    EXPECT_EQ(folded[0] & 0x00001FE000000000ULL, 0x0000006000000000ULL);
    EXPECT_EQ(folded[0] & 0x0000200000000000ULL, 0ULL); // bit45 不置位
    EXPECT_NE(folded[0] & 0x0000400000000000ULL, 0ULL); // bit46 置位
}

// V2 全零 offset Const：对称语义，编码与不接 offset 完全一致（高位全零）
TEST_F(FusedWeightQuantMatMulFusionPassTest, QuantFusionV2ZeroOffsetConst)
{
    es::EsGraphBuilder gb("fwqm_quant_v2_zero_offset");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    auto s = gb.CreateConst(antiScaleData, {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto qOffset = gb.CreateConst(std::vector<float>{0.0F}, {1}, DT_FLOAT, FORMAT_ND); // 全零 offset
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
    EXPECT_FALSE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_INT8);

    std::vector<uint64_t> folded;
    ASSERT_TRUE(ReadFusedScaleConst(graph, folded));
    ASSERT_EQ(folded.size(), static_cast<size_t>(DIM_N));
    for (int64_t i = 0; i < DIM_N; i++) {
        float sW = RefDecodeDeqScale(antiScaleData[static_cast<size_t>(i)]);
        uint64_t expected = RefEncodeDeqScale(sW / 0.005F); // 高位全零，与对称一致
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

// V2 offset 非整数（1.5）：硬件 offset 字段为整型码偏移，round 引入 ≤0.5 code 误差，
// 保守准入拒绝 → fallback 子模式 a
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenOffsetNotInteger)
{
    es::EsGraphBuilder gb("fwqm_quant_offset_not_integer");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto qOffset = gb.CreateConst(std::vector<float>{1.5F}, {1}, DT_FLOAT, FORMAT_ND); // 非整数 offset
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

// V2 offset 超出 int8 零点值域（200）：8 bit 值字段无法承载，fallback 子模式 a
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenOffsetOutOfRange)
{
    es::EsGraphBuilder gb("fwqm_quant_offset_out_of_range");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto qOffset = gb.CreateConst(std::vector<float>{200.0F}, {1}, DT_FLOAT, FORMAT_ND); // 超值域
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
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}

// V2 offset 非 Const（子图输入）：无法在编译期读取编码，fallback 子模式 a
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenOffsetNotConst)
{
    es::EsGraphBuilder gb("fwqm_quant_offset_not_const");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    auto qOffset = gb.CreateInput(2, "quant_offset", DT_FLOAT, FORMAT_ND, {1}); // 非 Const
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
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}

// V2 per-channel offset 尺寸与 n 不符（size=2, n=256）：广播规则不满足，fallback 子模式 a
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenOffsetSizeMismatch)
{
    es::EsGraphBuilder gb("fwqm_quant_offset_size_mismatch");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);
    auto qScale = gb.CreateConst(std::vector<float>{0.005F}, {1}, DT_FLOAT, FORMAT_ND);
    // size=2 且非 1：per-channel 尺寸与 n=256 不符
    auto qOffset = gb.CreateConst(std::vector<float>{-1.0F, 2.0F}, {2}, DT_FLOAT, FORMAT_ND);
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
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}

// 上游 antiquant_scale 自带高位字段（bits 32-63 非零，如老代 pass 复合编码产物）：
// 二次折叠会静默丢弃上游高位，保守拒绝子模式 b → fallback 子模式 a
// （a 模式 scale 直通不改写，原图语义不受影响）
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenAntiScaleHighBitsNonZero)
{
    es::EsGraphBuilder gb("fwqm_quant_anti_scale_high_bits");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    // 构造带 bit46 signed 标志的表项（模拟老代 pass 复合编码）
    auto antiScaleData = GenAntiScaleConst(DIM_N);
    for (auto& v : antiScaleData) {
        v |= 0x0000400000000000ULL;
    }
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

    // fallback a：WQBMMV2+Relu 融合（y FP16，antiquant_scale 原样直通），量化节点保留
    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}

// V1 AscendQuant 缺 offset 属性（scale/offset 均为 REQUIRED 属性，缺失即异常）：不能按
// 对称量化（offset=0）假定继续（非零 offset 会被静默丢弃），保守 fallback 子模式 a
TEST_F(FusedWeightQuantMatMulFusionPassTest, FallbackToReluWhenV1OffsetAttrMissing)
{
    es::EsGraphBuilder gb("fwqm_v1_offset_missing");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateConst(GenAntiScaleConst(DIM_N), {DIM_N}, DT_UINT64, FORMAT_ND);
    auto wq = es::WeightQuantBatchMatmulV2(x, w, s, nullptr, nullptr, nullptr, nullptr, false, false, 0, -1, 0);
    auto relu = es::Relu(wq);

    // 手工建 AscendQuant 节点：仅设 scale 属性，不设 offset（模拟属性缺失/未物化）
    auto* graph = gb.GetCGraphBuilder()->GetGraph();
    ge::GNode quantNode = ge::es::CompliantNodeBuilder(graph)
                              .OpType("AscendQuant")
                              .Name("quant")
                              .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                              .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .Build();
    (void)ge::es::AddEdgeAndUpdatePeerDesc(*graph, *relu.GetProducer(), relu.GetProducerOutIndex(), quantNode, 0);
    quantNode.UpdateInputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));
    quantNode.UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_INT8));
    float scale = 0.125F;
    (void)quantNode.SetAttr("scale", scale);

    SetWqbmmInputDescs(wq, false, DT_FLOAT16, {DIM_M, DIM_K}, {DIM_K, DIM_N}, {DIM_N}, DIM_N);
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, DIM_N}, DT_FLOAT16));

    auto quantOut = es::EsTensorHolder(gb.GetCGraphBuilder()->GetTensorHolderFromNode(quantNode, 0));
    std::shared_ptr<Graph> graphOut = gb.BuildAndReset({quantOut});
    ASSERT_NE(graphOut, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graphOut, passContext), SUCCESS);

    // fallback a：WQBMMV2+Relu 融合（y FP16），AscendQuant 保留为独立节点
    auto r = CheckFusionResult(graphOut);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasRelu);
    EXPECT_TRUE(r.hasQuant);
    EXPECT_EQ(r.fusedYDtype, DT_FLOAT16);
}

// ===== FE 布局（bias@4 / pertoken_scale@5，无 quant 输入）路径 =====
// FE 生成的 WQBMMV2 节点为另一输入布局（x=0/weight=1/antiquant_scale=2/antiquant_offset=3/
// bias=4/pertoken_scale=5），端口经 _input_name_key/_input_name_value 名字映射或节点 IR 名
// 解析（见 ResolveInputPorts）；底座 checker 要求 pertoken_scale 为空，接入即拒绝融合

namespace {

// 构造 FE 布局 WQBMMV2 节点（CompliantNodeBuilder 自定义 IR：bias@4/pertoken_scale@5），
// 按 FE 物理布线连边（bias→端口 4、pertoken→端口 5），可选写入 _input_name_key 名字映射
static ge::GNode MakeFeLayoutWqbmm(es::EsGraphBuilder& gb, const es::EsTensorHolder& x, const es::EsTensorHolder& w,
                                   const es::EsTensorHolder& s, const es::EsTensorHolder* bias,
                                   const es::EsTensorHolder* pertoken, bool withNameMap, int64_t nDim)
{
    auto* graph = gb.GetCGraphBuilder()->GetGraph();
    ge::GNode node = ge::es::CompliantNodeBuilder(graph)
                         .OpType("WeightQuantBatchMatmulV2")
                         .Name("fe_wqbmm")
                         .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                       {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                       {"antiquant_scale", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                       {"antiquant_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                       {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                       {"pertoken_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                         .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
    // 按 FE 物理布线连边：x@0/weight@1/antiquant_scale@2/bias@4/pertoken_scale@5
    (void)ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    (void)ge::es::AddEdgeAndUpdatePeerDesc(*graph, *w.GetProducer(), w.GetProducerOutIndex(), node, 1);
    (void)ge::es::AddEdgeAndUpdatePeerDesc(*graph, *s.GetProducer(), s.GetProducerOutIndex(), node, 2);
    if (bias != nullptr) {
        (void)ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias->GetProducer(), bias->GetProducerOutIndex(), node, 4);
    }
    if (pertoken != nullptr) {
        (void)ge::es::AddEdgeAndUpdatePeerDesc(*graph, *pertoken->GetProducer(), pertoken->GetProducerOutIndex(), node,
                                               5);
    }
    // es 建点仅连边不落输入 desc/attr，需显式 UpdateInputDesc + SetAttr
    node.UpdateInputDesc(0, MakeTD({DIM_M, DIM_K}, DT_FLOAT16));
    node.UpdateInputDesc(1, MakeTD({DIM_K, DIM_N}, DT_INT8));
    node.UpdateInputDesc(2, MakeTD({DIM_N}, DT_UINT64));
    if (bias != nullptr) {
        node.UpdateInputDesc(4, MakeTD({nDim}, DT_FLOAT16));
    }
    node.UpdateOutputDesc(0, MakeTD({DIM_M, nDim}, DT_FLOAT16));
    bool tx = false;
    bool tw = false;
    int64_t groupSize = 0;
    (void)node.SetAttr("transpose_x", tx);
    (void)node.SetAttr("transpose_weight", tw);
    (void)node.SetAttr("antiquant_group_size", groupSize);
    if (withNameMap) {
        // 名字映射为权威端口来源（FE 后续阶段写入）：x=0/weight=1/antiquant_scale=2/
        // antiquant_offset=3/bias=4[/pertoken_scale=5]，映射未列出的输入视为不存在
        std::vector<ge::AscendString> nameKeys = {"x", "weight", "antiquant_scale", "antiquant_offset", "bias"};
        std::vector<int64_t> namePorts = {0, 1, 2, 3, 4};
        if (pertoken != nullptr) {
            nameKeys.emplace_back(ge::AscendString("pertoken_scale"));
            namePorts.push_back(5);
        }
        (void)node.SetAttr(ge::AscendString("_input_name_key"), nameKeys);
        (void)node.SetAttr(ge::AscendString("_input_name_value"), namePorts);
    }
    return node;
}

// FE 节点输出接 Relu（唯一 consumer），返回 Relu holder 供构图收尾
static es::EsTensorHolder ReluOn(es::EsGraphBuilder& gb, const ge::GNode& node, int64_t nDim)
{
    auto relu = es::Relu(es::EsTensorHolder(gb.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0)));
    relu.GetProducer()->UpdateOutputDesc(0, MakeTD({DIM_M, nDim}, DT_FLOAT16));
    return relu;
}
} // namespace

// FE 布局 + _input_name_key 名字映射：bias 接在端口 4，融合后 bias 边不丢失
TEST_F(FusedWeightQuantMatMulFusionPassTest, FusionWithFeLayoutBiasViaNameMap)
{
    es::EsGraphBuilder gb("fwqm_fe_layout_name_map");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto b = gb.CreateInput(3, "bias", DT_FLOAT16, FORMAT_ND, {DIM_N});
    auto wqNode = MakeFeLayoutWqbmm(gb, x, w, s, &b, nullptr, true, DIM_N);
    auto relu = ReluOn(gb, wqNode, DIM_N);

    std::shared_ptr<Graph> graph = gb.BuildAndReset({relu});
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    TestablePass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    auto r = CheckFusionResult(graph);
    EXPECT_TRUE(r.hasFused);
    EXPECT_FALSE(r.hasWqbmm);
    EXPECT_FALSE(r.hasRelu);
    EXPECT_EQ(r.fusedInputNum, 4); // x/weight/antiquant_scale/bias，FE 布局 bias@4 不丢失
}

// FE 布局 + 名字映射 + pertoken_scale 接入（端口 5）：不融合（底座 checker 要求为空，
// 端口 5 连接边无论语义为 pertoken_scale 还是 quant_offset 均拒绝）
TEST_F(FusedWeightQuantMatMulFusionPassTest, NoFusionWhenPertokenScalePresent)
{
    es::EsGraphBuilder gb("fwqm_fe_layout_pertoken");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto b = gb.CreateInput(3, "bias", DT_FLOAT16, FORMAT_ND, {DIM_N});
    auto p = gb.CreateInput(4, "pertoken_scale", DT_FLOAT, FORMAT_ND, {1});
    auto wqNode = MakeFeLayoutWqbmm(gb, x, w, s, &b, &p, true, DIM_N);
    auto relu = ReluOn(gb, wqNode, DIM_N);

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

// FE 布局无名字映射：端口按节点 IR 名解析（GetInputIndexByName），bias@4 融合不丢失
TEST_F(FusedWeightQuantMatMulFusionPassTest, FusionWithFeLayoutBiasViaIrNames)
{
    es::EsGraphBuilder gb("fwqm_fe_layout_ir_names");
    auto x = gb.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {DIM_M, DIM_K});
    auto w = gb.CreateInput(1, "weight", DT_INT8, FORMAT_ND, {DIM_K, DIM_N});
    auto s = gb.CreateInput(2, "antiquant_scale", DT_UINT64, FORMAT_ND, {DIM_N});
    auto b = gb.CreateInput(3, "bias", DT_FLOAT16, FORMAT_ND, {DIM_N});
    auto wqNode = MakeFeLayoutWqbmm(gb, x, w, s, &b, nullptr, false, DIM_N);
    auto relu = ReluOn(gb, wqNode, DIM_N);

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
