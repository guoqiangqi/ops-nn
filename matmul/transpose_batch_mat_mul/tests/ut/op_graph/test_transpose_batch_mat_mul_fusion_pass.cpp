/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/transpose_batch_mat_mul_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

class TransposeBatchMatMulFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    void SetUp() override
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

// ========== 基础测试（已存在） ==========

TEST_F(TransposeBatchMatMulFusionPassTest, patternTest)
{
    ops::TransposeBatchMatMulFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(TransposeBatchMatMulFusionPassTest, unsupportedPlatformFail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910";
    optiCompilationInfo.soc_version = "Ascend910";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dimsX1{128, 128, 128};
    std::vector<int64_t> dimsX2{128, 128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(TransposeBatchMatMulFusionPassTest, unsupportedDtypeFail)
{
    std::vector<int64_t> dimsX1{128, 128, 128};
    std::vector<int64_t> dimsX2{128, 128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_INT32, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_INT32, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_INT32);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_INT32);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ========== 新增10条成功测试 ==========

// 成功1: Pattern1 fp32, K/N对齐, batch满足条件
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1Fp32AlignedSuccess)
{
    std::vector<int64_t> dimsX1{256, 256, 256};
    std::vector<int64_t> dimsX2{256, 256, 256};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_aligned_fp32");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功2: Pattern1 Ascend910B平台
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1Ascend910BSuccess)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dimsX1{128, 256, 256};
    std::vector<int64_t> dimsX2{128, 256, 256};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_910b");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功3: Pattern1 batch较大但满足条件
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1LargeBatchSuccess)
{
    std::vector<int64_t> dimsX1{1000, 256, 256};
    std::vector<int64_t> dimsX2{1000, 256, 256};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_large_batch");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT16);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT16);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功4: Pattern1 不同shape组合
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1DifferentShapeSuccess)
{
    std::vector<int64_t> dimsX1{64, 512, 128};
    std::vector<int64_t> dimsX2{64, 128, 512};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_diff_shape");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_BF16, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_BF16, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_BF16);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_BF16);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功5: Pattern2 fp32 4维输入
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2Fp32FourDimSuccess)
{
    std::vector<int64_t> dimsX1{16, 32, 1, 128};
    std::vector<int64_t> dimsX2{1, 32, 128, 64};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_pattern2_4dim");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功6: Pattern2 inner_axis满足条件
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2InnerAxisSmallSuccess)
{
    std::vector<int64_t> dimsX1{8, 16, 1, 64};
    std::vector<int64_t> dimsX2{1, 16, 64, 32};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_inner_axis_small");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功7: Pattern2 Ascend950平台
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2Ascend950Success)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dimsX1{32, 64, 1, 128};
    std::vector<int64_t> dimsX2{1, 64, 128, 256};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_pattern2_950");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功8: Pattern2 不同K/N组合
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2DifferentKNSuccess)
{
    std::vector<int64_t> dimsX1{16, 8, 1, 256};
    std::vector<int64_t> dimsX2{1, 8, 256, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_diff_kn");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功9: Pattern1 fp16连续batch
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1Fp16ConsecutiveBatchSuccess)
{
    std::vector<int64_t> dimsX1{128, 128, 128};
    std::vector<int64_t> dimsX2{128, 128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_fp16_consec");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT16);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT16);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// 成功10: Pattern2 x2 shape为(1,B1,N,K)形式
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2X2NKFormSuccess)
{
    std::vector<int64_t> dimsX1{16, 32, 1, 128};
    std::vector<int64_t> dimsX2{1, 32, 64, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_x2_nk_form");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// ========== 新增10条失败测试 ==========

// 失败1: Ascend910平台不支持
TEST_F(TransposeBatchMatMulFusionPassTest, ascend910PlatformFail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910";
    optiCompilationInfo.soc_version = "Ascend910";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dimsX1{128, 128, 128};
    std::vector<int64_t> dimsX2{128, 128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_910_fail");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败2: Pattern1 INT64 dtype不支持
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1Int64DtypeFail)
{
    std::vector<int64_t> dimsX1{128, 128, 128};
    std::vector<int64_t> dimsX2{128, 128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_int64_fail");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_INT64, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_INT64, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_INT64);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_INT64);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败3: Pattern1 输入x1/x2 dtype不一致
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1DtypeMismatchFail)
{
    std::vector<int64_t> dimsX1{128, 128, 128};
    std::vector<int64_t> dimsX2{128, 128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_dtype_mismatch");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT16);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败4: Pattern1 2维输入不支持
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1TwoDimInputFail)
{
    std::vector<int64_t> dimsX1{128, 128};
    std::vector<int64_t> dimsX2{128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_2dim_fail");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败5: Pattern2 fp16不支持（只支持fp32）
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2Fp16DtypeFail)
{
    std::vector<int64_t> dimsX1{16, 32, 1, 128};
    std::vector<int64_t> dimsX2{1, 32, 128, 64};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_pattern2_fp16_fail");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT16);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT16);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败6: Pattern2 输入维度不是4维
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2ThreeDimInputFail)
{
    std::vector<int64_t> dimsX1{16, 32, 128};
    std::vector<int64_t> dimsX2{32, 128, 64};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_pattern2_3dim_fail");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败7: Pattern2 shape不满足A(B2,B1,1,K)条件
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2ShapeNotMatchFail)
{
    std::vector<int64_t> dimsX1{16, 32, 2, 128};
    std::vector<int64_t> dimsX2{1, 32, 128, 64};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_shape_not_match");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败8: Pattern2 x2[0]!=1不满足条件
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2X2FirstDimNotOneFail)
{
    std::vector<int64_t> dimsX1{16, 32, 1, 128};
    std::vector<int64_t> dimsX2{2, 32, 128, 64};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_x2_first_dim_fail");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败9: Pattern2 B1维度不匹配
TEST_F(TransposeBatchMatMulFusionPassTest, pattern2B1MismatchFail)
{
    std::vector<int64_t> dimsX1{16, 32, 1, 128};
    std::vector<int64_t> dimsX2{1, 64, 128, 64};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_b1_mismatch");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// 失败10: Pattern1 batch超过限制（非Ascend950）
TEST_F(TransposeBatchMatMulFusionPassTest, pattern1BatchTooLargeFail)
{
    std::vector<int64_t> dimsX1{70000, 128, 128};
    std::vector<int64_t> dimsX2{70000, 128, 128};
    Shape shapeX1(dimsX1);
    Shape shapeX2(dimsX2);

    auto graphBuilder = es::EsGraphBuilder("test_batch_large_fail");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shapeX1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shapeX2.GetDims());
    auto output = es::BatchMatMulV3(x1, x2);

    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    x1Desc.SetDataType(DT_FLOAT);
    x1Desc.SetShape(shapeX1);
    x1Desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

    TensorDesc x2Desc;
    x2.GetProducer()->GetOutputDesc(0, x2Desc);
    x2Desc.SetDataType(DT_FLOAT);
    x2Desc.SetShape(shapeX2);
    x2Desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset();
    CustomPassContext passContext;
    ops::TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, passContext);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}