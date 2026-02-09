/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class ManifoldConstrainedHyperConnectionPre : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ManifoldConstrainedHyperConnectionPre SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ManifoldConstrainedHyperConnectionPre TearDown" << std::endl;
    }
};

TEST_F(ManifoldConstrainedHyperConnectionPre, mhc_pre_infershape_950_test_bf16)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ge::op::ManifoldConstrainedHyperConnectionPre op;

    uint32_t B = 1;
    uint32_t S = 1024;
    uint32_t n = 4;
    uint32_t D = 5120;
    uint32_t nD = n * D;

    auto tensor_desc_x = create_desc({B, S, n, D}, ge::DT_BF16, ge::FORMAT_ND);
    auto tensor_desc_phi = create_desc({nD, nD}, ge::DT_FLOAT, ge::FORMAT_ND);
    auto tensor_desc_alpha = create_desc({nD}, ge::DT_FLOAT, ge::FORMAT_ND);
    auto tensor_desc_bias = create_desc({nD}, ge::DT_FLOAT, ge::FORMAT_ND);
    auto tensor_desc_gamma = create_desc({nD}, ge::DT_FLOAT, ge::FORMAT_ND);

    op.UpdateInputDesc("x", tensor_desc_x);
    op.UpdateInputDesc("phi", tensor_desc_phi);
    op.UpdateInputDesc("alpha", tensor_desc_alpha);
    op.UpdateInputDesc("bias", tensor_desc_bias);
    op.UpdateInputDesc("gamma", tensor_desc_gamma);

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc_hin = op.GetOutputDesc("hin");
    EXPECT_EQ(output_desc_hin.GetDataType(), ge::DT_BF16);
    EXPECT_EQ(output_desc_hin.GetShape().GetDimNum(), 3);

    auto output_desc_h_post = op.GetOutputDesc("h_post");
    EXPECT_EQ(output_desc_h_post.GetDataType(), ge::DT_FLOAT);
    EXPECT_EQ(output_desc_h_post.GetShape().GetDimNum(), 3);

    auto output_desc_h_res = op.GetOutputDesc("h_res");
    EXPECT_EQ(output_desc_h_res.GetDataType(), ge::DT_FLOAT);
    EXPECT_EQ(output_desc_h_res.GetShape().GetDimNum(), 4);
}

TEST_F(ManifoldConstrainedHyperConnectionPre, mhc_pre_infershape_950_test_fp16)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ge::op::ManifoldConstrainedHyperConnectionPre op;

    uint32_t B = 1;
    uint32_t S = 2048;
    uint32_t n = 4;
    uint32_t D = 2560;
    uint32_t nD = n * D;

    auto tensor_desc_x = create_desc({B, S, n, D}, ge::DT_FLOAT16, ge::FORMAT_ND);
    auto tensor_desc_phi = create_desc({nD, nD}, ge::DT_FLOAT, ge::FORMAT_ND);
    auto tensor_desc_alpha = create_desc({nD}, ge::DT_FLOAT, ge::FORMAT_ND);
    auto tensor_desc_bias = create_desc({nD}, ge::DT_FLOAT, ge::FORMAT_ND);
    auto tensor_desc_gamma = create_desc({nD}, ge::DT_FLOAT, ge::FORMAT_ND);

    op.UpdateInputDesc("x", tensor_desc_x);
    op.UpdateInputDesc("phi", tensor_desc_phi);
    op.UpdateInputDesc("alpha", tensor_desc_alpha);
    op.UpdateInputDesc("bias", tensor_desc_bias);
    op.UpdateInputDesc("gamma", tensor_desc_gamma);

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc_hin = op.GetOutputDesc("hin");
    EXPECT_EQ(output_desc_hin.GetDataType(), ge::DT_FLOAT16);
    EXPECT_EQ(output_desc_hin.GetShape().GetDimNum(), 3);

    auto output_desc_inv_rms = op.GetOutputDesc("inv_rms");
    EXPECT_EQ(output_desc_inv_rms.GetDataType(), ge::DT_FLOAT);
    EXPECT_EQ(output_desc_inv_rms.GetShape().GetDimNum(), 2);
}

TEST_F(ManifoldConstrainedHyperConnectionPre, mhc_pre_infershape_950_test_tnd)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ManifoldConstrainedHyperConnectionPre")->infer_shape;

    uint32_t T = 1024;
    uint32_t n = 4;
    uint32_t D = 5120;
    uint32_t nD = n * D;

    gert::Shape input_shape_x = {T, n, D};
    gert::Shape input_shape_phi = {nD, nD};
    gert::Shape input_shape_alpha = {nD};
    gert::Shape input_shape_bias = {nD};
    gert::Shape input_shape_gamma = {nD};

    gert::Shape output_shape_hin = {};
    gert::Shape output_shape_h_post = {};
    gert::Shape output_shape_h_res = {};
    gert::Shape output_shape_inv_rms = {};
    gert::Shape output_shape_mm_res = {};
    gert::Shape output_shape_h_pre = {};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(5, 6)
                    .IrInstanceNum({1, 1, 1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_phi, &input_shape_alpha, &input_shape_bias, &input_shape_gamma})
                    .OutputShapes({&output_shape_hin, &output_shape_h_post, &output_shape_h_res, &output_shape_inv_rms, &output_shape_mm_res, &output_shape_h_pre})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    // Verify output shapes
    std::vector<int64_t> expected_hin = {T, D};
    EXPECT_EQ(output_shape_hin.GetDimNum(), expected_hin.size());
    for (size_t i = 0; i < expected_hin.size(); i++) {
        EXPECT_EQ(output_shape_hin.GetDim(i), expected_hin[i]);
    }

    std::vector<int64_t> expected_h_post = {T, n};
    EXPECT_EQ(output_shape_h_post.GetDimNum(), expected_h_post.size());
    for (size_t i = 0; i < expected_h_post.size(); i++) {
        EXPECT_EQ(output_shape_h_post.GetDim(i), expected_h_post[i]);
    }
}

TEST_F(ManifoldConstrainedHyperConnectionPre, mhc_pre_infershape_950_test_bsnd)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ManifoldConstrainedHyperConnectionPre")->infer_shape;

    uint32_t B = 2;
    uint32_t S = 512;
    uint32_t n = 4;
    uint32_t D = 2560;
    uint32_t nD = n * D;

    gert::Shape input_shape_x = {B, S, n, D};
    gert::Shape input_shape_phi = {nD, nD};
    gert::Shape input_shape_alpha = {nD};
    gert::Shape input_shape_bias = {nD};
    gert::Shape input_shape_gamma = {nD};

    gert::Shape output_shape_hin = {};
    gert::Shape output_shape_h_post = {};
    gert::Shape output_shape_h_res = {};
    gert::Shape output_shape_inv_rms = {};
    gert::Shape output_shape_mm_res = {};
    gert::Shape output_shape_h_pre = {};

    auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(5, 6)
                    .IrInstanceNum({1, 1, 1, 1, 1})
                    .InputShapes({&input_shape_x, &input_shape_phi, &input_shape_alpha, &input_shape_bias, &input_shape_gamma})
                    .OutputShapes({&output_shape_hin, &output_shape_h_post, &output_shape_h_res, &output_shape_inv_rms, &output_shape_mm_res, &output_shape_h_pre})
                    .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    // Verify output shapes for BSND format
    std::vector<int64_t> expected_hin = {B, S, D};
    EXPECT_EQ(output_shape_hin.GetDimNum(), expected_hin.size());
    for (size_t i = 0; i < expected_hin.size(); i++) {
        EXPECT_EQ(output_shape_hin.GetDim(i), expected_hin[i]);
    }

    std::vector<int64_t> expected_h_post = {B, S, n};
    EXPECT_EQ(output_shape_h_post.GetDimNum(), expected_h_post.size());
    for (size_t i = 0; i < expected_h_post.size(); i++) {
        EXPECT_EQ(output_shape_h_post.GetDim(i), expected_h_post[i]);
    }
}
