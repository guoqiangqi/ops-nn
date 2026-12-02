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
#include <iostream>
#include "infershape_test_util.h"
#include "../../../op_graph/instance_norm_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class InstanceNormTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InstanceNormTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InstanceNormTest TearDown" << std::endl; }
};

TEST_F(InstanceNormTest, instance_norm_infer_shape_float_nchw_001)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 3, 2, 2});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};
    auto input_gamma_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 3, 1, 1});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_shape_float_ncdhw_002)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 3, 2, 2, 2});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{64, 64}};
    auto input_gamma_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 3, 1, 1, 1});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NCDHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_shape_float_nhwc_003)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 2, 2, 3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};
    auto input_gamma_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 1, 1, 3});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_shape_float_ndhwc_004)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 2, 2, 2, 3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};
    auto input_gamma_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 1, 1, 1, 3});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NDHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_shape_float16_nchw_005)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 3, 1024, 1024});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT16;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};
    auto input_gamma_dtype = DT_FLOAT16;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 3, 1, 1});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_shape_float16_ncdhw_006)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 3, 1024, 1024, 1024});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT16;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{64, 64}};
    auto input_gamma_dtype = DT_FLOAT16;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 3, 1, 1, 1});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NCDHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_shape_float16_nhwc_007)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 1024, 1024, 3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT16;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};
    auto input_gamma_dtype = DT_FLOAT16;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 1, 1, 3});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_shape_float16_ndhwc_008)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({4, 1024, 1024, 1024, 3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_x_dtype = DT_FLOAT16;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};
    auto input_gamma_dtype = DT_FLOAT16;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({4, 1, 1, 1, 3});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NDHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}

TEST_F(InstanceNormTest, instance_norm_infer_dtype_float16_float16)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    ge::op::InstanceNorm op;
    op.UpdateInputDesc("x", create_desc({1, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({1152}, ge::DT_FLOAT16));
    op.SetAttr("data_format", "NCDHW");
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);

    auto output_dtype = op.GetOutputDesc("y").GetDataType();
    auto mean_dtype = op.GetOutputDesc("mean").GetDataType();
    auto var_dtype = op.GetOutputDesc("variance").GetDataType();

    EXPECT_EQ(output_dtype, ge::DT_FLOAT16);
    EXPECT_EQ(mean_dtype, ge::DT_FLOAT16);
    EXPECT_EQ(var_dtype, ge::DT_FLOAT16);
}

TEST_F(InstanceNormTest, instance_norm_infer_dtype_float16_float)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    ge::op::InstanceNorm op;
    op.UpdateInputDesc("x", create_desc({1, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_FLOAT));
    op.UpdateInputDesc("beta", create_desc({1152}, ge::DT_FLOAT));
    op.SetAttr("data_format", "NCDHW");
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);

    auto output_dtype = op.GetOutputDesc("y").GetDataType();
    auto mean_dtype = op.GetOutputDesc("mean").GetDataType();
    auto var_dtype = op.GetOutputDesc("variance").GetDataType();

    EXPECT_EQ(output_dtype, ge::DT_FLOAT16);
    EXPECT_EQ(mean_dtype, ge::DT_FLOAT);
    EXPECT_EQ(var_dtype, ge::DT_FLOAT);
}

// ============ Host 推理门校验负向用例（账本 #1950~#1954，期望 GRAPH_FAILED） ============

// #1950：ND 格式 rank 9 超出 [2, 8] 文档上限（账本 witness：x=[1,1,...,1] 九维曾传播成功）
TEST_F(InstanceNormTest, instance_norm_infer_shape_nd_rank9_fail)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({1, 1, 1, 1, 1, 1, 1, 1, 1});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x(9, {-64, 64});
    auto input_gamma_shape = vector<int64_t>({1});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_ND, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_FAILED);
}

// #1950：NCHW 格式 rank 3，不符合 4D 约束
TEST_F(InstanceNormTest, instance_norm_infer_shape_nchw_rank3_fail)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({4, 3, 2});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}};
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_FAILED);
}

// #1954：NCHW N 轴为 0（账本 witness：x=[0,4,4,4] 曾放行）
TEST_F(InstanceNormTest, instance_norm_infer_shape_nchw_n_zero_fail)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({0, 4, 4, 4});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_gamma_shape = vector<int64_t>({4});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_FAILED);
}

// #1954：NHWC C 轴（最后一维）为 0（账本 witness：x=[4,0,4,0] 曾放行；R 轴为 0 合法）
TEST_F(InstanceNormTest, instance_norm_infer_shape_nhwc_c_zero_fail)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({4, 0, 4, 0});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_gamma_shape = vector<int64_t>({4});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_NHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_FAILED);
}

// #1953：data_format 越枚举（账本 witness：'FRACTAL_NZ' 曾被回调忽略并放行）
TEST_F(InstanceNormTest, instance_norm_infer_shape_data_format_invalid_fail)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({4, 3, 2, 2});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    test_op.SetAttr("data_format", "FRACTAL_NZ");

    Runtime2TestParam param;
    param.attrs = {"data_format"};
    EXPECT_EQ(InferShapeTest(test_op, param), ge::GRAPH_FAILED);
}

// #1952：gamma rank 2（账本 witness：gamma rank 2 曾放行，晚到 tiling 才拒）
TEST_F(InstanceNormTest, instance_norm_infer_shape_gamma_rank2_fail)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({4, 26, 2, 2});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_gamma_shape = vector<int64_t>({26, 1});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}, {-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_FAILED);
}

// #1952：gamma 长度与 x 的 C 轴不一致（账本 witness：x C=26、gamma=[999] 曾放行）
TEST_F(InstanceNormTest, instance_norm_infer_shape_gamma_len_mismatch_fail)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({4, 26, 2, 2});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_gamma_shape = vector<int64_t>({999});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_FAILED);
}

// 正向：ND 归约轴为 0（README：仅归约轴支持为 0；账本 #1954 正例 x=[2,3,0,5]）
TEST_F(InstanceNormTest, instance_norm_infer_shape_nd_reduce_axis_zero_success)
{
    using namespace ge;
    auto input_x_shape = vector<int64_t>({2, 3, 0, 5});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{-64, 64}, {-64, 64}, {-64, 64}, {-64, 64}};
    auto input_gamma_shape = vector<int64_t>({3});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{-64, 64}};

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, DT_FLOAT, FORMAT_ND, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, DT_FLOAT, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), input_x_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), vector<int64_t>({2, 3, 1, 1}));
    auto output_var_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), vector<int64_t>({2, 3, 1, 1}));
}

// ============ InferDataType 校验负向用例（账本 #1951，期望 GRAPH_FAILED） ============

// #1951：x dtype 非白名单（账本 witness：x=int32→y=int32 曾放行）
TEST_F(InstanceNormTest, instance_norm_infer_dtype_x_int32_fail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    ge::op::InstanceNorm op;
    op.UpdateInputDesc("x", create_desc({1, 1152, 64, 64}, ge::DT_INT32));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_INT32));
    op.UpdateInputDesc("beta", create_desc({1152}, ge::DT_INT32));
    op.SetAttr("data_format", "NCDHW");
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_FAILED);
}

// #1951：x dtype 非白名单（账本 witness：x=bool→y=bool 曾放行）
TEST_F(InstanceNormTest, instance_norm_infer_dtype_x_bool_fail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    ge::op::InstanceNorm op;
    op.UpdateInputDesc("x", create_desc({1, 1152, 64, 64}, ge::DT_BOOL));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_BOOL));
    op.UpdateInputDesc("beta", create_desc({1152}, ge::DT_BOOL));
    op.SetAttr("data_format", "NCDHW");
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_FAILED);
}

// #1951：gamma dtype 既非 x dtype 也非 FLOAT（账本 witness：x=fp16、gamma=int8→mean/var=int8 曾放行）
TEST_F(InstanceNormTest, instance_norm_infer_dtype_gamma_int8_fail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    ge::op::InstanceNorm op;
    op.UpdateInputDesc("x", create_desc({1, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_INT8));
    op.UpdateInputDesc("beta", create_desc({1152}, ge::DT_INT8));
    op.SetAttr("data_format", "NCDHW");
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_FAILED);
}

// #1945：beta dtype 与 gamma 不一致（README：beta 数据类型、shape 与 gamma 保持一致）
TEST_F(InstanceNormTest, instance_norm_infer_dtype_beta_mismatch_fail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    ge::op::InstanceNorm op;
    op.UpdateInputDesc("x", create_desc({1, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_FLOAT));
    op.UpdateInputDesc("beta", create_desc({1152}, ge::DT_INT8));
    op.SetAttr("data_format", "NCDHW");
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_FAILED);
}
