/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "graph/ge_tensor.h"
#include "register/op_registry.h"
#include "common/debug/ge_log.h"
#include "op_test_framework.h"

using namespace ge;
using namespace std;

class FusedAdamWInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedAdamWInfershapeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedAdamWInfershapeTest TearDown" << std::endl; }
};

TEST_F(FusedAdamWInfershapeTest, test_fused_adamw_infershape_fp32)
{
    std::string op_type("FusedAdamw");
    std::vector<int64_t> shape = {2, 64};
    
    OpDesc op_desc(op_type);
    
    GeTensorDesc params_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc grads_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc exp_avgs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc max_exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc state_steps_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc grad_scale_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc found_inf_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    
    op_desc.AddInputDesc(params_desc);
    op_desc.AddInputDesc(grads_desc);
    op_desc.AddInputDesc(exp_avgs_desc);
    op_desc.AddInputDesc(exp_avg_sqs_desc);
    op_desc.AddInputDesc(max_exp_avg_sqs_desc);
    op_desc.AddInputDesc(state_steps_desc);
    op_desc.AddInputDesc(grad_scale_desc);
    op_desc.AddInputDesc(found_inf_desc);
    
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    
    op_desc.SetAttr("lr", 0.001f);
    op_desc.SetAttr("beta1", 0.9f);
    op_desc.SetAttr("beta2", 0.999f);
    op_desc.SetAttr("weight_decay", 0.01f);
    op_desc.SetAttr("eps", 1e-8f);
    op_desc.SetAttr("amsgrad", false);
    op_desc.SetAttr("maximize", false);
    
    auto infer_shape_func = OpRegistry::GetInstance()->GetInferFunc(op_type.c_str());
    ASSERT_NE(infer_shape_func, nullptr);
    
    Status ret = infer_shape_func(op_desc);
    EXPECT_EQ(ret, GRAPH_SUCCESS);
    
    EXPECT_EQ(op_desc.GetOutputDesc(0).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(1).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(2).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(3).GetShape().GetDims(), shape);
}

TEST_F(FusedAdamWInfershapeTest, test_fused_adamw_infershape_fp16)
{
    std::string op_type("FusedAdamw");
    std::vector<int64_t> shape = {2, 64};
    
    OpDesc op_desc(op_type);
    
    GeTensorDesc params_desc(GeShape(shape), FORMAT_ND, DT_FLOAT16);
    GeTensorDesc grads_desc(GeShape(shape), FORMAT_ND, DT_FLOAT16);
    GeTensorDesc exp_avgs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT16);
    GeTensorDesc exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT16);
    GeTensorDesc max_exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT16);
    GeTensorDesc state_steps_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc grad_scale_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc found_inf_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    
    op_desc.AddInputDesc(params_desc);
    op_desc.AddInputDesc(grads_desc);
    op_desc.AddInputDesc(exp_avgs_desc);
    op_desc.AddInputDesc(exp_avg_sqs_desc);
    op_desc.AddInputDesc(max_exp_avg_sqs_desc);
    op_desc.AddInputDesc(state_steps_desc);
    op_desc.AddInputDesc(grad_scale_desc);
    op_desc.AddInputDesc(found_inf_desc);
    
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT16));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT16));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT16));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT16));
    
    op_desc.SetAttr("lr", 0.001f);
    op_desc.SetAttr("beta1", 0.9f);
    op_desc.SetAttr("beta2", 0.999f);
    op_desc.SetAttr("weight_decay", 0.01f);
    op_desc.SetAttr("eps", 1e-8f);
    op_desc.SetAttr("amsgrad", false);
    op_desc.SetAttr("maximize", false);
    
    auto infer_shape_func = OpRegistry::GetInstance()->GetInferFunc(op_type.c_str());
    ASSERT_NE(infer_shape_func, nullptr);
    
    Status ret = infer_shape_func(op_desc);
    EXPECT_EQ(ret, GRAPH_SUCCESS);
    
    EXPECT_EQ(op_desc.GetOutputDesc(0).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(1).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(2).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(3).GetShape().GetDims(), shape);
}

TEST_F(FusedAdamWInfershapeTest, test_fused_adamw_infershape_bf16)
{
    std::string op_type("FusedAdamw");
    std::vector<int64_t> shape = {2, 64};
    
    OpDesc op_desc(op_type);
    
    GeTensorDesc params_desc(GeShape(shape), FORMAT_ND, DT_BF16);
    GeTensorDesc grads_desc(GeShape(shape), FORMAT_ND, DT_BF16);
    GeTensorDesc exp_avgs_desc(GeShape(shape), FORMAT_ND, DT_BF16);
    GeTensorDesc exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_BF16);
    GeTensorDesc max_exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_BF16);
    GeTensorDesc state_steps_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc grad_scale_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc found_inf_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    
    op_desc.AddInputDesc(params_desc);
    op_desc.AddInputDesc(grads_desc);
    op_desc.AddInputDesc(exp_avgs_desc);
    op_desc.AddInputDesc(exp_avg_sqs_desc);
    op_desc.AddInputDesc(max_exp_avg_sqs_desc);
    op_desc.AddInputDesc(state_steps_desc);
    op_desc.AddInputDesc(grad_scale_desc);
    op_desc.AddInputDesc(found_inf_desc);
    
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_BF16));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_BF16));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_BF16));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_BF16));
    
    op_desc.SetAttr("lr", 0.001f);
    op_desc.SetAttr("beta1", 0.9f);
    op_desc.SetAttr("beta2", 0.999f);
    op_desc.SetAttr("weight_decay", 0.01f);
    op_desc.SetAttr("eps", 1e-8f);
    op_desc.SetAttr("amsgrad", false);
    op_desc.SetAttr("maximize", false);
    
    auto infer_shape_func = OpRegistry::GetInstance()->GetInferFunc(op_type.c_str());
    ASSERT_NE(infer_shape_func, nullptr);
    
    Status ret = infer_shape_func(op_desc);
    EXPECT_EQ(ret, GRAPH_SUCCESS);
    
    EXPECT_EQ(op_desc.GetOutputDesc(0).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(1).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(2).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(3).GetShape().GetDims(), shape);
}

TEST_F(FusedAdamWInfershapeTest, test_fused_adamw_infershape_amsgrad)
{
    std::string op_type("FusedAdamw");
    std::vector<int64_t> shape = {4, 32};
    
    OpDesc op_desc(op_type);
    
    GeTensorDesc params_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc grads_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc exp_avgs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc max_exp_avg_sqs_desc(GeShape(shape), FORMAT_ND, DT_FLOAT);
    GeTensorDesc state_steps_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc grad_scale_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    GeTensorDesc found_inf_desc(GeShape({1}), FORMAT_ND, DT_FLOAT);
    
    op_desc.AddInputDesc(params_desc);
    op_desc.AddInputDesc(grads_desc);
    op_desc.AddInputDesc(exp_avgs_desc);
    op_desc.AddInputDesc(exp_avg_sqs_desc);
    op_desc.AddInputDesc(max_exp_avg_sqs_desc);
    op_desc.AddInputDesc(state_steps_desc);
    op_desc.AddInputDesc(grad_scale_desc);
    op_desc.AddInputDesc(found_inf_desc);
    
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    op_desc.AddOutputDesc(GeTensorDesc(FORMAT_ND, DT_FLOAT));
    
    op_desc.SetAttr("lr", 0.001f);
    op_desc.SetAttr("beta1", 0.9f);
    op_desc.SetAttr("beta2", 0.999f);
    op_desc.SetAttr("weight_decay", 0.01f);
    op_desc.SetAttr("eps", 1e-8f);
    op_desc.SetAttr("amsgrad", true);
    op_desc.SetAttr("maximize", false);
    
    auto infer_shape_func = OpRegistry::GetInstance()->GetInferFunc(op_type.c_str());
    ASSERT_NE(infer_shape_func, nullptr);
    
    Status ret = infer_shape_func(op_desc);
    EXPECT_EQ(ret, GRAPH_SUCCESS);
    
    EXPECT_EQ(op_desc.GetOutputDesc(0).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(1).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(2).GetShape().GetDims(), shape);
    EXPECT_EQ(op_desc.GetOutputDesc(3).GetShape().GetDims(), shape);
}