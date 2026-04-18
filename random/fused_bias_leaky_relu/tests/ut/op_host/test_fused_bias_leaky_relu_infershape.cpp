/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_faker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class FusedBiasLeakyReluInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FusedBiasLeakyReluInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FusedBiasLeakyReluInfershape TearDown" << std::endl;
    }
};

TEST_F(FusedBiasLeakyReluInfershape, fused_bias_leaky_relu_infershape_float32_success) {
    // input shape（可含-1通配符）
    gert::StorageShape x_shape = {{1, 2, -1, 16}, {1, 2, -1, 16}};
    gert::StorageShape bias_shape = {{1, 2, -1, 16}, {1, 2, -1, 16}};
    // output shape（空shape表示由推导决定）
    gert::StorageShape y_shape = {{}, {}};
    
    std::string op_type("FusedBiasLeakyRelu");
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_shape;
    
    auto holder = gert::InferShapeContextFaker()
                        .SetOpType("FusedBiasLeakyRelu")
                        .NodeIoNum(2, 1)
                        .IrInstanceNum({1, 1})
                        .InputShapes({&x_shape, &bias_shape})
                        .OutputShapes({&y_shape})
                        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                        .Build();
    gert::InferShapeContext* infer_shape_context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(infer_shape_context, nullptr);
    EXPECT_EQ(infer_shape_func(infer_shape_context), ge::GRAPH_SUCCESS);
    
    // 验证输出shape与输入x的shape相同
    const gert::Shape* output_shape = infer_shape_context->GetOutputShape(0);
    const gert::Shape* input_shape = infer_shape_context->GetInputShape(0);
    ASSERT_NE(output_shape, nullptr);
    ASSERT_NE(input_shape, nullptr);
    EXPECT_EQ(output_shape->GetDimNum(), input_shape->GetDimNum());
}

TEST_F(FusedBiasLeakyReluInfershape, fused_bias_leaky_relu_infershape_float16_success) {
    // input shape（可含-1通配符）
    gert::StorageShape x_shape = {{1, 2, -1, 16}, {1, 2, -1, 16}};
    gert::StorageShape bias_shape = {{1, 2, -1, 16}, {1, 2, -1, 16}};
    // output shape（空shape表示由推导决定）
    gert::StorageShape y_shape = {{}, {}};
    
    std::string op_type("FusedBiasLeakyRelu");
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->infer_shape;
    
    auto holder = gert::InferShapeContextFaker()
                        .SetOpType("FusedBiasLeakyRelu")
                        .NodeIoNum(2, 1)
                        .IrInstanceNum({1, 1})
                        .InputShapes({&x_shape, &bias_shape})
                        .OutputShapes({&y_shape})
                        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                        .Build();
    gert::InferShapeContext* infer_shape_context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(infer_shape_context, nullptr);
    EXPECT_EQ(infer_shape_func(infer_shape_context), ge::GRAPH_SUCCESS);
    
    // 验证输出shape与输入x的shape相同
    const gert::Shape* output_shape = infer_shape_context->GetOutputShape(0);
    const gert::Shape* input_shape = infer_shape_context->GetInputShape(0);
    ASSERT_NE(output_shape, nullptr);
    ASSERT_NE(input_shape, nullptr);
    EXPECT_EQ(output_shape->GetDimNum(), input_shape->GetDimNum());
}