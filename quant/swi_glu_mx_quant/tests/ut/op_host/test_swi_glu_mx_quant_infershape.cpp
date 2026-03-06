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
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../op_graph/swi_glu_mx_quant_proto.h"

namespace {
class SwiGluMxQuantTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SwiGluMxQuantTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SwiGluMxQuantTest TearDown" << std::endl;
    }
};

TEST_F(SwiGluMxQuantTest, SwiGluMxQuant_infershape_case_0_fp16_to_fp8_e4m3)
{
    // Test case: input [batch=8, seq_len=128, hidden_dim*2=8192], output [8, 128, 4096]
    ge::op::SwiGluMxQuant op;
    op.UpdateInputDesc("x", create_desc({8, 128, 8192}, ge::DT_FLOAT16));
    op.SetAttr("activate_dim", -1);
    op.SetAttr("axis", -1);
    op.SetAttr("round_mode", "rint");
    op.SetAttr("dst_type", 2);  // FP8_E4M3FN
    op.SetAttr("blockSize", 32);
    op.SetAttr("scale_alg", 0);  // OCP/cuBLAS
    Runtime2TestParam param{{"activate_dim", "axis", "round_mode", "dst_type", "blockSize", "scale_alg"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {8, 128, 4096};  // SwiGLU halves the last dim
    std::vector<int64_t> expectedScaleShape = {8, 128, 129, 2};  // ceil(4096/32)=128, (128+1)//2=65, +2
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwiGluMxQuantTest, SwiGluMxQuant_infershape_case_1_bf16_to_fp8_e5m2)
{
    // Test case: input [4, 64, 2048], output [4, 64, 1024]
    ge::op::SwiGluMxQuant op;
    op.UpdateInputDesc("x", create_desc({4, 64, 2048}, ge::DT_BF16));
    op.SetAttr("activate_dim", -1);
    op.SetAttr("axis", -1);
    op.SetAttr("round_mode", "rint");
    op.SetAttr("dst_type", 3);  // FP8_E5M2
    op.SetAttr("blockSize", 32);
    op.SetAttr("scale_alg", 0);
    Runtime2TestParam param{{"activate_dim", "axis", "round_mode", "dst_type", "blockSize", "scale_alg"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {4, 64, 1024};
    std::vector<int64_t> expectedScaleShape = {4, 64, 33, 2};  // ceil(1024/32)=32, (32+1)//2=17, +2
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwiGluMxQuantTest, SwiGluMxQuant_infershape_case_dynamic_shape)
{
    // Test case: dynamic shape [-2]
    ge::op::SwiGluMxQuant op;
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT16));
    op.SetAttr("activate_dim", -1);
    op.SetAttr("axis", -1);
    op.SetAttr("round_mode", "rint");
    op.SetAttr("dst_type", 2);
    op.SetAttr("blockSize", 32);
    op.SetAttr("scale_alg", 0);
    Runtime2TestParam param{{"activate_dim", "axis", "round_mode", "dst_type", "blockSize", "scale_alg"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {-2};
    std::vector<int64_t> expectedScaleShape = {-2};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwiGluMxQuantTest, SwiGluMxQuant_infershape_case_unknown_dim)
{
    // Test case: unknown dimension [-1, -1]
    ge::op::SwiGluMxQuant op;
    op.UpdateInputDesc("x", create_desc({-1, -1}, ge::DT_FLOAT16));
    op.SetAttr("activate_dim", -1);
    op.SetAttr("axis", -1);
    op.SetAttr("round_mode", "rint");
    op.SetAttr("dst_type", 2);
    op.SetAttr("blockSize", 32);
    op.SetAttr("scale_alg", 0);
    Runtime2TestParam param{{"activate_dim", "axis", "round_mode", "dst_type", "blockSize", "scale_alg"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {-1, -1};
    std::vector<int64_t> expectedScaleShape = {-1, -1, 2};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwiGluMxQuantTest, SwiGluMxQuant_infershape_error_invalid_activate_dim)
{
    // Test case: activate_dim dimension not divisible by 2
    ge::op::SwiGluMxQuant op;
    op.UpdateInputDesc("x", create_desc({4, 64, 1023}, ge::DT_FLOAT16));  // 1023 not divisible by 2
    op.SetAttr("activate_dim", -1);
    op.SetAttr("axis", -1);
    op.SetAttr("round_mode", "rint");
    op.SetAttr("dst_type", 2);
    op.SetAttr("blockSize", 32);
    op.SetAttr("scale_alg", 0);
    Runtime2TestParam param{{"activate_dim", "axis", "round_mode", "dst_type", "blockSize", "scale_alg"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(SwiGluMxQuant_infer_dtype_test)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGluMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGluMxQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType output_y_ref = ge::DT_FLOAT8_E4M3FN;
        ge::DataType output_scale_ref = ge::DT_FLOAT8_E8M0;
        auto context_holder = gert::InferDataTypeContextFaker()
            .IrInputNum(1)
            .NodeIoNum(2, 1)  // 2 outputs, 1 input
            .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
            .InputDataTypes({&input_ref})
            .OutputDataTypes({&output_y_ref, &output_scale_ref})
            .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), output_scale_ref);
    }
}

}  // namespace
