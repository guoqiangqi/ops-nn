/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #include <gtest/gtest.h>  // NOLINT
 #include <iostream>
 #include "infershape_test_util.h"
 #include "ut_op_common.h"
 #include "../../../op_graph/fused_patch_mlp_proto.h"
 #include "log/log.h"
 class FusedPatchMlp : public testing::Test {
  protected:
   static void SetUpTestCase() {
     std::cout << "FusedPatchMlp SetUp" << std::endl;
   }
 
   static void TearDownTestCase() {
     std::cout << "FusedPatchMlp TearDown" << std::endl;
   }
 };
 
 // 单个 dtype 的 infershape/inferdatatype 用例：x/weights/biases/y 同 dtype。
 // 3D 输入 [4, 1, 64] -> [4, 1, 256]（hidden=768/3=256），形状与 dtype 无关，重点验证 dtype 透传不被拒绝。
 static void RunInferCase(ge::DataType dtype) {
   ge::op::FusedPatchMlp op;
   // biases：bf16 组合下为 FLOAT（与 op def 一致）
   ge::DataType biasDtype = (dtype == ge::DT_BF16) ? ge::DT_FLOAT : dtype;
   op.UpdateInputDesc("x", create_desc({4, 1, 64}, dtype));
   op.UpdateInputDesc("weights", create_desc({147456}, dtype));
   op.UpdateInputDesc("biases", create_desc({768}, biasDtype));
   op.set_attr_num_layers(3);
 
   // num_layers 是 InferShape 计算 hidden_size 所需的必选属性，需通过 param 透传给 InferShape 上下文
   Runtime2TestParam param;
   param.attrs = {"num_layers"};
   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
   EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
 }
 
 TEST_F(FusedPatchMlp, FusedPatchMlp_infershape_float16) {
   RunInferCase(ge::DT_FLOAT16);
 }
 
 TEST_F(FusedPatchMlp, FusedPatchMlp_infershape_bfloat16) {
   RunInferCase(ge::DT_BF16);
 }
 
 TEST_F(FusedPatchMlp, FusedPatchMlp_infershape_float32) {
   RunInferCase(ge::DT_FLOAT);
 }
 