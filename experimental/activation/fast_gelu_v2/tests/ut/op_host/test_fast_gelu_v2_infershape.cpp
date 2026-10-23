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

#include "infershape_case_executor.h"
#include "infer_shape_context_faker.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class FastGeluV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FastGeluV2Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FastGeluV2Infershape TearDown" << std::endl; }
};

// 输出 shape 与 dtype 均跟随输入（元素级算子）
TEST_F(FastGeluV2Infershape, fast_gelu_v2_infershape_float32)
{
    gert::InfershapeContextPara infershapeContextPara("FastGeluV2",
                                                      {
                                                          {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(FastGeluV2Infershape, fast_gelu_v2_infershape_float16)
{
    gert::InfershapeContextPara infershapeContextPara("FastGeluV2",
                                                      {
                                                          {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(FastGeluV2Infershape, fast_gelu_v2_infershape_bfloat16)
{
    gert::InfershapeContextPara infershapeContextPara("FastGeluV2",
                                                      {
                                                          {{{2048}, {2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2048},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 动态维度透传（-1 传播到输出）
TEST_F(FastGeluV2Infershape, fast_gelu_v2_infershape_dynamic_dim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FastGeluV2",
        {
            {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, -1, -1, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 输入 dtype 不在支持列表内时 InferDataType 独立拒绝（GEIR.05/1 修复）。
// infershape_case_executor 只驱动 infer_shape，故此处直接取 infer_datatype 函数指针验证。
TEST_F(FastGeluV2Infershape, fast_gelu_v2_infershape_invalid_dtype_rejected)
{
    gert::StorageShape xShape = {{4, 8}, {4, 8}};
    gert::StorageShape yShape = {{4, 8}, {4, 8}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .NodeInputTd(0, ge::DT_INT8, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .Build();

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FastGeluV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_EQ(opImpl->infer_datatype(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_FAILED);
}
