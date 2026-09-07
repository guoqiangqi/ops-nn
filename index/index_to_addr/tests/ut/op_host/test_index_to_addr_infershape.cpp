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
#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "../../../op_graph/index_to_addr_proto.h"

class IndexToAddrInfershapeTest : public testing::Test {};

TEST_F(IndexToAddrInfershapeTest, rt1_infershape_uses_block_size_and_input_dtype)
{
    ge::op::IndexToAddr op;
    op.UpdateInputDesc("base_addr", create_desc({2}, ge::DT_UINT64));
    op.UpdateInputDesc("x", create_desc({2}, ge::DT_UINT64));
    op.SetAttr("ori_shape", std::vector<int64_t>({32, 64}));
    op.SetAttr("block_size", std::vector<int64_t>({8, 16}));

    ASSERT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
    const auto output_desc = op.GetOutputDescByName("addrs_table");
    EXPECT_EQ(output_desc.GetShape().GetDims(), std::vector<int64_t>({8, 4}));
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_UINT64);
}

TEST_F(IndexToAddrInfershapeTest, rt2_infershape_uses_block_size)
{
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexToAddr");
    gert::Shape base_addr_shape = {2};
    gert::Shape x_shape = {2};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&base_addr_shape, &x_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"attr_ori_shape", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({32, 64})},
                                  {"attr_block_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({8, 16})}})
                      .NodeInputTd(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->infer_shape, nullptr);
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(op_impl->infer_shape(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(*context->GetOutputShape(0), gert::Shape({8, 4}));
}

TEST_F(IndexToAddrInfershapeTest, rt2_inferdatatype_copies_base_addr_dtype)
{
    ge::op::IndexToAddr op;
    op.UpdateInputDesc("base_addr", create_desc({2}, ge::DT_UINT64));
    op.UpdateInputDesc("x", create_desc({2}, ge::DT_UINT64));

    ASSERT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("addrs_table").GetDataType(), ge::DT_UINT64);
}
