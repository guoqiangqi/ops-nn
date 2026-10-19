/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_mlp_chunk_sum_exp_infershape.cpp
 * \brief MlpChunkSumExp infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"

using namespace ge;

class MlpChunkSumExpProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpChunkSumExpProtoTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MlpChunkSumExpProtoTest TearDown" << std::endl; }
};

TEST_F(MlpChunkSumExpProtoTest, mlp_chunk_sum_exp_infer_shape_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpChunkSumExp"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpChunkSumExp")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape logitsShape = {8, 64};
    gert::Shape logitsMaxShape = {8};
    gert::Shape localSumExpShape = {};
    gert::Shape logitsSubmaxShape = {};
    gert::Shape expLogitsShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 3)
                      .IrInstanceNum({1, 1}, {1, 1, 1})
                      .InputShapes({&logitsShape, &logitsMaxShape})
                      .OutputShapes({&localSumExpShape, &logitsSubmaxShape, &expLogitsShape})
                      .Attr("bs", static_cast<int64_t>(8))
                      .Attr("vocab_size", static_cast<int64_t>(64))
                      .Attr("split_num", static_cast<int64_t>(1))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* out0 = context->GetOutputShape(0);
    const gert::Shape* out1 = context->GetOutputShape(1);
    const gert::Shape* out2 = context->GetOutputShape(2);
    ASSERT_NE(out0, nullptr);
    ASSERT_NE(out1, nullptr);
    ASSERT_NE(out2, nullptr);
    gert::Shape expect0 = {8};
    gert::Shape expect1 = {8, 64};
    gert::Shape expect2 = {8, 64};
    EXPECT_EQ(Ops::Base::ToString(*out0), Ops::Base::ToString(expect0));
    EXPECT_EQ(Ops::Base::ToString(*out1), Ops::Base::ToString(expect1));
    EXPECT_EQ(Ops::Base::ToString(*out2), Ops::Base::ToString(expect2));
}

TEST_F(MlpChunkSumExpProtoTest, mlp_chunk_sum_exp_infer_dtype_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpChunkSumExp"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpChunkSumExp")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType logitsDtype = ge::DT_BF16;
    ge::DataType logitsMaxDtype = ge::DT_BF16;
    ge::DataType out0 = ge::DT_BF16;
    ge::DataType out1 = ge::DT_BF16;
    ge::DataType out2 = ge::DT_BF16;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 3)
                      .IrInstanceNum({1, 1}, {1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&logitsDtype, &logitsMaxDtype})
                      .OutputDataTypes({&out0, &out1, &out2})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_BF16);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_BF16);
}
