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
 * \file test_mlp_chunk_output_layer_matmul_bwd_dx_cast_infershape.cpp
 * \brief MlpChunkOutputLayerMatmulBwdDXCast infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"

using namespace ge;

class MlpChunkOutputLayerMatmulBwdDXCastProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpChunkOutputLayerMatmulBwdDXCastProtoTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MlpChunkOutputLayerMatmulBwdDXCastProtoTest TearDown" << std::endl; }
};

TEST_F(MlpChunkOutputLayerMatmulBwdDXCastProtoTest, mlp_chunk_output_layer_matmul_bwd_dx_cast_infer_shape_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpChunkOutputLayerMatmulBwdDXCast"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("MlpChunkOutputLayerMatmulBwdDXCast")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape aShape = {3, 16, 32};
    gert::Shape bShape = {3, 32, 64};
    gert::Shape cShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&aShape, &bShape})
                      .OutputShapes({&cShape})
                      .Attr("transA", false)
                      .Attr("transB", false)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* out = context->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    gert::Shape expect = {16, 64};
    EXPECT_EQ(Ops::Base::ToString(*out), Ops::Base::ToString(expect));
}

TEST_F(MlpChunkOutputLayerMatmulBwdDXCastProtoTest, mlp_chunk_output_layer_matmul_bwd_dx_cast_infer_dtype_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpChunkOutputLayerMatmulBwdDXCast"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance()
                            .GetOpImpl("MlpChunkOutputLayerMatmulBwdDXCast")
                            ->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType aDtype = ge::DT_FLOAT;
    ge::DataType bDtype = ge::DT_BF16;
    ge::DataType cDtype = ge::DT_FLOAT;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&aDtype, &bDtype})
                      .OutputDataTypes({&cDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}
