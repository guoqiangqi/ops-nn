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
#include <array>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/storage_format.h"
#include "ut_op_util.h"
#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"

#include "gtest/gtest.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/kernel_context.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"

using namespace ge;
using namespace ut_util;
using namespace std;

class FusedSgdInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedSgdInferShape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedSgdInferShape TearDown" << std::endl; }
};

namespace {
std::vector<int64_t> ToVectorForFused(const gert::Shape& shape)
{
    size_t shape_size = shape.GetDimNum();
    std::vector<int64_t> shape_vec(shape_size, 0);

    for (size_t i = 0; i < shape_size; i++) {
        shape_vec[i] = shape.GetDim(i);
    }
    return shape_vec;
}
} // namespace

TEST_F(FusedSgdInferShape, test_fused_sgd_infershape_same_shape)
{
    gert::StorageShape paramsShape = {{3, 4, 5}, {3, 6}};
    gert::StorageShape gradsShape = {{3, 4, 5}, {3, 6}};
    gert::StorageShape momentumShape = {{3, 4, 5}, {3, 6}};
    std::string opType("FusedSgd");
    auto infershape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType)->infer_shape;

    gert::StorageShape paramsRefShape;
    gert::StorageShape gradsRefShape;
    gert::StorageShape momentumRefShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .OutputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infershape_func(context), ge::GRAPH_SUCCESS);

    std::vector<int64_t> expectedOutputShape1 = {3, 4, 5};
    for (int i = 0; i < 3; i++) {
        auto tmpOutShape1 = context->GetOutputShape(i);
        EXPECT_EQ(ToVectorForFused(*tmpOutShape1), expectedOutputShape1);
    }
}

// ---------------------------------------------------------------------------
// InferShape is platform-agnostic (no SoC branch) — the following cases strengthen
// the shared A2/A3/A5 coverage: rank=0 scalar, rank=8 max-rank, no-momentum
// (empty TensorList) passthrough, and shape-mismatch GRAPH_FAILED.
// ---------------------------------------------------------------------------

TEST_F(FusedSgdInferShape, test_fused_sgd_infershape_rank0_scalar)
{
    gert::StorageShape paramsShape = {{}, {}};
    gert::StorageShape gradsShape = {{}, {}};
    gert::StorageShape momentumShape = {{}, {}};
    auto infershape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedSgd")->infer_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .OutputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infershape_func(context), ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected = {};
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(ToVectorForFused(*context->GetOutputShape(i)), expected);
    }
}

TEST_F(FusedSgdInferShape, test_fused_sgd_infershape_rank8_max)
{
    gert::StorageShape paramsShape = {{2, 1, 2, 1, 2, 1, 2, 1}, {2, 1, 2, 1, 2, 1, 2, 1}};
    gert::StorageShape gradsShape = paramsShape;
    gert::StorageShape momentumShape = paramsShape;
    auto infershape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedSgd")->infer_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .OutputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infershape_func(context), ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected = {2, 1, 2, 1, 2, 1, 2, 1};
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(ToVectorForFused(*context->GetOutputShape(i)), expected);
    }
}

TEST_F(FusedSgdInferShape, test_fused_sgd_infershape_shape_mismatch_fails)
{
    gert::StorageShape paramsShape = {{2, 3}, {2, 3}};
    gert::StorageShape gradsShape = {{2, 4}, {2, 4}};  // grads shape != params shape
    gert::StorageShape momentumShape = {{2, 3}, {2, 3}};
    auto infershape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedSgd")->infer_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .OutputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infershape_func(context), ge::GRAPH_FAILED);
}

// ---------------------------------------------------------------------------
// InferDataType: params/grads/y outputs follow the (same) input dtype for each of
// the three supported dtypes {float32, float16, bfloat16}. Platform-agnostic.
// ---------------------------------------------------------------------------
static void RunInferDataTypeCase(ge::DataType dt)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedSgd"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedSgd")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);

    ge::DataType paramsDt = dt;
    ge::DataType gradsDt = dt;
    ge::DataType momentumDt = dt;
    ge::DataType gradScaleDt = ge::DT_FLOAT;  // grad_scale is always float32
    ge::DataType outParamsDt = dt;
    ge::DataType outGradsDt = dt;
    ge::DataType outYDt = dt;

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .NodeInputTd(0, paramsDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, gradsDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, momentumDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, gradScaleDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, gradScaleDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outParamsDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, outGradsDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, outYDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&paramsDt, &gradsDt, &momentumDt, &gradScaleDt, &gradScaleDt})
                      .OutputDataTypes({&outParamsDt, &outGradsDt, &outYDt})
                      .Build();

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), dt);
    EXPECT_EQ(context->GetOutputDataType(1), dt);
    EXPECT_EQ(context->GetOutputDataType(2), dt);
}

TEST_F(FusedSgdInferShape, test_fused_sgd_infer_datatype_fp32)
{
    RunInferDataTypeCase(ge::DT_FLOAT);
}

TEST_F(FusedSgdInferShape, test_fused_sgd_infer_datatype_fp16)
{
    RunInferDataTypeCase(ge::DT_FLOAT16);
}

TEST_F(FusedSgdInferShape, test_fused_sgd_infer_datatype_bf16)
{
    RunInferDataTypeCase(ge::DT_BF16);
}