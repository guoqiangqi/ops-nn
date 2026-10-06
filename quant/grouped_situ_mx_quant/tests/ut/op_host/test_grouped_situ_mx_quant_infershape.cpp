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
 * \file test_grouped_situ_mx_quant_infershape.cpp
 * \brief Infershape UT for GroupedSituMxQuant (direct InferShapeContextFaker style).
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "infer_shape_context_faker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "../../../op_graph/grouped_situ_mx_quant_proto.h"

namespace {
constexpr const char* OP_TYPE = "GroupedSituMxQuant";

std::vector<int64_t> DimsOf(const gert::Shape* shape)
{
    std::vector<int64_t> dims;
    if (shape == nullptr) {
        return dims;
    }
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        dims.push_back(shape->GetDim(i));
    }
    return dims;
}

class GroupedSituMxQuantTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupedSituMxQuantTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "GroupedSituMxQuantTest TearDown" << std::endl; }

    // Builds the infer-shape context for x/et and runs the registered infer function;
    // returns the context for output-shape inspection.
    // Context holder must outlive the context inspection, so the test owns it.
    struct InferResult {
        gert::KernelRunContextHolder holder;
        gert::InferShapeContext* context = nullptr;
    };

    static InferResult MakeInferContext(gert::StorageShape& xShape, ge::DataType xDtype, gert::StorageShape& etShape)
    {
        InferResult result;
        gert::StorageShape outY({});
        gert::StorageShape outScale({});
        const std::vector<gert::StorageShape*> inShapes = {&xShape, &etShape};
        const std::vector<gert::StorageShape*> outShapes = {&outY, &outScale};
        result.holder = gert::InferShapeContextFaker()
                            .SetOpType(OP_TYPE)
                            .NodeIoNum(2, 2)
                            .IrInstanceNum({1, 1})
                            .InputShapes(inShapes)
                            .OutputShapes(outShapes)
                            .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                            .Attr("beta", 1.0f)
                            .Attr("alpha", 1.0f)
                            .Attr("high_precision", false)
                            .Build();
        result.context = result.holder.GetContext<gert::InferShapeContext>();
        EXPECT_NE(result.context, nullptr);
        return result;
    }

    static void RunInferAndCheck(gert::StorageShape& xShape, ge::DataType xDtype, gert::StorageShape& etShape,
                                 const std::vector<int64_t>& expectY, const std::vector<int64_t>& expectScale)
    {
        auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE)->infer_shape;
        ASSERT_NE(inferShapeFunc, nullptr);
        InferResult result = MakeInferContext(xShape, xDtype, etShape);
        ASSERT_NE(result.context, nullptr);
        EXPECT_EQ(inferShapeFunc(result.context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(DimsOf(result.context->GetOutputShape(0)), expectY);
        EXPECT_EQ(DimsOf(result.context->GetOutputShape(1)), expectScale);
    }
};

TEST_F(GroupedSituMxQuantTest, grouped_situ_mx_quant_infershape_main_case)
{
    gert::StorageShape xShape({{128, 6144}, {128, 6144}});
    gert::StorageShape etShape({{2}, {2}});
    // y = x with last dim halved; groupCount = ceil(3072/32) = 96, scaleDim = ceil(96/2) = 48
    RunInferAndCheck(xShape, ge::DT_BF16, etShape, {128, 3072}, {128, 48, 2});
}

TEST_F(GroupedSituMxQuantTest, grouped_situ_mx_quant_infershape_multi_dim)
{
    gert::StorageShape xShape({{2, 3, 6144}, {2, 3, 6144}});
    gert::StorageShape etShape({{1}, {1}});
    RunInferAndCheck(xShape, ge::DT_FLOAT16, etShape, {2, 3, 3072}, {2, 3, 48, 2});
}

TEST_F(GroupedSituMxQuantTest, grouped_situ_mx_quant_infershape_epr256)
{
    gert::StorageShape xShape({{4, 512}, {4, 512}});
    gert::StorageShape etShape({{1}, {1}});
    RunInferAndCheck(xShape, ge::DT_BF16, etShape, {4, 256}, {4, 4, 2}); // groupCount = 8, scaleDim = 4
}

TEST_F(GroupedSituMxQuantTest, grouped_situ_mx_quant_infershape_odd_last_dim_fail)
{
    gert::StorageShape xShape({{128, 6143}, {128, 6143}});
    gert::StorageShape etShape({{1}, {1}});
    gert::StorageShape outY({});
    gert::StorageShape outScale({});
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<gert::StorageShape*>{&xShape, &etShape})
                      .OutputShapes(std::vector<gert::StorageShape*>{&outY, &outScale})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("beta", 1.0f)
                      .Attr("alpha", 1.0f)
                      .Attr("high_precision", false)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
} // namespace
