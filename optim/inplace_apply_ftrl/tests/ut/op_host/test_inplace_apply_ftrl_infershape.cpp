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
#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/inplace_apply_ftrl_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class InplaceApplyFtrlInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyFtrl InferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyFtrl InferShape Test TearDown" << std::endl; }
};

static void DoInferShapeTest(gert::StorageShape& inputShape, ge::graphStatus expectedStatus)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyFtrl")->infer_shape;
    gert::StorageShape outVarShape = {{}, {}};
    gert::StorageShape outAccumShape = {{}, {}};
    gert::StorageShape outLinearShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(8, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&inputShape, &inputShape, &inputShape, &inputShape, &inputShape, &inputShape,
                                    &inputShape, &inputShape})
                      .OutputShapes({&outVarShape, &outAccumShape, &outLinearShape})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetOutputShape(0)->GetDimNum(), inputShape.GetOriginShape().GetDimNum());
        EXPECT_EQ(context->GetOutputShape(1)->GetDimNum(), inputShape.GetOriginShape().GetDimNum());
        EXPECT_EQ(context->GetOutputShape(2)->GetDimNum(), inputShape.GetOriginShape().GetDimNum());
    }
}

TEST_F(InplaceApplyFtrlInferShapeTest, infershape_1d_fp32_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyFtrl")->infer_shape;

    gert::StorageShape varShape = {{128}, {128}};
    gert::StorageShape outVarShape = {{}, {}};
    gert::StorageShape outAccumShape = {{}, {}};
    gert::StorageShape outLinearShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(8, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&varShape, &varShape, &varShape, &varShape, &varShape, &varShape, &varShape, &varShape})
                      .OutputShapes({&outVarShape, &outAccumShape, &outLinearShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const auto* actualVarShape = context->GetOutputShape(0);
    const auto* actualAccumShape = context->GetOutputShape(1);
    const auto* actualLinearShape = context->GetOutputShape(2);
    ASSERT_NE(actualVarShape, nullptr);
    ASSERT_NE(actualAccumShape, nullptr);
    ASSERT_NE(actualLinearShape, nullptr);
    EXPECT_EQ(actualVarShape->GetDimNum(), 1);
    EXPECT_EQ(actualVarShape->GetDim(0), 128);
    EXPECT_EQ(actualAccumShape->GetDimNum(), 1);
    EXPECT_EQ(actualAccumShape->GetDim(0), 128);
    EXPECT_EQ(actualLinearShape->GetDimNum(), 1);
    EXPECT_EQ(actualLinearShape->GetDim(0), 128);
}

TEST_F(InplaceApplyFtrlInferShapeTest, infershape_2d_test)
{
    gert::StorageShape shape2d = {{2, 3}, {2, 3}};
    DoInferShapeTest(shape2d, ge::GRAPH_SUCCESS);
}

TEST_F(InplaceApplyFtrlInferShapeTest, infershape_rank0_test)
{
    gert::StorageShape rank0Shape = {{}, {}};
    DoInferShapeTest(rank0Shape, ge::GRAPH_SUCCESS);
}

TEST_F(InplaceApplyFtrlInferShapeTest, MissingStateOrOutputReportsOneError)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyFtrl");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    for (bool missingOutput : {false, true}) {
        for (size_t slot = 0; slot < 3; ++slot) {
            SCOPED_TRACE(slot);
            SCOPED_TRACE(missingOutput);
            gert::StorageShape state = {{2, 3}, {2, 3}};
            auto holder = gert::InferShapeContextFaker()
                              .SetOpType("InplaceApplyFtrl")
                              .NodeIoNum(8, 3)
                              .InputShapes({&state, &state, &state, &state, &state, &state, &state, &state})
                              .OutputShapes({&state, &state, &state})
                              .Build();
            auto* kernel = holder.GetContext<gert::KernelContext>();
            auto* value = missingOutput ? kernel->GetOutput(slot) : kernel->MutableInput(slot);
            ASSERT_NE(value, nullptr);
            value->Set(nullptr, nullptr);
            manager.GetRawErrorMessages();
            EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
            const auto errors = manager.GetRawErrorMessages();
            ASSERT_EQ(errors.size(), 1U);
            EXPECT_EQ(errors[0].error_id, missingOutput ? "EZ1014" : "EZ0004");
        }
    }
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(nullptr), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
}

namespace {
auto BuildDtypeContext(ge::DataType dtype, size_t outputs = 3, int changedInput = -1)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpName("InplaceApplyFtrl")
        .OpType("InplaceApplyFtrl")
        .IOInstanceNum(std::vector<uint32_t>(8, 1), std::vector<uint32_t>(outputs, 1));
    for (size_t i = 0; i < 8; ++i) {
        builder.InputTensorDesc(i, static_cast<int>(i) == changedInput ? ge::DT_FLOAT16 : dtype, ge::FORMAT_ND,
                                ge::FORMAT_ND);
    }
    for (size_t i = 0; i < outputs; ++i) {
        builder.OutputTensorDesc(i, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    return builder.Build();
}

void ExpectDtypeError(gert::InferDataTypeContext* context, const char* code)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyFtrl");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, code);
}
} // namespace

TEST(InplaceApplyFtrlInferDtype, MissingOutputSlotsFailOnce)
{
    for (size_t outputs : {1U, 2U}) {
        SCOPED_TRACE(outputs);
        auto holder = BuildDtypeContext(ge::DT_FLOAT, outputs);
        ASSERT_NE(holder.GetContext(), nullptr);
        ExpectDtypeError(holder.GetContext(), "EZ1014");
    }
}

TEST(InplaceApplyFtrlInferDtype, RejectsNullContext) { ExpectDtypeError(nullptr, "EZ1014"); }

TEST(InplaceApplyFtrlInferDtype, RejectsUnsupportedAndMixedDtypesOnce)
{
    for (auto dtype : {ge::DT_INT32, ge::DT_DOUBLE, ge::DT_UNDEFINED}) {
        auto holder = BuildDtypeContext(dtype);
        ExpectDtypeError(holder.GetContext(), "EZ0019");
    }
    for (int input = 0; input < 8; ++input) {
        SCOPED_TRACE(input);
        auto holder = BuildDtypeContext(ge::DT_FLOAT, 3, input);
        ExpectDtypeError(holder.GetContext(), "EZ0019");
    }
}

TEST(InplaceApplyFtrlInferDtype, SetsAllThreeOutputs)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyFtrl");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        auto holder = BuildDtypeContext(dtype);
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(context->GetOutputDataType(i), dtype);
        }
    }
}
