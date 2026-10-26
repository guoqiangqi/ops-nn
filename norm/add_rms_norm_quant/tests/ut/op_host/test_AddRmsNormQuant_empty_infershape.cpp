/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "../../../op_graph/add_rms_norm_quant_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

namespace {
// gert::StorageShape only constructs from initializer_list pairs, so build one from a Shape.
gert::StorageShape MakeStorageShape(const gert::Shape& shape)
{
    gert::StorageShape storage;
    storage.MutableShape() = shape;
    storage.MutableStorageShape() = shape;
    return storage;
}

// Mirrors the existing CheckSecondQuantInferShape helper, parameterised over the empty x1 shape and
// the optional second-quant parameter shape. secondQuant == nullptr means neither scales2 nor
// zeroPoints2 is fed (y2 must stay the documented {1} placeholder and must not be numerically read).
// x1Shape's tail axis drives gamma/scales1: {0,64}->{64,}, {4,0}->{0,}.
void CheckEmptyInferShape(const std::string& opType, size_t outputNum, const gert::Shape& x1Shape,
                          const gert::Shape* secondQuantShape, bool secondQuantIsZp2)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::Shape quantShape{x1Shape.GetDim(x1Shape.GetDimNum() - 1)};
    gert::StorageShape xStorage = MakeStorageShape(x1Shape);
    gert::StorageShape quantStorage = MakeStorageShape(quantShape);
    gert::StorageShape secondStorage = MakeStorageShape(gert::Shape{1});
    std::vector<gert::StorageShape*> inputShapes = {&xStorage, &xStorage, &quantStorage, &quantStorage};
    std::vector<uint32_t> inputInstanceNum = {1, 1, 1, 1, 0, 0, 0, 0};
    if (secondQuantShape != nullptr) {
        secondStorage = MakeStorageShape(*secondQuantShape);
        inputShapes.emplace_back(&secondStorage);
        // scales2 sits at IR index 4, zeroPoints2 at IR index 6.
        inputInstanceNum[secondQuantIsZp2 ? 6 : 4] = 1;
    }

    auto faker = gert::InferShapeContextFaker();
    faker.SetOpType(opType)
        .NodeIoNum(8, outputNum)
        .IrInstanceNum(inputInstanceNum, std::vector<uint32_t>(outputNum, 1))
        .InputShapes(inputShapes);
    auto holder = faker.Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->infer_shape(context), ge::GRAPH_SUCCESS);

    const size_t dimNum = x1Shape.GetDimNum();
    // y1/x (/resOut for V2) must copy x1Shape — 0-dim values propagate verbatim.
    const gert::Shape* y1Shape = context->GetOutputShape(0);
    const gert::Shape* y2Shape = context->GetOutputShape(1);
    const gert::Shape* xOutShape = context->GetOutputShape(2);
    ASSERT_NE(y1Shape, nullptr);
    ASSERT_NE(y2Shape, nullptr);
    ASSERT_NE(xOutShape, nullptr);
    ASSERT_EQ(y1Shape->GetDimNum(), dimNum);
    ASSERT_EQ(xOutShape->GetDimNum(), dimNum);
    for (size_t i = 0; i < dimNum; ++i) {
        EXPECT_EQ(y1Shape->GetDim(i), x1Shape.GetDim(i));
        EXPECT_EQ(xOutShape->GetDim(i), x1Shape.GetDim(i));
    }
    if (outputNum == 4) {
        const gert::Shape* resOutShape = context->GetOutputShape(3);
        ASSERT_NE(resOutShape, nullptr);
        ASSERT_EQ(resOutShape->GetDimNum(), dimNum);
        for (size_t i = 0; i < dimNum; ++i) {
            EXPECT_EQ(resOutShape->GetDim(i), x1Shape.GetDim(i));
        }
    }

    // y2: with a present second quant param (present-empty (0,) has dimNum 1 != 0, so it counts as
    // present) y2 copies x1Shape; without one y2 stays the documented {1} placeholder (A-10: never
    // written, never numerically read — no Duplicate-style non-empty fill exists).
    if (secondQuantShape != nullptr) {
        ASSERT_EQ(y2Shape->GetDimNum(), dimNum);
        for (size_t i = 0; i < dimNum; ++i) {
            EXPECT_EQ(y2Shape->GetDim(i), x1Shape.GetDim(i));
        }
    } else {
        ASSERT_EQ(y2Shape->GetDimNum(), 1);
        EXPECT_EQ(y2Shape->GetDim(0), 1);
    }
}
} // namespace

class AddRmsNormQuantEmpty : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddRmsNormQuant Empty InferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddRmsNormQuant Empty InferShape Test TearDown" << std::endl; }
};

// IS-01: V1, leading-dim empty x1=(0,64), no second quant params -> y2 == {1} placeholder.
TEST_F(AddRmsNormQuantEmpty, v1_leading_empty_no_second)
{
    gert::Shape x1{0, 64};
    CheckEmptyInferShape("AddRmsNormQuant", 3, x1, nullptr, false);
}

// IS-02: V1, leading-dim empty x1=(0,64), zeroPoints2=(64,) present -> y2 = x1Shape.
TEST_F(AddRmsNormQuantEmpty, v1_leading_empty_zp2_present)
{
    gert::Shape x1{0, 64};
    gert::Shape zp2{64};
    CheckEmptyInferShape("AddRmsNormQuant", 3, x1, &zp2, true);
}

// IS-03: V1, leading-dim empty x1=(0,64), zeroPoints2=(0,) present-empty (dimNum 1 != 0 -> present,
// second quant enabled) -> y2 = x1Shape. Guards the optional-absent vs present-empty boundary (A-16).
TEST_F(AddRmsNormQuantEmpty, v1_leading_empty_zp2_present_empty)
{
    gert::Shape x1{0, 64};
    gert::Shape zp2{0};
    CheckEmptyInferShape("AddRmsNormQuant", 3, x1, &zp2, true);
}

// IS-04: V1, tail-dim empty x1=(4,0), no second quant params -> y1/x=(4,0), y2 == {1}.
TEST_F(AddRmsNormQuantEmpty, v1_tail_empty_no_second)
{
    gert::Shape x1{4, 0};
    CheckEmptyInferShape("AddRmsNormQuant", 3, x1, nullptr, false);
}

// IS-05: V1, tail-dim empty x1=(4,0), scales2=(0,) present-empty -> y2 = (4,0).
TEST_F(AddRmsNormQuantEmpty, v1_tail_empty_scales2_present_empty)
{
    gert::Shape x1{4, 0};
    gert::Shape s2{0};
    CheckEmptyInferShape("AddRmsNormQuant", 3, x1, &s2, false);
}

// IS-06: V2 registration path, leading-dim empty, no second quant params -> y1/x/resOut = (0,64), y2 == {1}.
TEST_F(AddRmsNormQuantEmpty, v2_leading_empty_no_second)
{
    gert::Shape x1{0, 64};
    CheckEmptyInferShape("AddRmsNormQuantV2", 4, x1, nullptr, false);
}

// IS-07: V2, leading-dim empty, zeroPoints2=(64,) present -> y2 = (0,64).
TEST_F(AddRmsNormQuantEmpty, v2_leading_empty_zp2_present)
{
    gert::Shape x1{0, 64};
    gert::Shape zp2{64};
    CheckEmptyInferShape("AddRmsNormQuantV2", 4, x1, &zp2, true);
}

// IS-08: V2, tail-dim empty, no second quant params -> y1/x/resOut = (4,0), y2 == {1}.
TEST_F(AddRmsNormQuantEmpty, v2_tail_empty_no_second)
{
    gert::Shape x1{4, 0};
    CheckEmptyInferShape("AddRmsNormQuantV2", 4, x1, nullptr, false);
}

// IS-09: V2, tail-dim empty, scales2=(0,) present-empty -> y2 = (4,0).
TEST_F(AddRmsNormQuantEmpty, v2_tail_empty_scales2_present_empty)
{
    gert::Shape x1{4, 0};
    gert::Shape s2{0};
    CheckEmptyInferShape("AddRmsNormQuantV2", 4, x1, &s2, false);
}

// IS-10: empty x1 must not affect InferDataType — y1/y2 follow dst_type, x (/resOut for V2) follow x1.
TEST_F(AddRmsNormQuantEmpty, v1_v2_leading_empty_infer_dtype)
{
    {
        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormQuant");
        ASSERT_NE(opImpl, nullptr);
        ASSERT_NE(opImpl->infer_datatype, nullptr);
        ge::DataType inputRef = ge::DT_FLOAT16;
        ge::DataType yRef = ge::DT_FLOAT8_E4M3FN;
        auto holder = gert::InferDataTypeContextFaker()
                          .IrInputNum(7)
                          .NodeIoNum(7, 3)
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                      {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                      {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(36)}})
                          .InputDataTypes({&inputRef, &inputRef, &inputRef, &inputRef, &inputRef, &inputRef, &inputRef})
                          .OutputDataTypes({&yRef, &yRef, &inputRef})
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), yRef);
        EXPECT_EQ(context->GetOutputDataType(1), yRef);
        EXPECT_EQ(context->GetOutputDataType(2), inputRef);
    }
    {
        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormQuantV2");
        ASSERT_NE(opImpl, nullptr);
        ASSERT_NE(opImpl->infer_datatype, nullptr);
        ge::DataType inputRef = ge::DT_FLOAT16;
        ge::DataType yRef = ge::DT_FLOAT8_E4M3FN;
        auto holder = gert::InferDataTypeContextFaker()
                          .IrInputNum(8)
                          .NodeIoNum(8, 4)
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                      {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                      {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(36)}})
                          .InputDataTypes(
                              {&inputRef, &inputRef, &inputRef, &inputRef, &inputRef, &inputRef, &inputRef, &inputRef})
                          .OutputDataTypes({&yRef, &yRef, &inputRef, &inputRef})
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), yRef);
        EXPECT_EQ(context->GetOutputDataType(1), yRef);
        EXPECT_EQ(context->GetOutputDataType(2), inputRef);
        EXPECT_EQ(context->GetOutputDataType(3), inputRef);
    }
}
