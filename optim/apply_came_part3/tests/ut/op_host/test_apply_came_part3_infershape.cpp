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
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "../../../op_graph/apply_came_part3_proto.h"

namespace {
class ApplyCamePart3InferTest : public testing::Test {};

gert::KernelRunContextHolder BuildShapeContext(gert::Shape& uShape, gert::Shape& mShape, gert::Shape& mOutShape,
                                               gert::Shape& rowShape, gert::Shape& colShape,
                                               gert::Shape& totalShape)
{
    static gert::Shape scalarShape = {1};
    static gert::Shape globalShape = {2};
    return gert::InferShapeContextFaker()
        .NodeIoNum(7, 4)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&uShape, &mShape, &scalarShape, &scalarShape, &scalarShape, &scalarShape, &globalShape})
        .OutputShapes({&mOutShape, &rowShape, &colShape, &totalShape})
        .Build();
}

TEST_F(ApplyCamePart3InferTest, InfersFourOutputShapes)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyCamePart3");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::Shape uShape = {29, 3907};
    gert::Shape mShape = {29, 3907};
    gert::Shape mOutShape;
    gert::Shape rowShape;
    gert::Shape colShape;
    gert::Shape totalShape;
    auto holder = BuildShapeContext(uShape, mShape, mOutShape, rowShape, colShape, totalShape);

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto inferredMOutShape = context->GetOutputShape(0);
    auto inferredRowShape = context->GetOutputShape(1);
    auto inferredColShape = context->GetOutputShape(2);
    auto inferredTotalShape = context->GetOutputShape(3);
    ASSERT_NE(inferredMOutShape, nullptr);
    ASSERT_NE(inferredRowShape, nullptr);
    ASSERT_NE(inferredColShape, nullptr);
    ASSERT_NE(inferredTotalShape, nullptr);
    EXPECT_EQ(inferredMOutShape->GetDimNum(), 2U);
    EXPECT_EQ(inferredMOutShape->GetDim(0), 29);
    EXPECT_EQ(inferredMOutShape->GetDim(1), 3907);
    EXPECT_EQ(inferredRowShape->GetDimNum(), 1U);
    EXPECT_EQ(inferredRowShape->GetDim(0), 29);
    EXPECT_EQ(inferredColShape->GetDimNum(), 1U);
    EXPECT_EQ(inferredColShape->GetDim(0), 3907);
    EXPECT_EQ(inferredTotalShape->GetDimNum(), 1U);
    EXPECT_EQ(inferredTotalShape->GetDim(0), 1);
}

TEST_F(ApplyCamePart3InferTest, PropagatesUnknownRank)
{
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyCamePart3")->infer_shape;
    gert::Shape uShape = {-2};
    gert::Shape mShape = {-2};
    gert::Shape mOutShape;
    gert::Shape rowShape;
    gert::Shape colShape;
    gert::Shape totalShape;
    auto holder = BuildShapeContext(uShape, mShape, mOutShape, rowShape, colShape, totalShape);

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShape(context), ge::GRAPH_SUCCESS);
    auto inferredMOutShape = context->GetOutputShape(0);
    auto inferredRowShape = context->GetOutputShape(1);
    auto inferredColShape = context->GetOutputShape(2);
    auto inferredTotalShape = context->GetOutputShape(3);
    ASSERT_NE(inferredMOutShape, nullptr);
    ASSERT_NE(inferredRowShape, nullptr);
    ASSERT_NE(inferredColShape, nullptr);
    ASSERT_NE(inferredTotalShape, nullptr);
    EXPECT_TRUE(Ops::Base::IsUnknownRank(*inferredMOutShape));
    EXPECT_TRUE(Ops::Base::IsUnknownRank(*inferredRowShape));
    EXPECT_TRUE(Ops::Base::IsUnknownRank(*inferredColShape));
    EXPECT_EQ(inferredTotalShape->GetDimNum(), 1U);
    EXPECT_EQ(inferredTotalShape->GetDim(0), 1);
}

TEST_F(ApplyCamePart3InferTest, PropagatesUnknownDimensions)
{
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyCamePart3")->infer_shape;
    gert::Shape uShape = {-1, 32};
    gert::Shape mShape = {-1, 32};
    gert::Shape mOutShape;
    gert::Shape rowShape;
    gert::Shape colShape;
    gert::Shape totalShape;
    auto holder = BuildShapeContext(uShape, mShape, mOutShape, rowShape, colShape, totalShape);

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShape(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), -1);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(1), 32);
    EXPECT_EQ(context->GetOutputShape(1)->GetDim(0), -1);
    EXPECT_EQ(context->GetOutputShape(2)->GetDim(0), 32);
    EXPECT_EQ(context->GetOutputShape(3)->GetDim(0), 1);
}

TEST_F(ApplyCamePart3InferTest, RejectsRankAndShapeMismatch)
{
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyCamePart3")->infer_shape;
    gert::Shape badRank = {64};
    gert::Shape matrix = {64, 32};
    gert::Shape mOutShape;
    gert::Shape rowShape;
    gert::Shape colShape;
    gert::Shape totalShape;
    auto badRankHolder = BuildShapeContext(badRank, matrix, mOutShape, rowShape, colShape, totalShape);
    EXPECT_EQ(inferShape(badRankHolder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);

    gert::Shape uShape = {64, 32};
    gert::Shape badMomentShape = {64, 31};
    auto mismatchHolder = BuildShapeContext(uShape, badMomentShape, mOutShape, rowShape, colShape, totalShape);
    EXPECT_EQ(inferShape(mismatchHolder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ApplyCamePart3InferTest, InfersMomentAndReductionDtypes)
{
    auto inferDtype = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyCamePart3")->infer_datatype;
    ASSERT_NE(inferDtype, nullptr);
    for (ge::DataType momentDtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        ge::DataType uDtype = ge::DT_FLOAT;
        ge::DataType scalarDtype = ge::DT_FLOAT;
        ge::DataType globalDtype = ge::DT_INT64;
        ge::DataType out0 = ge::DT_UNDEFINED;
        ge::DataType out1 = ge::DT_UNDEFINED;
        ge::DataType out2 = ge::DT_UNDEFINED;
        ge::DataType out3 = ge::DT_UNDEFINED;
        auto holder = gert::InferDataTypeContextFaker()
                          .NodeIoNum(7, 4)
                          .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                          .InputDataTypes({&uDtype, &momentDtype, &scalarDtype, &scalarDtype, &scalarDtype,
                                           &scalarDtype, &globalDtype})
                          .OutputDataTypes({&out0, &out1, &out2, &out3})
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_EQ(inferDtype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), momentDtype);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
        EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT);
        EXPECT_EQ(context->GetOutputDataType(3), ge::DT_FLOAT);
    }
}
} // namespace
