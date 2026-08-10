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
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

TEST(AttentionResidualsPhase1InferShape, ProducesPhase1OutputShapes)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AttentionResidualsPhase1");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);

    gert::StorageShape blockResidual = {{2, 8, 7168}, {2, 8, 7168}};
    gert::StorageShape effectiveQuery = {{24, 7168}, {24, 7168}};
    gert::StorageShape validBlocks = {{1}, {1}};
    gert::StorageShape m;
    gert::StorageShape o;
    gert::StorageShape l;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&blockResidual, &effectiveQuery, &validBlocks})
                      .OutputShapes({&m, &o, &l})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    const auto* mShape = context->GetOutputShape(0);
    const auto* oShape = context->GetOutputShape(1);
    const auto* lShape = context->GetOutputShape(2);
    ASSERT_EQ(mShape->GetDimNum(), 2U);
    EXPECT_EQ(mShape->GetDim(0), 24);
    EXPECT_EQ(mShape->GetDim(1), 2);
    ASSERT_EQ(oShape->GetDimNum(), 3U);
    EXPECT_EQ(oShape->GetDim(0), 24);
    EXPECT_EQ(oShape->GetDim(1), 2);
    EXPECT_EQ(oShape->GetDim(2), 7168);
    ASSERT_EQ(lShape->GetDimNum(), 2U);
    EXPECT_EQ(lShape->GetDim(0), 24);
    EXPECT_EQ(lShape->GetDim(1), 2);
}

TEST(AttentionResidualsPhase1InferShape, ProducesFp32Outputs)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AttentionResidualsPhase1");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    ge::DataType blockResidual = ge::DT_FLOAT;
    ge::DataType effectiveQuery = ge::DT_FLOAT;
    ge::DataType validBlocks = ge::DT_INT32;
    ge::DataType m = ge::DT_UNDEFINED;
    ge::DataType o = ge::DT_UNDEFINED;
    ge::DataType l = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputDataTypes({&blockResidual, &effectiveQuery, &validBlocks})
                      .OutputDataTypes({&m, &o, &l})
                      .Build();

    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT);
}
