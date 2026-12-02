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
 * \file test_lru_cache_v2_infershape.cpp
 * \brief lru_cache_v2 infer test
 */

#include <iostream>
#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "../../../../../tests/ut/common/any_value.h"
#include "../../../op_graph/lru_cache_v2_proto.h"

namespace {
class LRUCacheV2InferTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LRUCacheV2 Infer Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LRUCacheV2 Infer Test TearDown" << std::endl; }
};

TEST_F(LRUCacheV2InferTest, infer_shape_and_dtype_succeed)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("LRUCacheV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LRUCacheV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LRUCacheV2")->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    gert::StorageShape indexListShape = {{128}, {128}};
    gert::StorageShape dataShape = {{128, 8}, {128, 8}};
    gert::StorageShape cacheShape = {{4096}, {4096}};
    gert::StorageShape tagShape = {{512}, {512}};
    gert::StorageShape lastCallShape = {{1}, {1}};
    gert::StorageShape outDataShape;
    gert::StorageShape outCacheShape;
    gert::StorageShape outTagShape;
    gert::StorageShape outOffsetShape;
    gert::StorageShape outNotInCacheShape;
    gert::StorageShape outNumShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 6)
                      .InputShapes({&indexListShape, &dataShape, &cacheShape, &tagShape, &lastCallShape})
                      .OutputShapes({&outDataShape, &outCacheShape, &outTagShape, &outOffsetShape, &outNotInCacheShape,
                                     &outNumShape})
                      .NodeAttrs({{"pre_route_count", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetOutputShape(0)->GetDimNum(), 2);
    ASSERT_EQ(context->GetOutputShape(0)->GetDim(0), 128);
    ASSERT_EQ(context->GetOutputShape(0)->GetDim(1), 8);
    ASSERT_EQ(context->GetOutputShape(2)->GetDim(0), 512);
    ASSERT_EQ(context->GetOutputShape(3)->GetDim(0), 128);
    ASSERT_EQ(context->GetOutputShape(5)->GetDimNum(), 1);
    ASSERT_EQ(context->GetOutputShape(5)->GetDim(0), 1);

    ge::DataType indexDtype = ge::DT_INT32;
    ge::DataType dataDtype = ge::DT_FLOAT;
    ge::DataType tagDtype = ge::DT_INT32;
    ge::DataType lastCallDtype = ge::DT_INT32;
    ge::DataType outDataDtype = ge::DT_FLOAT;
    ge::DataType outCacheDtype = ge::DT_FLOAT;
    ge::DataType outTagDtype = ge::DT_INT32;
    ge::DataType outOffsetDtype = ge::DT_INT32;
    ge::DataType outNotInCacheDtype = ge::DT_INT32;
    ge::DataType outNumDtype = ge::DT_INT32;

    auto dtypeHolder = gert::InferDataTypeContextFaker()
                           .NodeIoNum(5, 6)
                           .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                           .InputDataTypes({&indexDtype, &dataDtype, &dataDtype, &tagDtype, &lastCallDtype})
                           .OutputDataTypes({&outDataDtype, &outCacheDtype, &outTagDtype, &outOffsetDtype,
                                             &outNotInCacheDtype, &outNumDtype})
                           .Build();

    ASSERT_EQ(inferDtypeFunc(dtypeHolder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
    ASSERT_EQ(dtypeHolder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(3), ge::DT_INT32);
}
} // namespace
