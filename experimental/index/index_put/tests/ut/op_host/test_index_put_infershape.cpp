/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_index_put_infershape.cpp
 * \brief IndexPut infershape UT: 校验 out shape 与 x shape 完全透传(多维/单元素/0 维标量)
 */
#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"

namespace ops {

// 构造 5 输入(x/value/indexed_sizes/indexed_strides/indices) + 1 输出(out) 的 infershape 上下文,
// 调用 IndexPut InferShape; out 回读自 context 的 output shape。
static ge::graphStatus RunIndexPutInferShape(gert::Shape& x, gert::Shape& out)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexPut");
    if (opImpl == nullptr || opImpl->infer_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape value = x;
    gert::Shape indexedSizes = {1};
    gert::Shape indexedStrides = {1};
    gert::Shape indices = {1};
    gert::Shape outShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x, &value, &indexedSizes, &indexedStrides, &indices})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ret = opImpl->infer_shape(context);
    if (ret == ge::GRAPH_SUCCESS && context->GetOutputShape(0) != nullptr) {
        out = *context->GetOutputShape(0);
    }
    return ret;
}

TEST(IndexPutInferShape, PassthroughMultiDim)
{
    gert::Shape x = {4, 3, 4};
    gert::Shape out = {};
    ASSERT_EQ(RunIndexPutInferShape(x, out), ge::GRAPH_SUCCESS);
    ASSERT_EQ(out.GetDimNum(), 3u);
    EXPECT_EQ(out.GetDim(0), 4);
    EXPECT_EQ(out.GetDim(1), 3);
    EXPECT_EQ(out.GetDim(2), 4);
}

TEST(IndexPutInferShape, SingleElement)
{
    gert::Shape x = {1};
    gert::Shape out = {};
    ASSERT_EQ(RunIndexPutInferShape(x, out), ge::GRAPH_SUCCESS);
    ASSERT_EQ(out.GetDimNum(), 1u);
    EXPECT_EQ(out.GetDim(0), 1);
}

TEST(IndexPutInferShape, ZeroDimScalar)
{
    gert::Shape x = {};
    gert::Shape out = {};
    ASSERT_EQ(RunIndexPutInferShape(x, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out.GetDimNum(), 0u);
}

} // namespace ops
