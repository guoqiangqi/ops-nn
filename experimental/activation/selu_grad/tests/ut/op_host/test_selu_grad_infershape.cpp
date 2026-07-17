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
 * \file test_selu_grad_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "infer_shape_context_faker.h"
#include "op_impl_registry.h"

using namespace std;
using namespace ge;

class SeluGradInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "SeluGradInfershape SetUp" << endl; }
    static void TearDownTestCase() { cout << "SeluGradInfershape TearDown" << endl; }
};

static ge::graphStatus RunSeluGradInfershape(
    const gert::StorageShape& gradShape, const gert::StorageShape& outShape, std::vector<int64_t>& outDims)
{
    auto infershape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("SeluGrad")
                      .NodeIoNum(2, 1)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes({const_cast<gert::StorageShape*>(&gradShape), const_cast<gert::StorageShape*>(&outShape)})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::graphStatus ret = infershape_func(context);
    if (ret == ge::GRAPH_SUCCESS) {
        const gert::Shape* out = context->GetOutputShape(0);
        if (out != nullptr) {
            for (size_t i = 0; i < out->GetDimNum(); i++) {
                outDims.push_back(out->GetDim(i));
            }
        }
    }
    return ret;
}

TEST_F(SeluGradInfershape, selu_grad_infershape_success)
{
    gert::StorageShape gradShape({3, 4}, {3, 4});
    gert::StorageShape outShape({3, 4}, {3, 4});
    std::vector<int64_t> outDims;
    EXPECT_EQ(RunSeluGradInfershape(gradShape, outShape, outDims), ge::GRAPH_SUCCESS);
    ASSERT_EQ(outDims.size(), 2u);
    EXPECT_EQ(outDims[0], 3);
    EXPECT_EQ(outDims[1], 4);
}
