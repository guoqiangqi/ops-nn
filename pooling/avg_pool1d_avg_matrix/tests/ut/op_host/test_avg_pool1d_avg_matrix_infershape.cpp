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
#include "infershape_context_faker.h"
#include "base/registry/op_impl_space_registry_v2.h"

static std::vector<int64_t> ToVector(const gert::Shape &shape)
{
    std::vector<int64_t> shapeVec(shape.GetDimNum(), 0);
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        shapeVec[i] = shape.GetDim(i);
    }
    return shapeVec;
}

TEST(AvgPool1DAvgMatrixInferShapeTest, infer_shape_success)
{
    gert::StorageShape inputShape = {{1, 1, 1, 4}, {1, 1, 1, 4}};
    gert::StorageShape outputShape = {};
    int64_t ksize = 2;
    int64_t strides = 2;
    bool ceilMode = false;
    bool countIncludePad = true;
    std::vector<int64_t> pads = {1, 2};
    std::vector<gert::Tensor *> inputTensors = {(gert::Tensor *)&inputShape};
    std::vector<gert::StorageShape *> outputShapes = {&outputShape};
    auto contextHolder = gert::InferShapeContextFaker()
                             .SetOpType("AvgPool1DAvgMatrix")
                             .NodeIoNum(1, 1)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0)
                             .InputTensors(inputTensors)
                             .OutputShapes(outputShapes)
                             .Attr("ksize", ksize)
                             .Attr("strides", strides)
                             .Attr("pads", pads)
                             .Attr("ceil_mode", ceilMode)
                             .Attr("count_include_pad", countIncludePad)
                             .Build();

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    auto inferShapeFunc = spaceRegistry->GetOpImpl("AvgPool1DAvgMatrix")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(contextHolder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(*contextHolder.GetContext()->GetOutputShape(0)), std::vector<int64_t>({1, 16, 1, 3}));
}
