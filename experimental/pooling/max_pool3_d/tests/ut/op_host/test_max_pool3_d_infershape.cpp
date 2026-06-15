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

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/max_pool3_d_proto.h"
#include "any_value.h"

using ge::FORMAT_NCDHW;
using ge::FORMAT_NDHWC;
using ge::FORMAT_ND;

namespace {
struct MaxPool3DInferShapeCase {
    std::vector<int64_t> xShape;
    std::vector<int64_t> expectedYShape;
    ge::Format xFormat = FORMAT_ND;
    ge::Format yFormat = FORMAT_ND;
    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::string padding;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilation;
    int64_t ceilMode = 0;
    std::string dataFormat;
    ge::graphStatus expectedStatus = ge::GRAPH_FAILED;
    ge::DataType dtype = ge::DT_FLOAT16;
};

class MaxPool3DInferShapeTest : public testing::TestWithParam<MaxPool3DInferShapeCase> {};

TEST_P(MaxPool3DInferShapeTest, RuntimeInferShape)
{
    const auto& param = GetParam();
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape;
    for (const auto dim : param.xShape) {
        xShape.MutableOriginShape().AppendDim(dim);
        xShape.MutableStorageShape().AppendDim(dim);
    }
    gert::StorageShape yShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .NodeInputTd(0, param.dtype, param.xFormat, param.xFormat)
                      .NodeOutputTd(0, param.dtype, param.yFormat, param.yFormat)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(param.padding)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(param.ceilMode)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.dataFormat)}})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), param.expectedStatus);
    if (param.expectedStatus == ge::GRAPH_SUCCESS) {
        auto* context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_NE(context, nullptr);
        auto output = context->GetOutputShape(0);
        ASSERT_NE(output, nullptr);
        std::string expected = "[";
        for (size_t i = 0; i < param.expectedYShape.size(); ++i) {
            expected += std::to_string(param.expectedYShape[i]);
            if (i + 1 < param.expectedYShape.size()) {
                expected += ", ";
            }
        }
        expected += "]";
        ASSERT_EQ(Ops::Base::ToString(*output), expected);
    }
}

static MaxPool3DInferShapeCase kInferShapeCases[] = {
    {{1, 4, 5, 6, 3},
     {1, 2, 2, 3, 3},
     FORMAT_NDHWC,
     FORMAT_NDHWC,
     {2, 3, 2},
     {2, 2, 2},
     "VALID",
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1},
     0,
     "NDHWC",
     ge::GRAPH_SUCCESS},
    {{1, 4, 5, 6, 3},
     {1, 2, 2, 3, 3},
     FORMAT_NDHWC,
     FORMAT_NDHWC,
     {2, 3, 2},
     {2, 2, 2},
     "VALID",
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1},
     0,
     "NDHWC",
     ge::GRAPH_SUCCESS,
     ge::DT_BF16},
    {{2, 8, 5, 6, 7},
     {2, 8, 3, 3, 4},
     FORMAT_NCDHW,
     FORMAT_NCDHW,
     {1, 1, 2, 3, 2},
     {1, 1, 2, 2, 2},
     "SAME",
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     0,
     "NCDHW",
     ge::GRAPH_SUCCESS},
    {{1, 3, 3, 3, 2},
     {1, 2, 2, 2, 2},
     FORMAT_NDHWC,
     FORMAT_NDHWC,
     {2, 2, 2},
     {2, 2, 2},
     "CALCULATED",
     {1, 0, 1, 0, 1, 0},
     {1, 1, 1},
     1,
     "NDHWC",
     ge::GRAPH_SUCCESS},
    {{1, 4, 4, 4, 2},
     {},
     FORMAT_NDHWC,
     FORMAT_NDHWC,
     {2, 2, 2},
     {2, 2, 2},
     "CALCULATED",
     {0, 0, 0, 0},
     {1, 1, 1},
     0,
     "NDHWC",
     ge::GRAPH_FAILED},
    {{1, 4, 4, 4, 2},
     {},
     FORMAT_NDHWC,
     FORMAT_NDHWC,
     {2, 2, 2},
     {2, 2, 2},
     "VALID",
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1},
     0,
     "INVALID",
     ge::GRAPH_FAILED},
};

INSTANTIATE_TEST_CASE_P(MaxPool3D, MaxPool3DInferShapeTest, testing::ValuesIn(kInferShapeCases));
} // namespace
