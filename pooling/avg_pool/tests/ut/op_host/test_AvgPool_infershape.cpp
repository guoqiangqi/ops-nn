/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "error_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

using ge::FORMAT_NCHW;
using ge::FORMAT_NHWC;
using ge::FORMAT_ND;

struct AvgPoolProtoTestParam {
    string case_name;

    std::initializer_list<int64_t> xOriginShape;
    std::initializer_list<int64_t> yOriginShape;

    ge::Format xFormat;
    ge::Format yFormat;

    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::string padding;
    std::string dataFormat;

    bool result;
};

class AvgPoolRuntimeInferShape : public testing::TestWithParam<AvgPoolProtoTestParam> {
};

TEST_P(AvgPoolRuntimeInferShape, general_cases) {
    AvgPoolProtoTestParam param = GetParam();
    std::cout << "run case " << param.case_name << std::endl;
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AvgPool")->infer_shape;

    gert::StorageShape xShape = {param.xOriginShape, {}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                        .NodeIoNum(1, 1)
                        .IrInstanceNum({1, 1})
                        .NodeInputTd(0, ge::DT_FLOAT16, param.xFormat, ge::Format::FORMAT_RESERVED)
                        .NodeOutputTd(0, ge::DT_FLOAT16, param.yFormat, ge::Format::FORMAT_RESERVED)
                        .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.ksize)},
                                    {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                                    {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(param.padding)},
                                    {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.dataFormat)}})
                        .InputShapes({&xShape})
                        .OutputShapes({&yShape})
                        .Build();

    if (param.result) {
        ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
        gert::Shape *output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
        ASSERT_EQ(Shape2String(*output), Shape2String(CreateShape(std::vector<int64_t>(param.yOriginShape))));
    } else {
        ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    }
}

static AvgPoolProtoTestParam general_cases_params[] = {
  { "AvgPool_basic_NCHW_VALID",
    {1, 64, 32, 32}, {1, 64, 16, 16}, FORMAT_NCHW, FORMAT_NCHW,
    {1, 1, 2, 2}, {1, 1, 2, 2}, "VALID", "NCHW", true
  },
  { "AvgPool_basic_NHWC_SAME",
    {3, 16, 16, 64}, {3, 16, 16, 64}, FORMAT_NHWC, FORMAT_NHWC,
    {1, 2, 2, 1}, {1, 1, 1, 1}, "SAME", "NHWC", true
  },
  { "AvgPool_basic_NCHW_SAME",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NCHW, FORMAT_NCHW,
    {1, 1, 3, 3}, {1, 1, 1, 1}, "SAME", "NCHW", true
  },
  { "AvgPool_invalidKsize_NCHW",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NCHW, FORMAT_NCHW,
    {1, 1, -2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", false
  },
  { "AvgPool_invalidKsize_NHWC",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NHWC, FORMAT_NHWC,
    {1, -1, 2, 1}, {1, 1, 1, 1}, "SAME", "NHWC", false
  },
  { "AvgPool_invalidKsize_size",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NCHW, FORMAT_NCHW,
    {1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", false
  },
  { "AvgPool_invalidStride_NHWC",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NHWC, FORMAT_NHWC,
    {1, 1, 2, 1}, {1, -1, -1, 1}, "SAME", "NHWC", false
  },
  { "AvgPool_invalidStride_size",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NHWC, FORMAT_NHWC,
    {1, 1, 2, 1}, {1, 1}, "SAME", "NHWC", false
  },
  { "AvgPool_invalidStride_zero",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NCHW, FORMAT_NCHW,
    {1, 1, 2, 2}, {1, 1, 0, 1}, "SAME", "NCHW", false
  },
  { "AvgPool_invalidDataFormat",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_ND, FORMAT_NCHW,
    {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", false
  },
  { "AvgPool_invalidOutputFormat",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NCHW, FORMAT_ND,
    {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", false
  },
  { "AvgPool_invalidInputDimSize",
    {1, 128, 32}, {1, 128, 32, 32}, FORMAT_NHWC, FORMAT_NHWC,
    {1, 2, 2, 1}, {1, 1, 1, 1}, "SAME", "NHWC", false
  },
  { "AvgPool_invalidPadmode",
    {1, 128, 32, 32}, {1, 128, 32, 32}, FORMAT_NCHW, FORMAT_NCHW,
    {1, 1, 2, 2}, {1, 1, 1, 1}, "CALCULATED", "NCHW", false
  },
};

INSTANTIATE_TEST_CASE_P(AvgPool, AvgPoolRuntimeInferShape, testing::ValuesIn(general_cases_params));
