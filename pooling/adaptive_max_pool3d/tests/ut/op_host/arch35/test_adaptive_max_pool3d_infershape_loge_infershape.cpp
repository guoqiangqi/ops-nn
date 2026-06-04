/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

using ge::FORMAT_NCDHW;
using ge::FORMAT_ND;

static void RunAdaptiveMaxPool3dInferShapeFailure(
    std::initializer_list<int64_t> x_shape,
    ge::Format x_format,
    std::vector<int64_t> output_size,
    int64_t indices_dtype)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveMaxPool3d")->infer_shape;

    gert::StorageShape x_ss = {x_shape, {}};
    gert::StorageShape y_ss = {{}, {}};
    gert::StorageShape indices_ss = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 2})
                      .NodeInputTd(0, ge::DT_FLOAT16, x_format, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(1, ge::DT_INT32, FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
                      .NodeAttrs({{"output_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(output_size)},
                                  {"indices_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(indices_dtype)}})
                      .InputShapes({&x_ss})
                      .OutputShapes({&y_ss, &indices_ss})
                      .Build();

    ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dInferShapeLoge, fail_dim_not_4_or_5_op_loge_invalid_shapedim)
{
    RunAdaptiveMaxPool3dInferShapeFailure({1, 2, 3, 4, 5, 6}, FORMAT_NCDHW, {1, 1, 1}, 3);
}

TEST(AdaptiveMaxPool3dInferShapeLoge, fail_dim_2d_op_loge_invalid_shapedim)
{
    RunAdaptiveMaxPool3dInferShapeFailure({1, 2}, FORMAT_NCDHW, {1, 1, 1}, 3);
}

TEST(AdaptiveMaxPool3dInferShapeLoge, fail_dim_3d_op_loge_invalid_shapedim)
{
    RunAdaptiveMaxPool3dInferShapeFailure({1, 2, 3}, FORMAT_NCDHW, {1, 1, 1}, 3);
}

TEST(AdaptiveMaxPool3dInferShapeLoge, fail_output_size_len_2_op_loge_invalid_listsize)
{
    RunAdaptiveMaxPool3dInferShapeFailure({3, 2, 14, 14, 3}, FORMAT_NCDHW, {7, 5}, 3);
}

TEST(AdaptiveMaxPool3dInferShapeLoge, fail_output_size_len_4_op_loge_invalid_listsize)
{
    RunAdaptiveMaxPool3dInferShapeFailure({3, 2, 14, 14, 3}, FORMAT_NCDHW, {7, 5, 3, 2}, 3);
}

TEST(AdaptiveMaxPool3dInferShapeLoge, fail_output_size_len_5_op_loge_invalid_listsize)
{
    RunAdaptiveMaxPool3dInferShapeFailure({3, 2, 14, 14, 3}, FORMAT_NCDHW, {7, 5, 3, 2, 1}, 3);
}