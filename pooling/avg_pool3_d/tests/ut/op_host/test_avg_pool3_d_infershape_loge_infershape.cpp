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

using ge::FORMAT_NDHWC;
using ge::FORMAT_NCDHW;
using ge::FORMAT_DHWCN;
using ge::FORMAT_ND;

static void RunAvgPool3DInferShapeFailure(
    std::initializer_list<int64_t> x_shape,
    ge::Format x_format,
    ge::Format y_format,
    std::vector<int64_t> ksize,
    std::vector<int64_t> strides,
    std::vector<int64_t> pads,
    bool ceil_mode,
    std::string data_format,
    std::string padding)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AvgPool3D")->infer_shape;

    gert::StorageShape x_ss = {x_shape, {}};
    gert::StorageShape y_ss = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, x_format, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, y_format, ge::Format::FORMAT_RESERVED)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(ceil_mode)},
                                  {"count_include_pad", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"divisor_override", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)}})
                      .InputShapes({&x_ss})
                      .OutputShapes({&y_ss})
                      .Build();

    ASSERT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST(AvgPool3DInferShapeLoge, fail_x_dim_not_5_op_loge_invalid_shapedim)
{
    RunAvgPool3DInferShapeFailure({8, 28, 60}, FORMAT_NCDHW, FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, "NCDHW", "VALID");
}

TEST(AvgPool3DInferShapeLoge, fail_x_format_ndhwc_but_x_format_nd_op_loge_invalid_format)
{
    RunAvgPool3DInferShapeFailure({8, 28, 8, 60, 88}, FORMAT_ND, FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, "NCDHW", "VALID");
}

TEST(AvgPool3DInferShapeLoge, fail_y_format_nd_op_loge_invalid_format)
{
    RunAvgPool3DInferShapeFailure({8, 28, 8, 60, 88}, FORMAT_NCDHW, FORMAT_ND,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, "NCDHW", "VALID");
}

TEST(AvgPool3DInferShapeLoge, fail_pads_size_invalid_op_loge_invalid_listsize)
{
    RunAvgPool3DInferShapeFailure({8, 28, 8, 60, 88}, FORMAT_NCDHW, FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0, 0}, false, "NCDHW", "VALID");
}

TEST(AvgPool3DInferShapeLoge, fail_pads_negative_op_loge_invalid_value)
{
    RunAvgPool3DInferShapeFailure({8, 28, 8, 60, 88}, FORMAT_NCDHW, FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {-1, -1, -1, -1, -1, -1}, false, "NCDHW", "VALID");
}

TEST(AvgPool3DInferShapeLoge, fail_strides_zero_op_loge_invalid_values)
{
    RunAvgPool3DInferShapeFailure({8, 28, 8, 60, 88}, FORMAT_NCDHW, FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, false, "NCDHW", "VALID");
}

TEST(AvgPool3DInferShapeLoge, fail_strides_zero_dhw_op_loge_invalid_values)
{
    RunAvgPool3DInferShapeFailure({8, 28, 8, 60, 88}, FORMAT_NCDHW, FORMAT_NCDHW,
        {2, 2, 2}, {0, 0, 0}, {0, 0, 0}, false, "NCDHW", "VALID");
}