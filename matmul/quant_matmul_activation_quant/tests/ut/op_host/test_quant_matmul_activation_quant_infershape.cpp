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

#include "log/log.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

namespace {

class TestQuantMatmulActivationQuantInferShape : public testing::Test {
};

// ---------------------------------------------------------------------------
// Case 1: basic valid shapes — FF, no bias, E4M3FN
// ---------------------------------------------------------------------------
TEST_F(TestQuantMatmulActivationQuantInferShape, basic_ff_nobias_e4m3)
{
    auto inferShapeFunc =
        gert::OpImplRegistry::GetInstance().GetOpImpl("QuantMatmulActivationQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const int64_t M = 128;
    const int64_t K = 512;
    const int64_t N = 256;

    gert::StorageShape x1Shape({M, K}, {M, K});
    gert::StorageShape x2Shape;
    x2Shape.MutableOriginShape() = gert::Shape({K, N});
    x2Shape.MutableStorageShape() = gert::Shape({K / 16, N / 16, 16, 16});
    gert::StorageShape x1ScaleShape({M, K / 32}, {M, K / 32});
    gert::StorageShape x2ScaleShape({K / 32, N}, {K / 32, N});
    gert::StorageShape yShape;
    gert::StorageShape yScaleShape;

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(5, 2)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
        .OutputShapes({&yShape, &yScaleShape})
        .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"activation_type", Ops::NN::AnyValue::CreateFrom<string>("gelu_tanh")},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("mx")},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(6.0f)}})
        .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// Case 2: transpose X2 + bias + E5M2
// ---------------------------------------------------------------------------
TEST_F(TestQuantMatmulActivationQuantInferShape, transpose_x2_bias_e5m2)
{
    auto inferShapeFunc =
        gert::OpImplRegistry::GetInstance().GetOpImpl("QuantMatmulActivationQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const int64_t M = 64;
    const int64_t K = 256;
    const int64_t N = 512;

    gert::StorageShape x1Shape({M, K}, {M, K});
    gert::StorageShape x2Shape;
    x2Shape.MutableOriginShape() = gert::Shape({N, K});
    x2Shape.MutableStorageShape() = gert::Shape({N / 16, K / 16, 16, 16});
    gert::StorageShape x1ScaleShape({M, K / 32}, {M, K / 32});
    gert::StorageShape x2ScaleShape({K / 32, N}, {K / 32, N});
    gert::StorageShape biasShape({N}, {N});
    gert::StorageShape yShape;
    gert::StorageShape yScaleShape;

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(5, 2)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, &biasShape, &x1ScaleShape, &x2ScaleShape})
        .OutputShapes({&yShape, &yScaleShape})
        .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                    {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"activation_type", Ops::NN::AnyValue::CreateFrom<string>("gelu_erf")},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("mx")},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(6.0f)}})
        .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// Case 3: batch dims (3D x1 and x2)
// ---------------------------------------------------------------------------
TEST_F(TestQuantMatmulActivationQuantInferShape, batch_3d)
{
    auto inferShapeFunc =
        gert::OpImplRegistry::GetInstance().GetOpImpl("QuantMatmulActivationQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const int64_t B = 4;
    const int64_t M = 128;
    const int64_t K = 512;
    const int64_t N = 256;

    gert::StorageShape x1Shape({B, M, K}, {B, M, K});
    gert::StorageShape x2Shape;
    x2Shape.MutableOriginShape() = gert::Shape({B, K, N});
    x2Shape.MutableStorageShape() = gert::Shape({B, K / 16, N / 16, 16, 16});
    gert::StorageShape x1ScaleShape({B, M, K / 32}, {B, M, K / 32});
    gert::StorageShape x2ScaleShape({B, K / 32, N}, {B, K / 32, N});
    gert::StorageShape yShape;
    gert::StorageShape yScaleShape;

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(5, 2)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
        .OutputShapes({&yShape, &yScaleShape})
        .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"activation_type", Ops::NN::AnyValue::CreateFrom<string>("gelu_tanh")},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("mx")},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(6.0f)}})
        .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

}  // namespace
