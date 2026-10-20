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
 * \file test_weight_quant_batch_matmul_experiment_infershape.cpp
 * \brief weight_quant_batch_matmul_experiment 算子 infershape 单元测试
 */

#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

namespace {
class TestWeightQuantBatchMatmulExperimentInfershape : public testing::Test {};
} // namespace

TEST_F(TestWeightQuantBatchMatmulExperimentInfershape, wq_experiment_infershape_basic)
{
    auto
        inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("WeightQuantBatchMatmulExperiment")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{16, 64}, {16, 64}};
    gert::StorageShape weight_shape = {{64, 32}, {64, 32}};
    gert::StorageShape scale_shape = {{32}, {32}};
    gert::StorageShape output_shape = {};

    auto holder = gert::InferShapeContextFacker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &weight_shape, &scale_shape})
                      .OutputShapes({&output_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(TestWeightQuantBatchMatmulExperimentInfershape, wq_experiment_infershape_nd_3dim)
{
    auto
        inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("WeightQuantBatchMatmulExperiment")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x_shape = {{2, 8, 128}, {2, 8, 128}};
    gert::StorageShape weight_shape = {{128, 64}, {128, 64}};
    gert::StorageShape scale_shape = {{64}, {64}};
    gert::StorageShape output_shape = {};

    auto holder = gert::InferShapeContextFacker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &weight_shape, &scale_shape})
                      .OutputShapes({&output_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
