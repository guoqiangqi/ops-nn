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
 * \file test_matmul_fp32_infershape.cpp
 * \brief matmul_fp32 算子 infershape 单元测试
 */

#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

namespace {
class TestMatmulFp32Infershape : public testing::Test {};
} // namespace

TEST_F(TestMatmulFp32Infershape, matmul_fp32_infershape_basic)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulFp32")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x1_shape = {{16, 64}, {16, 64}};
    gert::StorageShape x2_shape = {{64, 32}, {64, 32}};
    gert::StorageShape bias_shape = {{32}, {32}};
    gert::StorageShape output_shape = {};

    auto holder = gert::InferShapeContextFacker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                      .OutputShapes({&output_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(TestMatmulFp32Infershape, matmul_fp32_infershape_without_bias)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulFp32")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape x1_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x2_shape = {{128, 16}, {128, 16}};
    gert::StorageShape output_shape = {};

    auto holder = gert::InferShapeContextFacker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x1_shape, &x2_shape})
                      .OutputShapes({&output_shape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
