/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file test_inplace_apply_proximal_adagrad_infershape.cpp
 * \brief InferShape UT for InplaceApplyProximalAdagrad (iteration 1, fp32 core path).
 *
 * Verifies:
 *   - Output var shape = input var shape (output 0)
 *   - Output accum shape = input accum shape (output 1)
 *   - Output dtype inherits from input var dtype
 *   - Multi-rank coverage: 0D (scalar), 1D, 2D, 3D, 5D
 *   - Empty tensor (dim=0)
 *   - All supported dtypes: fp32, fp16, bf16
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class InplaceApplyProximalAdagradInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyProximalAdagradInferShape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyProximalAdagradInferShape TearDown" << std::endl; }
};

// =============================================================================
// Helper: build 6-input 2-output InferShapeContextPara
// Inputs: var, accum, lr, l1, l2, grad
// Outputs: var (shape TBD), accum (shape TBD)
// =============================================================================
static gert::InfershapeContextPara MakeParam(const std::string& opName, const gert::StorageShape& varShape,
                                             const gert::StorageShape& accumShape, const gert::StorageShape& gradShape,
                                             ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    gert::StorageShape scalarShape = {{1}, {1}};
    return gert::InfershapeContextPara(opName,
                                       {
                                           {varShape, dtype, format},    // input 0: var
                                           {accumShape, dtype, format},  // input 1: accum
                                           {scalarShape, dtype, format}, // input 2: lr
                                           {scalarShape, dtype, format}, // input 3: l1
                                           {scalarShape, dtype, format}, // input 4: l2
                                           {gradShape, dtype, format},   // input 5: grad
                                       },
                                       {
                                           {{{}, {}}, dtype, format}, // output 0: var (shape TBD)
                                           {{{}, {}}, dtype, format}, // output 1: accum (shape TBD)
                                       });
}

// =============================================================================
// Test 1: Standard 2D fp32 — var/accum/grad shape [2,3]
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_2d)
{
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}, {2, 3}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 2: Standard 2D fp16
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp16_2d)
{
    gert::StorageShape shape = {{4, 5}, {4, 5}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT16);
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5}, {4, 5}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 3: Standard 2D bf16
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_bf16_2d)
{
    gert::StorageShape shape = {{3, 7}, {3, 7}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_BF16);
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 7}, {3, 7}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 4: 0D scalar shape (rank=0)
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_0d_scalar)
{
    gert::StorageShape scalarShape = {{}, {}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", scalarShape, scalarShape, scalarShape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{}, {}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 5: 1D shape [8]
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_1d)
{
    gert::StorageShape shape = {{8}, {8}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{8}, {8}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 6: 3D shape [2, 3, 4]
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_3d)
{
    gert::StorageShape shape = {{2, 3, 4}, {2, 3, 4}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4}, {2, 3, 4}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 7: 5D shape [1, 2, 3, 4, 5]
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_5d)
{
    gert::StorageShape shape = {{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 8: Empty tensor — shape [0]
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_empty_tensor)
{
    gert::StorageShape shape = {{0}, {0}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{0}, {0}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 9: Empty tensor — shape [2, 0, 3] (zero-dim in middle)
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_empty_mid_dim)
{
    gert::StorageShape shape = {{2, 0, 3}, {2, 0, 3}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 0, 3}, {2, 0, 3}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 10: Large shape [1024, 2048]
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_large)
{
    gert::StorageShape shape = {{1024, 2048}, {1024, 2048}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024, 2048}, {1024, 2048}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Test 11: Single element — shape [1]
// =============================================================================
TEST_F(InplaceApplyProximalAdagradInferShape, test_infershape_fp32_single_elem)
{
    gert::StorageShape shape = {{1}, {1}};
    auto param = MakeParam("InplaceApplyProximalAdagrad", shape, shape, shape, ge::DT_FLOAT);
    std::vector<std::vector<int64_t>> expectOutputShape = {{1}, {1}};
    ExecuteTestCase(param, ge::GRAPH_SUCCESS, expectOutputShape);
}
