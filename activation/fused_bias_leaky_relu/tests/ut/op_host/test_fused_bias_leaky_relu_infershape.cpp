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
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class FusedBiasLeakyReluInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FusedBiasLeakyReluInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FusedBiasLeakyReluInfershape TearDown" << std::endl;
    }
};

// ============================================================================
// Test 1: Basic 2D shape inference
//   Input x: {1, 1024}, Output y should be {1, 1024}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{1, 1024}, {1, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 1024}, {1, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 2: 1D shape inference
//   Input x: {256}, Output y should be {256}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {256},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 3: Multi-dimensional shape inference (4D)
//   Input x: {2, 3, 4, 5}, Output y should be {2, 3, 4, 5}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_4d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Iteration 3: Full Coverage InferShape Tests
// ============================================================================

// ============================================================================
// Test 4: Single element shape inference
//   Input x: {1}, Output y should be {1}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_single_element)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 5: 3D shape inference
//   Input x: {2, 3, 4}, Output y should be {2, 3, 4}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 6: 5D shape inference
//   Input x: {2, 3, 4, 5, 6}, Output y should be {2, 3, 4, 5, 6}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_5d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5, 6},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 7: 6D shape inference
//   Input x: {1, 2, 3, 4, 5, 6}, Output y should be {1, 2, 3, 4, 5, 6}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_6d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 2, 3, 4, 5, 6},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 8: 8D shape inference (maximum supported dimension)
//   Input x: {1, 2, 1, 3, 1, 2, 1, 4}, Output y should be same
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_8d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{1, 2, 1, 3, 1, 2, 1, 4}, {1, 2, 1, 3, 1, 2, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 2, 1, 3, 1, 2, 1, 4}, {1, 2, 1, 3, 1, 2, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 2, 1, 3, 1, 2, 1, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 9: Large shape values
//   Input x: {4096, 4096}, Output y should be {4096, 4096}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_large_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4096, 4096},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 10: Shape with dimensions of size 1 (degenerate dimensions)
//   Input x: {1, 1, 1, 1024}, Output y should be {1, 1, 1, 1024}
// ============================================================================
TEST_F(FusedBiasLeakyReluInfershape, infershape_degenerate_dims)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FusedBiasLeakyRelu",
        {
            {{{1, 1, 1, 1024}, {1, 1, 1, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1, 1, 1024}, {1, 1, 1, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 1, 1, 1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
