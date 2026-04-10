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
 * @file test_softsign_infershape.cpp
 * @brief Softsign InferShape UT tests - Iteration 1 core path + Iteration 3 full dtype coverage
 *
 * Softsign is elementwise: output shape = input shape
 *
 * Test coverage (Iteration 1):
 *   1. Basic shape propagation (2D, 4D)
 *   2. Dynamic shape propagation (with -1 dims)
 *   3. Scalar shape
 *   4. 1D shape
 *   5. High-dimensional shape
 *
 * Test coverage (Iteration 3 - full spec):
 *   7. fp32 shape propagation
 *   8. bf16 shape propagation
 *   9. Large shape (stress)
 *   10. Very high-dimensional (8D)
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class SoftsignInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "SoftsignInfershapeTest SetUp" << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SoftsignInfershapeTest TearDown" << std::endl;
    }
};

// ============================================================================
// Test 1: Basic 2D shape (fp16)
// Input: {8, 256} -> Output: {8, 256}
// ============================================================================
TEST_F(SoftsignInfershapeTest, basic_2d_fp16)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{8, 256}, {8, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 256},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 2: 4D shape (fp16) - typical batch+channel+H+W
// Input: {32, 3, 224, 224} -> Output: {32, 3, 224, 224}
// ============================================================================
TEST_F(SoftsignInfershapeTest, basic_4d_fp16)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{32, 3, 224, 224}, {32, 3, 224, 224}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 3, 224, 224},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 3: Dynamic shape with -1 dimensions
// Input: {1, -1, -1, 64} -> Output: {1, -1, -1, 64}
// ============================================================================
TEST_F(SoftsignInfershapeTest, dynamic_shape)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, -1, -1, 64},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 4: 1D shape
// Input: {1024} -> Output: {1024}
// ============================================================================
TEST_F(SoftsignInfershapeTest, shape_1d)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 5: High-dimensional shape (6D)
// Input: {2, 3, 4, 5, 6, 7} -> Output: {2, 3, 4, 5, 6, 7}
// ============================================================================
TEST_F(SoftsignInfershapeTest, shape_6d)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{2, 3, 4, 5, 6, 7}, {2, 3, 4, 5, 6, 7}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5, 6, 7},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 6: Shape with dimension = 1 (squeeze-like)
// Input: {1, 1, 256} -> Output: {1, 1, 256}
// ============================================================================
TEST_F(SoftsignInfershapeTest, shape_with_ones)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{1, 1, 256}, {1, 1, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 1, 256},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Iteration 3: Full dtype coverage
// ============================================================================

// ============================================================================
// Test 7: fp32 shape propagation (2D)
// Input: {16, 512} -> Output: {16, 512}
// ============================================================================
TEST_F(SoftsignInfershapeTest, basic_2d_fp32)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{16, 512}, {16, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {16, 512},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 8: bf16 shape propagation (2D)
// Input: {16, 512} -> Output: {16, 512}
// ============================================================================
TEST_F(SoftsignInfershapeTest, basic_2d_bf16)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{16, 512}, {16, 512}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {16, 512},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 9: Large shape stress test (fp32)
// Input: {4096, 4096} -> Output: {4096, 4096}
// ============================================================================
TEST_F(SoftsignInfershapeTest, large_shape_fp32)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{4096, 4096}, {4096, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4096, 4096},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Test 10: Very high-dimensional shape (8D, bf16)
// Input: {1, 2, 3, 4, 5, 6, 7, 8} -> Output: {1, 2, 3, 4, 5, 6, 7, 8}
// ============================================================================
TEST_F(SoftsignInfershapeTest, shape_8d_bf16)
{
    gert::InfershapeContextPara para(
        "Softsign",
        {
            {{{1, 2, 3, 4, 5, 6, 7, 8}, {1, 2, 3, 4, 5, 6, 7, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 2, 3, 4, 5, 6, 7, 8},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
