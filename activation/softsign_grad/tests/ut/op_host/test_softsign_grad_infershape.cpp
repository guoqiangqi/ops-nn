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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file test_softsign_grad_infershape.cpp
 * \brief SoftsignGrad InferShape UT tests (iteration 3: full coverage)
 *
 * Iteration 1 tests (FP16):
 *   - Basic 2D, 4D, single element, large 1D
 *
 * Iteration 2 additions:
 *   - FP32 dtype: basic, 4D, single element, large 1D
 *   - BF16 dtype: basic, 4D, single element
 *
 * Iteration 3 additions:
 *   - BF16 large 1D
 *   - High-dimensional shapes (6D, 7D)
 *   - Extreme large shape (1M elements)
 *   - All dtypes verify: output shape = gradients shape
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class SoftsignGradInfershape : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftsignGradInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SoftsignGradInfershape TearDown" << std::endl;
    }
};

// =============================================================================
// FP16 tests (iteration 1, retained)
// =============================================================================

// Test 1: Basic 2D shape, FP16 dtype
TEST_F(SoftsignGradInfershape, basic_2d_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 2: 4D shape (batch-like), FP16 dtype
TEST_F(SoftsignGradInfershape, batch_4d_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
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

// Test 3: Single element (1D shape {1}), FP16 dtype
TEST_F(SoftsignGradInfershape, single_element_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 4: Large 1D shape, FP16 dtype
TEST_F(SoftsignGradInfershape, large_1d_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{65536}, {65536}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{65536}, {65536}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {65536},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// FP32 tests (iteration 2)
// =============================================================================

// Test 5: Basic 2D shape, FP32 dtype
TEST_F(SoftsignGradInfershape, basic_2d_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 6: 4D shape, FP32 dtype
TEST_F(SoftsignGradInfershape, batch_4d_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 7: Single element, FP32 dtype
TEST_F(SoftsignGradInfershape, single_element_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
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

// Test 8: Large 1D shape, FP32 dtype
TEST_F(SoftsignGradInfershape, large_1d_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{65536}, {65536}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{65536}, {65536}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {65536},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// BF16 tests (iteration 2)
// =============================================================================

// Test 9: Basic 2D shape, BF16 dtype
TEST_F(SoftsignGradInfershape, basic_2d_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{8, 16}, {8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 10: 4D shape, BF16 dtype
TEST_F(SoftsignGradInfershape, batch_4d_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 11: Single element, BF16 dtype
TEST_F(SoftsignGradInfershape, single_element_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =============================================================================
// Iteration 3 additions: boundary and edge cases
// =============================================================================

// Test 12: Large 1D shape, BF16 dtype (mirrors FP16/FP32 large_1d)
TEST_F(SoftsignGradInfershape, large_1d_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{65536}, {65536}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{65536}, {65536}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {65536},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 13: 6D high-dimensional shape, FP32 dtype
TEST_F(SoftsignGradInfershape, high_dim_6d_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{2, 3, 4, 5, 6, 7}, {2, 3, 4, 5, 6, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6, 7}, {2, 3, 4, 5, 6, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5, 6, 7},  // 2520 elements
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 14: 7D high-dimensional shape, FP16 dtype
TEST_F(SoftsignGradInfershape, high_dim_7d_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{1, 2, 3, 4, 5, 6, 7}, {1, 2, 3, 4, 5, 6, 7}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 2, 3, 4, 5, 6, 7}, {1, 2, 3, 4, 5, 6, 7}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 2, 3, 4, 5, 6, 7},  // 2520 elements
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 15: Extreme large 1D shape, FP32 dtype (1M elements)
TEST_F(SoftsignGradInfershape, extreme_large_1d_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1048576},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 16: 6D high-dimensional shape, BF16 dtype
TEST_F(SoftsignGradInfershape, high_dim_6d_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{2, 3, 4, 5, 6, 7}, {2, 3, 4, 5, 6, 7}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6, 7}, {2, 3, 4, 5, 6, 7}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5, 6, 7},  // 2520 elements
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 17: 2D large shape, BF16 dtype (multi-core scenario)
TEST_F(SoftsignGradInfershape, large_2d_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftsignGrad",
        {
            {{{256, 256}, {256, 256}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{256, 256}, {256, 256}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {256, 256},  // 65536 elements
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
