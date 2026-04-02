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
 * \file test_softplus_v2_infershape.cpp
 * \brief SoftplusV2 op_host UT - InferShape unit tests
 *
 * Iteration 1 P0: basic shape inference (elementwise: output == input)
 * Iteration 2 P0: FP16/BF16 dtype shape inference
 * Iteration 3 P0: empty tensor, high-dimensional, large shapes for all dtypes
 *
 * SoftplusV2 is elementwise: output shape == input shape for all dtypes.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class SoftplusV2Infershape : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftplusV2Infershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SoftplusV2Infershape TearDown" << std::endl;
    }
};

// [Iter1] Basic shape inference tests

TEST_F(SoftplusV2Infershape, infershape_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_4d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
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

TEST_F(SoftplusV2Infershape, infershape_scalar_like)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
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

// [Iter2] FP16 dtype shape inference tests

TEST_F(SoftplusV2Infershape, infershape_fp16_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{4096}, {4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4096},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_fp16_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64, 128},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// [Iter2] BF16 dtype shape inference tests

TEST_F(SoftplusV2Infershape, infershape_bf16_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{2048}, {2048}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2048},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_bf16_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{4, 32, 64}, {4, 32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 32, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// [Iter3] Empty tensor shape inference tests

TEST_F(SoftplusV2Infershape, infershape_empty_tensor_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {0},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_empty_tensor_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{0}, {0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {0},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_empty_tensor_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{0}, {0}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {0},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_empty_multidim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{32, 0, 64}, {32, 0, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 0, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// [Iter3] High-dimensional shape tests

TEST_F(SoftplusV2Infershape, infershape_fp32_5d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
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

TEST_F(SoftplusV2Infershape, infershape_fp16_5d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5, 6},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_bf16_5d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5, 6},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// [Iter3] Large shape tests

TEST_F(SoftplusV2Infershape, infershape_large_1d_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{104857600}, {104857600}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {104857600},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_large_2d_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024, 1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftplusV2Infershape, infershape_large_2d_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024, 1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// [Iter3] Scalar-like input for all dtypes

TEST_F(SoftplusV2Infershape, infershape_fp16_scalar_like)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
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

TEST_F(SoftplusV2Infershape, infershape_bf16_scalar_like)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftplusV2",
        {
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
