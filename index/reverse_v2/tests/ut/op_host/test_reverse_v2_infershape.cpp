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
 * \file test_reverse_v2_infershape.cpp
 * \brief the ut of reverse_v2 infershape
 */

#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_case_executor.h"

class ReverseV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReverseV2Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReverseV2Infershape TearDown" << std::endl; }
};

static const std::string OP_NAME = "ReverseV2";

TEST_F(ReverseV2Infershape, reverse_v2_infershape_float_1d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_float_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_float16_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_int32_3d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_int64_4d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8, 16}, {2, 4, 8, 16}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_bf16_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_bool_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_double_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_complex64_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_int8_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_uint8_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_int16_3d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_INT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_uint16_3d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_UINT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_UINT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_uint32_3d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_UINT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_UINT32, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_uint64_3d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_UINT64, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_UINT64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ReverseV2Infershape, reverse_v2_infershape_float_5d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 2, 4, 8, 16}, {2, 2, 4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 2, 4, 8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
