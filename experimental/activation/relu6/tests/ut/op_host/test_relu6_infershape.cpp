/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

/*!
 * \file test_relu6_infershape.cpp
 * \brief Relu6 算子形状推导 UT 测试
 *
 * Relu6 是逐元素激活函数，输出 shape 与输入 shape 完全相同
 *
 * 测试覆盖：
 * - 1D 张量 shape 推导：输入 (1024) -> 输出 (1024)
 * - 2D 张量 shape 推导：输入 (32, 32) -> 输出 (32, 32)
 * - 输出 dtype 与输入一致
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

using namespace std;

/// \brief InferShape 测试 Fixture
class Relu6Infershape : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "Relu6Infershape SetUp" << endl;
    }

    static void TearDownTestCase() {
        cout << "Relu6Infershape TearDown" << endl;
    }
};

/// \brief 1D 张量 shape 推导测试：输入 (1024) -> 输出 (1024)
TEST_F(Relu6Infershape, relu6_infershape_1d_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{1024}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 2D 张量 shape 推导测试：输入 (32, 32) -> 输出 (32, 32)
TEST_F(Relu6Infershape, relu6_infershape_2d_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{32, 32}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 32},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 输出 dtype 与输入一致测试（float）
TEST_F(Relu6Infershape, relu6_infershape_dtype_float_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{256}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {256},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 输出 dtype 与输入一致测试（int32）
TEST_F(Relu6Infershape, relu6_infershape_dtype_int32_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{512}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {512},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 4D 张量 shape 推导测试：模拟 CV 场景
TEST_F(Relu6Infershape, relu6_infershape_4d_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{1, 3, 224, 224}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 224, 224},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
