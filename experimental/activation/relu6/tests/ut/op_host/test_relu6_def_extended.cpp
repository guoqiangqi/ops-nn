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
 * \file test_relu6_def_extended.cpp
 * \brief Relu6 算子定义 UT 补充测试（迭代三：全覆盖）
 *
 * 补充覆盖：
 * - float dtype 一致性验证
 * - int32 dtype 一致性验证
 * - bfloat16 dtype 一致性验证
 * - 多维张量 IO 配置验证
 */

#include <iostream>
#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"
#include "graph/types.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

using namespace std;

/// \brief 算子定义扩展测试 Fixture
class Relu6DefExtendedTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "Relu6DefExtendedTest SetUp" << endl;
    }

    static void TearDownTestCase() {
        cout << "Relu6DefExtendedTest TearDown" << endl;
    }
};

/// \brief 验证 float 数据类型 dtype 一致性
TEST_F(Relu6DefExtendedTest, relu6_float_dtype_consistency_test) {
    // 验证 float 输入输出 dtype 一致
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{256}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{256}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 验证 int32 数据类型 dtype 一致性
TEST_F(Relu6DefExtendedTest, relu6_int32_dtype_consistency_test) {
    // 验证 int32 输入输出 dtype 一致
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{512}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{512}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 验证 bfloat16 数据类型 dtype 一致性
TEST_F(Relu6DefExtendedTest, relu6_bf16_dtype_consistency_test) {
    // 验证 bfloat16 输入输出 dtype 一致
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{128}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{128}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 验证 3D 张量 IO 配置
TEST_F(Relu6DefExtendedTest, relu6_3d_io_test) {
    // 验证 3D 张量输入输出 shape 正确
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{4, 128, 768}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 128, 768}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 验证 5D 张量 IO 配置
TEST_F(Relu6DefExtendedTest, relu6_5d_io_test) {
    // 验证 5D 张量输入输出 shape 正确
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{2, 3, 16, 32, 32}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 16, 32, 32}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
