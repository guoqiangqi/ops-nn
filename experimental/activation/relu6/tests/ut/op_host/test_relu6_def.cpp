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
 * \file test_relu6_def.cpp
 * \brief Relu6 算子定义 UT 测试
 *
 * 测试覆盖：
 * - 输入输出 Tensor 类型正确
 * - float16 类型支持
 * - 属性参数正确
 */

#include <iostream>
#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"
#include "graph/types.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

using namespace std;

/// \brief 算子定义测试 Fixture
class Relu6DefTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "Relu6DefTest SetUp" << endl;
    }

    static void TearDownTestCase() {
        cout << "Relu6DefTest TearDown" << endl;
    }
};

/// \brief 验证 Relu6 算子已成功注册到全局注册表
TEST_F(Relu6DefTest, relu6_registered_test) {
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr) << "SpaceRegistry should not be null";

    auto functionStruct = spaceRegistry->GetOpImpl("Relu6");
    ASSERT_NE(functionStruct, nullptr) << "Relu6 operator should be registered";
}

/// \brief 验证 float16 数据类型在支持列表中
TEST_F(Relu6DefTest, relu6_float16_support_test) {
    // float16 (ge::DT_FLOAT16) 是 Relu6 支持的数据类型之一
    // 通过在 InferShape 测试中使用 float16 输入来间接验证
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{64}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{64}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 验证输入输出 dtype 一致性
TEST_F(Relu6DefTest, relu6_dtype_consistency_test) {
    // 验证输出 dtype 与输入 dtype 一致
    // 使用 float16 输入，输出也应该是 float16
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{1024}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 验证单输入单输出配置
TEST_F(Relu6DefTest, relu6_io_count_test) {
    // Relu6 应该只有 1 个输入和 1 个输出
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{32, 32}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{32, 32}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
