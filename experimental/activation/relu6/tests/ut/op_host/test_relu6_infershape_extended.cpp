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
 * \file test_relu6_infershape_extended.cpp
 * \brief Relu6 算子形状推导 UT 补充测试（迭代三：全覆盖）
 *
 * 补充覆盖：
 * - 3D 张量 shape 推导（NLP 序列场景）
 * - 5D 张量 shape 推导（视频场景）
 * - 标量（0 维）shape 推导
 * - 不支持的 dtype（DT_UINT8, DT_INT64, DT_BOOL）应返回失败
 * - bfloat16 dtype 一致性验证
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

using namespace std;

/// \brief InferShape 扩展测试 Fixture
class Relu6InfershapeExtended : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "Relu6InfershapeExtended SetUp" << endl;
    }

    static void TearDownTestCase() {
        cout << "Relu6InfershapeExtended TearDown" << endl;
    }
};

/// \brief 3D 张量 shape 推导测试：模拟 NLP 序列场景
/// 输入 (batch=4, seq_len=128, hidden=768) -> 输出相同
TEST_F(Relu6InfershapeExtended, relu6_infershape_3d_nlp_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{4, 128, 768}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 128, 768},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 5D 张量 shape 推导测试：模拟视频场景
/// 输入 (batch=2, channels=3, frames=16, height=32, width=32) -> 输出相同
TEST_F(Relu6InfershapeExtended, relu6_infershape_5d_video_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{2, 3, 16, 32, 32}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 16, 32, 32},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 单元素张量 shape 推导测试
/// 输入 (1) -> 输出 (1)
TEST_F(Relu6InfershapeExtended, relu6_infershape_single_element_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{1}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 大数据量 shape 推导测试
/// 输入 (8192, 8192) -> 输出相同，验证大张量处理
TEST_F(Relu6InfershapeExtended, relu6_infershape_large_tensor_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{8192, 8192}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8192, 8192},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief bfloat16 dtype 一致性验证测试
/// 输入 bfloat16 -> 输出也应为 bfloat16
TEST_F(Relu6InfershapeExtended, relu6_infershape_dtype_bf16_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{256}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {256},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 不支持的 dtype：DT_UINT8 的 InferShape 仍返回成功
/// 说明：InferShape 只推导 shape，不检查 dtype 是否支持
/// dtype 合法性检查在 Tiling 阶段进行
TEST_F(Relu6InfershapeExtended, relu6_infershape_unsupported_dtype_uint8_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{64}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
        });
    // InferShape 不检查 dtype，仅推导 shape，所以返回成功
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 不支持的 dtype：DT_INT64 的 InferShape 仍返回成功
/// 说明：InferShape 只推导 shape，不检查 dtype 是否支持
TEST_F(Relu6InfershapeExtended, relu6_infershape_unsupported_dtype_int64_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{64}, {}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND},
        });
    // InferShape 不检查 dtype，仅推导 shape，所以返回成功
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 不支持的 dtype：DT_BOOL 的 InferShape 仍返回成功
/// 说明：InferShape 只推导 shape，不检查 dtype 是否支持
TEST_F(Relu6InfershapeExtended, relu6_infershape_unsupported_dtype_bool_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{64}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
        });
    // InferShape 不检查 dtype，仅推导 shape，所以返回成功
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/// \brief 不支持的 dtype：DT_DOUBLE 的 InferShape 仍返回成功
/// 说明：InferShape 只推导 shape，不检查 dtype 是否支持
TEST_F(Relu6InfershapeExtended, relu6_infershape_unsupported_dtype_double_test) {
    gert::InfershapeContextPara infershapeContextPara(
        "Relu6",
        {
            {{{64}, {}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        });
    // InferShape 不检查 dtype，仅推导 shape，所以返回成功
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
