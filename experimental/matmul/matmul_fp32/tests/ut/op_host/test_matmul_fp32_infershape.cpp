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
 * \file test_matmul_fp32_infershape.cpp
 * \brief MatmulFp32 InferShape UT - covers y=[M, N] derivation with transpose_x1/transpose_x2 attrs
 */

#include <gtest/gtest.h>
#include "infershape_case_executor.h"

using TensorDesc = gert::InfershapeContextPara::TensorDescription;
using OpAttr = gert::InfershapeContextPara::OpAttr;

class Matmulfp32Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Matmulfp32Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Matmulfp32Infershape TearDown" << std::endl; }
};

static gert::InfershapeContextPara MakePara(const gert::StorageShape& x1, const gert::StorageShape& x2,
                                            bool transposeX1, bool transposeX2)
{
    std::vector<TensorDesc> inputs = {
        TensorDesc({x1, x1}, ge::DT_FLOAT, ge::FORMAT_ND),
        TensorDesc({x2, x2}, ge::DT_FLOAT, ge::FORMAT_ND),
    };
    std::vector<TensorDesc> outputs = {
        TensorDesc({gert::StorageShape(), gert::StorageShape()}, ge::DT_FLOAT, ge::FORMAT_ND),
    };
    std::vector<OpAttr> attrs = {
        OpAttr("transpose_x1", Ops::Math::AnyValue::CreateFrom<bool>(transposeX1)),
        OpAttr("transpose_x2", Ops::Math::AnyValue::CreateFrom<bool>(transposeX2)),
    };
    return gert::InfershapeContextPara("MatmulFp32", inputs, outputs, attrs);
}

TEST_F(Matmulfp32Infershape, matmul_fp32_infershape_no_transpose)
{
    auto para = MakePara({{16, 32}, {16, 32}}, {{32, 48}, {32, 48}}, false, false);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Matmulfp32Infershape, matmul_fp32_infershape_transpose_x1)
{
    auto para = MakePara({{32, 16}, {32, 16}}, {{32, 48}, {32, 48}}, true, false);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Matmulfp32Infershape, matmul_fp32_infershape_transpose_x2)
{
    auto para = MakePara({{16, 32}, {16, 32}}, {{48, 32}, {48, 32}}, false, true);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Matmulfp32Infershape, matmul_fp32_infershape_transpose_both)
{
    auto para = MakePara({{32, 16}, {32, 16}}, {{48, 32}, {48, 32}}, true, true);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
