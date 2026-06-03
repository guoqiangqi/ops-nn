/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <iostream>
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class AveragePoolingGradTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AveragePoolingGradTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AveragePoolingGradTiling TearDown" << std::endl;
    }
};

TEST_F(AveragePoolingGradTiling, average_pooling_grad_float32_success)
{
    struct AveragePoolingGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "AveragePoolingGrad",
        {
            {{{2, 1, 4, 6}, {2, 1, 4, 6}}, ge::DT_FLOAT, ge::FORMAT_ND}, // dy
        },
        {
            {{{2, 1, 4, 6}, {2, 1, 4, 6}}, ge::DT_FLOAT, ge::FORMAT_ND}, // dx
        },
        {
            gert::TilingContextPara::OpAttr("kernel_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
            gert::TilingContextPara::OpAttr("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
            gert::TilingContextPara::OpAttr("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0}))
        },
        &compileInfo,
        64,  
        262144, 
        4096);  
    uint64_t expectTilingKey = 1; 
    string expectTilingData = "8 4 6 4 6 1 1 1 1065353216 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AveragePoolingGradTiling, average_pooling_grad_float16_success)
{
    struct AveragePoolingGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "AveragePoolingGrad",
        {
            {{{2, 1, 4, 6}, {2, 1, 4, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // dy
        },
        {
            {{{2, 1, 4, 6}, {2, 1, 4, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // dx
        },
        {
            gert::TilingContextPara::OpAttr("kernel_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
            gert::TilingContextPara::OpAttr("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
            gert::TilingContextPara::OpAttr("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0}))
        },
        &compileInfo);
    uint64_t expectTilingKey = 0; // FP16
    string expectTilingData = "8 4 6 4 6 1 1 1 1065353216 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AveragePoolingGradTiling, average_pooling_grad_bfloat16_success)
{
    struct AveragePoolingGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "AveragePoolingGrad",
        {
            {{{2, 1, 4, 6}, {2, 1, 4, 6}}, ge::DT_BF16, ge::FORMAT_ND}, // dy
        },
        {
            {{{2, 1, 4, 6}, {2, 1, 4, 6}}, ge::DT_BF16, ge::FORMAT_ND}, // dx
        },
        {
            gert::TilingContextPara::OpAttr("kernel_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
            gert::TilingContextPara::OpAttr("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
            gert::TilingContextPara::OpAttr("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0}))
        },
        &compileInfo);
    uint64_t expectTilingKey = 2; // BF16
    string expectTilingData = "8 4 6 4 6 1 1 1 1065353216 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
