/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_rms_norm_s_dynamic_mx_quant_infershape.cpp
 * \brief InferShape UT for RmsNormSDynamicMxQuant.
 *   Outputs:
 *     y.shape      = x.shape
 *     mxscale.shape = x.shape[:-2] + [ceil(headNum * headDim / 32)]
 */

#include "gtest/gtest.h"
#include "register/op_impl_registry.h"
#include "infershape_case_executor.h"

class RmsNormSDynamicMxQuantInfershape : public testing::Test {};

// ------------------- 3D: x=[B, headNum, headDim] -------------------

// x=[1,2,64] fp16 → y=[1,2,64], mxscale=[1, ceil(2*64/32)] = [1,4]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_3d_fp16_basic)
{
    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {{{1, 2, 64}, {1, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}
    );
    // Expected: y=[1,2,64], mxscale=[1,4]
    std::vector<std::vector<int64_t>> expected = {{1, 2, 64}, {1, 4}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expected);
}

// x=[2,8,128] bf16 → y=[2,8,128], mxscale=[2, ceil(8*128/32)] = [2,32]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_3d_bf16_basic)
{
    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {{{2, 8, 128}, {2, 8, 128}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}
    );
    // mxscale: ceil(8*128/32) = ceil(1024/32) = 32
    std::vector<std::vector<int64_t>> expected = {{2, 8, 128}, {2, 32}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expected);
}

// ------------------- 2D: x=[headNum, headDim] -------------------

// x=[4,64] fp16 → y=[4,64], mxscale=[ceil(4*64/32)] = [8]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_2d_fp16_basic)
{
    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {{{4, 64}, {4, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND}
    );
    // mxscale: x.shape[:-2]=[], ceil(4*64/32)=8 → shape=[8]
    std::vector<std::vector<int64_t>> expected = {{4, 64}, {8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expected);
}

// ------------------- 4D: x=[B, S, H, D] -------------------

// x=[1,4,8,128] bf16 → y=[1,4,8,128], mxscale=[1,4,ceil(8*128/32)] = [1,4,32]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_4d_bf16)
{
    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {{{1, 4, 8, 128}, {1, 4, 8, 128}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}
    );
    // mxscale: x.shape[:-2]=[1,4], ceil(8*128/32)=32 → [1,4,32]
    std::vector<std::vector<int64_t>> expected = {{1, 4, 8, 128}, {1, 4, 32}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expected);
}

// ------------------- Aligned boundary -------------------

// x=[2,4,32] fp16 → mxscale=[2, ceil(4*32/32)] = [2,4]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_aligned_headDim)
{
    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {{{2, 4, 32}, {2, 4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}
    );
    std::vector<std::vector<int64_t>> expected = {{2, 4, 32}, {2, 4}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expected);
}

// ------------------- Unaligned headDim -------------------

// x=[1,3,33] fp16 → mxscale=[1, ceil(3*33/32)] = [1,ceil(99/32)]==[1,4]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_unaligned_headDim)
{
    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {{{1, 3, 33}, {1, 3, 33}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}
    );
    // ceil(3*33/32) = ceil(99/32) = 4
    std::vector<std::vector<int64_t>> expected = {{1, 3, 33}, {1, 4}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expected);
}

// ------------------- Min rank (2D, rank < 2 should fail) -------------------

// x=[2,64] (2D) bf16 → valid
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_min_rank_2d_bf16)
{
    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {{{2, 64}, {2, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}
    );
    // ceil(2*64/32)=4 → mxscale=[4]
    std::vector<std::vector<int64_t>> expected = {{2, 64}, {4}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expected);
}
