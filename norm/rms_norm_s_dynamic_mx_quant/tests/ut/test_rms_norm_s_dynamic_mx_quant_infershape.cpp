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
 *   Inputs:  x (fp16/bf16), gamma (fp16/bf16/fp32), smooth_scale (optional)
 *   Outputs:
 *     y.shape      = x.shape
 *     mxscale.shape = x.shape[:-2] + [ceil(headNum * headDim / 32)]
 */

#include "gtest/gtest.h"
#include "register/op_impl_registry.h"
#include "infershape_case_executor.h"

using TD = gert::InfershapeContextPara::TensorDescription;

class RmsNormSDynamicMxQuantInfershape : public testing::Test {};

// ------------------- 3D: x=[B, headNum, headDim] -------------------

// x=[1,2,64] fp16, gamma=[64] fp16 → y=[1,2,64], mxscale=[1, ceil(2*64/32)=4]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_3d_fp16_basic)
{
    gert::StorageShape xShape    = {{1,2,64}, {1,2,64}};
    gert::StorageShape gShape    = {{64},     {64}};
    gert::StorageShape yShape    = {};
    gert::StorageShape mxShape   = {};

    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {TD(xShape, ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(gShape, ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(xShape, ge::DT_FLOAT16,       ge::FORMAT_ND)},
        {TD(yShape, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND),
         TD(mxShape, ge::DT_FLOAT8_E8M0,  ge::FORMAT_ND)}
    );
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 2, 64}, {1, 4}});
}

// x=[2,8,128] bf16, gamma=[128] bf16 → y=[2,8,128], mxscale=[2,32]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_3d_bf16_basic)
{
    gert::StorageShape xShape  = {{2,8,128}, {2,8,128}};
    gert::StorageShape gShape  = {{128},     {128}};
    gert::StorageShape yShape  = {};
    gert::StorageShape mxShape = {};

    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {TD(xShape,  ge::DT_BF16,          ge::FORMAT_ND),
         TD(gShape,  ge::DT_BF16,          ge::FORMAT_ND),
         TD(xShape,  ge::DT_BF16,          ge::FORMAT_ND)},
        {TD(yShape,  ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND),
         TD(mxShape, ge::DT_FLOAT8_E8M0,   ge::FORMAT_ND)}
    );
    // mxscale: ceil(8*128/32)=32
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 8, 128}, {2, 32}});
}

// ------------------- 2D: x=[headNum, headDim] -------------------

// x=[4,64] fp16 → y=[4,64], mxscale=[8]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_2d_fp16_basic)
{
    gert::StorageShape xShape  = {{4,64}, {4,64}};
    gert::StorageShape gShape  = {{64},   {64}};
    gert::StorageShape yShape  = {};
    gert::StorageShape mxShape = {};

    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(gShape,  ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND)},
        {TD(yShape,  ge::DT_FLOAT8_E5M2,   ge::FORMAT_ND),
         TD(mxShape, ge::DT_FLOAT8_E8M0,   ge::FORMAT_ND)}
    );
    // mxscale: x.shape[:-2]=[], ceil(4*64/32)=8 → [8]
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{4, 64}, {8}});
}

// ------------------- 4D: x=[B, S, H, D] -------------------

// x=[1,4,8,128] bf16 → y=[1,4,8,128], mxscale=[1,4,32]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_4d_bf16)
{
    gert::StorageShape xShape  = {{1,4,8,128}, {1,4,8,128}};
    gert::StorageShape gShape  = {{128},       {128}};
    gert::StorageShape yShape  = {};
    gert::StorageShape mxShape = {};

    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {TD(xShape,  ge::DT_BF16,          ge::FORMAT_ND),
         TD(gShape,  ge::DT_BF16,          ge::FORMAT_ND),
         TD(xShape,  ge::DT_BF16,          ge::FORMAT_ND)},
        {TD(yShape,  ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND),
         TD(mxShape, ge::DT_FLOAT8_E8M0,   ge::FORMAT_ND)}
    );
    // mxscale: x.shape[:-2]=[1,4], ceil(8*128/32)=32 → [1,4,32]
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 4, 8, 128}, {1, 4, 32}});
}

// ------------------- Aligned boundary -------------------

// x=[2,4,32] fp16 → mxscale=[2, ceil(4*32/32)=4]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_aligned_headDim)
{
    gert::StorageShape xShape  = {{2,4,32}, {2,4,32}};
    gert::StorageShape gShape  = {{32},     {32}};
    gert::StorageShape yShape  = {};
    gert::StorageShape mxShape = {};

    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(gShape,  ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND)},
        {TD(yShape,  ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND),
         TD(mxShape, ge::DT_FLOAT8_E8M0,   ge::FORMAT_ND)}
    );
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 4, 32}, {2, 4}});
}

// ------------------- Unaligned headDim -------------------

// x=[1,3,33] fp16 → mxscale=[1, ceil(3*33/32)=4]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_unaligned_headDim)
{
    gert::StorageShape xShape  = {{1,3,33}, {1,3,33}};
    gert::StorageShape gShape  = {{33},     {33}};
    gert::StorageShape yShape  = {};
    gert::StorageShape mxShape = {};

    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(gShape,  ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND)},
        {TD(yShape,  ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND),
         TD(mxShape, ge::DT_FLOAT8_E8M0,   ge::FORMAT_ND)}
    );
    // ceil(3*33/32) = ceil(99/32) = 4
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 3, 33}, {1, 4}});
}

// ------------------- fp16 x, fp32 gamma -------------------

// x=[2,4,128] fp16, gamma=[128] fp32 → y=[2,4,128], mxscale=[2,16]
TEST_F(RmsNormSDynamicMxQuantInfershape, infershape_fp16_fp32_gamma)
{
    gert::StorageShape xShape  = {{2,4,128}, {2,4,128}};
    gert::StorageShape gShape  = {{128},     {128}};
    gert::StorageShape yShape  = {};
    gert::StorageShape mxShape = {};

    gert::InfershapeContextPara para("RmsNormSDynamicMxQuant",
        {TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND),
         TD(gShape,  ge::DT_FLOAT,         ge::FORMAT_ND),
         TD(xShape,  ge::DT_FLOAT16,       ge::FORMAT_ND)},
        {TD(yShape,  ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND),
         TD(mxShape, ge::DT_FLOAT8_E8M0,   ge::FORMAT_ND)}
    );
    // mxscale: ceil(4*128/32)=16
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 4, 128}, {2, 16}});
}
