/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_add_layer_norm_quant_v2.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../add_layer_norm_quant/tests/ut/op_kernel/add_layer_norm_quant_tiling_def.h"

using namespace std;

extern "C" void add_layer_norm_quant_v2(
    uint8_t* x1, uint8_t* x2, uint8_t* gamma, uint8_t* beta, uint8_t* bias, uint8_t* scales1, uint8_t* scales2,
    uint8_t* zeroOffset1, uint8_t* zeroOffset2, uint8_t* y1, uint8_t* y2, uint8_t* x, uint8_t* layernormRes,
    uint8_t* outScale1, uint8_t* outScale2, uint8_t* workspace, uint8_t* tiling);

class add_layer_norm_quant_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "add_layer_norm_quant_v2_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "add_layer_norm_quant_v2_test TearDown\n" << endl;
    }
};

TEST_F(add_layer_norm_quant_v2_test, test_case_fp16_normal)
{
    int N = 3;
    int D = 128;
    size_t inputByteSize = N * D * sizeof(uint16_t);
    size_t weightByteSize = D * sizeof(uint16_t);
    size_t outputByteSize = N * D * sizeof(uint16_t);
    size_t quantByteSize = N * D * sizeof(int8_t);
    size_t tiling_data_size = sizeof(AddLayerNormQuantTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* s1 = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* s2 = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* o1 = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* o2 = (uint8_t*)AscendC::GmAlloc(weightByteSize);

    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(quantByteSize);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(quantByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* layernorm_res = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* out_scale1 = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* out_scale2 = (uint8_t*)AscendC::GmAlloc(32);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    AddLayerNormQuantTilingData* tilingDatafromBin =
        reinterpret_cast<AddLayerNormQuantTilingData*>(tiling);

    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->rowSize = N;
    tilingDatafromBin->colSize = D;
    tilingDatafromBin->rowWork = N;
    tilingDatafromBin->colWork = D;
    tilingDatafromBin->rowStep = 1;
    tilingDatafromBin->colStep = D;
    tilingDatafromBin->rowTail = 0;
    tilingDatafromBin->colTail = 0;
    tilingDatafromBin->scaleOffsetMode = 200;
    tilingDatafromBin->eps = 1e-5;
    tilingDatafromBin->divMode = 1;
    tilingDatafromBin->outputX = 1;
    tilingDatafromBin->outputLayernormRes = 1;

    ICPU_SET_TILING_KEY(1001);
    ICPU_RUN_KF(
        add_layer_norm_quant_v2, blockDim, x1, x2, gamma, beta, bias, s1, s2, o1, o2, y1, y2, x, layernorm_res,
        out_scale1, out_scale2, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(bias);
    AscendC::GmFree(s1);
    AscendC::GmFree(s2);
    AscendC::GmFree(o1);
    AscendC::GmFree(o2);

    AscendC::GmFree(y1);
    AscendC::GmFree(y2);
    AscendC::GmFree(x);
    AscendC::GmFree(layernorm_res);
    AscendC::GmFree(out_scale1);
    AscendC::GmFree(out_scale2);

    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(add_layer_norm_quant_v2_test, test_case_fp16_single_row)
{
    int N = 1;
    int D = 128;
    size_t inputByteSize = N * D * sizeof(uint16_t);
    size_t weightByteSize = D * sizeof(uint16_t);
    size_t outputByteSize = N * D * sizeof(uint16_t);
    size_t quantByteSize = N * D * sizeof(int8_t);
    size_t tiling_data_size = sizeof(AddLayerNormQuantTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* bias = nullptr;
    uint8_t* s1 = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* s2 = nullptr;
    uint8_t* o1 = nullptr;
    uint8_t* o2 = nullptr;

    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(quantByteSize);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* layernorm_res = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* out_scale1 = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* out_scale2 = (uint8_t*)AscendC::GmAlloc(32);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    AddLayerNormQuantTilingData* tilingDatafromBin =
        reinterpret_cast<AddLayerNormQuantTilingData*>(tiling);

    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->rowSize = N;
    tilingDatafromBin->colSize = D;
    tilingDatafromBin->rowWork = N;
    tilingDatafromBin->colWork = D;
    tilingDatafromBin->rowStep = 1;
    tilingDatafromBin->colStep = D;
    tilingDatafromBin->rowTail = 0;
    tilingDatafromBin->colTail = 0;
    tilingDatafromBin->scaleOffsetMode = 100;
    tilingDatafromBin->eps = 1e-5;
    tilingDatafromBin->divMode = 1;
    tilingDatafromBin->outputX = 1;
    tilingDatafromBin->outputLayernormRes = 1;

    ICPU_SET_TILING_KEY(1021);
    ICPU_RUN_KF(
        add_layer_norm_quant_v2, blockDim, x1, x2, gamma, beta, bias, s1, s2, o1, o2, y1, y2, x, layernorm_res,
        out_scale1, out_scale2, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(s1);

    AscendC::GmFree(y1);
    AscendC::GmFree(y2);
    AscendC::GmFree(x);
    AscendC::GmFree(layernorm_res);
    AscendC::GmFree(out_scale1);
    AscendC::GmFree(out_scale2);

    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}