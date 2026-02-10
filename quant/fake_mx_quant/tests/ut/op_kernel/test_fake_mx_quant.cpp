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
 * \file test_fake_mx_quant.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include <cstdint>
#include "../../../op_kernel/arch35/fake_mx_quant_tilingdata.h"

using namespace std;

extern "C" __global__ __aicore__ void fake_mx_quant(GM_ADDR x, GM_ADDR yOut, GM_ADDR workspace, GM_ADDR tiling);

class fake_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "fake_mx_quant_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "fake_mx_quant_test TearDown\n" << endl;
    }
};

TEST_F(fake_mx_quant_test, test_case_001)
{
    size_t inputXSize = 128 * 256 * sizeof(uint16_t);
    size_t outputYSize = inputXSize;
    size_t tiling_data_size = sizeof(FakeMxQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    FakeMxQuantTilingData* tilingDatafromBin = reinterpret_cast<FakeMxQuantTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 110;
    tilingDatafromBin->ubSize = 253952;
    tilingDatafromBin->vfLen = 256;
    tilingDatafromBin->roundMode = 4;
    tilingDatafromBin->quantDataType = 40;
    tilingDatafromBin->scaleAlg = 0;
    tilingDatafromBin->dstTypeMax = 0.0;
    tilingDatafromBin->invDstTypeMax = 0.0;
    tilingDatafromBin->blockSize = 32;
    tilingDatafromBin->totalCoreNum = 64;
    tilingDatafromBin->usedCoreNum = 64;
    tilingDatafromBin->colTileNum = 1;
    tilingDatafromBin->rowTileNum = 64;
    tilingDatafromBin->rowNum = 128;
    tilingDatafromBin->colNum = 256;
    tilingDatafromBin->colNormalBlockNum = 1;
    tilingDatafromBin->colTailLen = 0;
    tilingDatafromBin->rowNormalBlockNum = 2;
    tilingDatafromBin->rowTailLen = 128;
    tilingDatafromBin->maxUbBlockNum = 947;


    ICPU_SET_TILING_KEY(110);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(fake_mx_quant, 1, x, y, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
}