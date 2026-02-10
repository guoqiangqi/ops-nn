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
 * \file test_batch_norm_v3.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "instance_norm_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void instance_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean_out, GM_ADDR variance_out, GM_ADDR workspace,
    GM_ADDR tiling);

class instance_norm_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << " instance_norm_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << " instance_norm_test TearDown\n" << endl;
    }
};

TEST_F(instance_norm_test, test_case_1000)
{
    size_t xByteSize = 1 * 1 * 1 * 18 * sizeof(float);
    size_t gammaByteSize = 1 * sizeof(float);

    size_t tiling_data_size = sizeof(InstanceNormARFullReduceTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* mean_out = (uint8_t*)AscendC::GmAlloc(gammaByteSize);
    uint8_t* variance_out = (uint8_t*)AscendC::GmAlloc(gammaByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    InstanceNormARFullReduceTilingData* tilingDatafromBin =
        reinterpret_cast<InstanceNormARFullReduceTilingData*>(tiling);

    tilingDatafromBin->a1 = 0;           // 在AR Pattern下输入tensor的行
    tilingDatafromBin->r = 0;            // 输入tensor的列，即reduce的轴
    tilingDatafromBin->blockNum = 0;     // 实际使用的core数量
    tilingDatafromBin->aBlockFactor = 0; // 整核处理的row大小
    tilingDatafromBin->aFactor = 0;      // 每个UB内处理的A的行数（对齐值）
    tilingDatafromBin->rAlign = 0;       // r的维度与UB（32B）和元素类型长度的对齐值
    tilingDatafromBin->binaryAddQuotient = 0;
    tilingDatafromBin->binaryAddK = 0;
    tilingDatafromBin->binaryAddLast = 0;
    tilingDatafromBin->powerOfTwoForR = 0;
    tilingDatafromBin->epsilon = 1e-6;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_SET_TILING_KEY(200000);
    ICPU_RUN_KF(
        instance_norm, blockDim, x, gamma, beta, y, mean_out, variance_out, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(weight);
    AscendC::GmFree(bias);
    AscendC::GmFree(mean);
    AscendC::GmFree(variance);
    AscendC::GmFree(y);
    AscendC::GmFree(mean_out);
    AscendC::GmFree(variance_out);
    AscendC::GmFree(save_mean);
    AscendC::GmFree(save_var);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}