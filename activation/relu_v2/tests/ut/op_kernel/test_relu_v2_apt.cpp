/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include "../../../op_kernel/relu_v2_apt.cpp"
#include "../../../op_kernel/arch35/relu_v2_tiling_struct.h"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void relu_v2(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling);

class relu_v2_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "relu_v2_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu_v2_test TearDown\n" << endl;
    }
};

TEST_F(relu_v2_test, test_case_fp32_1)
{
    size_t xByteSize = 256 * sizeof(float);
    size_t yByteSize = 256 * sizeof(float);
    size_t zByteSize = 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(ReluV2TilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(zByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16*1024*1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    system("cp -r ../../../../activation/relu_v2/tests/ut/op_kernel/relu_v2_data ./");
    system("chmod -R 755 ./relu_v2_data/");
    system("cd ./relu_v2_data/ && rm -rf ./*bin");
    system("cd ./relu_v2_data/ && python3 gen_data.py '(256)' float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    ReluV2TilingData* tilingDatafromBin = reinterpret_cast<ReluV2TilingData*>(tiling);

    tilingDatafromBin->baseTiling.dim0 = 256;
    tilingDatafromBin->baseTiling.coreNum = 1;
    tilingDatafromBin->baseTiling.ubFormer = 1024;
    tilingDatafromBin->baseTiling.blockFormer = 256;
    tilingDatafromBin->baseTiling.blockNum = 1;
    tilingDatafromBin->baseTiling.ubLoopOfFormerBlock = 1;
    tilingDatafromBin->baseTiling.ubLoopOfTailBlock = 1;
    tilingDatafromBin->baseTiling.ubTailOfFormerBlock = 256;
    tilingDatafromBin->baseTiling.ubTailOfTailBlock = 256;
    tilingDatafromBin->baseTiling.elemNum = 256;
    tilingDatafromBin->baseTiling.scheMode = 0;
    
    ReadFile(path + "/relu_v2_data/input_x.bin", xByteSize, x, xByteSize);
    auto KernelReluV2 = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
        ::relu_v2(x, y, z, workspace, tiling);
    };
    ICPU_SET_TILING_KEY(103);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelReluV2, blockDim, x, y, z, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/relu_v2_data/output.bin", y, yByteSize);
    WriteFile(path + "/relu_v2_data/output_mask.bin", z, zByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(z);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}