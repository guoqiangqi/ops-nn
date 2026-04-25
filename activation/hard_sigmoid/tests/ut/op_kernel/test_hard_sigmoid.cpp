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
 * \file test_hard_sigmoid.cpp
 * \brief
 */

#include "../../../op_kernel/hard_sigmoid_apt.cpp"
#include "hard_sigmoid_tiling.h"
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstdlib>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

using namespace std;

class HardSigmoidTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "HardSigmoidTest SetUp\n" << endl;
        std::cout << "hard_sigmoid_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./hard_sigmoid_data/");
    }
    static void TearDownTestCase()
    {
        cout << "HardSigmoidTest TearDown\n" << endl;
    }
private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string HardSigmoidTest::rootPath = "../../../../";
const std::string HardSigmoidTest::dataPath = rootPath + "random/hard_sigmoid/tests/ut/op_kernel/hard_sigmoid_data";

TEST_F(HardSigmoidTest, test_case_float32)
{
    size_t xByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t yByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(HardSigmoidTilingData);
    uint32_t numBlocks = 64;

    system("cd ./hard_sigmoid_data/ && python3 gen_data.py '(32, 4, 4, 4)' 'float32'");
    std::string fileName = "./hard_sigmoid_data/float32_input_hard_sigmoid.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    ReadFile(fileName, xByteSize, x, xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    HardSigmoidTilingData* tilingDatafromBin = reinterpret_cast<HardSigmoidTilingData*>(tiling);
    tilingDatafromBin->needCoreNum = 64;
    tilingDatafromBin->totalElements = 32 * 4 * 4 * 4;
    tilingDatafromBin->perCoreElements = 32;
    tilingDatafromBin->lastCoreElements = 32;

    ICPU_SET_TILING_KEY(0); // TILING_KEY_FLOAT = 0
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF(hard_sigmoid<0>,
        numBlocks,
        x,
        y,
        workspace,
        (uint8_t *)(tilingDatafromBin));
    
    fileName = "./hard_sigmoid_data/float32_output_hard_sigmoid.bin";
    WriteFile(fileName, y, yByteSize);

    // 释放资源
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    system("cd ./hard_sigmoid_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

TEST_F(HardSigmoidTest, test_case_float16)
{
    size_t xByteSize = 32 * 4 * 4 * 4 * sizeof(int16_t);  // float16 = 2 bytes
    size_t yByteSize = 32 * 4 * 4 * 4 * sizeof(int16_t);
    size_t tiling_data_size = sizeof(HardSigmoidTilingData);
    uint32_t numBlocks = 64;

    system("cd ./hard_sigmoid_data/ && python3 gen_data.py '(32, 4, 4, 4)' 'float16'");
    std::string fileName = "./hard_sigmoid_data/float16_input_hard_sigmoid.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    ReadFile(fileName, xByteSize, x, xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    HardSigmoidTilingData* tilingDatafromBin = reinterpret_cast<HardSigmoidTilingData*>(tiling);
    tilingDatafromBin->needCoreNum = 64;
    tilingDatafromBin->totalElements = 32 * 4 * 4 * 4;
    tilingDatafromBin->perCoreElements = 32;
    tilingDatafromBin->lastCoreElements = 32;

    ICPU_SET_TILING_KEY(1); // TILING_KEY_FLOAT16 = 1
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF(hard_sigmoid<1>,
        numBlocks,
        x,
        y,
        workspace,
        (uint8_t *)(tilingDatafromBin));

    fileName = "./hard_sigmoid_data/float16_output_hard_sigmoid.bin";
    WriteFile(fileName, y, yByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    system("cd ./hard_sigmoid_data/ && python3 compare_data.py 'float16'");
}
