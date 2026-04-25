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
 * \file test_soft_shrink.cpp
 * \brief
 */

#include "../../../op_kernel/soft_shrink_apt.cpp"
#include "soft_shrink_tiling.h"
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

class SoftShrinkTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SoftShrinkTest SetUp\n" << endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./soft_shrink_data/");
    }
    static void TearDownTestCase()
    {
        cout << "SoftShrinkTest TearDown\n" << endl;
    }
private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string SoftShrinkTest::rootPath = "../../../../";
const std::string SoftShrinkTest::dataPath = rootPath + "random/soft_shrink/tests/ut/op_kernel/soft_shrink_data";

TEST_F(SoftShrinkTest, test_case_float32)
{
    size_t xByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t yByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(SoftShrinkTilingData);
    uint32_t numBlocks = 1;

    system("cd ./soft_shrink_data/ && python3 gen_data.py '(32, 4, 4, 4)' 'float32'");
    std::string fileName = "./soft_shrink_data/float32_input_soft_shrink.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    ReadFile(fileName, xByteSize, x, xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    SoftShrinkTilingData* tilingDatafromBin = reinterpret_cast<SoftShrinkTilingData*>(tiling);
    tilingDatafromBin->needCoreNum = 1;
    tilingDatafromBin->totalElements = 32 * 4 * 4 * 4;
    tilingDatafromBin->perCoreElements = 32 * 4 * 4 * 4;
    tilingDatafromBin->lastCoreElements = 32 * 4 * 4 * 4;
    tilingDatafromBin->lambd = 0.5f;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF(soft_shrink<0>,
        numBlocks,
        x,
        y,
        workspace,
        (uint8_t *)(tilingDatafromBin));

    fileName = "./soft_shrink_data/float32_output_soft_shrink.bin";
    WriteFile(fileName, y, yByteSize);

    // 释放资源
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    system("cd ./soft_shrink_data/ && python3 compare_data.py 'float32'");
    free(path_);
}
