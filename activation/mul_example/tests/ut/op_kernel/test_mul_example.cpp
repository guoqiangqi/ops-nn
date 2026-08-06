/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#include "gtest/gtest.h"
#include <array>
#include <vector>

#ifdef __CCE_KT_TEST__
#include "data_utils.h"
#include "string.h"
#include "tikicpulib.h"
#include <iostream>
#include <string>
#endif
#include "../../../op_kernel/mul_example.cpp"
#include "../../../op_kernel/mul_example_tiling_data.h"
#include <cstdint>

using namespace std;

class mul_example_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mul_example_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mul_example_test TearDown\n" << endl; }
};

TEST_F(mul_example_test, test_case_0)
{
    size_t xByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t yByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t zByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(MulExampleTilingData);
    uint32_t numBlocks = 8;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(zByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MulExampleTilingData* tilingDatafromBin = reinterpret_cast<MulExampleTilingData*>(tiling);

    tilingDatafromBin->totalNum = 32 * 4 * 4 * 4;
    tilingDatafromBin->blockFactor = 256;
    tilingDatafromBin->ubFactor = 256;

    // 初始化输入数据
    float* xFloat = reinterpret_cast<float*>(x);
    float* yFloat = reinterpret_cast<float*>(y);
    for (size_t i = 0; i < 32 * 4 * 4 * 4; i++) {
        xFloat[i] = static_cast<float>(i);
        yFloat[i] = static_cast<float>(i) * 0.5f;
    }

    auto MulExampleKernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
        ::mul_example<float>(x, y, z, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(MulExampleKernel, numBlocks, x, y, z, workspace, (uint8_t*)(tilingDatafromBin));

    // 校验输出结果
    float* zFloat = reinterpret_cast<float*>(z);
    for (size_t i = 0; i < 32 * 4 * 4 * 4; i++) {
        EXPECT_NEAR(zFloat[i], static_cast<float>(i) * static_cast<float>(i) * 0.5f, 0.001f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(z);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}
