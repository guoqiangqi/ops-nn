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
 * \file test_scatter_elements_with_sorted.cpp
 * \brief kernel test for scatter_elements_with_sorted
 */

#include <array>
#include <vector>
#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void scatter_elements_with_sorted(
    GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, 
    GM_ADDR workSpace, GM_ADDR tiling);

class scatter_elements_with_sorted_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "scatter_elements_with_sorted_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "scatter_elements_with_sorted_test TearDown\n" << endl;
    }
};

TEST_F(scatter_elements_with_sorted_test, test_case_128_256_fp32)
{
    size_t dataSize = 128 * 256 * sizeof(float);
    size_t indicesSize = 64 * 256 * sizeof(int32_t);
    size_t updatesSize = 64 * 256 * sizeof(float);
    size_t ySize = 128 * 256 * sizeof(float);
    size_t tilingSize = sizeof(ScatterElementsWithSortedTilingData);
    size_t workspaceSize = 16 * 1024 * 1024;

    uint8_t* data = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);

    memset(workspace, 0, workspaceSize);

    system("cp -r ../../../../index/scatter_elements_with_sorted/tests/ut/op_kernel/data ./");
    system("chmod -R 755 ./data/");
    system("cd ./data/ && rm -rf ./*bin");
    system("cd ./data/ && python3 gen_data.py 128 256 64");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/data/data.bin", dataSize, data, dataSize);
    ReadFile(path + "/data/indices.bin", indicesSize, indices, indicesSize);
    ReadFile(path + "/data/updates.bin", updatesSize, updates, updatesSize);
    ReadFile(path + "/data/tiling.bin", tilingSize, tiling, tilingSize);

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_elements_with_sorted, 40, data, indices, updates, y, workspace, tiling);

    AscendC::GmFree(data);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
    free(path_);
}