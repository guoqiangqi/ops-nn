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
 * \file test_foreach_cosh_simt.cpp
 * \brief CPU UT test for foreach_cosh SIMT kernel (arch35/ascend950)
 */

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "foreach_cosh_tiling_def.h"
#include "data_utils.h"
#include "../../../../op_kernel/foreach_cosh_apt.cpp"
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstdlib>

using namespace std;

constexpr int32_t TENSOR_COUNT = 2;

class ForeachCoshSimtTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "ForeachCoshSimtTest SetUp\n" << endl;
        system("cp -rf ../../../../foreach/foreach_cosh/tests/ut/op_kernel/foreach_cosh_simt_data ./");
        system("chmod -R 755 ./foreach_cosh_simt_data/");
    }
    static void TearDownTestCase()
    {
        cout << "ForeachCoshSimtTest TearDown\n" << endl;
    }
};

static void BuildListTensorDesc(uint8_t* descBuf, uint8_t** dataPtrs, int32_t count)
{
    uint64_t* desc = reinterpret_cast<uint64_t*>(descBuf);
    desc[0] = 8;
    for (int32_t i = 0; i < count; i++) {
        desc[1 + i] = reinterpret_cast<uint64_t>(dataPtrs[i]);
    }
}

TEST_F(ForeachCoshSimtTest, test_case_float32)
{
    int64_t elemCount0 = 4 * 4;
    int64_t elemCount1 = 2 * 3;
    int64_t totalElements = elemCount0 + elemCount1;

    size_t xByteSize0 = elemCount0 * sizeof(float);
    size_t xByteSize1 = elemCount1 * sizeof(float);
    size_t yByteSize0 = elemCount0 * sizeof(float);
    size_t yByteSize1 = elemCount1 * sizeof(float);

    size_t tiling_data_size = sizeof(ForeachCoshTilingData);
    uint32_t numBlocks = 1;

    system("cd ./foreach_cosh_simt_data/ && python3 gen_data.py 'float32'");

    uint8_t* x0 = (uint8_t*)AscendC::GmAlloc(xByteSize0);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(xByteSize1);
    ReadFile("./foreach_cosh_simt_data/float32_input_0_foreach_cosh.bin", xByteSize0, x0, xByteSize0);
    ReadFile("./foreach_cosh_simt_data/float32_input_1_foreach_cosh.bin", xByteSize1, x1, xByteSize1);

    uint8_t* y0 = (uint8_t*)AscendC::GmAlloc(yByteSize0);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(yByteSize1);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);

    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    ForeachCoshTilingData* tilingData = reinterpret_cast<ForeachCoshTilingData*>(tiling);
    memset(tilingData, 0, tiling_data_size);
    tilingData->needCoreNum = numBlocks;
    tilingData->tensorCount = TENSOR_COUNT;
    tilingData->totalElements = totalElements;
    tilingData->tensorElements[0] = elemCount0;
    tilingData->tensorElements[1] = elemCount1;

    size_t listDescSize = (1 + TENSOR_COUNT) * sizeof(uint64_t);
    uint8_t* xListDesc = (uint8_t*)AscendC::GmAlloc(listDescSize);
    uint8_t* xPtrs[TENSOR_COUNT] = {x0, x1};
    BuildListTensorDesc(xListDesc, xPtrs, TENSOR_COUNT);

    uint8_t* yListDesc = (uint8_t*)AscendC::GmAlloc(listDescSize);
    uint8_t* yPtrs[TENSOR_COUNT] = {y0, y1};
    BuildListTensorDesc(yListDesc, yPtrs, TENSOR_COUNT);

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF(foreach_cosh<0>,
        numBlocks,
        xListDesc,
        yListDesc,
        workspace,
        (uint8_t *)(tilingData));

    WriteFile("./foreach_cosh_simt_data/float32_output_0_foreach_cosh.bin", y0, yByteSize0);
    WriteFile("./foreach_cosh_simt_data/float32_output_1_foreach_cosh.bin", y1, yByteSize1);

    system("cd ./foreach_cosh_simt_data/ && python3 compare_data.py 'float32'");

    AscendC::GmFree(x0);
    AscendC::GmFree(x1);
    AscendC::GmFree(y0);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    AscendC::GmFree(xListDesc);
    AscendC::GmFree(yListDesc);
}
