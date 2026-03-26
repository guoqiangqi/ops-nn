/*
 * Copyright (c) 2025 联通（广东）产业互联网有限公司.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "../../../op_kernel/adam_apply_one.cpp"
#include "../../../op_kernel/adam_apply_one_tiling_key.h"
#include "../../../op_kernel/adam_apply_one_tiling_data.h"
#include <cstdint>

using namespace std;


extern "C" __global__ __aicore__ void adam_apply_one(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling);

class adam_apply_one_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "adam_apply_one SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "adam_apply_one TearDown\n" << endl;
    }
};


TEST_F(adam_apply_one_test, test_adam_apply_one_dynamic)
{
    size_t gradByteSize = 32 * 4 *  sizeof(float);
    size_t xByteSize = 32 * 4 *  sizeof(float);
    size_t grad_xByteSize = 32 * 4 *  sizeof(float);
    size_t tiling_data_size = sizeof(AdamApplyOneTilingData);
    uint32_t blockDim = 1;

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(grad_xByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AdamApplyOneTilingData* tilingDatafromBin = reinterpret_cast<AdamApplyOneTilingData*>(tiling);

    tilingDatafromBin->smallCoreDataNum = 128;
    tilingDatafromBin->bigCoreDataNum = 136;
    tilingDatafromBin->tileDataNum = 8176;
    tilingDatafromBin->smallTailDataNum = 128;
    tilingDatafromBin->bigTailDataNum = 136;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;

    auto AdamApplyOneKernel = [](GM_ADDR grad, GM_ADDR x, GM_ADDR grad_x, GM_ADDR workspace, GM_ADDR tiling) {
        ::adam_apply_one<0>(grad, x, grad_x, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(AdamApplyOneKernel, blockDim, grad, x, grad_x, workspace, (uint8_t *)(tilingDatafromBin));

    AscendC::GmFree(grad);
    AscendC::GmFree(x);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}