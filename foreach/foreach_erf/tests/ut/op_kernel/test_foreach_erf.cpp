/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file test_foreach_erf.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../../foreach_utils/op_host/foreach_tiling_func.cpp"
#include "tensor_list_operate.h"

extern "C" __global__ __aicore__ void foreach_erf(GM_ADDR inputs,
    GM_ADDR outputs, GM_ADDR workspace, GM_ADDR tiling);

class foreach_erf_test : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "foreach_erf_test SetUp\n" << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "foreach_erf_test TearDown\n" << std::endl;
    }
};

TEST_F(foreach_erf_test, test_case_float_1) {
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
    system(
        "cp -rf "
        "../../../../../../../ops/foreach/foreach_erf/tests/ut/op_kernel/erf_data ./");
    system("chmod -R 755 ./erf_data/");
    system("cd ./erf_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 'float32'");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, 1, 12);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateErfTensorList<float>(shapeInfos, "float32");
    uint8_t* x2 = CreateErfTensorList<float>(shapeInfos, "float32");

    ICPU_SET_TILING_KEY(2); // float
    ICPU_RUN_KF(foreach_erf, blockDim, x1, x2, workspace, tiling);

    FreeErfTensorList<float>(x2, shapeInfos, "float32");
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./erf_data/ && python3 compare_data.py 'float32'");
}

TEST_F(foreach_erf_test, test_case_float16_2) {
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
     system(
        "cp -rf "
        "../../../../../../../ops/foreach/foreach_erf/tests/ut/op_kernel/erf_data ./");
    system("chmod -R 755 ./erf_data/");
    system("cd ./erf_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 'float16'");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, 2, 12);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateErfTensorList<half>(shapeInfos, "float16");
    uint8_t* x2 = CreateErfTensorList<half>(shapeInfos, "float16");

    ICPU_SET_TILING_KEY(1); // half
    ICPU_RUN_KF(foreach_erf, blockDim, x1, x2, workspace, tiling);

    FreeErfTensorList<half>(x2, shapeInfos, "float16");
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./erf_data/ && python3 compare_data.py 'float16'");
}

TEST_F(foreach_erf_test, test_case_bfloat16_3) {
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
     system(
        "cp -rf "
        "../../../../../../../ops/foreach/foreach_erf/tests/ut/op_kernel/erf_data ./");
    system("chmod -R 755 ./erf_data/");
    system("cd ./erf_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 'bfloat16_t'");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, 4, 12);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateErfTensorList<bfloat16_t>(shapeInfos, "bfloat16_t");
    uint8_t* x2 = CreateErfTensorList<bfloat16_t>(shapeInfos, "bfloat16_t");

    ICPU_SET_TILING_KEY(4); // bfloat16
    ICPU_RUN_KF(foreach_erf, blockDim, x1, x2, workspace, tiling);

    FreeErfTensorList<bfloat16_t>(x2, shapeInfos, "bfloat16_t");
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./erf_data/ && python3 compare_data.py 'bfloat16_t'");
}
