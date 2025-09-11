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
 * \file test_foreach_addcmul_scalar_list.cpp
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

extern "C" __global__ __aicore__ void foreach_addcmul_scalar_list(GM_ADDR inputs, GM_ADDR tensor1, 
                                                            GM_ADDR tensor2, GM_ADDR scalar,
                                                            GM_ADDR outputs,
                                                            GM_ADDR workspace, GM_ADDR tiling);

class foreach_addcmul_scalar_list_test : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "foreach_addcmul_scalar_list_test SetUp\n" << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "foreach_addcmul_scalar_list_test TearDown\n" << std::endl;
    }
};

TEST_F(foreach_addcmul_scalar_list_test, test_case_float_1) {
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
    system(
        "cp -rf "
        "../../../../../../../ops/foreach/foreach_addcmul_scalar_list/tests/ut/op_kernel/addcmul_scalar_list_data ./");
    system("chmod -R 755 ./addcmul_scalar_list_data/");
    system("cd ./addcmul_scalar_list_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 'float32'");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, 1, 4);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateTensorListForeachAddcmulScalarList<float>(shapeInfos, "float32", "input");
    uint8_t* tensor1 = CreateTensorListForeachAddcmulScalarList<float>(shapeInfos, "float32", "tensor1");
    uint8_t* tensor2 = CreateTensorListForeachAddcmulScalarList<float>(shapeInfos, "float32", "tensor2");
    uint8_t* out = CreateTensorListForeachAddcmulScalarList<float>(shapeInfos, "float32", "input");
    float* scalar = (float*)AscendC::GmAlloc(sizeof(float)*3);

    for (int i = 0; i < 3; i++) {
        scalar[i] = i;
    }

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(foreach_addcmul_scalar_list, blockDim, x1, tensor1, tensor2, (uint8_t*)scalar, out, workspace, tiling);

    FreeTensorListForeachAddcmulScalarList<float>(out, shapeInfos, "float32");
    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)scalar);
    AscendC::GmFree((void*)tensor1);
    AscendC::GmFree((void*)tensor2);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./addcmul_scalar_list_data/ && python3 compare_data.py 'float32'");
}

TEST_F(foreach_addcmul_scalar_list_test, test_case_float16_2) {
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
    system(
        "cp -rf "
        "../../../../../../../ops/foreach/foreach_addcmul_scalar_list/tests/ut/op_kernel/addcmul_scalar_list_data ./");
    system("chmod -R 755 ./addcmul_scalar_list_data/");
    system("cd ./addcmul_scalar_list_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 'float16'");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, 2, 4);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateTensorListForeachAddcmulScalarList<half>(shapeInfos, "float16", "input");
    uint8_t* tensor1 = CreateTensorListForeachAddcmulScalarList<half>(shapeInfos, "float16", "tensor1");
    uint8_t* tensor2 = CreateTensorListForeachAddcmulScalarList<half>(shapeInfos, "float16", "tensor2");
    uint8_t* out = CreateTensorListForeachAddcmulScalarList<half>(shapeInfos, "float16", "input");
    float* scalar = (float*)AscendC::GmAlloc(sizeof(float)*3);

    for (int i = 0; i < 3; i++) {
        scalar[i] = i;
    }
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(foreach_addcmul_scalar_list, blockDim, x1, tensor1, tensor2, (uint8_t*)scalar, out, workspace, tiling);

    FreeTensorListForeachAddcmulScalarList<half>(out, shapeInfos, "float16");
    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)scalar);
    AscendC::GmFree((void*)tensor1);
    AscendC::GmFree((void*)tensor2);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./addcmul_scalar_list_data/ && python3 compare_data.py 'float16'");
}

TEST_F(foreach_addcmul_scalar_list_test, test_case_int32_3) {
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
    system(
        "cp -rf "
        "../../../../../../../ops/foreach/foreach_addcmul_scalar_list/tests/ut/op_kernel/addcmul_scalar_list_data ./");
    system("chmod -R 755 ./addcmul_scalar_list_data/");
    system("cd ./addcmul_scalar_list_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 'int32'");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, 3, 4);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateTensorListForeachAddcmulScalarList<int32_t>(shapeInfos, "int32", "input");
    uint8_t* tensor1 = CreateTensorListForeachAddcmulScalarList<int32_t>(shapeInfos, "int32", "tensor1");
    uint8_t* tensor2 = CreateTensorListForeachAddcmulScalarList<int32_t>(shapeInfos, "int32", "tensor2");
    uint8_t* out = CreateTensorListForeachAddcmulScalarList<int32_t>(shapeInfos, "int32", "input");
    float* scalar = (float*)AscendC::GmAlloc(sizeof(float)*3);

    for (int i = 0; i < 3; i++) {
        scalar[i] = i;
    }

    ICPU_SET_TILING_KEY(3);
    ICPU_RUN_KF(foreach_addcmul_scalar_list, blockDim, x1, tensor1, tensor2, (uint8_t*)scalar, out, workspace, tiling);

    FreeTensorListForeachAddcmulScalarList<int32_t>(out, shapeInfos, "int32");
    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)scalar);
    AscendC::GmFree((void*)tensor1);
    AscendC::GmFree((void*)tensor2);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./addcmul_scalar_list_data/ && python3 compare_data.py 'int32'");
}

TEST_F(foreach_addcmul_scalar_list_test, test_case_bfloat16_4) {
    std::vector<std::vector<uint64_t>> shapeInfos = {{128, 64}, {16, 128}, {32, 128}};
    system(
        "cp -rf "
        "../../../../../../../ops/foreach/foreach_addcmul_scalar_list/tests/ut/op_kernel/addcmul_scalar_list_data ./");
    system("chmod -R 755 ./addcmul_scalar_list_data/");
    system("cd ./addcmul_scalar_list_data/ && python3 gen_data.py '{{128, 64}, {16, 128}, {32, 128}}' 'bfloat16_t'");
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 4;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    optiling::ForeachCommonTiling tilingFuncObj;
    tilingFuncObj.Init(shapeInfos, 4, 4);
    tilingFuncObj.RunBigKernelTiling(blockDim);
    tilingFuncObj.FillTilingData(reinterpret_cast<ForeachCommonTilingData*>(tiling));

    uint8_t* x1 = CreateTensorListForeachAddcmulScalarList<bfloat16_t>(shapeInfos, "bfloat16_t", "input");
    uint8_t* tensor1 = CreateTensorListForeachAddcmulScalarList<bfloat16_t>(shapeInfos, "bfloat16_t", "tensor1");
    uint8_t* tensor2 = CreateTensorListForeachAddcmulScalarList<bfloat16_t>(shapeInfos, "bfloat16_t", "tensor2");
    uint8_t* out = CreateTensorListForeachAddcmulScalarList<bfloat16_t>(shapeInfos, "bfloat16_t", "input");
    float* scalar = (float*)AscendC::GmAlloc(sizeof(float)*3);

    for (int i = 0; i < 3; i++) {
        scalar[i] = i;
    }

    ICPU_SET_TILING_KEY(4);
    ICPU_RUN_KF(foreach_addcmul_scalar_list, blockDim, x1, tensor1, tensor2, (uint8_t*)scalar, out, workspace, tiling);

    FreeTensorListForeachAddcmulScalarList<bfloat16_t>(out, shapeInfos, "bfloat16_t");
    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)scalar);
    AscendC::GmFree((void*)tensor1);
    AscendC::GmFree((void*)tensor2);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./addcmul_scalar_list_data/ && python3 compare_data.py 'bfloat16_t'");
}

