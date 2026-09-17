/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the 'License').
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <string_view>
#include <cstdint>
#include <type_traits>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "silu_mul_tiling_def.h"
#include "data_utils.h"

using namespace std;

#ifndef DTYPE_X
#define DTYPE_X float
#endif

extern "C" __global__ __aicore__ void silu_mul(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling);

class silu_mul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "silu_mul SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "silu_mul TearDown\n" << endl; }
};

template <typename T>
struct DataTypeName {
    static constexpr const char* val = "unknown";
};
template <>
struct DataTypeName<float> {
    static constexpr const char* val = "float32";
};
template <>
struct DataTypeName<half> {
    static constexpr const char* val = "float16";
};
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
template <>
struct DataTypeName<bfloat16_t> {
    static constexpr const char* val = "bfloat16_t";
};
#endif

TEST_F(silu_mul_test, test_silu_mul_dynamic)
{
#if defined(UT_SOC_VERSION)
    // opFile=silu_mul makes the framework glob "test_silu_mul*.cpp" into every
    // soc's UT target. This 910b test only understands SiluMulTilingData, so
    // skip it when compiled into a non-910b build (e.g. the ascend950 UT target
    // would otherwise feed the arch35 kernel an old-layout tiling buffer).
    if (std::string_view(UT_SOC_VERSION) != "Ascend910B1") {
        GTEST_SKIP() << "910b tiling-layout UT compiled into a non-910b build";
    }
#endif
    const char* dtypeStr = DataTypeName<DTYPE_X>::val;
    std::cout << ">>> Current Test Type: " << dtypeStr << std::endl;

    system("cp -rf "
           "../../../../activation/silu_mul/tests/ut/op_kernel/silu_mul_data ./");
    system("chmod -R 755 ./silu_mul_data/");

    std::string genCmd = std::string("cd ./silu_mul_data/ && python3 gen_data.py '(2, 4)' '(2, 2)' '") + dtypeStr + "'";
    system(genCmd.c_str());

    size_t M = 2;
    size_t N = 4;
    size_t D = N;

    size_t xFileSize = M * N * sizeof(DTYPE_X);
    size_t yFileSize = M * D * sizeof(DTYPE_X);
    size_t zFileSize = xFileSize;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xFileSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yFileSize);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(zFileSize);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    size_t workspaceFileSize = 16781184;
    size_t tilingDataSize = sizeof(SiluMulTilingData);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    std::string xFileName = std::string("./silu_mul_data/") + dtypeStr + "_input_x.bin";
    std::string yFileName = std::string("./silu_mul_data/") + dtypeStr + "_input_y.bin";

    ReadFile(xFileName, xFileSize, x, xFileSize);
    ReadFile(yFileName, yFileSize, y, yFileSize);

    SiluMulTilingData* tilingDatafromBin = reinterpret_cast<SiluMulTilingData*>(tiling);
    tilingDatafromBin->lastDimSize = 4;
    tilingDatafromBin->batchSize = 2;
    tilingDatafromBin->PPMaxCalNum = 5888;
    tilingDatafromBin->needCoreNum = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(silu_mul, blockDim, x, y, z, workspace, (uint8_t*)tilingDatafromBin);

    std::string zFileName = std::string("./silu_mul_data/") + dtypeStr + "_output_silu_mul.bin";
    WriteFile(zFileName, z, zFileSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    std::string compareCmd = std::string("cd ./silu_mul_data/ && python3 compare_data.py '") + dtypeStr + "'";
    system(compareCmd.c_str());
}