/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

#define __HARD_SWISH_GRAD_V2_TILING_KEY_H__
#include "../../../../op_kernel/arch35/hard_swish_grad_v2_tiling_data.h"
#include "../../../../op_kernel/arch35/hard_swish_grad_v2.h"

using namespace std;

template <typename T, int BUFFER_MODE>
static void hard_swish_grad_v2_kernel(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, GM_ADDR tiling)
{
    const HardSwishGradV2TilingData* tilingData = reinterpret_cast<const HardSwishGradV2TilingData*>(tiling);
    NsHardSwishGradV2::HardSwishGradV2<T, BUFFER_MODE> op;
    op.Init(gradOutput, self, out, tilingData);
    op.Process();
}

class hard_swish_grad_v2_arch35_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "hard_swish_grad_v2_arch35 SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "hard_swish_grad_v2_arch35 TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./hard_swish_grad_v2_data");
    }
};

TEST_F(hard_swish_grad_v2_arch35_test, test_fp32_single_buffer)
{
    size_t dataNum = 256;
    size_t byteSize = dataNum * sizeof(float);
    size_t tilingDataSize = sizeof(HardSwishGradV2TilingData);

    uint8_t* gradOutput = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* self = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment(
        "activation/hard_swish_grad_v2/tests/ut/op_kernel/hard_swish_grad_v2_data", "hard_swish_grad_v2_data");
    kernel_ut::RunGenData("./hard_swish_grad_v2_data", {"'(256)'", "'float32'"});

    HardSwishGradV2TilingData* tilingData = reinterpret_cast<HardSwishGradV2TilingData*>(tiling);
    tilingData->totalNum = static_cast<int64_t>(dataNum);
    tilingData->blockFactor = static_cast<int64_t>(dataNum);
    tilingData->ubFactor = static_cast<int64_t>(2048); // single pass

    ReadFile("./hard_swish_grad_v2_data/float32_grad_output.bin", byteSize, gradOutput, byteSize);
    ReadFile("./hard_swish_grad_v2_data/float32_self.bin", byteSize, self, byteSize);

    auto kernel = [](GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
        hard_swish_grad_v2_kernel<float, 0>(gradOutput, self, out, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, gradOutput, self, out, workspace, (uint8_t*)tilingData);
    WriteFile("./hard_swish_grad_v2_data/float32_npuout.bin", out, byteSize);

    AscendC::GmFree((void*)gradOutput);
    AscendC::GmFree((void*)self);
    AscendC::GmFree((void*)out);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    kernel_ut::RunCompareData("./hard_swish_grad_v2_data", {"'float32'"});
}

TEST_F(hard_swish_grad_v2_arch35_test, test_fp32_double_buffer_multi_pass)
{
    size_t dataNum = 2048;
    size_t byteSize = dataNum * sizeof(float);
    size_t tilingDataSize = sizeof(HardSwishGradV2TilingData);

    uint8_t* gradOutput = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* self = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment(
        "activation/hard_swish_grad_v2/tests/ut/op_kernel/hard_swish_grad_v2_data", "hard_swish_grad_v2_data");
    kernel_ut::RunGenData("./hard_swish_grad_v2_data", {"'(2048)'", "'float32'"});

    HardSwishGradV2TilingData* tilingData = reinterpret_cast<HardSwishGradV2TilingData*>(tiling);
    tilingData->totalNum = static_cast<int64_t>(dataNum);
    tilingData->blockFactor = static_cast<int64_t>(dataNum);
    tilingData->ubFactor = static_cast<int64_t>(512); // 4 UB passes

    ReadFile("./hard_swish_grad_v2_data/float32_grad_output.bin", byteSize, gradOutput, byteSize);
    ReadFile("./hard_swish_grad_v2_data/float32_self.bin", byteSize, self, byteSize);

    auto kernel = [](GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
        hard_swish_grad_v2_kernel<float, 1>(gradOutput, self, out, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, gradOutput, self, out, workspace, (uint8_t*)tilingData);
    WriteFile("./hard_swish_grad_v2_data/float32_npuout.bin", out, byteSize);

    AscendC::GmFree((void*)gradOutput);
    AscendC::GmFree((void*)self);
    AscendC::GmFree((void*)out);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    kernel_ut::RunCompareData("./hard_swish_grad_v2_data", {"'float32'"});
}

TEST_F(hard_swish_grad_v2_arch35_test, test_fp16_single_buffer)
{
    size_t dataNum = 256;
    size_t byteSize = dataNum * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(HardSwishGradV2TilingData);

    uint8_t* gradOutput = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* self = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment(
        "activation/hard_swish_grad_v2/tests/ut/op_kernel/hard_swish_grad_v2_data", "hard_swish_grad_v2_data");
    kernel_ut::RunGenData("./hard_swish_grad_v2_data", {"'(256)'", "'float16'"});

    HardSwishGradV2TilingData* tilingData = reinterpret_cast<HardSwishGradV2TilingData*>(tiling);
    tilingData->totalNum = static_cast<int64_t>(dataNum);
    tilingData->blockFactor = static_cast<int64_t>(dataNum);
    tilingData->ubFactor = static_cast<int64_t>(2048); // single pass

    ReadFile("./hard_swish_grad_v2_data/float16_grad_output.bin", byteSize, gradOutput, byteSize);
    ReadFile("./hard_swish_grad_v2_data/float16_self.bin", byteSize, self, byteSize);

    auto kernel = [](GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
        hard_swish_grad_v2_kernel<half, 0>(gradOutput, self, out, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, gradOutput, self, out, workspace, (uint8_t*)tilingData);
    WriteFile("./hard_swish_grad_v2_data/float16_npuout.bin", out, byteSize);

    AscendC::GmFree((void*)gradOutput);
    AscendC::GmFree((void*)self);
    AscendC::GmFree((void*)out);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    kernel_ut::RunCompareData("./hard_swish_grad_v2_data", {"'float16'"});
}

TEST_F(hard_swish_grad_v2_arch35_test, test_bf16_double_buffer_multi_pass)
{
    size_t dataNum = 2048;
    size_t byteSize = dataNum * sizeof(uint16_t);
    size_t tilingDataSize = sizeof(HardSwishGradV2TilingData);

    uint8_t* gradOutput = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* self = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint32_t blockDim = 1;

    kernel_ut::SetupTestEnvironment(
        "activation/hard_swish_grad_v2/tests/ut/op_kernel/hard_swish_grad_v2_data", "hard_swish_grad_v2_data");
    kernel_ut::RunGenData("./hard_swish_grad_v2_data", {"'(2048)'", "'bfloat16_t'"});

    HardSwishGradV2TilingData* tilingData = reinterpret_cast<HardSwishGradV2TilingData*>(tiling);
    tilingData->totalNum = static_cast<int64_t>(dataNum);
    tilingData->blockFactor = static_cast<int64_t>(dataNum);
    tilingData->ubFactor = static_cast<int64_t>(512); // 4 UB passes

    ReadFile("./hard_swish_grad_v2_data/bfloat16_t_grad_output.bin", byteSize, gradOutput, byteSize);
    ReadFile("./hard_swish_grad_v2_data/bfloat16_t_self.bin", byteSize, self, byteSize);

    auto kernel = [](GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
        hard_swish_grad_v2_kernel<bfloat16_t, 1>(gradOutput, self, out, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, gradOutput, self, out, workspace, (uint8_t*)tilingData);
    WriteFile("./hard_swish_grad_v2_data/bfloat16_t_npuout.bin", out, byteSize);

    AscendC::GmFree((void*)gradOutput);
    AscendC::GmFree((void*)self);
    AscendC::GmFree((void*)out);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    kernel_ut::RunCompareData("./hard_swish_grad_v2_data", {"'bfloat16_t'"});
}
