/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

#include "../../../op_kernel/leaky_relu_grad_apt.cpp"

extern "C" __global__ __aicore__ void leaky_relu_grad(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                                      GM_ADDR workspace, GM_ADDR tiling);

class leaky_relu_grad_test : public testing::Test {
protected:
    static void TearDownTestCase() { kernel_ut::CleanGeneratedBinFiles("./leaky_relu_grad_data"); }
};

TEST_F(leaky_relu_grad_test, test_case_fp32_1)
{
    constexpr size_t elementCount = 256;
    constexpr size_t tensorBytes = elementCount * sizeof(float);
    const size_t tilingBytes = sizeof(BroadcastOneDimTilingData);
    ASSERT_TRUE(kernel_ut::SetupTestEnvironment("activation/leaky_relu_grad/tests/ut/op_kernel/leaky_relu_grad_data",
                                                "leaky_relu_grad_data"));
    ASSERT_TRUE(kernel_ut::RunGenData("./leaky_relu_grad_data", {"'(256)'", "float32", "0.01"}));
    const std::string dataDir = kernel_ut::GetTestWorkDir() + "/leaky_relu_grad_data/";

    std::array<float, elementCount> expected{};
    size_t readBytes = tensorBytes;
    ASSERT_TRUE(ReadFile(dataDir + "golden.bin", readBytes, expected.data(), tensorBytes));
    ASSERT_EQ(readBytes, tensorBytes);

    auto freeGm = [](uint8_t* ptr) { AscendC::GmFree(ptr); };
    using GmBuffer = std::unique_ptr<uint8_t, decltype(freeGm)>;
    GmBuffer gradients(static_cast<uint8_t*>(AscendC::GmAlloc(tensorBytes)), freeGm);
    GmBuffer features(static_cast<uint8_t*>(AscendC::GmAlloc(tensorBytes)), freeGm);
    GmBuffer backprops(static_cast<uint8_t*>(AscendC::GmAlloc(tensorBytes)), freeGm);
    GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024)), freeGm);
    GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes)), freeGm);
    ASSERT_NE(gradients.get(), nullptr);
    ASSERT_NE(features.get(), nullptr);
    ASSERT_NE(backprops.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);
    readBytes = tensorBytes;
    ASSERT_TRUE(ReadFile(dataDir + "input_gradients.bin", readBytes, gradients.get(), tensorBytes));
    ASSERT_EQ(readBytes, tensorBytes);
    readBytes = tensorBytes;
    ASSERT_TRUE(ReadFile(dataDir + "input_features.bin", readBytes, features.get(), tensorBytes));
    ASSERT_EQ(readBytes, tensorBytes);

    std::array<float, elementCount> initialOutput;
    initialOutput.fill(std::numeric_limits<float>::quiet_NaN());
    std::memcpy(backprops.get(), initialOutput.data(), tensorBytes);
    std::memset(tiling.get(), 0, tilingBytes);
    auto* tilingData = reinterpret_cast<BroadcastOneDimTilingData*>(tiling.get());
    tilingData->scalarFlag = 0;
    tilingData->ubSplitAxis = 0;
    tilingData->ubFormer = elementCount;
    tilingData->ubTail = elementCount;
    tilingData->blockNum = 1;
    tilingData->blockFormer = 1;
    tilingData->blockTail = 1;
    *reinterpret_cast<float*>(tilingData->scalarData) = 0.01f;
    auto kernel = [](GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops, GM_ADDR workspace, GM_ADDR tiling) {
        ::leaky_relu_grad<201, LEAKY_RELU_GRAD_TPL_FP32>(gradients, features, backprops, workspace, tiling);
    };
    ICPU_SET_TILING_KEY(1003);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, gradients.get(), features.get(), backprops.get(), workspace.get(), tiling.get());
    const float* actual = reinterpret_cast<const float*>(backprops.get());
    for (size_t i = 0; i < elementCount; ++i) {
        EXPECT_FLOAT_EQ(actual[i], expected[i]) << "element " << i;
    }
    EXPECT_TRUE(WriteFile(dataDir + "output.bin", backprops.get(), tensorBytes));
}
