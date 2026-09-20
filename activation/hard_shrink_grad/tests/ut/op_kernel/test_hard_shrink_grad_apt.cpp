/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include <cstdint>
#include <limits>
#include <string>
#include <gtest/gtest.h>
#include "data_utils.h"
#include "kernel_ut_data_executor.h"
#include "kernel_ut_data_helper.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/hard_shrink_grad.h"

template <typename T>
__global__ __aicore__ void RunHardShrinkGrad(GM_ADDR grad, GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* tilingData = reinterpret_cast<const HardShrinkGradTilingData*>(tiling);
    NsHardShrinkGrad::HardShrinkGrad<T, 0> op;
    op.Init(grad, self, out, tilingData);
    op.Process();
}

namespace {

class HardShrinkGradKernelTest : public testing::Test {
protected:
    static void TearDownTestCase() { kernel_ut::CleanGeneratedBinFiles("./hard_shrink_grad_data"); }
};

template <typename T>
void RunCase(const std::string& name, const std::string& dtype, int64_t count, float lambd, uint32_t blockDim)
{
    kernel_ut::SetupTestEnvironment("activation/hard_shrink_grad/tests/ut/op_kernel/hard_shrink_grad_data",
                                    "hard_shrink_grad_data");
    ASSERT_TRUE(kernel_ut::RunGenData("./hard_shrink_grad_data",
                                      {name, dtype, std::to_string(count), std::to_string(lambd)}));
    const std::string path = kernel_ut::GetTestWorkDir() + "/hard_shrink_grad_data/";
    size_t bytes = static_cast<size_t>(count) * sizeof(T);
    auto grad = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto self = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto out = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HardShrinkGradTilingData)));
    ASSERT_NE(grad, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(out, nullptr);
    ASSERT_NE(tiling, nullptr);
    ReadFile(path + name + "_grad.bin", bytes, grad, bytes);
    ReadFile(path + name + "_self.bin", bytes, self, bytes);
    auto* tilingData = reinterpret_cast<HardShrinkGradTilingData*>(tiling);
    tilingData->totalNum = count;
    tilingData->blockFactor = count / blockDim;
    tilingData->blockRemainder = count % blockDim;
    tilingData->ubFactor = 64;
    tilingData->lambd = lambd;
    auto kernel = [](GM_ADDR gradAddr, GM_ADDR selfAddr, GM_ADDR outAddr, GM_ADDR ws, GM_ADDR td) {
        RunHardShrinkGrad<T>(gradAddr, selfAddr, outAddr, ws, td);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, grad, self, out, workspace, tiling);
    WriteFile(path + name + "_out.bin", out, bytes);
    AscendC::GmFree(grad);
    AscendC::GmFree(self);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    EXPECT_TRUE(kernel_ut::RunCompareData("./hard_shrink_grad_data", {name, dtype}));
}

TEST_F(HardShrinkGradKernelTest, Fp32TailAndBalancedMulticore)
{
    RunCase<float>("fp32_tail", "float32", 129, 0.5f, 4);
}

TEST_F(HardShrinkGradKernelTest, Fp16UsesFloatThreshold)
{
    RunCase<half>("fp16_adjacent", "float16", 65, 0.4999f, 1);
}

TEST_F(HardShrinkGradKernelTest, Bf16AndNanSelfPassGradient)
{
    RunCase<bfloat16_t>("bf16_nan_self", "bfloat16", 65, 0.5f, 1);
}

TEST_F(HardShrinkGradKernelTest, NanLambdaPassesGradient)
{
    RunCase<float>("fp32_nan_lambda", "float32", 65, std::numeric_limits<float>::quiet_NaN(), 1);
}

} // namespace
