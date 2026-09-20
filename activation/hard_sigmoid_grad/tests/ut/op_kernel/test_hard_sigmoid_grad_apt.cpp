#include <string>
#include <gtest/gtest.h>
#include "data_utils.h"
#include "kernel_ut_data_executor.h"
#include "kernel_ut_data_helper.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/hard_sigmoid_grad.h"

template <typename T, uint32_t Mode>
__global__ __aicore__ void RunHardSigmoidGrad(GM_ADDR grad, GM_ADDR self, GM_ADDR out, GM_ADDR ws, GM_ADDR tiling)
{
    const auto* data = reinterpret_cast<const HardSigmoidGradTilingData*>(tiling);
    NsHardSigmoidGrad::HardSigmoidGrad<T> op;
    op.Init(grad, self, out, data);
    op.Process();
}

namespace {
template <typename T, uint32_t Mode>
void RunCase(const std::string& name, const std::string& dtype, int64_t count)
{
    kernel_ut::SetupTestEnvironment("activation/hard_sigmoid_grad/tests/ut/op_kernel/hard_sigmoid_grad_data",
                                    "hard_sigmoid_grad_data");
    ASSERT_TRUE(kernel_ut::RunGenData("./hard_sigmoid_grad_data", {name, dtype, std::to_string(count)}));
    const auto path = kernel_ut::GetTestWorkDir() + "/hard_sigmoid_grad_data/";
    size_t bytes = static_cast<size_t>(count) * sizeof(T);
    auto grad = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto self = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto out = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto ws = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(HardSigmoidGradTilingData)));
    ASSERT_NE(grad, nullptr); ASSERT_NE(self, nullptr); ASSERT_NE(out, nullptr); ASSERT_NE(tiling, nullptr);
    ReadFile(path + name + "_grad.bin", bytes, grad, bytes);
    ReadFile(path + name + "_self.bin", bytes, self, bytes);
    auto* data = reinterpret_cast<HardSigmoidGradTilingData*>(tiling);
    data->totalLength = count; data->blockFactor = count; data->ubFactor = 64;
    data->alpha = 1.0f / 6.0f; data->beta = 0.5f;
    auto kernel = [](GM_ADDR g, GM_ADDR s, GM_ADDR o, GM_ADDR w, GM_ADDR t) { RunHardSigmoidGrad<T, Mode>(g, s, o, w, t); };
    ICPU_SET_TILING_KEY(Mode); AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, grad, self, out, ws, tiling);
    WriteFile(path + name + "_out.bin", out, bytes);
    EXPECT_TRUE(kernel_ut::RunCompareData("./hard_sigmoid_grad_data", {name, dtype}));
    AscendC::GmFree(grad); AscendC::GmFree(self); AscendC::GmFree(out); AscendC::GmFree(ws); AscendC::GmFree(tiling);
}

TEST(HardSigmoidGradKernelTest, Float32Boundary) { RunCase<float, 0>("fp32_boundary", "float32", 65); }
TEST(HardSigmoidGradKernelTest, Float16Boundary) { RunCase<half, 1>("fp16_boundary", "float16", 65); }
TEST(HardSigmoidGradKernelTest, BFloat16Special) { RunCase<bfloat16_t, 2>("bf16_special", "bfloat16", 65); }
}
