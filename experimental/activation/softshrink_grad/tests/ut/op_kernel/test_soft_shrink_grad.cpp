/*!
 * \file test_soft_shrink_grad.cpp
 * \brief SoftShrinkGrad 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "soft_shrink_grad_tiling.h"
#include "../../../op_kernel/soft_shrink_grad.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class SoftShrinkGradKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SoftShrinkGradKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SoftShrinkGradKernelTest TearDown" << endl;
    }
};

TEST_F(SoftShrinkGradKernelTest, test_kernel_run)
{
    constexpr size_t size = 5;
    constexpr size_t tilingDataSize = sizeof(SoftShrinkGradTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t input_gradByteSize = 5 * 2;
    constexpr size_t input_xByteSize = 5 * 2;
    constexpr size_t output_yByteSize = 5 * 2;
    std::vector<float> input_gradHost(5, 1);
    std::vector<float> input_xHost(5, 1);
    std::vector<float> output_yHost(5, 0);
    
    
    uint8_t* input_grad = (uint8_t*)AscendC::GmAlloc(input_gradByteSize);
    uint8_t* input_x = (uint8_t*)AscendC::GmAlloc(input_xByteSize);
    uint8_t* output_y = (uint8_t*)AscendC::GmAlloc(output_yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    for (size_t _i = 0; _i < 5; _i++) { uint16_t _h = FloatToHalf(input_gradHost[_i]); memcpy(input_grad + _i * 2, &_h, 2); }
    for (size_t _i = 0; _i < 5; _i++) { uint16_t _h = FloatToHalf(input_xHost[_i]); memcpy(input_x + _i * 2, &_h, 2); }
    
    // 直接构造 tilingData（固定值，生成时确定）
    SoftShrinkGradTilingData* tilingData = reinterpret_cast<SoftShrinkGradTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((soft_shrink_grad<0>), numBlocks, input_grad, input_x, output_y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(output_yHost.data(), output_y, output_yByteSize);
    { std::ofstream _ofs("float16_output_soft_shrink_grad_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(output_yHost.data()), output_yByteSize); }
    
    AscendC::GmFree(input_grad);
    AscendC::GmFree(input_x);
    AscendC::GmFree(output_y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
