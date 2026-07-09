/*!
 * \file test_hard_swish_grad.cpp
 * \brief HardSwishGrad 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "hard_swish_grad_tiling.h"
#include "../../../op_kernel/hard_swish_grad.cpp"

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

class HardSwishGradKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "HardSwishGradKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "HardSwishGradKernelTest TearDown" << endl;
    }
};

TEST_F(HardSwishGradKernelTest, test_kernel_run)
{
    constexpr size_t size = 21;
    constexpr size_t tilingDataSize = sizeof(HardSwishGradTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 21 * 4;
    constexpr size_t gradByteSize = 21 * 4;
    constexpr size_t yByteSize = 21 * 4;
    std::vector<float> xHost(21, 1);
    std::vector<float> gradHost(21, 1);
    std::vector<float> yHost(21, 0);
    
    
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    memcpy(x, xHost.data(), xByteSize);
    memcpy(grad, gradHost.data(), gradByteSize);
    
    // 直接构造 tilingData（固定值，生成时确定）
    HardSwishGradTilingData* tilingData = reinterpret_cast<HardSwishGradTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((hard_swish_grad<1>), numBlocks, x, grad, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs("float32_output_hard_swish_grad_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(grad);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
