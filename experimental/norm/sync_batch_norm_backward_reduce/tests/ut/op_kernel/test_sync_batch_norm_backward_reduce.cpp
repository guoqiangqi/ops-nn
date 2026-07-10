/*!
 * \file test_sync_batch_norm_backward_reduce.cpp
 * \brief SyncBatchNormBackwardReduce 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "sync_batch_norm_backward_reduce_tiling.h"
#include "../../../op_kernel/sync_batch_norm_backward_reduce.cpp"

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

class SyncBatchNormBackwardReduceKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SyncBatchNormBackwardReduceKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SyncBatchNormBackwardReduceKernelTest TearDown" << endl;
    }
};

TEST_F(SyncBatchNormBackwardReduceKernelTest, test_kernel_run)
{
    constexpr size_t size = 5;
    constexpr size_t tilingDataSize = sizeof(SyncBatchNormBackwardReduceTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t sum_dyByteSize = 5 * 2;
    constexpr size_t sum_dy_dx_padByteSize = 5 * 2;
    constexpr size_t meanByteSize = 5 * 2;
    constexpr size_t invert_stdByteSize = 5 * 2;
    constexpr size_t sum_dy_xmuByteSize = 5 * 2;
    constexpr size_t yByteSize = 5 * 2;
    std::vector<float> sum_dyHost(5, 1);
    std::vector<float> sum_dy_dx_padHost(5, 1);
    std::vector<float> meanHost(5, 1);
    std::vector<float> invert_stdHost(5, 1);
    std::vector<float> sum_dy_xmuHost(5, 0);
    std::vector<float> yHost(5, 0);
    
    
    uint8_t* sum_dy = (uint8_t*)AscendC::GmAlloc(sum_dyByteSize);
    uint8_t* sum_dy_dx_pad = (uint8_t*)AscendC::GmAlloc(sum_dy_dx_padByteSize);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* invert_std = (uint8_t*)AscendC::GmAlloc(invert_stdByteSize);
    uint8_t* sum_dy_xmu = (uint8_t*)AscendC::GmAlloc(sum_dy_xmuByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    for (size_t _i = 0; _i < 5; _i++) { uint16_t _h = FloatToHalf(sum_dyHost[_i]); memcpy(sum_dy + _i * 2, &_h, 2); }
    for (size_t _i = 0; _i < 5; _i++) { uint16_t _h = FloatToHalf(sum_dy_dx_padHost[_i]); memcpy(sum_dy_dx_pad + _i * 2, &_h, 2); }
    for (size_t _i = 0; _i < 5; _i++) { uint16_t _h = FloatToHalf(meanHost[_i]); memcpy(mean + _i * 2, &_h, 2); }
    for (size_t _i = 0; _i < 5; _i++) { uint16_t _h = FloatToHalf(invert_stdHost[_i]); memcpy(invert_std + _i * 2, &_h, 2); }
    
    // 直接构造 tilingData（固定值，生成时确定）
    SyncBatchNormBackwardReduceTilingData* tilingData = reinterpret_cast<SyncBatchNormBackwardReduceTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((sync_batch_norm_backward_reduce<0>), numBlocks, sum_dy, sum_dy_dx_pad, mean, invert_std, sum_dy_xmu, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(sum_dy_xmuHost.data(), sum_dy_xmu, sum_dy_xmuByteSize);
    { std::ofstream _ofs("float16_output_sync_batch_norm_backward_reduce_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(sum_dy_xmuHost.data()), sum_dy_xmuByteSize); }
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs("float16_output_sync_batch_norm_backward_reduce_1.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(sum_dy);
    AscendC::GmFree(sum_dy_dx_pad);
    AscendC::GmFree(mean);
    AscendC::GmFree(invert_std);
    AscendC::GmFree(sum_dy_xmu);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
