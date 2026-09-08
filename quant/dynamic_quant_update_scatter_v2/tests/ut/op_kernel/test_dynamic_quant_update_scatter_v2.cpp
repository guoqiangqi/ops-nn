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
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstring>
#include <iostream>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "dynamic_quant_update_scatter_v2_tiling_def.h"
#include "data_utils.h"
#include <cstdint>

using namespace std;
using namespace AscendC;

extern "C" __global__ __aicore__ void dynamic_quant_update_scatter_v2(GM_ADDR x, GM_ADDR indices, GM_ADDR var,
                                                                      GM_ADDR varScale, GM_ADDR varOffset,
                                                                      GM_ADDR varOut, GM_ADDR varScaleOut,
                                                                      GM_ADDR varOffsetOut, GM_ADDR workSpace,
                                                                      GM_ADDR tiling);

class dynamic_quant_update_scatter_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "dynamic_quant_update_scatter_v2_test SetUp\n" << endl;
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
    }
    static void TearDownTestCase() { cout << "dynamic_quant_update_scatter_v2_test TearDown\n" << endl; }
};

// TEST_F(dynamic_quant_update_scatter_v2_test, test_case_0)
// {
//     size_t xByteSize = 192 * 1 * 14960 * sizeof(half);
//     // size_t xBf16ByteSize = 192 * 1 * 128 * sizeof(bfloat16_t);
//     size_t indicesByteSize = 192 * sizeof(uint32_t);
//     size_t varByteSize = 192 * 4 * 14960 * sizeof(int4b_t);
//     size_t varScaleByteSize = 192 * 4 * sizeof(float);
//     size_t varOffsetByteSize = 192 * 4 * sizeof(float);
//     size_t tiling_data_size = sizeof(DynamicQuantUpdateScatterV2TilingData);
//     uint32_t blockDim = 48;

//     uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
//     // uint8_t* xBf16 = (uint8_t*)AscendC::GmAlloc(xBf16ByteSize);
//     uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesByteSize);
//     uint8_t* var = (uint8_t*)AscendC::GmAlloc(varByteSize);
//     uint8_t* varScale = (uint8_t*)AscendC::GmAlloc(varScaleByteSize);
//     uint8_t* varOffset = (uint8_t*)AscendC::GmAlloc(varOffsetByteSize);
//     uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

//     char* path_ = get_current_dir_name();
//     string path(path_);

//     DynamicQuantUpdateScatterV2TilingData* tilingDatafromBin =
//         reinterpret_cast<DynamicQuantUpdateScatterV2TilingData*>(tiling);

//     tilingDatafromBin->coreNum = 48;
//     tilingDatafromBin->rowLen = 14960;
//     tilingDatafromBin->headCoreNum = 47;
//     tilingDatafromBin->rowPerHeadCore = 4;
//     tilingDatafromBin->rowPerTailCore = 4;
//     tilingDatafromBin->multiRowNumHeadCore = 1;
//     tilingDatafromBin->multiRowNumTailCore = 1;
//     tilingDatafromBin->batchSize = 192;
//     tilingDatafromBin->dstSeqLen = 4;

//     // ICPU_SET_TILING_KEY(0);
//     // ICPU_RUN_KF(dynamic_quant_update_scatter_v2, blockDim, xBf16, indices, var, varScale, varOffset, workSpace,
//     // (uint8_t*)(tilingDatafromBin));

//     ICPU_SET_TILING_KEY(1);
//     ICPU_RUN_KF(
//         dynamic_quant_update_scatter_v2, blockDim, x, indices, var, varScale, varOffset, var, varScale, varOffset,
//         workSpace, (uint8_t*)(tilingDatafromBin));

//     AscendC::GmFree(x);
//     AscendC::GmFree(indices);
//     AscendC::GmFree(var);
//     AscendC::GmFree(varScale);
//     AscendC::GmFree(varOffset);
//     AscendC::GmFree(workSpace);
//     AscendC::GmFree(tilingDatafromBin);
//     free(path_);
// }

TEST_F(dynamic_quant_update_scatter_v2_test, test_case_1)
{
    size_t xByteSize = 192 * 1 * 128 * sizeof(half);
    // size_t xBf16ByteSize = 192 * 1 * 128 * sizeof(bfloat16_t);
    size_t indicesByteSize = 192 * sizeof(uint32_t);
    size_t varByteSize = 192 * 1075 * 128 * sizeof(int4b_t);
    size_t varScaleByteSize = 192 * 1075 * sizeof(float);
    size_t varOffsetByteSize = 192 * 1075 * sizeof(float);
    size_t tiling_data_size = sizeof(DynamicQuantUpdateScatterV2TilingData);
    uint32_t blockDim = 48;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    // uint8_t* xBf16 = (uint8_t*)AscendC::GmAlloc(xBf16ByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesByteSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(varByteSize);
    uint8_t* varScale = (uint8_t*)AscendC::GmAlloc(varScaleByteSize);
    uint8_t* varOffset = (uint8_t*)AscendC::GmAlloc(varOffsetByteSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    DynamicQuantUpdateScatterV2TilingData* tilingDatafromBin = reinterpret_cast<DynamicQuantUpdateScatterV2TilingData*>(
        tiling);

    tilingDatafromBin->coreNum = 48;
    tilingDatafromBin->rowLen = 128;
    tilingDatafromBin->headCoreNum = 47;
    tilingDatafromBin->rowPerHeadCore = 4;
    tilingDatafromBin->rowPerTailCore = 4;
    tilingDatafromBin->multiRowNumHeadCore = 4;
    tilingDatafromBin->multiRowNumTailCore = 4;
    tilingDatafromBin->batchSize = 192;
    tilingDatafromBin->dstSeqLen = 1075;

    // ICPU_SET_TILING_KEY(2);
    // ICPU_RUN_KF(dynamic_quant_update_scatter_v2, blockDim, xBf16, indices, var, varScale, varOffset, workSpace,
    // (uint8_t*)(tilingDatafromBin));

    // 已知值输入（位序无关+舍入无关锚定设计）：
    // x[b,0,2k]=x[b,0,2k+1]=((k%16)-8)/4 → q=x*4=(k%16)-8 全整数（CAST 无舍入歧义），
    // 且对内两元素相同（int4x2 打包位序无关，两 nibble 同值）；min=-2/max=1.75 →
    // scale=3.75/15=0.25、offset=7-1.75/0.25=0（fp32 精确）
    {
        half* xh = reinterpret_cast<half*>(x);
        for (int64_t b = 0; b < 192; b++) {
            for (int64_t k = 0; k < 64; k++) {
                half v = static_cast<half>((static_cast<float>(k % 16) - 8.0f) * 0.25f);
                xh[b * 128 + 2 * k] = v;
                xh[b * 128 + 2 * k + 1] = v;
            }
        }
        uint32_t* idx = reinterpret_cast<uint32_t*>(indices);
        for (int64_t b = 0; b < 192; b++) {
            idx[b] = static_cast<uint32_t>(b % 1075);
        }
    }
    memset(var, 0xA5, varByteSize);
    memset(varScale, 0xA5, varScaleByteSize);
    memset(varOffset, 0xA5, varOffsetByteSize);

    ICPU_SET_TILING_KEY(3);
    ICPU_RUN_KF(dynamic_quant_update_scatter_v2, blockDim, x, indices, var, varScale, varOffset, var, varScale,
                varOffset, workSpace, (uint8_t*)(tilingDatafromBin));

    // 校验：varScale[dstRow]=0.25、varOffset[dstRow]=0（fp32 位级精确）；
    // var 打包字节 byte[k]=((k%16)-8)&0xF 重复两 nibble（dstRow=b*1075+b%1075）
    {
        const float* sc = reinterpret_cast<const float*>(varScale);
        const float* of = reinterpret_cast<const float*>(varOffset);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(var);
        const float expScale = 0.25f;
        const float expOffset = 0.0f;
        uint32_t scaleMismatch = 0;
        uint32_t byteMismatch = 0;
        for (int64_t b = 0; b < 192; b++) {
            int64_t dstRow = b * 1075 + (b % 1075);
            if (std::memcmp(&sc[dstRow], &expScale, sizeof(float)) != 0) {
                scaleMismatch++;
            }
            if (std::memcmp(&of[dstRow], &expOffset, sizeof(float)) != 0) {
                scaleMismatch++;
            }
            for (int64_t k = 0; k < 64; k++) {
                uint8_t v = static_cast<uint8_t>(k % 16) - 8u;
                uint8_t expected = static_cast<uint8_t>((v & 0xFu) | ((v & 0xFu) << 4));
                if (vb[dstRow * 64 + k] != expected) {
                    byteMismatch++;
                }
            }
        }
        std::cout << "[INFO] dqus_v2: scaleMismatch=" << scaleMismatch << ", byteMismatch=" << byteMismatch
                  << std::endl;
        ASSERT_EQ(0u, scaleMismatch) << "scale/offset mismatch";
        ASSERT_EQ(0u, byteMismatch) << "int4 packed byte mismatch";
    }

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(var);
    AscendC::GmFree(varScale);
    AscendC::GmFree(varOffset);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tilingDatafromBin);
    free(path_);
}
