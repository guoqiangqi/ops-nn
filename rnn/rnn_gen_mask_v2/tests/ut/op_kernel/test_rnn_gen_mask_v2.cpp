/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_rnn_gen_mask_v2.cpp
 * \brief RnnGenMaskV2 kernel UT（CPU mock）：验证两种调度策略下kernel可正常执行
 *
 * 说明：CPU mock对DataCopyPad写GM的支持有限（bnll同款限制），结果精度验证依赖NPU上
 * 的aclnn example（examples/test_aclnn_rnn_gen_mask_v2.cpp含golden比对）。
 */

#include <cstdint>
#include <cstring>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/arch35/rnn_gen_mask_v2_tiling_data.h"

using namespace std;

extern "C" __global__ __aicore__ void rnn_gen_mask_v2(GM_ADDR seqLength, GM_ADDR x, GM_ADDR seqMask, GM_ADDR workspace,
                                                      GM_ADDR tiling);
extern "C" __global__ __aicore__ void rnn_gen_mask_v2_brcb(GM_ADDR seqLength, GM_ADDR x, GM_ADDR seqMask,
                                                           GM_ADDR workspace, GM_ADDR tiling);

class RnnGenMaskV2KernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "RnnGenMaskV2KernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "RnnGenMaskV2KernelTest TearDown" << endl; }
};

static void RunKernelCase(int64_t t, int64_t b, int64_t h, uint32_t blockDim, int64_t blockFactor, int64_t tileFactor,
                          const std::vector<int32_t>& seqLength, bool useBrcb = false, bool verify = false)
{
    size_t seqLenByteSize = seqLength.size() * sizeof(int32_t);
    size_t xByteSize = static_cast<size_t>(t) * b * 8 * sizeof(float);
    size_t outByteSize = static_cast<size_t>(t) * b * h * sizeof(float);
    size_t tilingSize = sizeof(RnnGenMaskV2TilingData);

    uint8_t* seqLenBuf = (uint8_t*)AscendC::GmAlloc(seqLenByteSize);
    uint8_t* xBuf = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* outBuf = (uint8_t*)AscendC::GmAlloc(outByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    ASSERT_NE(seqLenBuf, nullptr);
    ASSERT_NE(xBuf, nullptr);
    ASSERT_NE(outBuf, nullptr);
    ASSERT_NE(tiling, nullptr);

    memcpy(seqLenBuf, seqLength.data(), seqLenByteSize);
    memset(outBuf, 0xFF, outByteSize);

    auto* tilingData = reinterpret_cast<RnnGenMaskV2TilingData*>(tiling);
    tilingData->totalRows = t * b;
    tilingData->batchSize = b;
    tilingData->hiddenSize = h;
    tilingData->blockFactor = blockFactor;
    tilingData->tileFactor = tileFactor;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (useBrcb) {
        ICPU_RUN_KF(rnn_gen_mask_v2_brcb, blockDim, seqLenBuf, xBuf, outBuf, workspace, tiling);
    } else {
        ICPU_RUN_KF(rnn_gen_mask_v2, blockDim, seqLenBuf, xBuf, outBuf, workspace, tiling);
    }

    if (verify && outByteSize > 0) {
        const float* out = reinterpret_cast<const float*>(outBuf);
        int64_t outElemNum = static_cast<int64_t>(outByteSize / sizeof(float));
        int64_t diffCnt = 0;
        for (int64_t idx = 0; idx < outElemNum; idx++) {
            int64_t timeStep = idx / (b * h);
            int64_t batch = (idx / h) % b;
            float expect = (timeStep < seqLength[batch]) ? 1.0f : 0.0f;
            if (out[idx] != expect) {
                diffCnt++;
            }
        }
        EXPECT_EQ(diffCnt, 0);
    }

    AscendC::GmFree(seqLenBuf);
    AscendC::GmFree(xBuf);
    AscendC::GmFree(outBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// DUP策略（UT_SCH_MODE默认0）：H=1024大于BRCB上限，任意B/T
TEST_F(RnnGenMaskV2KernelTest, test_dup_basic)
{
    // T=4, B=2, H=1024, seq_length=[3,1]
    RunKernelCase(4, 2, 1024, 1, 8, 2, {3, 1}, false, true);
}

TEST_F(RnnGenMaskV2KernelTest, test_dup_multi_core_multi_tile)
{
    // T=33, B=5, H=64（DUP路径），多核多tile、B非8对齐
    RunKernelCase(33, 5, 64, 4, 42, 17, {33, 20, 5, 1, 0}, false, true);
}

TEST_F(RnnGenMaskV2KernelTest, test_dup_seq_len_zero_and_full)
{
    // seq_length含0与T边界值
    RunKernelCase(8, 4, 128, 2, 16, 4, {0, 8, 1, 7}, false, true);
}

TEST_F(RnnGenMaskV2KernelTest, test_dup_empty)
{
    // 空tensor直接空跑
    RunKernelCase(0, 0, 16, 1, 0, 0, {});
}

// BRCB策略：要求B为8的倍数（tiling保证）
TEST_F(RnnGenMaskV2KernelTest, test_brcb_basic)
{
    // T=4, B=8, H=128(k=16), 单tile单repeat
    RunKernelCase(4, 8, 128, 1, 4, 1, {4, 0, 3, 1, 2, 4, 0, 1}, true, true);
}

TEST_F(RnnGenMaskV2KernelTest, test_brcb_multi_core_multi_tile)
{
    // T=33, B=16, H=64，多核多tile、多repeat
    RunKernelCase(33, 16, 64, 4, 9, 3, {33, 20, 5, 1, 0, 33, 16, 8, 2, 30, 11, 4, 1, 33, 7, 25}, true, true);
}

TEST_F(RnnGenMaskV2KernelTest, test_brcb_seq_len_zero_and_full)
{
    // H=8(k=1)最小BRCB块
    RunKernelCase(8, 8, 8, 2, 4, 2, {0, 8, 1, 7, 8, 0, 3, 5}, true, true);
}

// 复现NPU上失败的fp32 DUP用例：T=16, B=9, H=1024, 29核, blockFactor=5, tileFactor=29
TEST_F(RnnGenMaskV2KernelTest, test_dup_repro_npu_fail)
{
    std::vector<int32_t> seqLen = {16, 0, 7, 1, 15, 8, 3, 12, 5};
    RunKernelCase(16, 9, 1024, 29, 5, 29, seqLen, false, true);
}

// DUP策略：H非32B对齐时走标量兜底路径
TEST_F(RnnGenMaskV2KernelTest, test_dup_unaligned_h)
{
    // H=100, 100*4=400B，400%32!=0
    RunKernelCase(4, 3, 100, 1, 12, 4, {4, 2, 0}, false, true);
}

// DUP策略：B大于tileRows，单tile内多时间步分段
TEST_F(RnnGenMaskV2KernelTest, test_dup_large_batch_segments)
{
    // T=3, B=64, H=64, tileRows=32（每个tile跨2个时间步）
    std::vector<int32_t> bigSeqLen(64);
    for (int32_t i = 0; i < 64; i++) {
        bigSeqLen[i] = (i * 7) % 4; // 0~3
    }
    RunKernelCase(3, 64, 64, 2, 96, 32, bigSeqLen, false, true);
}
