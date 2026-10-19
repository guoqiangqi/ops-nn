/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_mlp_chunk_sum_exp.cpp
 * \brief MlpChunkSumExp kernel UT（x86 CPU 仿真）
 */
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "data_utils.h"
#include "mlp_chunk_sum_exp_tiling_def.h"
#include "tikicpulib.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_chunk_sum_exp(GM_ADDR logits, GM_ADDR global_max, GM_ADDR local_sum_exp,
                                                        GM_ADDR logits_submax, GM_ADDR exp_logits, GM_ADDR workspace,
                                                        GM_ADDR tiling);

namespace {
// 测试数据均为小整数值：logits 与对应 global_max 相等，则 submax=0、exp=1，结果可精确表示
uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t bits)
{
    uint32_t out = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

struct SumExpTestParams {
    uint32_t bs;
    uint32_t vocab;
    uint32_t chunkNum;
    bool isBf16;
};

class mlp_chunk_sum_exp_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_chunk_sum_exp_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_chunk_sum_exp_test TearDown\n" << endl; }

    static void RunTest(const SumExpTestParams& params, int tilingKey, int coreNum)
    {
        const uint32_t bs = params.bs;
        const uint32_t vocab = params.vocab;
        const uint32_t chunkNum = params.chunkNum;
        const uint32_t vocabPerChunk = vocab / chunkNum;
        const uint32_t elemBytes = params.isBf16 ? 2U : 4U;

        const size_t logitsSize = static_cast<size_t>(bs) * vocab * elemBytes;
        const size_t scalarSize = static_cast<size_t>(bs) * elemBytes;
        const size_t workspaceSize = 1024;
        const size_t tilingSize = sizeof(MlpChunkSumExpTilingData);

        uint8_t* logitsGM = (uint8_t*)AscendC::GmAlloc(logitsSize);
        uint8_t* globalMaxGM = (uint8_t*)AscendC::GmAlloc(scalarSize);
        uint8_t* localSumExpGM = (uint8_t*)AscendC::GmAlloc(scalarSize);
        uint8_t* submaxGM = (uint8_t*)AscendC::GmAlloc(logitsSize);
        uint8_t* expLogitsGM = (uint8_t*)AscendC::GmAlloc(logitsSize);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

        vector<float> logitsHost(static_cast<size_t>(bs) * vocab);
        vector<float> globalMaxHost(bs);
        for (uint32_t b = 0; b < bs; ++b) {
            const float v = static_cast<float>(b + 1);
            globalMaxHost[b] = v;
            for (uint32_t i = 0; i < vocab; ++i) {
                logitsHost[static_cast<size_t>(b) * vocab + i] = v;
            }
        }

        if (params.isBf16) {
            vector<uint16_t> tmp(static_cast<size_t>(bs) * vocab);
            for (size_t i = 0; i < tmp.size(); ++i) {
                tmp[i] = FloatToBf16Bits(logitsHost[i]);
            }
            memcpy(logitsGM, tmp.data(), logitsSize);
            vector<uint16_t> sm(bs);
            for (uint32_t b = 0; b < bs; ++b) {
                sm[b] = FloatToBf16Bits(globalMaxHost[b]);
            }
            memcpy(globalMaxGM, sm.data(), scalarSize);
        } else {
            memcpy(logitsGM, logitsHost.data(), logitsSize);
            memcpy(globalMaxGM, globalMaxHost.data(), scalarSize);
        }

        MlpChunkSumExpTilingData* tilingData = reinterpret_cast<MlpChunkSumExpTilingData*>(tiling);
        tilingData->batchSeqLen = bs;
        tilingData->chunkNum = chunkNum;
        tilingData->vocabSplitNum = vocabPerChunk;
        tilingData->redCountPerLoop = vocabPerChunk;
        tilingData->redCountTailLoop = vocabPerChunk;
        tilingData->redTmpSize = 256;
        tilingData->innerLoop = 1;
        tilingData->outerLoop = chunkNum;
        tilingData->vocabSize = vocab;

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_chunk_sum_exp, coreNum, logitsGM, globalMaxGM, localSumExpGM, submaxGM, expLogitsGM, workspace,
                    tiling);

        // golden: submax=0, exp=1, local_sum_exp=vocab
        vector<float> submaxResult(static_cast<size_t>(bs) * vocab);
        vector<float> expResult(static_cast<size_t>(bs) * vocab);
        vector<float> localSumResult(bs);
        if (params.isBf16) {
            vector<uint16_t> buf(static_cast<size_t>(bs) * vocab);
            memcpy(buf.data(), submaxGM, logitsSize);
            for (size_t i = 0; i < buf.size(); ++i) {
                submaxResult[i] = Bf16BitsToFloat(buf[i]);
            }
            memcpy(buf.data(), expLogitsGM, logitsSize);
            for (size_t i = 0; i < buf.size(); ++i) {
                expResult[i] = Bf16BitsToFloat(buf[i]);
            }
            vector<uint16_t> sbuf(bs);
            memcpy(sbuf.data(), localSumExpGM, scalarSize);
            for (uint32_t b = 0; b < bs; ++b) {
                localSumResult[b] = Bf16BitsToFloat(sbuf[b]);
            }
        } else {
            memcpy(submaxResult.data(), submaxGM, logitsSize);
            memcpy(expResult.data(), expLogitsGM, logitsSize);
            memcpy(localSumResult.data(), localSumExpGM, scalarSize);
        }

        for (size_t i = 0; i < submaxResult.size(); ++i) {
            EXPECT_NEAR(submaxResult[i], 0.0f, 1e-3f) << "submax idx " << i;
            EXPECT_NEAR(expResult[i], 1.0f, 1e-3f) << "exp idx " << i;
        }
        for (uint32_t b = 0; b < bs; ++b) {
            EXPECT_NEAR(localSumResult[b], static_cast<float>(vocab), 1e-2f) << "local_sum_exp bs " << b;
        }

        AscendC::GmFree(workspace);
        AscendC::GmFree(expLogitsGM);
        AscendC::GmFree(submaxGM);
        AscendC::GmFree(localSumExpGM);
        AscendC::GmFree(globalMaxGM);
        AscendC::GmFree(logitsGM);
        AscendC::GmFree(tiling);
    }
};
} // namespace

TEST_F(mlp_chunk_sum_exp_test, mlp_chunk_sum_exp_kernel_test_bf16)
{
    SumExpTestParams params = {.bs = 4, .vocab = 8, .chunkNum = 2, .isBf16 = true};
    RunTest(params, 0, 4);
}

TEST_F(mlp_chunk_sum_exp_test, mlp_chunk_sum_exp_kernel_test_fp32)
{
    SumExpTestParams params = {.bs = 4, .vocab = 16, .chunkNum = 2, .isBf16 = false};
    RunTest(params, 1, 4);
}

TEST_F(mlp_chunk_sum_exp_test, mlp_chunk_sum_exp_kernel_test_bf16_single_core)
{
    SumExpTestParams params = {.bs = 2, .vocab = 8, .chunkNum = 2, .isBf16 = true};
    RunTest(params, 0, 1);
}
