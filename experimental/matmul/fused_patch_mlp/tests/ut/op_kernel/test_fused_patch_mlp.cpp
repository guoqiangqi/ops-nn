/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "fused_patch_mlp_tiling_def.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include <cstring>

using namespace std;

extern "C" __global__ __aicore__ void fused_patch_mlp(GM_ADDR x, GM_ADDR weights, GM_ADDR biases, GM_ADDR y,
                                                      GM_ADDR workspace, GM_ADDR tiling);

// 与 op_host/op_kernel 保持一致：预留给 Matmul 的系统 workspace
static constexpr uint64_t SYS_WORKSPACE = 16UL * 1024 * 1024;

// 手动填充单核 matmul 的 TCubeTiling：C[M, N] = A[M, K] @ B[K, N] + bias（elemSize=输入元素字节数）。
// op_kernel UT 不链接 host 侧 matmul tiling API，故直接构造合法的单核单基块 tiling，
// 做法与 rnn/dynamic_rnn、rnn/single_layer_lstm_grad 的 op_kernel UT 一致。
static void FillCubeTiling(TCubeTiling& t, uint32_t M, uint32_t N, uint32_t K, uint32_t elemSize)
{
    constexpr uint32_t BLOCK = 16; // 分形基本块（fp16/bf16 C0=16；fp32 对齐到 16 亦为其 8 的整数倍）
    auto alignUp = [](uint32_t v, uint32_t a) { return (v + a - 1) / a * a; };

    memset(&t, 0, sizeof(TCubeTiling));
    t.usedCoreNum = 1;
    t.M = M;
    t.N = N;
    t.Ka = K;
    t.Kb = K;
    t.singleCoreM = M;
    t.singleCoreN = N;
    t.singleCoreK = K;
    t.baseM = alignUp(M, BLOCK);
    t.baseN = alignUp(N, BLOCK);
    t.baseK = alignUp(K, BLOCK);
    t.depthA1 = 1;
    t.depthB1 = 1;
    t.stepM = 1;
    t.stepN = 1;
    t.stepKa = 1;
    t.stepKb = 1;
    t.isBias = 1;
    t.transLength = 0;
    t.iterateOrder = 0;
    t.shareMode = 0;
    t.shareL1Size = 6144 * (elemSize / 2); // L1 存 A/B 分块，按元素字节数缩放（fp16/bf16=6144, fp32=12288）
    t.shareL0CSize = 2048;                 // L0C 累加器恒为 fp32，不随输入 dtype 变化
    t.shareUbSize = 0;
    t.batchM = 1;
    t.batchN = 1;
    t.singleBatchM = 1;
    t.singleBatchN = 1;
    t.dbL0A = 2;
    t.dbL0B = 2;
    t.dbL0C = 1;
    t.BatchNum = 0;
}

// 生成两套 TCubeTiling（首层 K=patch，后续层 K=hidden）
static void GenerateTiling(uint32_t M, uint32_t hidden, uint32_t patch, uint32_t numLayers, uint32_t elemSize,
                           FusedPatchMlpTilingData& t)
{
    t.totalN = M;
    t.inFeatures = patch;
    t.hiddenSize = hidden;
    t.numLayers = numLayers;

    FillCubeTiling(t.mm0Tiling, M, hidden, patch, elemSize);
    FillCubeTiling(t.mmHTiling, M, hidden, numLayers >= 2 ? hidden : patch, elemSize);
}

class fused_patch_mlp_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "fused_patch_mlp SetUp\n" << endl; }

    static void TearDownTestCase()
    {
        cout << "fused_patch_mlp TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./fused_patch_mlp_data");
    }
};

// 单个 dtype 用例：dtype=gen_data/compare 的类型串，tilingKey=1/2/3，elemSize=元素字节数(fp16/bf16=2, fp32=4)。
// 每次 RunGenData 会先 rm -rf *.bin，故三种 dtype 的 bin 不会互相干扰。
static void RunOneCase(const std::string& dtype, uint64_t tilingKey, uint32_t elemSize)
{
    const std::string dir = "./fused_patch_mlp_data";
    kernel_ut::SetupTestEnvironment("experimental/matmul/fused_patch_mlp/tests/ut/op_kernel/fused_patch_mlp_data",
                                    "fused_patch_mlp_data");
    // 3D 输入 (2, 4, 16) 展平为 M=8，patch_size=16，hidden=64，num_layers=3
    // patch/hidden 取 Cube 对齐尺寸：hidden>=32 使 bias C1->C2 拷贝>=64B，patch>=16 满足 K 的 fractal(C0=16)
    kernel_ut::RunGenData(dir, {"'(2, 4, 16)'", "'64'", "'3'", "'" + dtype + "'"});

    const uint32_t M = 8, patch = 16, hidden = 64, numLayers = 3;
    size_t totalW = static_cast<size_t>(patch) * hidden + static_cast<size_t>(numLayers - 1) * hidden * hidden;
    // bf16 的 bias 为 fp32（4B，bf16 matmul 的 bias 表为 fp32），其余与输入同字节数
    uint32_t biasElemSize = (dtype == "bfloat16") ? 4u : elemSize;

    size_t xFileSize = static_cast<size_t>(M) * patch * elemSize;
    size_t wFileSize = totalW * elemSize;
    size_t bFileSize = static_cast<size_t>(numLayers) * hidden * biasElemSize;
    size_t yFileSize = static_cast<size_t>(M) * hidden * elemSize;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xFileSize);
    uint8_t* weights = (uint8_t*)AscendC::GmAlloc(wFileSize);
    uint8_t* biases = (uint8_t*)AscendC::GmAlloc(bFileSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yFileSize);

    uint32_t blockDim = 1;
    // workspace = 系统区(Matmul) + 2 块中间缓冲 [M*hidden]（按元素字节数）
    size_t workspaceFileSize = SYS_WORKSPACE + 2UL * M * hidden * elemSize;
    size_t tilingDataSize = sizeof(FusedPatchMlpTilingData);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    ReadFile(dir + "/" + dtype + "_x_fused_patch_mlp.bin", xFileSize, x, xFileSize);
    ReadFile(dir + "/" + dtype + "_weights_fused_patch_mlp.bin", wFileSize, weights, wFileSize);
    ReadFile(dir + "/" + dtype + "_biases_fused_patch_mlp.bin", bFileSize, biases, bFileSize);

    FusedPatchMlpTilingData* tilingData = reinterpret_cast<FusedPatchMlpTilingData*>(tiling);
    GenerateTiling(M, hidden, patch, numLayers, elemSize, *tilingData);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(fused_patch_mlp, blockDim, x, weights, biases, y, workspace, (uint8_t*)tilingData);
    WriteFile(dir + "/" + dtype + "_output_fused_patch_mlp.bin", y, yFileSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)weights);
    AscendC::GmFree((void*)biases);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    kernel_ut::RunCompareData(dir, {"'" + dtype + "'"});
}

TEST_F(fused_patch_mlp_test, test_fused_patch_mlp_float16) { RunOneCase("float16", 1, 2); }

TEST_F(fused_patch_mlp_test, test_fused_patch_mlp_bfloat16) { RunOneCase("bfloat16", 2, 2); }

TEST_F(fused_patch_mlp_test, test_fused_patch_mlp_float32) { RunOneCase("float32", 3, 4); }
