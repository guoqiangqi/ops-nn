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
 * \file test_max_pool_v3_grad.cpp
 * \brief kernel UT for max_pool_v3_grad on ascend950 (tikicpulib CPU 仿真)
 *
 * 覆盖场景:
 *   - NCHW/NHWC 基本功能（int32/int64 indices 模板），与 CPU 参考实现逐位比对
 *   - 多 block 分核（验证 ComputePos 的 blockIdx/blockNum 分片）
 *   - 空张量（N/C/H/W 为 0）：必须在所有除法之前安全返回，不进入除数为 0 的快除
 *   - orig_input 非空而池化输出为空：out_grad 回写全 0
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "../../../op_kernel/arch35/max_pool_v3_grad.cpp"
#endif
#include "gtest/gtest.h"

using namespace MaxPoolGradWithArgmaxNHWCNameSpace;
using namespace PoolGradNameSpace;

namespace {

constexpr uint64_t KEY_NCHW_INT32 = 258UL;
constexpr uint64_t KEY_NHWC_INT32 = 274UL;
constexpr uint64_t KEY_NCHW_INT64 = 2UL;
constexpr uint64_t KEY_NHWC_INT64 = 18UL;
constexpr size_t WORKSPACE_SIZE = 16UL * 1024UL * 1024UL;

struct CaseParams {
    int64_t n = 1;
    int64_t c = 1;
    int64_t h = 4;
    int64_t w = 4;
    int64_t ho = 2;
    int64_t wo = 2;
    int64_t kh = 2;
    int64_t kw = 2;
    int64_t sh = 2;
    int64_t sw = 2;
    int64_t padH = 0;
    int64_t padW = 0;
    bool nhwc = false;
    bool int64Indices = false;
    uint32_t blockDim = 1;
    bool runInProcess = false;
};

// 与公共 SIMT kernel 语义一致的 CPU 参考实现：
// ComputePos 按 first-wins 选 argmax（NaN 不参与比较），ComputeBack 按窗口行优先顺序累加梯度
void ComputeReference(const CaseParams& p, const std::vector<float>& input, const std::vector<float>& grad,
                      std::vector<float>& out)
{
    const int64_t totalOut = p.n * p.c * p.ho * p.wo;
    const int64_t totalIn = p.n * p.c * p.h * p.w;
    auto inputIdx = [&](int64_t nIdx, int64_t cIdx, int64_t hIdx, int64_t wIdx) {
        return p.nhwc ? ((nIdx * p.h + hIdx) * p.w + wIdx) * p.c + cIdx :
                        ((nIdx * p.c + cIdx) * p.h + hIdx) * p.w + wIdx;
    };
    auto outputIdx = [&](int64_t nIdx, int64_t cIdx, int64_t hIdx, int64_t wIdx) {
        return p.nhwc ? ((nIdx * p.ho + hIdx) * p.wo + wIdx) * p.c + cIdx :
                        ((nIdx * p.c + cIdx) * p.ho + hIdx) * p.wo + wIdx;
    };

    std::vector<int64_t> argmax(static_cast<size_t>(totalOut), -1);
    for (int64_t nIdx = 0; nIdx < p.n; ++nIdx) {
        for (int64_t cIdx = 0; cIdx < p.c; ++cIdx) {
            for (int64_t oh = 0; oh < p.ho; ++oh) {
                for (int64_t ow = 0; ow < p.wo; ++ow) {
                    const int64_t hStartRaw = oh * p.sh - p.padH;
                    const int64_t wStartRaw = ow * p.sw - p.padW;
                    const int64_t hStart = std::max(hStartRaw, int64_t{0});
                    const int64_t wStart = std::max(wStartRaw, int64_t{0});
                    const int64_t hEnd = std::min(hStartRaw + p.kh, p.h);
                    const int64_t wEnd = std::min(wStartRaw + p.kw, p.w);
                    int64_t best = -1;
                    float bestVal = 0.0f;
                    for (int64_t i = hStart; i < hEnd; ++i) {
                        for (int64_t j = wStart; j < wEnd; ++j) {
                            const float val = input[static_cast<size_t>(inputIdx(nIdx, cIdx, i, j))];
                            if (!std::isnan(val) && (best < 0 || val > bestVal)) {
                                best = i * p.w + j;
                                bestVal = val;
                            }
                        }
                    }
                    argmax[static_cast<size_t>(outputIdx(nIdx, cIdx, oh, ow))] = best;
                }
            }
        }
    }

    out.assign(static_cast<size_t>(totalIn), 0.0f);
    for (int64_t nIdx = 0; nIdx < p.n; ++nIdx) {
        for (int64_t cIdx = 0; cIdx < p.c; ++cIdx) {
            for (int64_t i = 0; i < p.h; ++i) {
                for (int64_t j = 0; j < p.w; ++j) {
                    const int64_t phStart = (i + p.padH < p.kh) ? 0 : (i + p.padH - p.kh) / p.sh + 1;
                    const int64_t phEnd = std::min((i + p.padH) / p.sh + 1, p.ho);
                    const int64_t pwStart = (j + p.padW < p.kw) ? 0 : (j + p.padW - p.kw) / p.sw + 1;
                    const int64_t pwEnd = std::min((j + p.padW) / p.sw + 1, p.wo);
                    const int64_t inIdx = i * p.w + j;
                    float gradient = 0.0f;
                    for (int64_t ph = phStart; ph < phEnd; ++ph) {
                        for (int64_t pw = pwStart; pw < pwEnd; ++pw) {
                            const int64_t oIdx = outputIdx(nIdx, cIdx, ph, pw);
                            if (argmax[static_cast<size_t>(oIdx)] == inIdx) {
                                gradient += grad[static_cast<size_t>(oIdx)];
                            }
                        }
                    }
                    out[static_cast<size_t>(inputIdx(nIdx, cIdx, i, j))] = gradient;
                }
            }
        }
    }
}

template <uint64_t FORMAT, uint64_t INDICES_DTYPE>
void RunKernel(const CaseParams& p, uint8_t* origInput, uint8_t* origOutput, uint8_t* grad, uint8_t* outGrad,
               uint8_t* workspace, uint8_t* tiling, uint64_t tilingKey)
{
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kernelFunc = static_cast<void (*)(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR)>(
        max_pool_v3_grad<TPL_SIMT_KERNEL, FORMAT, INDICES_DTYPE, TPL_NO_CHECK_RANGE>);
    ICPU_RUN_KF(kernelFunc, p.blockDim, origInput, origOutput, grad, outGrad, workspace, tiling);
}

// 空张量用例在测试进程内直接调用 kernel 入口：
// fork 型 CPU 仿真中子进程崩溃不会传导为 gtest 失败，进程内调用可让除零崩溃直接暴露为用例失败
template <uint64_t FORMAT, uint64_t INDICES_DTYPE>
void RunKernelInProcess(uint8_t* origInput, uint8_t* origOutput, uint8_t* grad, uint8_t* outGrad, uint8_t* workspace,
                        uint8_t* tiling)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    max_pool_v3_grad<TPL_SIMT_KERNEL, FORMAT, INDICES_DTYPE, TPL_NO_CHECK_RANGE>(origInput, origOutput, grad, outGrad,
                                                                                 workspace, tiling);
}

void RunCase(const CaseParams& p)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    const int64_t totalIn = p.n * p.c * p.h * p.w;
    const int64_t totalOut = p.n * p.c * p.ho * p.wo;
    const size_t indicesSize = p.int64Indices ? sizeof(int64_t) : sizeof(int32_t);

    const size_t inBytes = static_cast<size_t>(std::max<int64_t>(totalIn * static_cast<int64_t>(sizeof(float)), 32));
    const size_t outBytes = static_cast<size_t>(std::max<int64_t>(totalIn * static_cast<int64_t>(sizeof(float)), 32));
    const size_t gradBytes = static_cast<size_t>(std::max<int64_t>(totalOut * static_cast<int64_t>(sizeof(float)), 32));

    uint8_t* origInput = static_cast<uint8_t*>(AscendC::GmAlloc(inBytes));
    uint8_t* origOutput = static_cast<uint8_t*>(AscendC::GmAlloc(gradBytes));
    uint8_t* grad = static_cast<uint8_t*>(AscendC::GmAlloc(gradBytes));
    uint8_t* outGrad = static_cast<uint8_t*>(AscendC::GmAlloc(outBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_SIZE));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(MaxPoolGradWithArgmaxSimtTilingCommonData)));
    ASSERT_NE(origInput, nullptr);
    ASSERT_NE(origOutput, nullptr);
    ASSERT_NE(grad, nullptr);
    ASSERT_NE(outGrad, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    std::memset(origInput, 0, inBytes);
    std::memset(origOutput, 0, gradBytes);
    std::memset(grad, 0, gradBytes);
    std::memset(outGrad, 0xFF, outBytes);
    std::memset(workspace, 0, WORKSPACE_SIZE);

    std::vector<float> inputData(static_cast<size_t>(totalIn));
    std::vector<float> gradData(static_cast<size_t>(totalOut));
    uint32_t seed = 20260902u;
    auto nextValue = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>((seed >> 8) & 0xFFu) / 64.0f - 2.0f;
    };
    for (auto& value : inputData) {
        value = nextValue();
    }
    for (auto& value : gradData) {
        value = nextValue();
    }
    if (totalIn > 0) {
        std::memcpy(origInput, inputData.data(), static_cast<size_t>(totalIn) * sizeof(float));
    }
    if (totalOut > 0) {
        std::memcpy(origOutput, inputData.data(),
                    std::min(static_cast<size_t>(totalIn), static_cast<size_t>(totalOut)) * sizeof(float));
        std::memcpy(grad, gradData.data(), static_cast<size_t>(totalOut) * sizeof(float));
    }

    MaxPoolGradWithArgmaxSimtTilingCommonData tilingData{};
    tilingData.nDim = p.n;
    tilingData.cDim = p.c;
    tilingData.hInDim = p.h;
    tilingData.wInDim = p.w;
    tilingData.hOutDim = p.ho;
    tilingData.wOutDim = p.wo;
    tilingData.kSizeH = p.kh;
    tilingData.kSizeW = p.kw;
    tilingData.stridesH = p.sh;
    tilingData.stridesW = p.sw;
    tilingData.padH = p.padH;
    tilingData.padW = p.padW;
    tilingData.dilationH = 1;
    tilingData.dilationW = 1;
    tilingData.ceilMode = 0;
    std::memcpy(tiling, &tilingData, sizeof(tilingData));

    const uint64_t tilingKey = p.nhwc ? (p.int64Indices ? KEY_NHWC_INT64 : KEY_NHWC_INT32) :
                                        (p.int64Indices ? KEY_NCHW_INT64 : KEY_NCHW_INT32);
    if (p.runInProcess) {
        if (p.nhwc) {
            if (p.int64Indices) {
                RunKernelInProcess<TPL_NHWC_FORMAT, TPL_INT64>(origInput, origOutput, grad, outGrad, workspace, tiling);
            } else {
                RunKernelInProcess<TPL_NHWC_FORMAT, TPL_INT32>(origInput, origOutput, grad, outGrad, workspace, tiling);
            }
        } else {
            if (p.int64Indices) {
                RunKernelInProcess<TPL_NCHW_FORMAT, TPL_INT64>(origInput, origOutput, grad, outGrad, workspace, tiling);
            } else {
                RunKernelInProcess<TPL_NCHW_FORMAT, TPL_INT32>(origInput, origOutput, grad, outGrad, workspace, tiling);
            }
        }
    } else if (p.nhwc) {
        if (p.int64Indices) {
            RunKernel<TPL_NHWC_FORMAT, TPL_INT64>(p, origInput, origOutput, grad, outGrad, workspace, tiling,
                                                  tilingKey);
        } else {
            RunKernel<TPL_NHWC_FORMAT, TPL_INT32>(p, origInput, origOutput, grad, outGrad, workspace, tiling,
                                                  tilingKey);
        }
    } else {
        if (p.int64Indices) {
            RunKernel<TPL_NCHW_FORMAT, TPL_INT64>(p, origInput, origOutput, grad, outGrad, workspace, tiling,
                                                  tilingKey);
        } else {
            RunKernel<TPL_NCHW_FORMAT, TPL_INT32>(p, origInput, origOutput, grad, outGrad, workspace, tiling,
                                                  tilingKey);
        }
    }

    std::vector<float> expect;
    ComputeReference(p, inputData, gradData, expect);
    ASSERT_EQ(expect.size(), static_cast<size_t>(totalIn));
    if (totalIn > 0) {
        EXPECT_EQ(std::memcmp(outGrad, expect.data(), static_cast<size_t>(totalIn) * sizeof(float)), 0);
    }

    AscendC::GmFree(origInput);
    AscendC::GmFree(origOutput);
    AscendC::GmFree(grad);
    AscendC::GmFree(outGrad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

class MaxPoolV3GradKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolV3GradKernelTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPoolV3GradKernelTest TearDown" << std::endl; }
};

// NCHW 基本功能，int32 indices
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_nchw_basic_int32)
{
    CaseParams p;
    RunCase(p);
}

// NCHW 多 block 分核，int32 indices
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_nchw_multiblock_int32)
{
    CaseParams p;
    p.n = 2;
    p.c = 3;
    p.h = 8;
    p.w = 8;
    p.ho = 4;
    p.wo = 4;
    p.kh = 3;
    p.kw = 3;
    p.sh = 2;
    p.sw = 2;
    p.padH = 1;
    p.padW = 1;
    p.blockDim = 4;
    RunCase(p);
}

// NHWC 基本功能（多 block），int32 indices
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_nhwc_basic_int32)
{
    CaseParams p;
    p.n = 2;
    p.c = 3;
    p.h = 4;
    p.w = 5;
    p.ho = 2;
    p.wo = 3;
    p.kh = 2;
    p.kw = 2;
    p.sh = 2;
    p.sw = 2;
    p.nhwc = true;
    p.blockDim = 2;
    RunCase(p);
}

// NCHW int64 indices 模板
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_nchw_basic_int64)
{
    CaseParams p;
    p.int64Indices = true;
    RunCase(p);
}

// NHWC int64 indices 模板
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_nhwc_basic_int64)
{
    CaseParams p;
    p.n = 2;
    p.c = 3;
    p.h = 4;
    p.w = 5;
    p.ho = 2;
    p.wo = 3;
    p.kh = 2;
    p.kw = 2;
    p.sh = 2;
    p.sw = 2;
    p.nhwc = true;
    p.int64Indices = true;
    RunCase(p);
}

// 空张量 N=0：安全返回，不进入除数为 0 的快除
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_empty_n)
{
    CaseParams p;
    p.runInProcess = true;
    p.n = 0;
    p.c = 1;
    p.h = 4;
    p.w = 4;
    p.ho = 2;
    p.wo = 2;
    RunCase(p);
}

// 空张量 C=0（NHWC 下 ComputePos/ComputeBack 均以 cDim 为除数）
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_empty_c)
{
    CaseParams p;
    p.runInProcess = true;
    p.n = 1;
    p.c = 0;
    p.h = 4;
    p.w = 4;
    p.ho = 2;
    p.wo = 2;
    p.nhwc = true;
    RunCase(p);
}

// 空张量 C=0（NCHW）
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_empty_c_nchw)
{
    CaseParams p;
    p.runInProcess = true;
    p.n = 1;
    p.c = 0;
    p.h = 4;
    p.w = 4;
    p.ho = 2;
    p.wo = 2;
    RunCase(p);
}

// 空张量 H=0（hInDim/hOutDim 为除数）
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_empty_h)
{
    CaseParams p;
    p.runInProcess = true;
    p.n = 1;
    p.c = 1;
    p.h = 0;
    p.w = 4;
    p.ho = 0;
    p.wo = 4;
    RunCase(p);
}

// 空张量 W=0（wInDim/wOutDim 为除数）
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_empty_w)
{
    CaseParams p;
    p.runInProcess = true;
    p.n = 1;
    p.c = 1;
    p.h = 4;
    p.w = 0;
    p.ho = 2;
    p.wo = 0;
    RunCase(p);
}

// orig_input 非空而池化输出为空（ho=0）：无梯度回传，out_grad 回写全 0
TEST_F(MaxPoolV3GradKernelTest, max_pool_v3_grad_empty_output_zero_grad)
{
    CaseParams p;
    p.n = 1;
    p.c = 1;
    p.h = 1;
    p.w = 4;
    p.ho = 0;
    p.wo = 3;
    p.kh = 3;
    p.kw = 2;
    p.sh = 1;
    p.sw = 1;
    RunCase(p);
}

} // namespace
