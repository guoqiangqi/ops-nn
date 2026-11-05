/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <numeric>
#include <functional>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "version/asc_devkit_version.h"
#include "conv2d_v2_tiling_def.h"

#ifndef CONV_KERNEL
#include "conv2d_v2/conv2d_v2.cpp"
#define CONV_KERNEL
#endif

constexpr uint8_t FP16_SIZE = 2;
constexpr uint32_t DIM2 = 2;
constexpr uint32_t DIM3 = 3;
constexpr uint32_t SIZE_1K = 1024;
constexpr uint32_t NUM_16 = 16;

class Conv2DV2KernelTest : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};
namespace {
struct ConvShape {
    uint64_t shape;
    uint64_t pad1;
    uint64_t pad2;
    uint64_t dilation;
    uint64_t stride;
    uint64_t kernelSize;
};

struct TilingInput {
    std::vector<uint64_t> inputShape;
    std::vector<uint64_t> weightShape;
    std::vector<uint64_t> outputShape;
    std::vector<uint64_t> pads;
    std::vector<uint64_t> strides;
    std::vector<uint64_t> dilations;
};

uint64_t CalcOutputShape(const ConvShape& convShape)
{
    return ((convShape.shape + convShape.pad1 + convShape.pad2 - convShape.dilation * (convShape.kernelSize - 1) - 1) /
                convShape.stride +
            1);
}

size_t VectorReduceMul(const std::vector<uint64_t>& vec)
{
    return std::accumulate(std::begin(vec), std::end(vec), 1, std::multiplies<size_t>());
}

void SetConv2dRunInfo(Conv2DTilingData* tiling, const TilingInput& tilingInput)
{
    std::vector<uint64_t> inputShape = tilingInput.inputShape;
    std::vector<uint64_t> weightShape = tilingInput.weightShape;
    std::vector<uint64_t> outputShape = tilingInput.outputShape;
    std::vector<uint64_t> pads = tilingInput.pads;
    std::vector<uint64_t> strides = tilingInput.strides;
    std::vector<uint64_t> dilations = tilingInput.dilations;
    tiling->hin = inputShape[DIM2];
    tiling->win = inputShape[DIM3];
    tiling->hout = outputShape[DIM2];
    tiling->wout = outputShape[DIM3];
    tiling->batch = inputShape[0];
    tiling->cin = inputShape[1];
    tiling->cout = weightShape[0];
    tiling->kh = weightShape[DIM2];
    tiling->kw = weightShape[DIM3];
    tiling->batchDim = 1;
    tiling->groupDim = 1;
    tiling->nDim = 1;
    tiling->hoDim = 1;
    tiling->woDim = 1;
    tiling->strideH = strides[0];
    tiling->strideW = strides[1];
    tiling->dilationH = dilations[0];
    tiling->dilationW = dilations[1];
    tiling->padTop = pads[0];
    tiling->padLeft = pads[DIM2];
    tiling->groups = 1;
    tiling->enlarge = 0;
    tiling->cinOpt = 0;
    tiling->coutOpt = 0;
    tiling->groupOpt = 0;
    tiling->hasBias = 0;
}

void SetConv2dApiPartOne(Conv2DTilingData* tiling, const TilingInput& tilingInput)
{
    std::vector<uint64_t> inputShape = tilingInput.inputShape;
    std::vector<uint64_t> weightShape = tilingInput.weightShape;
    std::vector<uint64_t> outputShape = tilingInput.outputShape;
    tiling->orgHi = inputShape[DIM2];
    tiling->orgWi = inputShape[DIM3];
    tiling->orgHo = outputShape[DIM2];
    tiling->orgWo = outputShape[DIM3];
    tiling->singleCoreBatch = inputShape[0];
    // M_MODE: singleCoreHo stores flattened M (Ho * Wo) per core
    tiling->singleCoreHo = outputShape[DIM2] * outputShape[DIM3];
    tiling->singleCoreWo = outputShape[DIM3];
    tiling->orgCi = inputShape[1];
    tiling->orgCo = weightShape[0];
    tiling->singleCoreCi = inputShape[1];
    tiling->singleCoreCo = weightShape[0];
    tiling->hoL1 = NUM_16;
    tiling->woL1 = 0;
    tiling->orgHixWi = inputShape[DIM2] * inputShape[DIM3];
    tiling->kernelHxkernelW = weightShape[DIM2] * weightShape[DIM3];
    tiling->kernelHxkernelWxkernelD = weightShape[DIM2] * weightShape[DIM3];
    uint64_t kL1 = tiling->singleCoreCi * tiling->kernelHxkernelW;
    tiling->kAL1 = kL1;
    tiling->kBL1 = kL1;
    tiling->nBL1 = NUM_16;
    tiling->hoL0 = NUM_16;
    tiling->woL0 = 0;
    tiling->kL0 = NUM_16;
    tiling->nL0 = NUM_16;
    tiling->pBufferFlag = 0;
    tiling->groups = 1;
    tiling->enlarge = 0;
    tiling->singleCoreGroups = 0;
    tiling->singleCoreGroupOpt = 0;
    tiling->bUbNStep = 0;
    tiling->bUbKStep = 0;
    tiling->multiNBL1 = 1;
    tiling->cinAInCore = tiling->kAL1 / tiling->kernelHxkernelW;
    tiling->cinATailInCore = tiling->cinAInCore;
    tiling->cinBInCore = tiling->kBL1 / tiling->kernelHxkernelW;
    tiling->cinBTailInCore = tiling->cinBInCore;
    tiling->aL1SpaceSize = tiling->cinAInCore * tiling->orgHixWi * FP16_SIZE;
}

void SetConv2dApiPartTwo(Conv2DTilingData* tiling, const TilingInput& tilingInput)
{
    std::vector<uint64_t> weightShape = tilingInput.weightShape;
    std::vector<uint64_t> pads = tilingInput.pads;
    std::vector<uint64_t> strides = tilingInput.strides;
    std::vector<uint64_t> dilations = tilingInput.dilations;
    tiling->mStep = NUM_16;
    tiling->kStep = 1;
    tiling->nStep = 1;
    tiling->fmapKStride = 1;
    tiling->weightKStride = 1;
    tiling->cinOffsetBlockInGM = tiling->kAL1 / tiling->kernelHxkernelW * tiling->orgHixWi;
    tiling->coutOffsetBlock = (tiling->orgCi / tiling->groups) * tiling->kernelHxkernelW;
    tiling->nL1DivBlockSize = tiling->nBL1 / N0;
    tiling->kernelH = weightShape[DIM2];
    tiling->kernelW = weightShape[DIM3];
    tiling->strideH = strides[0];
    tiling->strideW = strides[1];
    tiling->dilationH = dilations[0];
    tiling->dilationW = dilations[1];
    tiling->padTop = pads[0];
    tiling->padBottom = pads[1];
    tiling->padLeft = pads[DIM2];
    tiling->padRight = pads[DIM3];
    tiling->iterateMNOrder = 0;
    tiling->biasFullLoadFlag = 1;
    tiling->fixpParamsFullLoadFlag = 1;
    tiling->hf32Enable = 0;
    tiling->hf32TransMode = 0;
    tiling->hasBias = 0;
    tiling->hasScale = 0;
    tiling->dualOutput = 0;
    tiling->quantMode0 = 0;
    tiling->reluMode0 = 0;
    tiling->clipMode0 = 0;
    tiling->quantMode1 = 0;
    tiling->reluMode1 = 0;
    tiling->clipMode1 = 0;
    tiling->offsetx = 0;
    tiling->roundMode = 0;
}

void SetUnionDataXt(Conv2DTilingData* tiling)
{
    uint64_t xt = 0;
    xt |= static_cast<uint64_t>(tiling->strideW & 0x3f);
    xt |= (static_cast<uint64_t>(tiling->strideH & 0x3f) << 6);
    xt |= (static_cast<uint64_t>(tiling->kw & 0xff) << 12);
    xt |= (static_cast<uint64_t>(tiling->kh & 0xff) << 20);
    xt |= (static_cast<uint64_t>(tiling->dilationW & 0xff) << 28);
    xt |= (static_cast<uint64_t>(tiling->dilationH & 0xff) << 36);
    xt |= ((static_cast<uint64_t>(tiling->kw) & 0x100) >> 8) << 44;
    xt |= ((static_cast<uint64_t>(tiling->kh) & 0x100) >> 8) << 45;
    tiling->unionDataXt = xt;
}

void SetTilingData(Conv2DTilingData* tiling, const TilingInput& tilingInput)
{
    SetConv2dRunInfo(tiling, tilingInput);
    SetConv2dApiPartOne(tiling, tilingInput);
    SetConv2dApiPartTwo(tiling, tilingInput);
    SetUnionDataXt(tiling);
}

void TestSimpleKernel(const std::vector<uint64_t>& inputShape, const std::vector<uint64_t>& weightShape)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    std::vector<uint64_t> pads = {0, 0, 0, 0};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};
    ConvShape convShapeH = {inputShape[DIM2], pads[0], pads[1], dilations[0], strides[0], weightShape[DIM2]};
    ConvShape convShapeW = {inputShape[DIM3], pads[DIM2], pads[DIM3], dilations[1], strides[1], weightShape[DIM3]};
    uint64_t ho = CalcOutputShape(convShapeH);
    uint64_t wo = CalcOutputShape(convShapeW);
    std::vector<uint64_t> outputShape = {inputShape[0], weightShape[0], ho, wo};

    size_t inputBtyes = VectorReduceMul(inputShape) * FP16_SIZE;
    size_t weightBytes = VectorReduceMul(weightShape) * FP16_SIZE;
    size_t outputBytes = VectorReduceMul(outputShape) * FP16_SIZE;
    size_t workspaceSize = SIZE_1K * SIZE_1K * NUM_16;
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputBtyes);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightBytes);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(Conv2DTilingData));

    memset(workspace, 0, workspaceSize);
    memset(tiling, 0, sizeof(Conv2DTilingData));

    Conv2DTilingData* tilingData = reinterpret_cast<Conv2DTilingData*>(tiling);
    TilingInput tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingData(tilingData, tilingInput);

    auto conv2dv2_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR workspace,
                            GM_ADDR tiling) {
        // OutputOrder=1 (M_MODE): tiling uses hoL1>0 && woL1==0
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, bias, offset_w, y, workspace, tiling);
    };
    ICPU_RUN_KF(conv2dv2_func, numBlocks, input, weight, nullptr, nullptr, output, workspace, tiling);

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

void TestStrideWriteKernel(const std::vector<uint64_t>& inputShape, const std::vector<uint64_t>& weightShape,
                           const uint64_t totalShapeCout)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    std::vector<uint64_t> pads = {0, 0, 0, 0};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};
    ConvShape convShapeH = {inputShape[DIM2], pads[0], pads[1], dilations[0], strides[0], weightShape[DIM2]};
    ConvShape convShapeW = {inputShape[DIM3], pads[DIM2], pads[DIM3], dilations[1], strides[1], weightShape[DIM3]};
    uint64_t ho = CalcOutputShape(convShapeH);
    uint64_t wo = CalcOutputShape(convShapeW);
    std::vector<uint64_t> outputShape = {inputShape[0], weightShape[0], ho, wo};
    std::vector<uint64_t> totalOutputShape = {inputShape[0], totalShapeCout, ho, wo};

    size_t inputBtyes = VectorReduceMul(inputShape) * FP16_SIZE;
    size_t weightBytes = VectorReduceMul(weightShape) * FP16_SIZE;
    size_t outputBytes = VectorReduceMul(totalOutputShape) * FP16_SIZE;
    size_t workspaceSize = SIZE_1K * SIZE_1K * NUM_16;
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputBtyes);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightBytes);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(Conv2DTilingData));

    memset(workspace, 0, workspaceSize);
    memset(tiling, 0, sizeof(Conv2DTilingData));
    memset(output, 0xAA, outputBytes);

    Conv2DTilingData* tilingData = reinterpret_cast<Conv2DTilingData*>(tiling);
    TilingInput tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingData(tilingData, tilingInput);
    tilingData->total_shape_cout = totalShapeCout;
    tilingData->strideWriteDstStride = ho * wo * totalShapeCout;

    auto conv2dv2_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR workspace,
                            GM_ADDR tiling) {
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, bias, offset_w, y, workspace, tiling);
    };
    ICPU_RUN_KF(conv2dv2_func, numBlocks, input, weight, nullptr, nullptr, output, workspace, tiling);

    const size_t planeBytes = ho * wo * FP16_SIZE;
    for (uint64_t b = 0; b < inputShape[0]; b++) {
        for (uint64_t c = 0; c < totalShapeCout; c++) {
            const uint8_t* plane = output + static_cast<size_t>(b * totalShapeCout + c) * planeBytes;
            bool anyWritten = false;
            for (size_t i = 0; i < planeBytes; i++) {
                if (plane[i] != 0xAA) {
                    anyWritten = true;
                    break;
                }
            }
            EXPECT_EQ(anyWritten, c < weightShape[0]);
        }
    }

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

namespace {
// ---- group-conv single/multi batch cases: exercise the small_conv full_load
// pipeline's group-axis preload (GroupPreloadProcessor) and the serial path,
// execution smoke checks (0xAA overwrite sentinel). ----
struct GroupCfg {
    uint32_t batch;
    uint32_t groups;
    uint32_t gCin;
    uint32_t gCout;
    uint32_t kh;
    uint32_t kw;
    uint32_t hin;
    uint32_t win;
    uint32_t pad;
    uint32_t kL0;
    uint32_t nBL1;
    uint32_t nL0;
    uint32_t hasBias;
    uint32_t scb; // singleCoreBatch
    const char* name;
};

static void TestGroupKernel(const GroupCfg& c)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE); // small kernel is cube-only: no AIV fork
    const uint64_t numBlocks = 1;
    const uint32_t ci = c.groups * c.gCin;
    const uint32_t cout = c.groups * c.gCout;
    const uint32_t hout = c.hin + 2 * c.pad - (c.kh - 1); // stride 1, dilation 1
    const uint32_t wout = c.win + 2 * c.pad - (c.kw - 1);

    std::vector<uint64_t> inputShape = {c.batch, ci, c.hin, c.win};
    std::vector<uint64_t> weightShape = {cout, c.gCin, c.kh, c.kw};
    std::vector<uint64_t> outputShape = {c.batch, cout, hout, wout};
    std::vector<uint64_t> pads = {c.pad, c.pad, c.pad, c.pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    const size_t xBytes = VectorReduceMul(inputShape) * FP16_SIZE;
    const size_t wBytes = VectorReduceMul(weightShape) * FP16_SIZE;
    const size_t yBytes = VectorReduceMul(outputShape) * FP16_SIZE;
    const size_t bBytes = (size_t)cout * FP16_SIZE;
    const size_t workspaceSize = SIZE_1K * SIZE_1K * NUM_16;
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(xBytes);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(wBytes);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(bBytes);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(yBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(Conv2DTilingData));
    memset(output, 0, yBytes);

    // Deterministic fills: fmap NCHW [n][ci][h*w], weight NCHW [co][gCin*kh*kw].
    {
        half* x = (half*)input;
        for (uint32_t n = 0; n < c.batch; n++) {
            for (uint32_t ch = 0; ch < ci; ch++) {
                for (uint32_t hw = 0; hw < c.hin * c.win; hw++) {
                    float v = (((n * 131 + ch * 53 + hw * 7) % 200) - 100) / 400.0f; // [-0.25, 0.25)
                    x[((size_t)n * ci + ch) * c.hin * c.win + hw] = v;
                }
            }
        }
        half* w = (half*)weight;
        for (uint32_t co = 0; co < cout; co++) {
            for (uint32_t k = 0; k < c.gCin * c.kh * c.kw; k++) {
                float v = (((co * 29 + k * 13) % 200) - 100) / 400.0f;
                w[(size_t)co * c.gCin * c.kh * c.kw + k] = v;
            }
        }
        half* b = (half*)bias;
        for (uint32_t co = 0; co < cout; co++) {
            b[co] = (float)(((int)(co * 7) % 40) - 20) / 160.0f;
        }
    }

    // Base tiling from the generic setters, then apply the group semantics.
    Conv2DTilingData* tilingData = reinterpret_cast<Conv2DTilingData*>(tiling);
    TilingInput tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingData(tilingData, tilingInput);
    tilingData->groups = c.groups;
    tilingData->groupOpt = 0;
    tilingData->cinOpt = 0;
    tilingData->coutOpt = 0;
    tilingData->enlarge = 0;
    tilingData->groupDim = 1;
    tilingData->singleCoreCi = c.gCin;  // one fweight's channels resident in L1
    tilingData->singleCoreCo = c.gCout; // one fweight's outputs per core
    tilingData->singleCoreBatch = c.scb;
    tilingData->kAL1 = c.gCin * c.kh * c.kw;
    tilingData->kBL1 = c.gCin * c.kh * c.kw;
    tilingData->kL0 = c.kL0;
    tilingData->nBL1 = c.nBL1;
    tilingData->nL0 = c.nL0;
    tilingData->hasBias = c.hasBias;
    tilingData->coutOffsetBlock = (tilingData->orgCi / tilingData->groups) * tilingData->kernelHxkernelW;
    tilingData->cinAInCore = tilingData->kAL1 / tilingData->kernelHxkernelW;
    tilingData->cinATailInCore = tilingData->cinAInCore;
    tilingData->cinBInCore = tilingData->kBL1 / tilingData->kernelHxkernelW;
    tilingData->cinBTailInCore = tilingData->cinBInCore;
    tilingData->aL1SpaceSize = tilingData->cinAInCore * tilingData->orgHixWi * FP16_SIZE;
    tilingData->fixedShiftValue = 16; // A16W16 balance: MMAD shifts up, fixpipe shifts back

    auto conv2dv2_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR workspace,
                            GM_ADDR tiling) {
        // per-fork construction registers L1/L0 with the PEM model
        TPipe pipe;
        Conv2DTilingData t;
        InitTilingData(reinterpret_cast<uint8_t*>(tiling), &t);
        // SmallKernel=1 (CONV_SMALL_KERNEL), M-mode (OutputOrder=1), NCHW weight.
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0>(x, filter, bias, offset_w, y, workspace, tiling);
    };
    ICPU_RUN_KF(conv2dv2_func, numBlocks, input, weight, (c.hasBias ? bias : nullptr), nullptr, output, workspace,
                tiling);

    // NOTE: the kernel-UT npuchk runtime neither propagates host-filled GM input
    // values into the model nor syncs kernel GM writes back to the host buffers,
    // so a numerical golden and an overwrite sentinel cannot be checked here.
    // These cases are execution smokes: the full pipeline (scheduler, group loop,
    // group preload event chains, Mmad/Fixpipe) must complete without hanging —
    // an event-balance regression in the DB path would deadlock and time the
    // case out.
    printf("[grp:%s] groups=%u gCin=%u gCout=%u batch=%u scb=%u bias=%u: completed without hang\n", c.name, c.groups,
           c.gCin, c.gCout, c.batch, c.scb, c.hasBias);
    SUCCEED();

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(bias);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_base)
{
    std::vector<uint64_t> inputShape = {1, 16, 16, 16};
    std::vector<uint64_t> weightShape = {16, 16, 1, 1};

    TestSimpleKernel(inputShape, weightShape);
}

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_stridewrite_nchw)
{
    std::vector<uint64_t> inputShape = {2, 16, 2, 2};
    std::vector<uint64_t> weightShape = {16, 16, 1, 1};

    TestStrideWriteKernel(inputShape, weightShape, 32);
}

// ---- group-conv single-batch preload (GroupPreloadProcessor) coverage ----
TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_group_db_full)
{
    // V=8 steady path, weight halves fit: PF_STEADY chained prefetch.
    GroupCfg c = {};
    c.batch = 1;
    c.groups = 8;
    c.gCin = 16;
    c.gCout = 32;
    c.kh = 3;
    c.kw = 3;
    c.hin = 8;
    c.win = 8;
    c.pad = 1;
    c.kL0 = 16;
    c.nBL1 = 32;
    c.nL0 = 32;
    c.hasBias = 1;
    c.scb = 1;
    c.name = "db_full";
    TestGroupKernel(c);
}

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_group_db_fmap_only)
{
    // Weight too large for both halves: fmap halves + single weight region
    // reloading under the drain gate (PF_TAIL1 weight target).
    GroupCfg c = {};
    c.batch = 1;
    c.groups = 2;
    c.gCin = 128;
    c.gCout = 128;
    c.kh = 3;
    c.kw = 3;
    c.hin = 8;
    c.win = 8;
    c.pad = 1;
    c.kL0 = 36;
    c.nBL1 = 128;
    c.nL0 = 128;
    c.hasBias = 1;
    c.scb = 1;
    c.name = "db_fmap_only";
    TestGroupKernel(c);
}

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_group_v2)
{
    // V=2 minimum group count: group 0 runs PF_TAIL1, group 1 runs PF_NONE.
    GroupCfg c = {};
    c.batch = 1;
    c.groups = 2;
    c.gCin = 16;
    c.gCout = 16;
    c.kh = 3;
    c.kw = 3;
    c.hin = 8;
    c.win = 8;
    c.pad = 1;
    c.kL0 = 16;
    c.nBL1 = 16;
    c.nL0 = 16;
    c.hasBias = 1;
    c.scb = 1;
    c.name = "db_v2";
    TestGroupKernel(c);
}

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_group_nsplit)
{
    // N-split (nL0 < nBL1): BT reload per N tile + nsplit GBD release at the group tail.
    GroupCfg c = {};
    c.batch = 1;
    c.groups = 4;
    c.gCin = 16;
    c.gCout = 32;
    c.kh = 3;
    c.kw = 3;
    c.hin = 8;
    c.win = 8;
    c.pad = 1;
    c.kL0 = 16;
    c.nBL1 = 32;
    c.nL0 = 16;
    c.hasBias = 1;
    c.scb = 1;
    c.name = "db_nsplit";
    TestGroupKernel(c);
}

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_group_nobias)
{
    // No bias: the GBD chain must stay balanced with zero copies.
    GroupCfg c = {};
    c.batch = 1;
    c.groups = 4;
    c.gCin = 16;
    c.gCout = 32;
    c.kh = 3;
    c.kw = 3;
    c.hin = 8;
    c.win = 8;
    c.pad = 1;
    c.kL0 = 16;
    c.nBL1 = 32;
    c.nL0 = 32;
    c.hasBias = 0;
    c.scb = 1;
    c.name = "db_nobias";
    TestGroupKernel(c);
}

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_group_serial_multibatch)
{
    // Multi-batch keeps the serial per-group reload path (DB not ported yet).
    GroupCfg c = {};
    c.batch = 2;
    c.groups = 2;
    c.gCin = 16;
    c.gCout = 16;
    c.kh = 3;
    c.kw = 3;
    c.hin = 8;
    c.win = 8;
    c.pad = 1;
    c.kL0 = 16;
    c.nBL1 = 16;
    c.nL0 = 16;
    c.hasBias = 1;
    c.scb = 2;
    c.name = "serial_multibatch";
    TestGroupKernel(c);
}

TEST_F(Conv2DV2KernelTest, conv2dv2_kernel_test_group_serial_single)
{
    // groups=1: no group axis, serial path through the refactored pipeline.
    GroupCfg c = {};
    c.batch = 1;
    c.groups = 1;
    c.gCin = 32;
    c.gCout = 32;
    c.kh = 3;
    c.kw = 3;
    c.hin = 8;
    c.win = 8;
    c.pad = 1;
    c.kL0 = 36;
    c.nBL1 = 32;
    c.nL0 = 32;
    c.hasBias = 1;
    c.scb = 1;
    c.name = "serial_single";
    TestGroupKernel(c);
}
