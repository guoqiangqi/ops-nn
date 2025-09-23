/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /*!
 * \file test_conv3dv2.cpp
 * \brief
 */

#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <numeric>
#include <functional>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "conv3dv2_test_def_tiling.h"
#include "../../../../../built-in/tests/ut/fast_op_test/data_utils.h"

constexpr uint8_t DIM3_NUM = 3;
constexpr uint8_t KERNEL_DIM_IDX = 2;
constexpr uint8_t PAD_DOUBLE_DIM = 2;
constexpr uint8_t C0_B16 = 16;
constexpr uint8_t BF16_SIZE = 2;

extern "C" __global__ __aicore__ void conv3dv2(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR scale, GM_ADDR offset, GM_ADDR offset_w, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling);

class KernelConv3DV2_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "KernelConv3DV2_test SetUp\n" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "KernelConv3DV2_test TearDown\n" << std::endl;
    }
};

uint32_t CountOutShape(
    const uint32_t& inShape, const uint32_t& padFirst, const uint32_t& padSecond, const uint32_t& dilation,
    const uint32_t& kernelSize, const uint32_t& stride)
{
    return float((inShape + padFirst + padSecond - dilation * (kernelSize - 1) - 1) / float(stride)) + 1;
}

std::vector<uint32_t> CountNDC1HWC0(const std::vector<uint32_t>& inputShape)
{
    return {inputShape[0], inputShape[2], (inputShape[1] / C0_B16) + bool(inputShape[1] % C0_B16),
            inputShape[3], inputShape[4], C0_B16};
}

std::vector<uint32_t> CountZ3D(const std::vector<uint32_t>& inputShape)
{
    const uint32_t c1In = inputShape[1] / C0_B16 + bool(inputShape[1] % C0_B16);
    const uint32_t c1Out = inputShape[0] / C0_B16 + bool(inputShape[0] % C0_B16);
    return {inputShape[2] * c1In * inputShape[3] * inputShape[4], c1Out, C0_B16, C0_B16};
}

size_t VectorReduceMul(const std::vector<uint32_t>& vec)
{
    return std::accumulate(std::begin(vec), std::end(vec), 1, std::multiplies<size_t>());
}

void CallSimpleKernel(
    const std::vector<uint32_t>& inputShape, const std::vector<uint32_t>& weightShape,
    const std::vector<uint32_t>& dimConfig)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint32_t blockDim = 24;
    const uint32_t groups = 1;

    std::vector<uint32_t> pad = {0, 0, 0, 0, 0, 0};
    std::vector<uint32_t> stride = {1, 1, 1};
    std::vector<uint32_t> dilation = {1, 1, 1};

    std::vector<uint32_t> outputShape = {inputShape[0], weightShape[0]}; // NCDHW

    const uint32_t& batchDim = dimConfig[0];
    const uint32_t& doDim = dimConfig[1];
    const uint32_t& nDim = dimConfig[2];
    const uint32_t& mDim = dimConfig[3];

    for (uint8_t curDim = 0; curDim < DIM3_NUM; ++curDim) {
        outputShape.emplace_back(CountOutShape(
            inputShape[KERNEL_DIM_IDX + curDim], pad[PAD_DOUBLE_DIM * curDim], pad[PAD_DOUBLE_DIM * curDim + 1],
            dilation[curDim], weightShape[KERNEL_DIM_IDX + curDim], stride[curDim]));
    }

    std::vector<uint32_t> inputShapeNew(CountNDC1HWC0(inputShape));
    std::vector<uint32_t> weightShapeNew(CountZ3D(weightShape));
    std::vector<uint32_t> outputShapeNew(CountNDC1HWC0(outputShape));

    size_t inputByteSize = VectorReduceMul(inputShapeNew) * BF16_SIZE;
    size_t weightByteSize = VectorReduceMul(weightShapeNew) * BF16_SIZE;
    size_t outputByteSize = VectorReduceMul(outputShapeNew) * BF16_SIZE;
    size_t tilingDataSize = sizeof(Conv3DRunInfo);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(Conv3DTilingData));

    memset(workspace, 0, 16 * 1024 * 1024);

    char* path_ = get_current_dir_name();
    std::string path(path_);

    Conv3DTilingData* tilingDataFromBin = reinterpret_cast<Conv3DTilingData*>(tiling);

    tilingDataFromBin->conv3dRunInfo.batch = inputShapeNew[0];
    tilingDataFromBin->conv3dRunInfo.din = inputShapeNew[1];
    tilingDataFromBin->conv3dRunInfo.cin = inputShapeNew[2] * C0_B16;
    tilingDataFromBin->conv3dRunInfo.hin = inputShapeNew[3];
    tilingDataFromBin->conv3dRunInfo.win = inputShapeNew[4];
    tilingDataFromBin->conv3dRunInfo.cout = outputShapeNew[2] * C0_B16;
    tilingDataFromBin->conv3dRunInfo.kd = weightShape[2];
    tilingDataFromBin->conv3dRunInfo.kh = weightShape[3];
    tilingDataFromBin->conv3dRunInfo.kw = weightShape[4];
    tilingDataFromBin->conv3dRunInfo.dout = outputShapeNew[1];
    tilingDataFromBin->conv3dRunInfo.hout = outputShapeNew[3];
    tilingDataFromBin->conv3dRunInfo.wout = outputShapeNew[4];
    tilingDataFromBin->conv3dRunInfo.batchDim = batchDim;
    tilingDataFromBin->conv3dRunInfo.doDim = doDim;
    tilingDataFromBin->conv3dRunInfo.mDim = mDim;
    tilingDataFromBin->conv3dRunInfo.nDim = nDim;
    tilingDataFromBin->conv3dRunInfo.nDim = 1;
    tilingDataFromBin->conv3dRunInfo.strideH = stride[1];
    tilingDataFromBin->conv3dRunInfo.dilationH = dilation[1];
    tilingDataFromBin->conv3dRunInfo.strideW = stride[2];
    tilingDataFromBin->conv3dRunInfo.dilationW = dilation[2];
    tilingDataFromBin->conv3dRunInfo.strideD = stride[0];
    tilingDataFromBin->conv3dRunInfo.dilationD = dilation[0];
    tilingDataFromBin->conv3dRunInfo.padHead = pad[0];
    tilingDataFromBin->conv3dRunInfo.padTail = pad[1];
    tilingDataFromBin->conv3dRunInfo.padTop = pad[2];
    tilingDataFromBin->conv3dRunInfo.padBottom = pad[3];
    tilingDataFromBin->conv3dRunInfo.padLeft = pad[4];
    tilingDataFromBin->conv3dRunInfo.padRight = pad[5];
    tilingDataFromBin->conv3dRunInfo.hasBias = false;

    tilingDataFromBin->conv3dApiTiling.groups = 1;
    tilingDataFromBin->conv3dApiTiling.orgDo = outputShapeNew[1];
    tilingDataFromBin->conv3dApiTiling.orgCo = outputShapeNew[2] * C0_B16;
    tilingDataFromBin->conv3dApiTiling.orgHo = outputShapeNew[3];
    tilingDataFromBin->conv3dApiTiling.orgWo = outputShapeNew[4];
    tilingDataFromBin->conv3dApiTiling.orgCi = inputShapeNew[2] * C0_B16;
    tilingDataFromBin->conv3dApiTiling.orgDi = inputShapeNew[1];
    tilingDataFromBin->conv3dApiTiling.orgHi = inputShapeNew[3];
    tilingDataFromBin->conv3dApiTiling.orgWi = inputShapeNew[4];
    tilingDataFromBin->conv3dApiTiling.kernelD = weightShape[2];
    tilingDataFromBin->conv3dApiTiling.kernelH = weightShape[3];
    tilingDataFromBin->conv3dApiTiling.kernelW = weightShape[4];
    tilingDataFromBin->conv3dApiTiling.singleCoreCo = outputShapeNew[2] * C0_B16;
    tilingDataFromBin->conv3dApiTiling.singleCoreDo = outputShapeNew[1];
    tilingDataFromBin->conv3dApiTiling.singleCoreM = outputShapeNew[3] * outputShapeNew[4];
    tilingDataFromBin->conv3dApiTiling.strideH = stride[1];
    tilingDataFromBin->conv3dApiTiling.strideW = stride[2];
    tilingDataFromBin->conv3dApiTiling.strideD = stride[0];
    tilingDataFromBin->conv3dApiTiling.dilationH = dilation[1];
    tilingDataFromBin->conv3dApiTiling.dilationW = dilation[2];
    tilingDataFromBin->conv3dApiTiling.dilationD = dilation[0];
    tilingDataFromBin->conv3dApiTiling.padHead = pad[0];
    tilingDataFromBin->conv3dApiTiling.padTail = pad[1];
    tilingDataFromBin->conv3dApiTiling.padTop = pad[2];
    tilingDataFromBin->conv3dApiTiling.padBottom = pad[3];
    tilingDataFromBin->conv3dApiTiling.padLeft = pad[4];
    tilingDataFromBin->conv3dApiTiling.padRight = pad[5];
    tilingDataFromBin->conv3dApiTiling.mL0 = 16;
    tilingDataFromBin->conv3dApiTiling.kL0 = 16;
    tilingDataFromBin->conv3dApiTiling.nL0 = 16;
    tilingDataFromBin->conv3dApiTiling.kAL1 = weightShape[3] * weightShape[4] * 16;
    tilingDataFromBin->conv3dApiTiling.kBL1 = weightShape[3] * weightShape[4] * 16;
    tilingDataFromBin->conv3dApiTiling.nBL1 = 16;
    tilingDataFromBin->conv3dApiTiling.mAL1 = 16;
    tilingDataFromBin->conv3dApiTiling.pBufferFlag = 0;
    tilingDataFromBin->conv3dApiTiling.kernelHxkernelW = weightShape[3] * weightShape[4];
    tilingDataFromBin->conv3dApiTiling.cin1xOriHixOriWixk0 =
        inputShapeNew[2] * inputShapeNew[3] * inputShapeNew[4] * 16;
    tilingDataFromBin->conv3dApiTiling.oriHixOriWixk0 = inputShapeNew[3] * inputShapeNew[4] * 16;
    tilingDataFromBin->conv3dApiTiling.oriWixk0 = inputShapeNew[4] * 16;
    tilingDataFromBin->conv3dApiTiling.orgHixWi = inputShapeNew[3] * inputShapeNew[4];
    tilingDataFromBin->conv3dApiTiling.orgHoxWo = outputShapeNew[3] * outputShapeNew[4];
    tilingDataFromBin->conv3dApiTiling.mAL1DivmL0 = 1;
    tilingDataFromBin->conv3dApiTiling.nBL1DivnL0 = 1;
    tilingDataFromBin->conv3dApiTiling.cin1InAL1 = 1;
    tilingDataFromBin->conv3dApiTiling.kAL1Tail = weightShape[3] * weightShape[4] * 16;
    tilingDataFromBin->conv3dApiTiling.cin1InAL1Tail = 1;
    tilingDataFromBin->conv3dApiTiling.KBL1Divk0 = weightShape[3] * weightShape[4];
    tilingDataFromBin->conv3dApiTiling.kBL1Tail = weightShape[3] * weightShape[4] * 16;
    tilingDataFromBin->conv3dApiTiling.KBL1TailDivk0 = weightShape[3] * weightShape[4];
    tilingDataFromBin->conv3dApiTiling.nL0xk0 = 16 * 16;
    tilingDataFromBin->conv3dApiTiling.kL0xorgCoAlignN0 = 16 * outputShapeNew[2] * C0_B16;
    tilingDataFromBin->conv3dApiTiling.offsetx = 0;
    tilingDataFromBin->conv3dApiTiling.bl1FullLoad = 0;
    tilingDataFromBin->conv3dApiTiling.al1FullLoad = 0;
    tilingDataFromBin->conv3dApiTiling.bl1BypassFlag = 0;
    tilingDataFromBin->conv3dApiTiling.iterateMNOrder = 0;
    tilingDataFromBin->conv3dApiTiling.biasFullLoadFlag = 0;
    tilingDataFromBin->conv3dApiTiling.fixpParamsFullLoadFlag = 0;
    tilingDataFromBin->conv3dApiTiling.singleCoreGroupOpt = 1;
    tilingDataFromBin->conv3dApiTiling.groupOpt = 1;
    tilingDataFromBin->conv3dApiTiling.cinOpt = inputShapeNew[2] * C0_B16;
    tilingDataFromBin->conv3dApiTiling.coutOpt = outputShapeNew[2] * C0_B16;

    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(KernelConv3DV2_test, test_conv3dv2_base)
{
    std::vector<uint32_t> inputShape = {1, 16, 1, 16, 16}; // NCDHW
    std::vector<uint32_t> weightShape = {16, 16, 1, 3, 3}; // NCDHW
    std::vector<uint32_t> dimConfig = {1, 1, 1, 1};        // batchDim, doDim, nDim, mDim

    CallSimpleKernel(inputShape, weightShape, dimConfig);
}

TEST_F(KernelConv3DV2_test, test_conv3dv2_b_can_div_dout_can_div_c1_cant_div_m_cant_div)
{
    std::vector<uint32_t> inputShape = {1, 3, 3, 16, 16}; // NCDHW
    std::vector<uint32_t> weightShape = {48, 3, 3, 3, 3}; // NCDHW
    std::vector<uint32_t> dimConfig = {1, 1, 1, 1};       // batchDim, doDim, nDim, mDim

    CallSimpleKernel(inputShape, weightShape, dimConfig);
}

TEST_F(KernelConv3DV2_test, test_conv3dv2_b_can_div_dout_cant_div_c1_can_div_m_cant_div)
{
    std::vector<uint32_t> inputShape = {1, 3, 3, 16, 16}; // NCDHW
    std::vector<uint32_t> weightShape = {5, 3, 3, 3, 3};  // NCDHW
    std::vector<uint32_t> dimConfig = {1, 1, 1, 1};       // batchDim, doDim, nDim, mDim

    CallSimpleKernel(inputShape, weightShape, dimConfig);
}

TEST_F(KernelConv3DV2_test, test_conv3dv2_b_can_div_dout_cant_div_c1_cant_div_m_can_div)
{
    std::vector<uint32_t> inputShape = {1, 3, 3, 16, 16}; // NCDHW
    std::vector<uint32_t> weightShape = {48, 3, 3, 3, 3}; // NCDHW
    std::vector<uint32_t> dimConfig = {1, 1, 1, 1};       // batchDim, doDim, nDim, mDim

    CallSimpleKernel(inputShape, weightShape, dimConfig);
}

TEST_F(KernelConv3DV2_test, test_conv3dv2_b_cant_div_dout_cant_div_c1_can_div_m_can_div)
{
    std::vector<uint32_t> inputShape = {1, 16, 17, 17, 17}; // NCDHW
    std::vector<uint32_t> weightShape = {32, 16, 3, 3, 3};  // NCDHW
    std::vector<uint32_t> dimConfig = {1, 1, 1, 1};         // batchDim, doDim, nDim, mDim

    CallSimpleKernel(inputShape, weightShape, dimConfig);
}

TEST_F(KernelConv3DV2_test, test_quant_conv3dv2_success)
{
    std::vector<uint32_t> inputShape = {7, 1, 64, 122, 9}; // NCDHW
    std::vector<uint32_t> weightShape = {9, 1, 8, 16, 1};  // NCDHW

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint32_t blockDim = 24;

    std::vector<uint32_t> pad = {0, 0, 7, 7, 7, 7};
    std::vector<uint32_t> stride = {1, 1, 1};
    std::vector<uint32_t> dilation = {9, 9, 1};

    std::vector<uint32_t> outputShape = {inputShape[0], weightShape[0]}; // NCDHW

    for (uint8_t curDim = 0; curDim < DIM3_NUM; ++curDim) {
        outputShape.emplace_back(CountOutShape(
            inputShape[KERNEL_DIM_IDX + curDim], pad[PAD_DOUBLE_DIM * curDim], pad[PAD_DOUBLE_DIM * curDim + 1],
            dilation[curDim], weightShape[KERNEL_DIM_IDX + curDim], stride[curDim]));
    }

    std::vector<uint32_t> inputShapeNew({7, 64, 1, 122, 9, 32});
    std::vector<uint32_t> weightShapeNew({128, 1, 16, 32});
    std::vector<uint32_t> outputShapeNew({7, 1, 1, 1, 23, 16});

    size_t inputByteSize = VectorReduceMul(inputShapeNew) * sizeof(int8_t);
    size_t weightByteSize = VectorReduceMul(weightShapeNew) * sizeof(int8_t);
    size_t biasByteSize = outputShape[1] * sizeof(int32_t);
    size_t scaleByteSize = outputShape[1] * sizeof(int32_t);
    size_t outputByteSize = VectorReduceMul(outputShapeNew) * BF16_SIZE;
    size_t tilingDataSize = sizeof(Conv3DRunInfo);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(biasByteSize);
    uint8_t* offset = nullptr;
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scaleByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16834560);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(Conv3DTilingData));

    memset(workspace, 0, 16834560);

    char* path_ = get_current_dir_name();
    std::string path(path_);

    Conv3DTilingData* tilingDataFromBin = reinterpret_cast<Conv3DTilingData*>(tiling);

    tilingDataFromBin->conv3dRunInfo.batch = inputShape[0];
    tilingDataFromBin->conv3dRunInfo.din = inputShape[2];
    tilingDataFromBin->conv3dRunInfo.cin = inputShape[1];
    tilingDataFromBin->conv3dRunInfo.hin = inputShape[3];
    tilingDataFromBin->conv3dRunInfo.win = inputShape[4];
    tilingDataFromBin->conv3dRunInfo.cout = weightShape[0];
    tilingDataFromBin->conv3dRunInfo.kd = weightShape[2];
    tilingDataFromBin->conv3dRunInfo.kh = weightShape[3];
    tilingDataFromBin->conv3dRunInfo.kw = weightShape[4];
    tilingDataFromBin->conv3dRunInfo.dout = outputShape[2];
    tilingDataFromBin->conv3dRunInfo.hout = outputShape[3];
    tilingDataFromBin->conv3dRunInfo.wout = outputShape[4];
    tilingDataFromBin->conv3dRunInfo.batchDim = 7;
    tilingDataFromBin->conv3dRunInfo.doDim = 1;
    tilingDataFromBin->conv3dRunInfo.mDim = 2;
    tilingDataFromBin->conv3dRunInfo.nDim = 1;
    tilingDataFromBin->conv3dRunInfo.groupDim = 1;
    tilingDataFromBin->conv3dRunInfo.strideH = 1;
    tilingDataFromBin->conv3dRunInfo.dilationH = 9;
    tilingDataFromBin->conv3dRunInfo.strideW = 1;
    tilingDataFromBin->conv3dRunInfo.dilationW = 1;
    tilingDataFromBin->conv3dRunInfo.strideD = 1;
    tilingDataFromBin->conv3dRunInfo.dilationD = 9;
    tilingDataFromBin->conv3dRunInfo.padHead = 0;
    tilingDataFromBin->conv3dRunInfo.padTail = 0;
    tilingDataFromBin->conv3dRunInfo.padTop = 7;
    tilingDataFromBin->conv3dRunInfo.padBottom = 7;
    tilingDataFromBin->conv3dRunInfo.padLeft = 7;
    tilingDataFromBin->conv3dRunInfo.padRight = 7;
    tilingDataFromBin->conv3dRunInfo.hasBias = true;

    tilingDataFromBin->conv3dApiTiling.groups = 1;
    tilingDataFromBin->conv3dApiTiling.orgDo = 1;
    tilingDataFromBin->conv3dApiTiling.orgCo = 9;
    tilingDataFromBin->conv3dApiTiling.orgHo = 1;
    tilingDataFromBin->conv3dApiTiling.orgWo = 23;
    tilingDataFromBin->conv3dApiTiling.orgCi = 1;
    tilingDataFromBin->conv3dApiTiling.orgDi = 64;
    tilingDataFromBin->conv3dApiTiling.orgHi = 122;
    tilingDataFromBin->conv3dApiTiling.orgWi = 9;
    tilingDataFromBin->conv3dApiTiling.kernelD = 8;
    tilingDataFromBin->conv3dApiTiling.kernelH = 16;
    tilingDataFromBin->conv3dApiTiling.kernelW = 1;
    tilingDataFromBin->conv3dApiTiling.singleCoreCo = 9;
    tilingDataFromBin->conv3dApiTiling.singleCoreDo = 1;
    tilingDataFromBin->conv3dApiTiling.singleCoreM = 12;
    tilingDataFromBin->conv3dApiTiling.strideH = 1;
    tilingDataFromBin->conv3dApiTiling.strideW = 1;
    tilingDataFromBin->conv3dApiTiling.strideD = 1;
    tilingDataFromBin->conv3dApiTiling.dilationH = 9;
    tilingDataFromBin->conv3dApiTiling.dilationW = 1;
    tilingDataFromBin->conv3dApiTiling.dilationD = 9;
    tilingDataFromBin->conv3dApiTiling.padHead = 0;
    tilingDataFromBin->conv3dApiTiling.padTail = 0;
    tilingDataFromBin->conv3dApiTiling.padTop = 7;
    tilingDataFromBin->conv3dApiTiling.padBottom = 7;
    tilingDataFromBin->conv3dApiTiling.padLeft = 7;
    tilingDataFromBin->conv3dApiTiling.padRight = 7;
    tilingDataFromBin->conv3dApiTiling.mL0 = 16;
    tilingDataFromBin->conv3dApiTiling.kL0 = 2048;
    tilingDataFromBin->conv3dApiTiling.nL0 = 16;
    tilingDataFromBin->conv3dApiTiling.kAL1 = 4096;
    tilingDataFromBin->conv3dApiTiling.kBL1 = 4096;
    tilingDataFromBin->conv3dApiTiling.nBL1 = 16;
    tilingDataFromBin->conv3dApiTiling.mAL1 = 16;
    tilingDataFromBin->conv3dApiTiling.pBufferFlag = 39;
    tilingDataFromBin->conv3dApiTiling.kernelHxkernelW = 16;
    tilingDataFromBin->conv3dApiTiling.cin1xOriHixOriWixk0 = 35136;
    tilingDataFromBin->conv3dApiTiling.oriHixOriWixk0 = 35136;
    tilingDataFromBin->conv3dApiTiling.oriWixk0 = 288;
    tilingDataFromBin->conv3dApiTiling.orgHixWi = 1098;
    tilingDataFromBin->conv3dApiTiling.orgHoxWo = 23;
    tilingDataFromBin->conv3dApiTiling.mAL1DivmL0 = 1;
    tilingDataFromBin->conv3dApiTiling.nBL1DivnL0 = 1;
    tilingDataFromBin->conv3dApiTiling.cin1InAL1 = 8;
    tilingDataFromBin->conv3dApiTiling.kAL1Tail = 4096;
    tilingDataFromBin->conv3dApiTiling.cin1InAL1Tail = 8;
    tilingDataFromBin->conv3dApiTiling.KBL1Divk0 = 128;
    tilingDataFromBin->conv3dApiTiling.kBL1Tail = 4096;
    tilingDataFromBin->conv3dApiTiling.KBL1TailDivk0 = 128;
    tilingDataFromBin->conv3dApiTiling.nL0xk0 = 512;
    tilingDataFromBin->conv3dApiTiling.kL0xorgCoAlignN0 = 32768;
    tilingDataFromBin->conv3dApiTiling.offsetx = 0;
    tilingDataFromBin->conv3dApiTiling.bl1FullLoad = 1;
    tilingDataFromBin->conv3dApiTiling.al1FullLoad = 1;
    tilingDataFromBin->conv3dApiTiling.bl1BypassFlag = 0;
    tilingDataFromBin->conv3dApiTiling.iterateMNOrder = 0;
    tilingDataFromBin->conv3dApiTiling.biasFullLoadFlag = 0;
    tilingDataFromBin->conv3dApiTiling.fixpParamsFullLoadFlag = 0;
    tilingDataFromBin->conv3dApiTiling.singleCoreGroupOpt = 1;
    tilingDataFromBin->conv3dApiTiling.groupOpt = 1;
    tilingDataFromBin->conv3dApiTiling.cinOpt = 1;
    tilingDataFromBin->conv3dApiTiling.coutOpt = 9;
    tilingDataFromBin->conv3dApiTiling.mUB = 16;
    tilingDataFromBin->conv3dApiTiling.nUB = 16;
    tilingDataFromBin->conv3dApiTiling.quantType = 6;
    tilingDataFromBin->conv3dApiTiling.scaleAndBiasLoadType = 1;

    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, bias, scale, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(bias);
    AscendC::GmFree(scale);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(KernelConv3DV2_test, test_conv3dv2_hw_mode_success)
{
    std::vector<uint32_t> inputShape = {3, 1, 1, 410, 410}; // NCDHW
    std::vector<uint32_t> weightShape = {1, 1, 1, 51, 51};  // NCDHW

    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint32_t blockDim = 20;

    std::vector<uint32_t> pad = {0, 0, 0, 0, 0, 0};
    std::vector<uint32_t> stride = {1, 1, 1};
    std::vector<uint32_t> dilation = {1, 1, 1};

    std::vector<uint32_t> outputShape = {inputShape[0], weightShape[0]}; // NCDHW

    for (uint8_t curDim = 0; curDim < DIM3_NUM; ++curDim) {
        outputShape.emplace_back(CountOutShape(
            inputShape[KERNEL_DIM_IDX + curDim], pad[PAD_DOUBLE_DIM * curDim], pad[PAD_DOUBLE_DIM * curDim + 1],
            dilation[curDim], weightShape[KERNEL_DIM_IDX + curDim], stride[curDim]));
    }

    std::vector<uint32_t> inputShapeNew(CountNDC1HWC0(inputShape));
    std::vector<uint32_t> weightShapeNew(CountZ3D(weightShape));
    std::vector<uint32_t> outputShapeNew(CountNDC1HWC0(outputShape));

    size_t inputByteSize = VectorReduceMul(inputShapeNew) * BF16_SIZE;
    size_t weightByteSize = VectorReduceMul(weightShapeNew) * BF16_SIZE;
    size_t outputByteSize = VectorReduceMul(outputShapeNew) * BF16_SIZE;
    size_t tilingDataSize = sizeof(Conv3DRunInfo);

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(Conv3DTilingData));

    memset(workspace, 0, 16 * 1024 * 1024);

    char* path_ = get_current_dir_name();
    std::string path(path_);

    Conv3DTilingData* tilingDataFromBin = reinterpret_cast<Conv3DTilingData*>(tiling);

    tilingDataFromBin->conv3dRunInfo.batch = 3;
    tilingDataFromBin->conv3dRunInfo.din = 1;
    tilingDataFromBin->conv3dRunInfo.cin = 1;
    tilingDataFromBin->conv3dRunInfo.hin = 410;
    tilingDataFromBin->conv3dRunInfo.win = 410;
    tilingDataFromBin->conv3dRunInfo.cout = 1;
    tilingDataFromBin->conv3dRunInfo.kd = 1;
    tilingDataFromBin->conv3dRunInfo.kh = 51;
    tilingDataFromBin->conv3dRunInfo.kw = 51;
    tilingDataFromBin->conv3dRunInfo.dout = 1;
    tilingDataFromBin->conv3dRunInfo.hout = 360;
    tilingDataFromBin->conv3dRunInfo.wout = 360;
    tilingDataFromBin->conv3dRunInfo.batchDim = 2;
    tilingDataFromBin->conv3dRunInfo.doDim = 1;
    tilingDataFromBin->conv3dRunInfo.mDim = 10;
    tilingDataFromBin->conv3dRunInfo.nDim = 1;
    tilingDataFromBin->conv3dRunInfo.groupDim = 1;
    tilingDataFromBin->conv3dRunInfo.strideH = 1;
    tilingDataFromBin->conv3dRunInfo.dilationH = 1;
    tilingDataFromBin->conv3dRunInfo.strideW = 1;
    tilingDataFromBin->conv3dRunInfo.dilationW = 1;
    tilingDataFromBin->conv3dRunInfo.strideD = 1;
    tilingDataFromBin->conv3dRunInfo.dilationD = 1;
    tilingDataFromBin->conv3dRunInfo.padHead = 0;
    tilingDataFromBin->conv3dRunInfo.padTail = 0;
    tilingDataFromBin->conv3dRunInfo.padTop = 0;
    tilingDataFromBin->conv3dRunInfo.padBottom = 0;
    tilingDataFromBin->conv3dRunInfo.padLeft = 0;
    tilingDataFromBin->conv3dRunInfo.padRight = 0;
    tilingDataFromBin->conv3dRunInfo.hasBias = false;

    tilingDataFromBin->conv3dApiTiling.groups = 1;
    tilingDataFromBin->conv3dApiTiling.orgDo = 1;
    tilingDataFromBin->conv3dApiTiling.orgCo = 1;
    tilingDataFromBin->conv3dApiTiling.orgHo = 360;
    tilingDataFromBin->conv3dApiTiling.orgWo = 360;
    tilingDataFromBin->conv3dApiTiling.orgCi = 1;
    tilingDataFromBin->conv3dApiTiling.orgDi = 1;
    tilingDataFromBin->conv3dApiTiling.orgHi = 410;
    tilingDataFromBin->conv3dApiTiling.orgWi = 410;
    tilingDataFromBin->conv3dApiTiling.kernelD = 1;
    tilingDataFromBin->conv3dApiTiling.kernelH = 51;
    tilingDataFromBin->conv3dApiTiling.kernelW = 51;
    tilingDataFromBin->conv3dApiTiling.singleCoreCo = 1;
    tilingDataFromBin->conv3dApiTiling.singleCoreDo = 1;
    tilingDataFromBin->conv3dApiTiling.singleCoreM = 36;
    tilingDataFromBin->conv3dApiTiling.strideH = 1;
    tilingDataFromBin->conv3dApiTiling.strideW = 1;
    tilingDataFromBin->conv3dApiTiling.strideD = 1;
    tilingDataFromBin->conv3dApiTiling.dilationH = 1;
    tilingDataFromBin->conv3dApiTiling.dilationW = 1;
    tilingDataFromBin->conv3dApiTiling.dilationD = 1;
    tilingDataFromBin->conv3dApiTiling.padHead = 0;
    tilingDataFromBin->conv3dApiTiling.padTail = 0;
    tilingDataFromBin->conv3dApiTiling.padTop = 0;
    tilingDataFromBin->conv3dApiTiling.padBottom = 0;
    tilingDataFromBin->conv3dApiTiling.padLeft = 0;
    tilingDataFromBin->conv3dApiTiling.padRight = 0;
    tilingDataFromBin->conv3dApiTiling.mL0 = 256;
    tilingDataFromBin->conv3dApiTiling.kL0 = 48;
    tilingDataFromBin->conv3dApiTiling.nL0 = 16;
    tilingDataFromBin->conv3dApiTiling.kAL1 = 41616;
    tilingDataFromBin->conv3dApiTiling.kBL1 = 0;
    tilingDataFromBin->conv3dApiTiling.nBL1 = 0;
    tilingDataFromBin->conv3dApiTiling.mAL1 = 256;
    tilingDataFromBin->conv3dApiTiling.pBufferFlag = 7;
    tilingDataFromBin->conv3dApiTiling.kernelHxkernelW = 2601;
    tilingDataFromBin->conv3dApiTiling.cin1xOriHixOriWixk0 = 2689600;
    tilingDataFromBin->conv3dApiTiling.oriHixOriWixk0 = 2689600;
    tilingDataFromBin->conv3dApiTiling.oriWixk0 = 6560;
    tilingDataFromBin->conv3dApiTiling.orgHixWi = 168100;
    tilingDataFromBin->conv3dApiTiling.orgHoxWo = 129600;
    tilingDataFromBin->conv3dApiTiling.mAL1DivmL0 = 1;
    tilingDataFromBin->conv3dApiTiling.nBL1DivnL0 = 0;
    tilingDataFromBin->conv3dApiTiling.cin1InAL1 = 1;
    tilingDataFromBin->conv3dApiTiling.kAL1Tail = 41616;
    tilingDataFromBin->conv3dApiTiling.cin1InAL1Tail = 1;
    tilingDataFromBin->conv3dApiTiling.KBL1Divk0 = 0;
    tilingDataFromBin->conv3dApiTiling.kBL1Tail = 41616;
    tilingDataFromBin->conv3dApiTiling.KBL1TailDivk0 = 2601;
    tilingDataFromBin->conv3dApiTiling.nL0xk0 = 256;
    tilingDataFromBin->conv3dApiTiling.kL0xorgCoAlignN0 = 768;
    tilingDataFromBin->conv3dApiTiling.offsetx = 0;
    tilingDataFromBin->conv3dApiTiling.bl1FullLoad = 0;
    tilingDataFromBin->conv3dApiTiling.al1FullLoad = 0;
    tilingDataFromBin->conv3dApiTiling.bl1BypassFlag = 1;
    tilingDataFromBin->conv3dApiTiling.iterateMNOrder = 0;
    tilingDataFromBin->conv3dApiTiling.biasFullLoadFlag = 0;
    tilingDataFromBin->conv3dApiTiling.fixpParamsFullLoadFlag = 0;
    tilingDataFromBin->conv3dApiTiling.singleCoreGroupOpt = 1;
    tilingDataFromBin->conv3dApiTiling.groupOpt = 1;
    tilingDataFromBin->conv3dApiTiling.cinOpt = 1;
    tilingDataFromBin->conv3dApiTiling.coutOpt = 1;

    ICPU_SET_TILING_KEY(100000);
    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));
    ICPU_SET_TILING_KEY(100010);
    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));
    ICPU_SET_TILING_KEY(100200);
    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));
    ICPU_SET_TILING_KEY(100210);
    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));
    ICPU_SET_TILING_KEY(100400);
    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));
    ICPU_SET_TILING_KEY(100410);
    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));
    ICPU_SET_TILING_KEY(100610);
    ICPU_RUN_KF(
        conv3dv2, blockDim, input, weight, nullptr, nullptr, nullptr, nullptr, output, workspace,
        (uint8_t*)(tilingDataFromBin));

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}