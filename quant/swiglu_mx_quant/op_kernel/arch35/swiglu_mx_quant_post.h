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
 * \file swiglu_mx_quant_post.h
 * \brief Post processing for odd-scale scenarios.
 *        When ceil(axis_dim / blockSize) is odd, the last unpaired scale
 *        needs special handling to be placed in the correct mxscale position.
 *        Reference: dynamic_mx_quant_post.h
 */

#ifndef SWIGLU_MX_QUANT_POST_H
#define SWIGLU_MX_QUANT_POST_H

#include "kernel_operator.h"
#include "swiglu_mx_quant_common.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t SCALE_BUFFER_SIZE = 16 * 1024;
constexpr int64_t MAX_MTE_BLOCK_COUNT = 4095;
constexpr int64_t COPY_WITH_DIM_2 = 2;

/*!
 * \brief Post processing class for odd-scale mxscale layout fixup.
 *
 * When the number of MX blocks along the quantization axis is odd,
 * the main compute writes scales to workspace. This post class
 * reads pairs of scale rows from workspace, interleaves them,
 * and writes the correctly packed layout to mxscale GM output.
 *
 * Runs on a single core (blockIdx == 0) after SyncAll().
 * Reference: DynamicMxQuantPost in dynamic_mx_quant_post.h
 */
class SwigluMxQuantPost {
public:
    __aicore__ inline void Init(GM_ADDR mxScale, GM_ADDR workspace,
                                 const SwigluMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InterleaveCompute();
    __aicore__ inline void InterleaveVF(
        __local_mem__ uint8_t* localAddr1, __local_mem__ uint8_t* localAddr2,
        __local_mem__ uint8_t* scaleAddr, uint32_t elementNum);

    // GM Tensors
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> workspaceGm_;

    // Pipeline
    TPipe pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue1_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue2_;
    TQue<QuePosition::VECOUT, DB_BUFFER> scaleQueue_;

    // Tiling params
    int64_t blockIdx_;
    int64_t usedCoreNum_;
    int64_t mxScaleSize_;
    int64_t blockSizeNumInAxis_;
    int64_t preAxisSize_;
    int64_t postAxisSize_;

    // Derived params
    int64_t firstSize_;
    int64_t lastSize_;
    uint16_t rowPerLoop_;
    int64_t rowLoopBlockCount_;
    int64_t colLoopBlockCount_;
    int64_t colLoopBlockSize_;
};

__aicore__ inline void SwigluMxQuantPost::Init(
    GM_ADDR mxScale, GM_ADDR workspace,
    const SwigluMxQuantTilingData* tilingData)
{
    SyncAll();
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ > 0) {
        return;
    }

    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale));
    workspaceGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace));

    mxScaleSize_ = tilingData->mxScaleSize;
    preAxisSize_ = tilingData->preAxisSize;
    blockSizeNumInAxis_ = tilingData->blockSizeNumInAxis;
    postAxisSize_ = tilingData->postAxisSize;

    // Non-tail-axis post processing:
    // workspace has scale data laid out as blockSizeNumInAxis * postAxisSize per preAxis row
    // We need to interleave pairs of scale rows
    firstSize_ = (blockSizeNumInAxis_ + DIGIT_TWO - 1) / DIGIT_TWO * DIGIT_TWO * preAxisSize_;
    lastSize_ = postAxisSize_;

    rowPerLoop_ = static_cast<uint16_t>(SCALE_BUFFER_SIZE / lastSize_);
    if (rowPerLoop_ >= 1) {
        rowPerLoop_ = (rowPerLoop_ < (firstSize_ / DIGIT_TWO)) ?
                      rowPerLoop_ : static_cast<uint16_t>(firstSize_ / DIGIT_TWO);
        rowPerLoop_ = (rowPerLoop_ < MAX_MTE_BLOCK_COUNT) ?
                      rowPerLoop_ : static_cast<uint16_t>(MAX_MTE_BLOCK_COUNT);
        rowLoopBlockCount_ = (firstSize_ / DIGIT_TWO + rowPerLoop_ - 1) / rowPerLoop_;
        colLoopBlockCount_ = 1;
        colLoopBlockSize_ = lastSize_;
    } else {
        rowPerLoop_ = 1;
        colLoopBlockSize_ = SCALE_BUFFER_SIZE;
        colLoopBlockCount_ = (lastSize_ + colLoopBlockSize_ - 1) / colLoopBlockSize_;
        rowLoopBlockCount_ = firstSize_ / DIGIT_TWO;
    }

    // Initialize mxScale GM to zero
    InitOutput<uint8_t>(mxScaleGm_, mxScaleSize_, 0);
    PipeBarrier<PIPE_ALL>();

    pipe_.InitBuffer(inQueue1_, DB_BUFFER, SCALE_BUFFER_SIZE);
    pipe_.InitBuffer(inQueue2_, DB_BUFFER, SCALE_BUFFER_SIZE);
    pipe_.InitBuffer(scaleQueue_, DB_BUFFER, DIGIT_TWO * SCALE_BUFFER_SIZE);
}

__aicore__ inline void SwigluMxQuantPost::Process()
{
    if (blockIdx_ > 0) {
        return;
    }
    InterleaveCompute();
}

__aicore__ inline void SwigluMxQuantPost::InterleaveCompute()
{
    for (int64_t i = 0; i < rowLoopBlockCount_; ++i) {
        int64_t rowSize = (i == rowLoopBlockCount_ - 1) ?
                          firstSize_ / DIGIT_TWO - i * rowPerLoop_ : rowPerLoop_;
        for (int64_t j = 0; j < colLoopBlockCount_; ++j) {
            int64_t colSize = (j == colLoopBlockCount_ - 1) ?
                              lastSize_ - j * colLoopBlockSize_ : colLoopBlockSize_;
            int64_t wsGmOffset1 = DIGIT_TWO * i * rowPerLoop_ * lastSize_ + j * colLoopBlockSize_;
            int64_t wsGmOffset2 = (DIGIT_TWO * i * rowPerLoop_ + 1) * lastSize_ + j * colLoopBlockSize_;
            int64_t scaleGmOffset = DIGIT_TWO * i * rowPerLoop_ * lastSize_ + 2 * j * colLoopBlockSize_;

            // Alloc and enque scale output buffer
            auto scaleOut = scaleQueue_.AllocTensor<uint8_t>();
            scaleQueue_.EnQue(scaleOut);

            // Copy even-indexed rows
            MultiCopyLoopInfo<COPY_WITH_DIM_2> loopInfo = {
                {1, static_cast<uint32_t>(DIGIT_TWO * colSize)},
                {1, static_cast<uint32_t>(colSize)},
                {static_cast<uint32_t>(colSize), static_cast<uint32_t>(rowSize)},
                {0, 0},
                {0, 0}};
            static constexpr MultiCopyConfig config = {false};

            MultiCopyParams<uint8_t, COPY_WITH_DIM_2> params = {loopInfo, 0};
            auto localBuf1 = inQueue1_.AllocTensor<uint8_t>();
            DataCopy<uint8_t, COPY_WITH_DIM_2, config>(localBuf1, workspaceGm_[wsGmOffset1], params);
            inQueue1_.EnQue(localBuf1);

            // Copy odd-indexed rows
            auto localBuf2 = inQueue2_.AllocTensor<uint8_t>();
            DataCopy<uint8_t, COPY_WITH_DIM_2, config>(localBuf2, workspaceGm_[wsGmOffset2], params);
            inQueue2_.EnQue(localBuf2);

            // Compute: interleave even/odd
            auto inBuf1 = inQueue1_.DeQue<uint8_t>();
            auto inBuf2 = inQueue2_.DeQue<uint8_t>();
            auto outBuf = scaleQueue_.DeQue<uint8_t>();
            __local_mem__ uint8_t* inAddr1 = (__local_mem__ uint8_t*)inBuf1.GetPhyAddr();
            __local_mem__ uint8_t* inAddr2 = (__local_mem__ uint8_t*)inBuf2.GetPhyAddr();
            __local_mem__ uint8_t* outAddr = (__local_mem__ uint8_t*)outBuf.GetPhyAddr();

            InterleaveVF(inAddr1, inAddr2, outAddr, static_cast<uint32_t>(colSize * rowSize));

            inQueue1_.FreeTensor(inBuf1);
            inQueue2_.FreeTensor(inBuf2);
            scaleQueue_.EnQue(outBuf);

            // Copy out
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(colSize * rowSize * DIGIT_TWO);
            copyParams.dstStride = 0;
            copyParams.srcStride = 0;

            auto scaleData = scaleQueue_.DeQue<uint8_t>();
            DataCopyPad(mxScaleGm_[scaleGmOffset], scaleData, copyParams);
            scaleQueue_.FreeTensor(scaleData);
        }
    }
}

__aicore__ inline void SwigluMxQuantPost::InterleaveVF(
    __local_mem__ uint8_t* localAddr1, __local_mem__ uint8_t* localAddr2,
    __local_mem__ uint8_t* scaleAddr, uint32_t elementNum)
{
    uint32_t dtypeSize = sizeof(uint8_t);
    uint32_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoopNum = static_cast<uint16_t>((elementNum + VL - 1) / VL);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint8_t, MicroAPI::RegTraitNumOne> vreg0;
        AscendC::MicroAPI::RegTensor<uint8_t, MicroAPI::RegTraitNumOne> vreg1;
        AscendC::MicroAPI::RegTensor<uint8_t, MicroAPI::RegTraitNumOne> vreg3;
        AscendC::MicroAPI::RegTensor<uint8_t, MicroAPI::RegTraitNumOne> vreg4;

        AscendC::MicroAPI::MaskReg mask =
            AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < vfLoopNum; i++) {
            AscendC::MicroAPI::DataCopy(vreg0, localAddr1 + i * VL);
            AscendC::MicroAPI::DataCopy(vreg1, localAddr2 + i * VL);
            AscendC::MicroAPI::Interleave(vreg3, vreg4, vreg0, vreg1);
            AscendC::MicroAPI::DataCopy(scaleAddr + DIGIT_TWO * i * VL, vreg3, mask);
            AscendC::MicroAPI::DataCopy(scaleAddr + (DIGIT_TWO * i + 1) * VL, vreg4, mask);
        }
    }
}

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_POST_H
