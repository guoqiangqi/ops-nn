/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_mx_quant_not_tail_axis_optimize_high_perf.h
 * \brief
 */

#ifndef DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_HIGH_PERF_H
#define DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_HIGH_PERF_H

#include "dynamic_mx_quant_common.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"

namespace DynamicMxQuant {
using namespace AscendC;

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
class DynamicMxQuantNotTailAxisOptimizeSmallTail {
public:
    __aicore__ inline DynamicMxQuantNotTailAxisOptimizeSmallTail(){};
    __aicore__ inline void Init(
        TPipe* pipe, GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, const DynamicMxQuant4OptimizeTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const DynamicMxQuant4OptimizeTilingData* tilingData);
    template <const bool needPadBlock, const bool needPadAxis, const bool canInterleave>
    __aicore__ inline void ProcessWithPad();
    __aicore__ inline void CopyIn(int64_t offset, int64_t blockCount);
    template <const bool needPadBlock, const bool needPadAxis, const bool canInterleave>
    __aicore__ inline void SplitPreAxisCompute(int64_t offset, int64_t blockCount);
    template <const bool canInterleave>
    __aicore__ inline void Compute(
        __ubuf__ DTYPE_X* lhsXAddr, __ubuf__ DTYPE_X* rhsXAddr, __ubuf__ uint8_t* mxScaleAddr,
        __ubuf__ uint8_t* lhsYAddr, __ubuf__ uint8_t* rhsYAddr, uint16_t loop0, uint16_t loop1);
    __aicore__ inline void CopyOut(int64_t offset, int64_t blockCount);

private:
    struct ComputeRegisters {
        Reg::RegTensor<uint16_t> xRegTensor;
        Reg::RegTensor<bfloat16_t> bf16RegTensor0;
        Reg::RegTensor<bfloat16_t> bf16RegTensor1;
        Reg::RegTensor<float> fp32RegTensor0;
        Reg::RegTensor<float> fp32RegTensor1;
        Reg::RegTensor<DTYPE_Y> yRegTensor;
        Reg::RegTensor<uint16_t> u16RegTensor;
        Reg::RegTensor<uint16_t> expRegTensor;
        Reg::RegTensor<uint16_t> absMaxRegTensor;
        Reg::RegTensor<uint32_t> absMaxFP32RegTensor0;
        Reg::RegTensor<uint32_t> absMaxFP32RegTensor1;
        Reg::RegTensor<uint16_t> expMaxRegTensor;
        Reg::RegTensor<uint16_t> expMaxRegTensor1;
        Reg::RegTensor<uint16_t> mxScaleRegTensor;
        Reg::RegTensor<uint16_t> mxScaleRegTensor1;
        Reg::RegTensor<uint32_t> expMaxFP32RegTensor0;
        Reg::RegTensor<uint32_t> expMaxFP32RegTensor1;
        Reg::RegTensor<uint32_t> mxScaleFP32RegTensor0;
        Reg::RegTensor<uint32_t> mxScaleFP32RegTensor1;
        Reg::RegTensor<uint32_t> mxScaleFP32Add1RegTensor0;
        Reg::RegTensor<uint32_t> mxScaleFP32Add1RegTensor1;
        Reg::RegTensor<float> expFP32RegTensor0;
        Reg::RegTensor<float> expFP32RegTensor1;
        Reg::RegTensor<float> maxFP32RegTensor0;
        Reg::RegTensor<float> maxFP32RegTensor1;
    };
    struct AuxRegisters {
        Reg::RegTensor<float> dstTypeMaxReg;
        Reg::RegTensor<uint16_t> maxEleRegTensor; // also bf16 inf
        Reg::RegTensor<uint16_t> maxEleRegTensorHalf;
        Reg::RegTensor<uint16_t> fp8NanRegTensor;
        Reg::RegTensor<uint16_t> specialExpRegTensor;
        Reg::RegTensor<uint16_t> zeroRegTensor;
        Reg::RegTensor<uint16_t> nanRegTensor;
        Reg::RegTensor<uint16_t> absForX;
        Reg::RegTensor<uint32_t> absForXFP32;
        Reg::RegTensor<uint32_t> manForFP32;
        Reg::RegTensor<int32_t> negZeroRegTensor;
        Reg::RegTensor<uint16_t> bf16NegInfRegTensor;
        Reg::RegTensor<uint16_t> tgtMaxExpRegTensor;
        Reg::RegTensor<uint16_t> subNumForScale;
        Reg::RegTensor<uint16_t> biasRegTensor;
        Reg::RegTensor<int32_t> maxExpFP32RegTensor; // for fp32 -> fp4x2_e2m1
        Reg::RegTensor<int32_t> expFP32RegTensor0;   // for fp32 -> fp4x2_e2m1
        Reg::RegTensor<int32_t> expFP32RegTensor1;   // for fp32 -> fp4x2_e2m1
        Reg::MaskReg infMask;
        Reg::MaskReg negInfMask; // reused as negZeroMask
        Reg::MaskReg zeroMask;
        Reg::MaskReg specialMask; // reused as negValueMask
        Reg::MaskReg p0;
        Reg::MaskReg p1;
        Reg::MaskReg p2;
        Reg::MaskReg p3;
        Reg::MaskReg p4;
        Reg::MaskReg p5;
        Reg::MaskReg p6;

        Reg::RegTensor<uint32_t> invMax;
    };

    template <const bool canInterleave>
    __aicore__ inline void InitializeConstants(AuxRegisters& regs);

    template <const bool canInterleave>
    __aicore__ inline void ComputeMaxExponents(
        ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ DTYPE_X* lhsXAddr,
        __ubuf__ DTYPE_X* rhsXAddr, uint16_t loop0, uint16_t loop1);

    // 0: do nothing, 1: load from ub, 2: duplicate 0
    template <const uint8_t initRHS>
    __aicore__ inline void LoadData(
        ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ DTYPE_X* lhsXAddr,
        __ubuf__ DTYPE_X* rhsXAddr);
    template <const uint8_t initRHS>
    __aicore__ inline void LoadDataFP32(
        ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, __ubuf__ DTYPE_X* lhsXAddr,
        __ubuf__ DTYPE_X* rhsXAddr);
    template <const uint8_t initRHS>
    __aicore__ inline void LoadDataNonFP32(
        ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, __ubuf__ DTYPE_X* lhsXAddr,
        __ubuf__ DTYPE_X* rhsXAddr);

    __aicore__ inline void ComputeMax(ComputeRegisters& reg, AuxRegisters& auxRegs);
    __aicore__ inline void ComputeMaxModeZero(ComputeRegisters& reg, AuxRegisters& auxRegs);
    __aicore__ inline void ComputeMaxFP32(ComputeRegisters& reg, AuxRegisters& auxRegs);
    __aicore__ inline void ComputeMaxNonFP32(ComputeRegisters& reg, AuxRegisters& auxRegs);

    __aicore__ inline void InitFP32MaxRegs(ComputeRegisters& regs);

    template <const bool canInterleave>
    __aicore__ inline void ComputeScalesAndSharedExp(
        ComputeRegisters& Regs, AuxRegisters& auxRegs, __ubuf__ uint8_t* mxScaleAddr);

    template <const bool isEven>
    __aicore__ inline void ComputeScaleFromAbsMax(
        ComputeRegisters& Regs, AuxRegisters& auxRegs, Reg::RegTensor<float>& maxFP32Reg,
        Reg::RegTensor<uint32_t>& mxScaleFP32Reg,
        Reg::RegTensor<uint32_t>& mxScaleFP32Add1Reg, Reg::RegTensor<uint16_t>& mxScaleReg);
    template <const bool isEven>
    __aicore__ inline void ComputeScaleFromAbsMaxFP32(
        ComputeRegisters& Regs, AuxRegisters& auxRegs, Reg::RegTensor<float>& maxFP32Reg,
        Reg::RegTensor<uint32_t>& mxScaleFP32Reg,
        Reg::RegTensor<uint32_t>& mxScaleFP32Add1Reg, Reg::RegTensor<uint16_t>& mxScaleReg);
    template <const bool isEven>
    __aicore__ inline void ComputeScaleFromAbsMaxNonFP32(
        ComputeRegisters& Regs, AuxRegisters& auxRegs, Reg::RegTensor<float>& maxFP32Reg,
        Reg::RegTensor<uint32_t>& mxScaleFP32Reg,
        Reg::RegTensor<uint32_t>& mxScaleFP32Add1Reg, Reg::RegTensor<uint16_t>& mxScaleReg);

    template <const bool canInterleave>
    __aicore__ inline void QuantizeValues(
        ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ DTYPE_X* lhsXAddr,
        __ubuf__ DTYPE_X* rhsXAddr, __ubuf__ uint8_t* lhsYAddr, __ubuf__ uint8_t* rhsYAddr, uint16_t loop0,
        uint16_t loop1);

    // Additional helper function declarations
    template <const bool canInterleave, const bool withRHS>
    __aicore__ inline void ProcessFP32Quantization(
        ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ uint8_t* lhsYAddr,
        __ubuf__ uint8_t* rhsYAddr);

    template <const bool canInterleave, const bool withRHS>
    __aicore__ inline void ProcessBF16ToFP4Quantization(
        ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ uint8_t* lhsYAddr,
        __ubuf__ uint8_t* rhsYAddr);

    template <const bool canInterleave>
    __aicore__ inline void ProcessFP4QuantizationFromFP32(
        ComputeRegisters& regs, AuxRegisters& auxRegs, __ubuf__ uint8_t* yAddr);

    template <const bool canInterleave>
    __aicore__ inline void ProcessFP8QuantizationFromFP32(
        ComputeRegisters& regs, AuxRegisters& auxRegs, __ubuf__ uint8_t* yAddr);
    __aicore__ inline void PreProcessFP32(Reg::RegTensor<float>& in, AuxRegisters& auxRegs);

private:
    TPipe* pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_, mxScaleQueue_;
    GlobalTensor<DTYPE_X> xGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> yGm_;

    int64_t blkIdx_{0}; // compute core index, not the calculated datablock index
    int64_t usedCoreNum_{0};
    // we dont need to pad the quant axis when the quant axis <= blockSize, or axisSize % blockSize == 0
    bool needPadAxis_{false};
    // we need to pad the block when the block num in axis is odd, for interleave output
    bool needPadBlock_{false};
    bool canInterleave_{false};
    bool needPadPostAxis_{false};
    int64_t quantAxisSize_{0};
    uint32_t alignedPostAxisSize_{0}, alignedOutputPostAxisSize_{0}, postAxisSize_{0}, outputPostAxisSize_{0};
    uint16_t blockSize_{0}, tailBlockSize_{0};
    int64_t blockNumInAxis_{0}, padBlockNumInAxis_{0}, totalBlockNum_{0}, blockNumPerTask_{0};
    int64_t totalTaskNum_{0}, avgTaskNum_{0}, tailTaskNum_{0}, blockNumLastTask_{0};
    int64_t taskStartIdx_{0}, taskEndIdx_{0};
    DataCopyPadExtParams<DTYPE_X> padParams_{false, 0, 0, 0};
    int64_t nextInRowOffset_, nextOutRowOffset_;
    uint32_t inStride_, outStride_, scaleStride_;
    uint16_t DTYPE_Y_MAX_EXP{0};
    uint16_t subNumForScale_{0};
    uint32_t INV_DTYPE_MAX{0};
    float invDstTypeMax_{0};
};

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::Init(
    TPipe* pipe, GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, const DynamicMxQuant4OptimizeTilingData* tilingData)
{
#if (__NPU_ARCH__ == 3510)
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    pipe_ = pipe;
    blkIdx_ = GetBlockIdx();
    ParseTilingData(tilingData);
    xGm_.SetGlobalBuffer((__gm__ DTYPE_X*)(x));
    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale));
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y));
    pipe_->InitBuffer(inQueue_, DB_BUFFER, blockNumPerTask_ * alignedPostAxisSize_ * blockSize_ * sizeof(DTYPE_X));
    pipe_->InitBuffer(outQueue_, DB_BUFFER, blockNumPerTask_ * alignedOutputPostAxisSize_ * blockSize_);
    pipe_->InitBuffer(mxScaleQueue_, DB_BUFFER, blockNumPerTask_ * alignedPostAxisSize_);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ParseTilingData(
    const DynamicMxQuant4OptimizeTilingData* tilingData)
{
    quantAxisSize_ = tilingData->quantAxisSize;
    postAxisSize_ = tilingData->postAxisSize;
    blockSize_ = tilingData->blockSize;
    usedCoreNum_ = tilingData->usedCoreNum;
    needPadAxis_ = tilingData->isPad;
    tailBlockSize_ = tilingData->tailBlockSize;
    blockNumInAxis_ = tilingData->mAlignBlockCount;
    needPadBlock_ = tilingData->quantAxisIsOdd;
    alignedPostAxisSize_ = tilingData->nAlignSize;
    canInterleave_ = alignedPostAxisSize_ * DIGIT_TWO * sizeof(DTYPE_X) <= Ops::Base::GetVRegSize();
    padBlockNumInAxis_ = tilingData->mAlignGroupCount * DIGIT_TWO;
    totalBlockNum_ = tilingData->totalGroupNum * DIGIT_TWO;
    needPadPostAxis_ = tilingData->needPadPostAxis;
    blockNumPerTask_ = tilingData->blockNumPerTask;
    totalTaskNum_ = tilingData->totalTaskNum;
    avgTaskNum_ = totalTaskNum_ / usedCoreNum_;
    tailTaskNum_ = totalTaskNum_ % usedCoreNum_;
    taskStartIdx_ = blkIdx_ * avgTaskNum_ + min(blkIdx_, tailTaskNum_);
    taskEndIdx_ = taskStartIdx_ + avgTaskNum_ + (blkIdx_ < tailTaskNum_ ? 1 : 0);
    blockNumLastTask_ = totalBlockNum_ - (totalTaskNum_ - 1) * blockNumPerTask_;
    if constexpr (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value || IsSame<DTYPE_Y, fp4x2_e1m2_t>::value) {
        outputPostAxisSize_ = Ceil(postAxisSize_, DIGIT_TWO);
        alignedOutputPostAxisSize_ = alignedPostAxisSize_ / DIGIT_TWO;
    } else {
        outputPostAxisSize_ = postAxisSize_;
        alignedOutputPostAxisSize_ = alignedPostAxisSize_;
    }
    padParams_.rightPadding = AlignUp(postAxisSize_, ONE_BLK_SIZE / sizeof(DTYPE_X)) - postAxisSize_;
    uint32_t quantedVFBlock = DIGIT_FOUR; // for fp8, 256B/2/32B = 4
    if constexpr (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value || IsSame<DTYPE_Y, fp4x2_e1m2_t>::value) {
        quantedVFBlock = DIGIT_TWO; // for fp4x2, 256B/4/32B = 2
    }
    inStride_ =
        alignedPostAxisSize_ / ONE_BLK_SIZE * sizeof(DTYPE_X) - Ceil(postAxisSize_, ONE_BLK_SIZE / sizeof(DTYPE_X));
    outStride_ = alignedOutputPostAxisSize_ / ONE_BLK_SIZE - Ceil(outputPostAxisSize_, ONE_BLK_SIZE);
    scaleStride_ = alignedPostAxisSize_ * DIGIT_TWO / ONE_BLK_SIZE - Ceil(postAxisSize_ * DIGIT_TWO, ONE_BLK_SIZE);

    nextInRowOffset_ = (taskStartIdx_ * blockNumPerTask_) / padBlockNumInAxis_ * quantAxisSize_ +
                       (taskStartIdx_ * blockNumPerTask_) % padBlockNumInAxis_ * blockSize_;
    nextOutRowOffset_ = nextInRowOffset_;
    // Determine target data type maximum exponent
    invDstTypeMax_ = tilingData->invDstTypeMax;

    if constexpr (IsSame<DTYPE_Y, fp8_e4m3fn_t>::value) {
        DTYPE_Y_MAX_EXP = FP8_E4M3_MAX_EXP;
        INV_DTYPE_MAX = FP8_E4M3_MAX;
    } else if constexpr (IsSame<DTYPE_Y, fp8_e5m2_t>::value) {
        DTYPE_Y_MAX_EXP = FP8_E5M2_MAX_EXP;
        INV_DTYPE_MAX = FP8_E5M2_MAX;
    } else if constexpr (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value) {
        DTYPE_Y_MAX_EXP = FP4_E2M1_BF16_MAX_EXP;
    }
    if (calcMode == ModeTwo) {
        subNumForScale_ = static_cast<uint16_t>(tilingData->subNumForScale);
    } else {
        subNumForScale_ = DTYPE_Y_MAX_EXP;
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::Process()
{
    if (blkIdx_ >= usedCoreNum_) {
        return;
    }

    if (needPadBlock_) {
        if (needPadAxis_) {
            if (canInterleave_) {
                ProcessWithPad<true, true, true>();
            } else {
                ProcessWithPad<true, true, false>();
            }
        } else {
            if (canInterleave_) {
                ProcessWithPad<true, false, true>();
            } else {
                ProcessWithPad<true, false, false>();
            }
        }
    } else {
        if (needPadAxis_) {
            if (canInterleave_) {
                ProcessWithPad<false, true, true>();
            } else {
                ProcessWithPad<false, true, false>();
            }
        } else {
            if (canInterleave_) {
                ProcessWithPad<false, false, true>();
            } else {
                ProcessWithPad<false, false, false>();
            }
        }
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool needPadBlock, const bool needPadAxis, const bool canInterleave>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ProcessWithPad()
{
    int64_t blockIdx = taskStartIdx_ * blockNumPerTask_;
    int64_t blockCount = taskStartIdx_ == totalTaskNum_ - 1 ? blockNumLastTask_ : blockNumPerTask_;
    CopyIn(blockIdx, blockCount);

    for (int64_t taskIdx = taskStartIdx_ + 1; taskIdx < taskEndIdx_; taskIdx++) {
        int64_t nextBlockIdx = taskIdx * blockNumPerTask_;
        int64_t nextBlockCount = taskIdx == totalTaskNum_ - 1 ? blockNumLastTask_ : blockNumPerTask_;
        CopyIn(nextBlockIdx, nextBlockCount);
        SplitPreAxisCompute<needPadBlock, needPadAxis, canInterleave>(blockIdx, blockCount);
        CopyOut(blockIdx, blockCount);
        blockIdx = nextBlockIdx;
        blockCount = nextBlockCount;
    }
    SplitPreAxisCompute<needPadBlock, needPadAxis, canInterleave>(blockIdx, blockCount);
    CopyOut(blockIdx, blockCount);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::CopyIn(
    int64_t offset, int64_t count)
{
    int64_t rowOffset =
        (offset + count) / padBlockNumInAxis_ * quantAxisSize_ + (offset + count) % padBlockNumInAxis_ * blockSize_;
    int64_t inOffset = nextInRowOffset_ * postAxisSize_;
    uint16_t nBurst = needPadPostAxis_ ? rowOffset - nextInRowOffset_ : 1;
    uint32_t blockLen = needPadPostAxis_ ? postAxisSize_ * sizeof(DTYPE_X) :
                                           (rowOffset - nextInRowOffset_) * postAxisSize_ * sizeof(DTYPE_X);
    nextInRowOffset_ = rowOffset;
    LocalTensor<DTYPE_X> x = inQueue_.AllocTensor<DTYPE_X>();
    DataCopyExtParams copyParams = {nBurst, blockLen, 0, inStride_, 0};
    DataCopyPad(x, xGm_[inOffset], copyParams, padParams_);
    inQueue_.EnQue(x);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::CopyOut(
    int64_t offset, int64_t count)
{
    int64_t rowOffset =
        (offset + count) / padBlockNumInAxis_ * quantAxisSize_ + (offset + count) % padBlockNumInAxis_ * blockSize_;
    int64_t outOffset = nextOutRowOffset_ * outputPostAxisSize_;
    uint16_t outNBurst = needPadPostAxis_ ? rowOffset - nextOutRowOffset_ : 1;
    uint32_t outBlockLen =
        needPadPostAxis_ ? outputPostAxisSize_ : (rowOffset - nextOutRowOffset_) * outputPostAxisSize_;
    uint16_t scaleNBurst = needPadPostAxis_ ? count / 2 : 1;
    uint32_t scaleBlockLen = needPadPostAxis_ ? postAxisSize_ * DIGIT_TWO : count * postAxisSize_;
    int64_t scaleOffset = offset * postAxisSize_; // byte
    nextOutRowOffset_ = rowOffset;

    LocalTensor<uint8_t> y = outQueue_.DeQue<uint8_t>();
    DataCopyExtParams copyOutParams = {outNBurst, outBlockLen, outStride_, 0, 0};
    DataCopyPad(yGm_[outOffset], y, copyOutParams);
    outQueue_.FreeTensor(y);

    LocalTensor<uint8_t> mxScale = mxScaleQueue_.DeQue<uint8_t>();
    DataCopyExtParams copyScaleParams = {scaleNBurst, scaleBlockLen, scaleStride_, 0, 0};
    DataCopyPad(mxScaleGm_[scaleOffset], mxScale, copyScaleParams);
    mxScaleQueue_.FreeTensor(mxScale);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool needPadBlock, const bool needPadAxis, const bool canInterleave>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::SplitPreAxisCompute(
    int64_t offset, int64_t count)
{
    LocalTensor<DTYPE_X> x = inQueue_.DeQue<DTYPE_X>();
    LocalTensor<uint8_t> mxScale = mxScaleQueue_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> y = outQueue_.AllocTensor<uint8_t>();

    auto xAddr = (__ubuf__ DTYPE_X*)x.GetPhyAddr();
    auto mxScaleAddr = (__ubuf__ uint8_t*)mxScale.GetPhyAddr();
    auto yAddr = (__ubuf__ uint8_t*)y.GetPhyAddr();
    // NORMAL, NORMAL
    // NORMAL, TAIL (needPadAxis)
    // TAIL, PAD (needPadBlock)
    for (int64_t i = 0; i < count / DIGIT_TWO; ++i) {
        uint16_t loop0 = blockSize_;
        uint16_t loop1 = 0;
        if constexpr (needPadBlock || needPadAxis) { // all normal blocks
            int64_t lhsBlockIdx = offset + i * 2;
            bool isLhsNormal = lhsBlockIdx % padBlockNumInAxis_ < blockNumInAxis_ - 1;
            if (needPadBlock && !isLhsNormal) { // TAIL,PAD
                loop0 = 0;
                loop1 = tailBlockSize_;
            } else if (needPadAxis && isLhsNormal) {
                int64_t rhsBlockIdx = lhsBlockIdx + 1;
                bool isRhsNormal = rhsBlockIdx % padBlockNumInAxis_ < blockNumInAxis_ - 1;
                if (!isRhsNormal) { // NORMAL, TAIL
                    loop0 = tailBlockSize_;
                    loop1 = blockSize_ - tailBlockSize_;
                }
            }
        }
        Compute<canInterleave>(
            xAddr, xAddr + (loop0 + loop1) * alignedPostAxisSize_, mxScaleAddr, yAddr,
            yAddr + (loop0 + loop1) * alignedOutputPostAxisSize_, loop0, loop1);

        xAddr += (2 * loop0 + loop1) * alignedPostAxisSize_;
        yAddr += (2 * loop0 + loop1) * alignedOutputPostAxisSize_;
        mxScaleAddr += 2 * alignedPostAxisSize_;
    }

    inQueue_.FreeTensor(x);
    mxScaleQueue_.EnQue(mxScale);
    outQueue_.EnQue(y);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool canInterleave>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::Compute(
    __ubuf__ DTYPE_X* lhsXAddr, __ubuf__ DTYPE_X* rhsXAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* lhsYAddr,
    __ubuf__ uint8_t* rhsYAddr, uint16_t loop0, uint16_t loop1)
{
    __VEC_SCOPE__
    {
        ComputeRegisters lhsRegs;
        ComputeRegisters rhsRegs;
        AuxRegisters auxRegs;

        // Initialize constants and register tensors
        InitializeConstants<canInterleave>(auxRegs);

        ComputeMaxExponents<canInterleave>(lhsRegs, rhsRegs, auxRegs, lhsXAddr, rhsXAddr, loop0, loop1);

        // Compute MX scales and shared exponents
        ComputeScalesAndSharedExp<canInterleave>(lhsRegs, auxRegs, mxScaleAddr);
        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(
            (Reg::RegTensor<uint8_t>&)lhsRegs.mxScaleRegTensor, lhsRegs.mxScaleRegTensor);

        if constexpr (!canInterleave) {
            ComputeScalesAndSharedExp<canInterleave>(rhsRegs, auxRegs, mxScaleAddr);
            Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::HIGHEST>(
                (Reg::RegTensor<uint8_t>&)rhsRegs.mxScaleRegTensor, rhsRegs.mxScaleRegTensor);
            Reg::Or(
                lhsRegs.mxScaleRegTensor, lhsRegs.mxScaleRegTensor, rhsRegs.mxScaleRegTensor, auxRegs.p0);
        }

Reg::DataCopy(
            mxScaleAddr, (Reg::RegTensor<uint8_t>&)lhsRegs.mxScaleRegTensor, auxRegs.p2);

        QuantizeValues<canInterleave>(lhsRegs, rhsRegs, auxRegs, lhsXAddr, rhsXAddr, lhsYAddr, rhsYAddr, loop0, loop1);
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool canInterleave>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::InitializeConstants(AuxRegisters& regs)
{
    // Initialize mask registers
    regs.p0 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    regs.p1 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    uint32_t scaleMask = alignedPostAxisSize_ * DIGIT_TWO;
    regs.p2 = Reg::UpdateMask<uint8_t>(scaleMask);

    uint32_t outputMask = alignedOutputPostAxisSize_ * DIGIT_TWO;
    if constexpr (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value || IsSame<DTYPE_Y, fp4x2_e1m2_t>::value) {
        outputMask = alignedOutputPostAxisSize_ * DIGIT_FOUR;
    }
    regs.p3 = Reg::UpdateMask<uint8_t>(outputMask);

    // Initialize constant register tensors
    Reg::Duplicate(regs.maxEleRegTensor, MAX_EXP_FOR_BF16);
    Reg::Duplicate(regs.maxEleRegTensorHalf, HALF_INF);
    Reg::Duplicate(regs.fp8NanRegTensor, MAX_EXP_FOR_FP8);
    Reg::Duplicate(regs.biasRegTensor, EXP_BF16_BIAS);
    Reg::Duplicate(regs.zeroRegTensor, 0);
    Reg::Duplicate(regs.nanRegTensor, NAN_CUSTOMIZATION);
    Reg::Duplicate(regs.specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
    Reg::Duplicate(regs.bf16NegInfRegTensor, BF16_NEG_INF);
    Reg::Duplicate(regs.tgtMaxExpRegTensor, DTYPE_Y_MAX_EXP);
    Reg::Duplicate(regs.subNumForScale, subNumForScale_);

    Reg::Duplicate(regs.invMax, INV_DTYPE_MAX);
    Reg::Duplicate(regs.absForX, ABS_MASK_FOR_16BIT);
    Reg::Duplicate(regs.absForXFP32, ABS_MASK_FOR_32BIT);
    Reg::Duplicate(regs.manForFP32, MAN_FOR_FP32);
    Reg::Duplicate(regs.dstTypeMaxReg, invDstTypeMax_);

    if constexpr (IsSame<DTYPE_X, half>::value) {
        if constexpr (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value) {
            Reg::Duplicate(regs.maxExpFP32RegTensor, MAX_EXP_FOR_FP32);
            Reg::Duplicate(regs.negZeroRegTensor, NEG_ZERO);
        }
        if constexpr (IsSame<DTYPE_Y, fp4x2_e1m2_t>::value) {
            Reg::Duplicate(regs.negZeroRegTensor, NEG_ZERO);
        }
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const uint8_t initRHS>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::LoadData(
    ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ DTYPE_X* lhsXAddr,
    __ubuf__ DTYPE_X* rhsXAddr)
{
    if constexpr (IsSame<DTYPE_X, float>::value) {
        LoadDataFP32<initRHS>(lhsRegs, rhsRegs, lhsXAddr, rhsXAddr);
    } else {
        LoadDataNonFP32<initRHS>(lhsRegs, rhsRegs, lhsXAddr, rhsXAddr);
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const uint8_t initRHS>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::LoadDataFP32(
    ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, __ubuf__ DTYPE_X* lhsXAddr,
    __ubuf__ DTYPE_X* rhsXAddr)
{
    Reg::MaskReg pregAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait castTraitFP32toBF16Zero = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
    static constexpr Reg::CastTrait castTraitFP32toBF16One = {
        Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
    // lhsRegs.fp32RegTensor0: 1,3,5,7,...,127
    // lhsRegs.fp32RegTensor1: 2,4,6,8,...,128
    Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B32>(lhsRegs.fp32RegTensor0, lhsRegs.fp32RegTensor1, lhsXAddr); 
    Reg::Cast<bfloat16_t, float, castTraitFP32toBF16Zero>(lhsRegs.bf16RegTensor0, lhsRegs.fp32RegTensor0, pregAll32);
    Reg::Cast<bfloat16_t, float, castTraitFP32toBF16One>(lhsRegs.bf16RegTensor1, lhsRegs.fp32RegTensor1, pregAll32);
    Reg::Add(
        (Reg::RegTensor<uint16_t>&)lhsRegs.xRegTensor, (Reg::RegTensor<uint16_t>&)lhsRegs.bf16RegTensor0, 
        (Reg::RegTensor<uint16_t>&)lhsRegs.bf16RegTensor1, pregAll16);
    // lhsRegs.fp32RegTensor0: 1,2,3,4,...,64
    // lhsRegs.fp32RegTensor1: 65,66,67,...,128
    Reg::Interleave(lhsRegs.fp32RegTensor0, lhsRegs.fp32RegTensor1, lhsRegs.fp32RegTensor0, lhsRegs.fp32RegTensor1);
    if constexpr (initRHS == 1) {
        // rhsRegs.fp32RegTensor0: 129,131,133,...,255
        // rhsRegs.fp32RegTensor1: 130,132,134,...,256
        Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B32>(rhsRegs.fp32RegTensor0, rhsRegs.fp32RegTensor1, rhsXAddr); 
        Reg::Cast<bfloat16_t, float, castTraitFP32toBF16Zero>(rhsRegs.bf16RegTensor0, rhsRegs.fp32RegTensor0, pregAll32);
        Reg::Cast<bfloat16_t, float, castTraitFP32toBF16One>(rhsRegs.bf16RegTensor1, rhsRegs.fp32RegTensor1, pregAll32);
        Reg::Add(
            (Reg::RegTensor<uint16_t>&)rhsRegs.xRegTensor, (Reg::RegTensor<uint16_t>&)rhsRegs.bf16RegTensor0, 
            (Reg::RegTensor<uint16_t>&)rhsRegs.bf16RegTensor1, pregAll16);
        // rhsRegs.fp32RegTensor0: 129,130,131,...,192
        // rhsRegs.fp32RegTensor1: 193,194,195,...,256
        Reg::Interleave(rhsRegs.fp32RegTensor0, rhsRegs.fp32RegTensor1, rhsRegs.fp32RegTensor0, rhsRegs.fp32RegTensor1);
    } else if constexpr (initRHS == 2) {
        Reg::Duplicate((Reg::RegTensor<bfloat16_t>&)rhsRegs.xRegTensor, 0);
        Reg::Duplicate((Reg::RegTensor<float>&)rhsRegs.fp32RegTensor0, 0);
        Reg::Duplicate((Reg::RegTensor<float>&)rhsRegs.fp32RegTensor1, 0);
    }
    // lhsRegs.xRegTensor: 1,129,2,130,...,64,192
    // rhsRegs.xRegTensor: 65,193,...,128,256
    Reg::Interleave(lhsRegs.xRegTensor, rhsRegs.xRegTensor, lhsRegs.xRegTensor, rhsRegs.xRegTensor);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const uint8_t initRHS>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::LoadDataNonFP32(
    ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, __ubuf__ DTYPE_X* lhsXAddr,
    __ubuf__ DTYPE_X* rhsXAddr)
{
    // lhsRegs.xRegTensor: 1,2,3,4,...,128
    DataCopy((Reg::RegTensor<xDtype>&)lhsRegs.xRegTensor, lhsXAddr);
    if constexpr (initRHS == 1) {
        // rhsRegs.xRegTensor: 129,130,...,256
        DataCopy((Reg::RegTensor<xDtype>&)rhsRegs.xRegTensor, rhsXAddr);
    } else if constexpr (initRHS == 2) {
        Reg::Duplicate((Reg::RegTensor<xDtype>&)rhsRegs.xRegTensor, 0);
    }
    // lhsRegs.xRegTensor: 1,129,2,130,...,64,192
    // rhsRegs.xRegTensor: 65,193,...,128,256
    Reg::Interleave(lhsRegs.xRegTensor, rhsRegs.xRegTensor, lhsRegs.xRegTensor, rhsRegs.xRegTensor);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeMax(
    ComputeRegisters& reg, AuxRegisters& auxRegs)
{
    if constexpr (calcMode == ModeZero) {
        ComputeMaxModeZero(reg, auxRegs);
    } else if constexpr (IsSame<DTYPE_X, float>::value) {
        ComputeMaxFP32(reg, auxRegs);
    } else {
        ComputeMaxNonFP32(reg, auxRegs);
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeMaxModeZero(
    ComputeRegisters& reg, AuxRegisters& auxRegs)
{
    static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
        Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
    // scaleAlg只需要计算指数位，所以float当场bf16计算也没问题
    if constexpr (IsSame<DTYPE_X, half>::value) {
        Reg::And(
            reg.expRegTensor, (Reg::RegTensor<uint16_t>&)reg.xRegTensor, auxRegs.maxEleRegTensorHalf,
            auxRegs.p0);
        Reg::CompareScalar<uint16_t, CMPMODE::EQ>(
            auxRegs.infMask, (Reg::RegTensor<uint16_t>&)reg.expRegTensor, HALF_INF, auxRegs.p0);
        Reg::Cast<bfloat16_t, DTYPE_X, castTraitHalf2Bf16>(
            (Reg::RegTensor<bfloat16_t>&)reg.expRegTensor,
            (Reg::RegTensor<DTYPE_X>&)reg.xRegTensor, auxRegs.p0);
        Reg::Select<uint16_t>(
            (Reg::RegTensor<uint16_t>&)reg.expRegTensor, auxRegs.maxEleRegTensor,
            (Reg::RegTensor<uint16_t>&)reg.expRegTensor, auxRegs.infMask);
        Reg::And(
            reg.expRegTensor, (Reg::RegTensor<uint16_t>&)reg.expRegTensor, auxRegs.maxEleRegTensor,
            auxRegs.p0);
    } else {
        Reg::And(
            reg.expRegTensor, (Reg::RegTensor<uint16_t>&)reg.xRegTensor, auxRegs.maxEleRegTensor,
            auxRegs.p0);
    }
    Reg::Max(reg.expMaxRegTensor, reg.expMaxRegTensor, reg.expRegTensor, auxRegs.p0);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeMaxFP32(
    ComputeRegisters& reg, AuxRegisters& auxRegs)
{
    Reg::And((Reg::RegTensor<uint32_t>&)reg.fp32RegTensor0, (Reg::RegTensor<uint32_t>&)reg.fp32RegTensor0, auxRegs.absForXFP32, auxRegs.p1);
    Reg::And((Reg::RegTensor<uint32_t>&)reg.fp32RegTensor1, (Reg::RegTensor<uint32_t>&)reg.fp32RegTensor1, auxRegs.absForXFP32, auxRegs.p1);
    Reg::Max(reg.absMaxFP32RegTensor0, reg.absMaxFP32RegTensor0, (Reg::RegTensor<uint32_t>&)reg.fp32RegTensor0, auxRegs.p1);
    Reg::Max(reg.absMaxFP32RegTensor1, reg.absMaxFP32RegTensor1, (Reg::RegTensor<uint32_t>&)reg.fp32RegTensor1, auxRegs.p1);
    Reg::And(reg.expRegTensor, (Reg::RegTensor<uint16_t>&)reg.xRegTensor, auxRegs.absForX, auxRegs.p0);
    Reg::Max(reg.absMaxRegTensor, reg.absMaxRegTensor, reg.expRegTensor, auxRegs.p0);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeMaxNonFP32(
    ComputeRegisters& reg, AuxRegisters& auxRegs)
{
    static constexpr Reg::CastTrait castTraitCublsHalf2Bf16 = {
        Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::And(
        reg.expRegTensor, (Reg::RegTensor<uint16_t>&)reg.xRegTensor, auxRegs.absForX, auxRegs.p0);
    if constexpr (calcMode == ModeTwo && (IsSame<DTYPE_X, half>::value)) {
        Reg::Cast<bfloat16_t, DTYPE_X, castTraitCublsHalf2Bf16>(
            (Reg::RegTensor<bfloat16_t>&)reg.expRegTensor,
            (Reg::RegTensor<DTYPE_X>&)reg.expRegTensor, auxRegs.p0);
    }
    Reg::Max(reg.absMaxRegTensor, reg.absMaxRegTensor, reg.expRegTensor, auxRegs.p0);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::InitFP32MaxRegs(
    ComputeRegisters& regs)
{
    Reg::Duplicate(regs.expMaxFP32RegTensor0, 0);
    Reg::Duplicate(regs.expMaxFP32RegTensor1, 0);
    Reg::Duplicate(regs.absMaxFP32RegTensor0, 0);
    Reg::Duplicate(regs.absMaxFP32RegTensor1, 0);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool canInterleave>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeMaxExponents(
    ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ DTYPE_X* lhsXAddr,
    __ubuf__ DTYPE_X* rhsXAddr, uint16_t loop0, uint16_t loop1)
{
    Reg::Duplicate(lhsRegs.expMaxRegTensor, 0);
    Reg::Duplicate(lhsRegs.absMaxRegTensor, 0);
    if constexpr (IsSame<DTYPE_X, float>::value) {
        InitFP32MaxRegs(lhsRegs);
    }
    if constexpr (!canInterleave) {
        Reg::Duplicate(rhsRegs.expMaxRegTensor, 0);
        Reg::Duplicate(rhsRegs.absMaxRegTensor, 0);
        if constexpr (IsSame<DTYPE_X, float>::value) {
            InitFP32MaxRegs(rhsRegs);
        }
    }

    uint16_t xOffset0 = 0;
    for (uint16_t i = 0; i < loop0; ++i) {
        LoadData<1>(
            lhsRegs, rhsRegs, auxRegs, lhsXAddr + xOffset0 * alignedPostAxisSize_,
            rhsXAddr + xOffset0 * alignedPostAxisSize_);
        ComputeMax(lhsRegs, auxRegs);
        if constexpr (!canInterleave) {
            ComputeMax(rhsRegs, auxRegs);
        }
        xOffset0++;
    }

    for (uint16_t i = 0; i < loop1; ++i) {
        LoadData<2>(lhsRegs, rhsRegs, auxRegs, lhsXAddr + xOffset0 * alignedPostAxisSize_, nullptr);
        ComputeMax(lhsRegs, auxRegs);
        if constexpr (!canInterleave) {
            ComputeMax(rhsRegs, auxRegs);
        }
        xOffset0++;
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool canInterleave>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeScalesAndSharedExp(
    ComputeRegisters& Regs, AuxRegisters& auxRegs, __ubuf__ uint8_t* mxScaleAddr)
{
    if constexpr (calcMode == ModeOne || calcMode == ModeThree) {
        ComputeScaleFromAbsMax<false>(
            Regs, auxRegs, Regs.maxFP32RegTensor0, Regs.mxScaleFP32RegTensor0, Regs.mxScaleFP32Add1RegTensor0,
            Regs.mxScaleRegTensor);
        ComputeScaleFromAbsMax<true>(
            Regs, auxRegs, Regs.maxFP32RegTensor1, Regs.mxScaleFP32RegTensor1, Regs.mxScaleFP32Add1RegTensor1,
            Regs.mxScaleRegTensor1);

        Reg::Interleave(
            Regs.mxScaleRegTensor, Regs.mxScaleRegTensor1, Regs.mxScaleRegTensor, Regs.mxScaleRegTensor1);
        Reg::ShiftLefts(Regs.expMaxRegTensor, Regs.mxScaleRegTensor, SHR_NUM_FOR_BF16, auxRegs.p0);
        // Calculate 1/scale
        Reg::Compare<uint16_t, CMPMODE::EQ>(
            auxRegs.infMask, Regs.expMaxRegTensor, auxRegs.maxEleRegTensor, auxRegs.p0);
        Reg::Compare<uint16_t, CMPMODE::EQ>(
            auxRegs.specialMask, Regs.expMaxRegTensor, auxRegs.biasRegTensor, auxRegs.p0);
        Reg::Sub(Regs.expMaxRegTensor, auxRegs.biasRegTensor, Regs.expMaxRegTensor, auxRegs.p0);
        Reg::Select<uint16_t>(
            Regs.expMaxRegTensor, auxRegs.nanRegTensor, Regs.expMaxRegTensor, auxRegs.infMask);
        Reg::Select<uint16_t>(
            Regs.expMaxRegTensor, auxRegs.specialExpRegTensor, Regs.expMaxRegTensor, auxRegs.specialMask);
    } else {
        if constexpr (calcMode == ModeTwo) {
            Reg::And(Regs.expMaxRegTensor, Regs.absMaxRegTensor, auxRegs.maxEleRegTensor, auxRegs.p0);
            Reg::Compare<uint16_t, CMPMODE::EQ>(
                auxRegs.infMask, Regs.expMaxRegTensor, auxRegs.maxEleRegTensor, auxRegs.p0);
            Reg::Compare<uint16_t, CMPMODE::LT>(
                auxRegs.specialMask, Regs.expMaxRegTensor, auxRegs.tgtMaxExpRegTensor, auxRegs.p0);

            Reg::Sub(Regs.expMaxRegTensor, Regs.absMaxRegTensor, auxRegs.subNumForScale, auxRegs.p0);
            Reg::Select<uint16_t>(
                Regs.expMaxRegTensor, auxRegs.zeroRegTensor, Regs.expMaxRegTensor, auxRegs.specialMask);
            Reg::ShiftRights(Regs.mxScaleRegTensor, Regs.expMaxRegTensor, SHR_NUM_FOR_BF16, auxRegs.p0);

            Reg::Select<uint16_t>(
                Regs.mxScaleRegTensor, auxRegs.fp8NanRegTensor, Regs.mxScaleRegTensor, auxRegs.infMask);
            Reg::And(Regs.expMaxRegTensor, Regs.expMaxRegTensor, auxRegs.maxEleRegTensor, auxRegs.p0);
        } else {
            Reg::Compare<uint16_t, CMPMODE::EQ>(
                auxRegs.infMask, Regs.expMaxRegTensor, auxRegs.maxEleRegTensor, auxRegs.p0);
            Reg::Compare<uint16_t, CMPMODE::LT>(
                auxRegs.specialMask, Regs.expMaxRegTensor, auxRegs.tgtMaxExpRegTensor, auxRegs.p0);

            Reg::Sub(Regs.expMaxRegTensor, Regs.expMaxRegTensor, auxRegs.subNumForScale, auxRegs.p0);
            Reg::Select<uint16_t>(
                Regs.expMaxRegTensor, auxRegs.zeroRegTensor, Regs.expMaxRegTensor, auxRegs.specialMask);
            Reg::ShiftRights(Regs.mxScaleRegTensor, Regs.expMaxRegTensor, SHR_NUM_FOR_BF16, auxRegs.p0);

            Reg::Select<uint16_t>(
                Regs.mxScaleRegTensor, auxRegs.fp8NanRegTensor, Regs.mxScaleRegTensor, auxRegs.infMask);
        }
        // Calculate 1/scale
        Reg::Compare<uint16_t, CMPMODE::EQ>(
            auxRegs.zeroMask, Regs.expMaxRegTensor, auxRegs.zeroRegTensor, auxRegs.p0);
        Reg::Compare<uint16_t, CMPMODE::EQ>(
            auxRegs.specialMask, Regs.expMaxRegTensor, auxRegs.biasRegTensor, auxRegs.p0);
        Reg::Sub(Regs.expMaxRegTensor, auxRegs.biasRegTensor, Regs.expMaxRegTensor, auxRegs.p0);
        Reg::Select<uint16_t>(
            Regs.expMaxRegTensor, auxRegs.nanRegTensor, Regs.expMaxRegTensor, auxRegs.infMask);
        Reg::Select<uint16_t>(
            Regs.expMaxRegTensor, auxRegs.zeroRegTensor, Regs.expMaxRegTensor, auxRegs.zeroMask);
        Reg::Select<uint16_t>(
            Regs.expMaxRegTensor, auxRegs.specialExpRegTensor, Regs.expMaxRegTensor, auxRegs.specialMask);
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool isEven>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeScaleFromAbsMax(
    ComputeRegisters& Regs, AuxRegisters& auxRegs, Reg::RegTensor<float>& maxFP32Reg,
    Reg::RegTensor<uint32_t>& mxScaleFP32Reg, Reg::RegTensor<uint32_t>& mxScaleFP32Add1Reg,
    Reg::RegTensor<uint16_t>& mxScaleReg)
{
    if constexpr (IsSame<DTYPE_X, float>::value) {
        ComputeScaleFromAbsMaxFP32<isEven>(Regs, auxRegs, maxFP32Reg, mxScaleFP32Reg, mxScaleFP32Add1Reg, mxScaleReg);
    } else {
        ComputeScaleFromAbsMaxNonFP32<isEven>(Regs, auxRegs, maxFP32Reg, mxScaleFP32Reg, mxScaleFP32Add1Reg, mxScaleReg);
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool isEven>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeScaleFromAbsMaxFP32(
    ComputeRegisters& Regs, AuxRegisters& auxRegs, Reg::RegTensor<float>& maxFP32Reg,
    Reg::RegTensor<uint32_t>& mxScaleFP32Reg, Reg::RegTensor<uint32_t>& mxScaleFP32Add1Reg,
    Reg::RegTensor<uint16_t>& mxScaleReg)
{
    if constexpr (isEven) {
        Reg::Move((Reg::RegTensor<uint32_t>&)maxFP32Reg, Regs.absMaxFP32RegTensor0, auxRegs.p1);
    } else {
        Reg::Move((Reg::RegTensor<uint32_t>&)maxFP32Reg, Regs.absMaxFP32RegTensor1, auxRegs.p1);
    }

    if constexpr (calcMode == ModeOne) {
        Reg::Mul(maxFP32Reg, maxFP32Reg, (Reg::RegTensor<float>&)auxRegs.invMax, auxRegs.p1);
    } else {
        Reg::Mul(maxFP32Reg, maxFP32Reg, auxRegs.dstTypeMaxReg, auxRegs.p1);
    }

    Reg::ShiftRights(
        mxScaleFP32Reg, (Reg::RegTensor<uint32_t>&)maxFP32Reg, SHR_NUM_FOR_FP32, auxRegs.p1);
    Reg::And(
        (Reg::RegTensor<uint32_t>&)maxFP32Reg, (Reg::RegTensor<uint32_t>&)maxFP32Reg,
        (Reg::RegTensor<uint32_t>&)auxRegs.manForFP32, auxRegs.p1);

    Reg::CompareScalar<uint32_t, CMPMODE::GT>(
        auxRegs.p4, (Reg::RegTensor<uint32_t>&)mxScaleFP32Reg, NUMBER_ZERO, auxRegs.p1);
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(
        auxRegs.p5, (Reg::RegTensor<uint32_t>&)mxScaleFP32Reg, NUMBER_TWO_FIVE_FOUR, auxRegs.p1);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(
        auxRegs.p6, (Reg::RegTensor<uint32_t>&)maxFP32Reg, NUMBER_ZERO, auxRegs.p1);
    Reg::MaskAnd(auxRegs.p4, auxRegs.p4, auxRegs.p5, auxRegs.p1);
    Reg::MaskAnd(auxRegs.p4, auxRegs.p4, auxRegs.p6, auxRegs.p1);

    if constexpr (calcMode == ModeOne) {
        Reg::CompareScalar<uint32_t, CMPMODE::EQ>(
            auxRegs.p5, (Reg::RegTensor<uint32_t>&)mxScaleFP32Reg, NUMBER_ZERO, auxRegs.p1);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(
            auxRegs.p6, (Reg::RegTensor<uint32_t>&)maxFP32Reg, NUMBER_HALF, auxRegs.p1);
        Reg::MaskAnd(auxRegs.p5, auxRegs.p5, auxRegs.p6, auxRegs.p1);
        Reg::MaskXor(auxRegs.p4, auxRegs.p4, auxRegs.p5, auxRegs.p1);
    }

    Reg::Adds(mxScaleFP32Add1Reg, mxScaleFP32Reg, 1, auxRegs.p4);
    Reg::Select(mxScaleFP32Reg, mxScaleFP32Add1Reg, mxScaleFP32Reg, auxRegs.p4);

    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(mxScaleReg, mxScaleFP32Reg);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool isEven>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ComputeScaleFromAbsMaxNonFP32(
    ComputeRegisters& Regs, AuxRegisters& auxRegs, Reg::RegTensor<float>& maxFP32Reg,
    Reg::RegTensor<uint32_t>& mxScaleFP32Reg, Reg::RegTensor<uint32_t>& mxScaleFP32Add1Reg,
    Reg::RegTensor<uint16_t>& mxScaleReg)
{
    if constexpr (isEven) {
        static constexpr Reg::CastTrait castTraitOne = {
            Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        Reg::Cast<float, DTYPE_X, castTraitOne>(
            maxFP32Reg, (Reg::RegTensor<DTYPE_X>&)Regs.absMaxRegTensor, auxRegs.p0);
    } else {
        static constexpr Reg::CastTrait castTraitZero = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        Reg::Cast<float, DTYPE_X, castTraitZero>(
            maxFP32Reg, (Reg::RegTensor<DTYPE_X>&)Regs.absMaxRegTensor, auxRegs.p0);
    }

    if constexpr (calcMode == ModeOne) {
        Reg::Mul(maxFP32Reg, maxFP32Reg, (Reg::RegTensor<float>&)auxRegs.invMax, auxRegs.p1);
    } else {
        Reg::Mul(maxFP32Reg, maxFP32Reg, auxRegs.dstTypeMaxReg, auxRegs.p1);
    }

    Reg::ShiftRights(
        mxScaleFP32Reg, (Reg::RegTensor<uint32_t>&)maxFP32Reg, SHR_NUM_FOR_FP32, auxRegs.p1);
    Reg::And(
        (Reg::RegTensor<uint32_t>&)maxFP32Reg, (Reg::RegTensor<uint32_t>&)maxFP32Reg,
        (Reg::RegTensor<uint32_t>&)auxRegs.manForFP32, auxRegs.p1);

    Reg::CompareScalar<uint32_t, CMPMODE::GT>(
        auxRegs.p4, (Reg::RegTensor<uint32_t>&)mxScaleFP32Reg, NUMBER_ZERO, auxRegs.p1);
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(
        auxRegs.p5, (Reg::RegTensor<uint32_t>&)mxScaleFP32Reg, NUMBER_TWO_FIVE_FOUR, auxRegs.p1);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(
        auxRegs.p6, (Reg::RegTensor<uint32_t>&)maxFP32Reg, NUMBER_ZERO, auxRegs.p1);
    Reg::MaskAnd(auxRegs.p4, auxRegs.p4, auxRegs.p5, auxRegs.p1);
    Reg::MaskAnd(auxRegs.p4, auxRegs.p4, auxRegs.p6, auxRegs.p1);

    if constexpr (calcMode == ModeOne) {
        Reg::CompareScalar<uint32_t, CMPMODE::EQ>(
            auxRegs.p5, (Reg::RegTensor<uint32_t>&)mxScaleFP32Reg, NUMBER_ZERO, auxRegs.p1);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(
            auxRegs.p6, (Reg::RegTensor<uint32_t>&)maxFP32Reg, NUMBER_HALF, auxRegs.p1);
        Reg::MaskAnd(auxRegs.p5, auxRegs.p5, auxRegs.p6, auxRegs.p1);
        Reg::MaskXor(auxRegs.p4, auxRegs.p4, auxRegs.p5, auxRegs.p1);
    }

    Reg::Adds(mxScaleFP32Add1Reg, mxScaleFP32Reg, 1, auxRegs.p4);
    Reg::Select(mxScaleFP32Reg, mxScaleFP32Add1Reg, mxScaleFP32Reg, auxRegs.p4);

    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(mxScaleReg, mxScaleFP32Reg);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool canInterleave>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::QuantizeValues(
    ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ DTYPE_X* lhsXAddr,
    __ubuf__ DTYPE_X* rhsXAddr, __ubuf__ uint8_t* lhsYAddr, __ubuf__ uint8_t* rhsYAddr, uint16_t loop0, uint16_t loop1)
{
    uint16_t xOffset1 = 0;
    for (uint16_t i = 0; i < loop0; ++i) {
        LoadData<1>(
            lhsRegs, rhsRegs, auxRegs, lhsXAddr + xOffset1 * alignedPostAxisSize_,
            rhsXAddr + xOffset1 * alignedPostAxisSize_);
        if constexpr (
            IsSame<DTYPE_X, half>::value || IsSame<DTYPE_X, float>::value || IsSame<DTYPE_Y, fp8_e4m3fn_t>::value ||
            IsSame<DTYPE_Y, fp8_e5m2_t>::value) {
            ProcessFP32Quantization<canInterleave, true>(
                lhsRegs, rhsRegs, auxRegs, lhsYAddr + xOffset1 * alignedOutputPostAxisSize_,
                rhsYAddr + xOffset1 * alignedOutputPostAxisSize_);
        } else {
            ProcessBF16ToFP4Quantization<canInterleave, true>(
                lhsRegs, rhsRegs, auxRegs, lhsYAddr + xOffset1 * alignedOutputPostAxisSize_,
                rhsYAddr + xOffset1 * alignedOutputPostAxisSize_);
        }
        xOffset1++;
    }
    for (uint16_t i = 0; i < loop1; ++i) {
        LoadData<0>(
            lhsRegs, rhsRegs, auxRegs, lhsXAddr + xOffset1 * alignedPostAxisSize_,
            rhsXAddr + xOffset1 * alignedPostAxisSize_);
        if constexpr (
            IsSame<DTYPE_X, half>::value || IsSame<DTYPE_X, float>::value || IsSame<DTYPE_Y, fp8_e4m3fn_t>::value ||
            IsSame<DTYPE_Y, fp8_e5m2_t>::value) {
            ProcessFP32Quantization<canInterleave, false>(
                lhsRegs, rhsRegs, auxRegs, lhsYAddr + xOffset1 * alignedOutputPostAxisSize_,
                rhsYAddr + xOffset1 * alignedOutputPostAxisSize_);
        } else {
            ProcessBF16ToFP4Quantization<canInterleave, false>(
                lhsRegs, rhsRegs, auxRegs, lhsYAddr + xOffset1 * alignedOutputPostAxisSize_,
                rhsYAddr + xOffset1 * alignedOutputPostAxisSize_);
        }
        xOffset1++;
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool canInterleave, const bool withRHS>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ProcessFP32Quantization(
    ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ uint8_t* lhsYAddr,
    __ubuf__ uint8_t* rhsYAddr)
{
    static constexpr Reg::CastTrait castTraitZero = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castTraitOne = {
        Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    Reg::Cast<float, bfloat16_t, castTraitZero>(
        lhsRegs.expFP32RegTensor0, (Reg::RegTensor<bfloat16_t>&)lhsRegs.expMaxRegTensor,
        auxRegs.p0);
    Reg::Cast<float, bfloat16_t, castTraitOne>(
        rhsRegs.expFP32RegTensor0, (Reg::RegTensor<bfloat16_t>&)lhsRegs.expMaxRegTensor,
        auxRegs.p0);
    if constexpr (!canInterleave) {
        Reg::Cast<float, bfloat16_t, castTraitZero>(
            lhsRegs.expFP32RegTensor1, (Reg::RegTensor<bfloat16_t>&)rhsRegs.expMaxRegTensor,
            auxRegs.p0);
        Reg::Cast<float, bfloat16_t, castTraitOne>(
            rhsRegs.expFP32RegTensor1, (Reg::RegTensor<bfloat16_t>&)rhsRegs.expMaxRegTensor,
            auxRegs.p0);
    }

    if constexpr (!IsSame<DTYPE_X, float>::value) {
        Reg::Cast<float, DTYPE_X, castTraitZero>(lhsRegs.fp32RegTensor0, (Reg::RegTensor<DTYPE_X>&)lhsRegs.xRegTensor, auxRegs.p0);
    }
    Reg::Mul(lhsRegs.fp32RegTensor0, lhsRegs.fp32RegTensor0, lhsRegs.expFP32RegTensor0, auxRegs.p1);
    if constexpr (withRHS) {
        if constexpr (!IsSame<DTYPE_X, float>::value) {
            Reg::Cast<float, DTYPE_X, castTraitOne>(rhsRegs.fp32RegTensor0, (Reg::RegTensor<DTYPE_X>&)lhsRegs.xRegTensor, auxRegs.p0);
        }
        Reg::Mul(rhsRegs.fp32RegTensor0, rhsRegs.fp32RegTensor0, rhsRegs.expFP32RegTensor0, auxRegs.p1);
    }
    if constexpr (!canInterleave) {
        if constexpr (!IsSame<DTYPE_X, float>::value) {
            Reg::Cast<float, DTYPE_X, castTraitZero>(lhsRegs.fp32RegTensor1, (Reg::RegTensor<DTYPE_X>&)rhsRegs.xRegTensor, auxRegs.p0);
        }
        Reg::Mul(lhsRegs.fp32RegTensor1, lhsRegs.fp32RegTensor1, lhsRegs.expFP32RegTensor1, auxRegs.p1);
        if constexpr (withRHS) {
            if constexpr (!IsSame<DTYPE_X, float>::value) {
                Reg::Cast<float, DTYPE_X, castTraitOne>(
                    rhsRegs.fp32RegTensor1, (Reg::RegTensor<DTYPE_X>&)rhsRegs.xRegTensor, auxRegs.p0);
            }
            Reg::Mul(
                rhsRegs.fp32RegTensor1, rhsRegs.fp32RegTensor1, rhsRegs.expFP32RegTensor1, auxRegs.p1);
        }
    }

    if constexpr (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value || IsSame<DTYPE_Y, fp4x2_e1m2_t>::value) {
        ProcessFP4QuantizationFromFP32<canInterleave>(lhsRegs, auxRegs, lhsYAddr);
        if constexpr (withRHS) {
            ProcessFP4QuantizationFromFP32<canInterleave>(rhsRegs, auxRegs, rhsYAddr);
        }
    } else {
        ProcessFP8QuantizationFromFP32<canInterleave>(lhsRegs, auxRegs, lhsYAddr);
        if constexpr (withRHS) {
            ProcessFP8QuantizationFromFP32<canInterleave>(rhsRegs, auxRegs, rhsYAddr);
        }
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
template <const bool canInterleave, const bool withRHS>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ProcessBF16ToFP4Quantization(
    ComputeRegisters& lhsRegs, ComputeRegisters& rhsRegs, AuxRegisters& auxRegs, __ubuf__ uint8_t* lhsYAddr,
    __ubuf__ uint8_t* rhsYAddr)
{
    static constexpr Reg::CastTrait castTraitDownZero = {
        Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
        roundMode};

    Reg::Mul(
        (Reg::RegTensor<DTYPE_X>&)lhsRegs.xRegTensor, (Reg::RegTensor<DTYPE_X>&)lhsRegs.xRegTensor, (Reg::RegTensor<DTYPE_X>&)lhsRegs.expMaxRegTensor,
        auxRegs.p0);
    if constexpr (!canInterleave) {
        Reg::Mul(
            (Reg::RegTensor<DTYPE_X>&)rhsRegs.xRegTensor, (Reg::RegTensor<DTYPE_X>&)rhsRegs.xRegTensor, (Reg::RegTensor<DTYPE_X>&)rhsRegs.expMaxRegTensor,
            auxRegs.p0);
    }
    Reg::DeInterleave(lhsRegs.xRegTensor, rhsRegs.xRegTensor, lhsRegs.xRegTensor, rhsRegs.xRegTensor);
    Reg::Cast<DTYPE_Y, bfloat16_t, castTraitDownZero>(
        lhsRegs.yRegTensor, (Reg::RegTensor<bfloat16_t>&)lhsRegs.xRegTensor, auxRegs.p0);
    DataCopy<uint8_t, Reg::StoreDist::DIST_PACK4_B32>(
        lhsYAddr, (Reg::RegTensor<uint8_t>&)lhsRegs.yRegTensor, auxRegs.p3);
    if constexpr (withRHS) {
        Reg::Cast<DTYPE_Y, bfloat16_t, castTraitDownZero>(
            rhsRegs.yRegTensor, (Reg::RegTensor<bfloat16_t>&)rhsRegs.xRegTensor, auxRegs.p0);
        DataCopy<uint8_t, Reg::StoreDist::DIST_PACK4_B32>(
            rhsYAddr, (Reg::RegTensor<uint8_t>&)rhsRegs.yRegTensor, auxRegs.p3);
    }
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
// Helper function for FP4 quantization from FP32
template <const bool canInterleave>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ProcessFP4QuantizationFromFP32(
    ComputeRegisters& regs, AuxRegisters& auxRegs, __ubuf__ uint8_t* yAddr)
{
    static constexpr Reg::CastTrait castTraitDownZero = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING, roundMode};
    static constexpr Reg::CastTrait castTraitDownZeroBF16 = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
        Reg::MaskMergeMode::ZEROING, roundMode};

    PreProcessFP32(regs.fp32RegTensor0, auxRegs);

    Reg::Cast<bfloat16_t, float, castTraitDownZeroBF16>(
        (Reg::RegTensor<bfloat16_t>&)regs.u16RegTensor, regs.fp32RegTensor0, auxRegs.p1);
    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
        regs.u16RegTensor, (Reg::RegTensor<uint32_t>&)regs.u16RegTensor);

    if constexpr (!canInterleave) {
        PreProcessFP32(regs.fp32RegTensor1, auxRegs);

        Reg::Cast<bfloat16_t, float, castTraitDownZeroBF16>(
            (Reg::RegTensor<bfloat16_t>&)regs.yRegTensor, regs.fp32RegTensor1, auxRegs.p1);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::HIGHEST>(
            (Reg::RegTensor<uint16_t>&)regs.yRegTensor,
            (Reg::RegTensor<uint32_t>&)regs.yRegTensor);

        Reg::Or<uint16_t>(
            (Reg::RegTensor<uint16_t>&)regs.u16RegTensor,
            (Reg::RegTensor<uint16_t>&)regs.u16RegTensor,
            (Reg::RegTensor<uint16_t>&)regs.yRegTensor, auxRegs.p0);
    }

    Reg::Cast<DTYPE_Y, bfloat16_t, castTraitDownZero>(
        regs.yRegTensor, (Reg::RegTensor<bfloat16_t>&)regs.u16RegTensor, auxRegs.p0);
    DataCopy<uint8_t, Reg::StoreDist::DIST_PACK4_B32>(
        yAddr, (Reg::RegTensor<uint8_t>&)regs.yRegTensor, auxRegs.p3);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
// Helper function for FP8 quantization from FP32
template <const bool canInterleave>
__aicore__ inline void
DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::ProcessFP8QuantizationFromFP32(
    ComputeRegisters& regs, AuxRegisters& auxRegs, __ubuf__ uint8_t* yAddr)
{
    static constexpr Reg::CastTrait castTraitDownZero = {
        Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT};

    Reg::Cast<DTYPE_Y, float, castTraitDownZero>(regs.yRegTensor, regs.fp32RegTensor0, auxRegs.p1);
    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
        (Reg::RegTensor<uint16_t>&)regs.yRegTensor,
        (Reg::RegTensor<uint32_t>&)regs.yRegTensor);

    if constexpr (!canInterleave) {
        Reg::Cast<DTYPE_Y, float, castTraitDownZero>(
            (Reg::RegTensor<DTYPE_Y>&)regs.u16RegTensor, regs.fp32RegTensor1, auxRegs.p1);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::HIGHEST>(
            regs.u16RegTensor, (Reg::RegTensor<uint32_t>&)regs.u16RegTensor);

        Reg::Or<uint16_t>(
            (Reg::RegTensor<uint16_t>&)regs.yRegTensor, regs.u16RegTensor,
            (Reg::RegTensor<uint16_t>&)regs.yRegTensor, auxRegs.p0);
    }
    DataCopy<uint8_t, Reg::StoreDist::DIST_PACK_B16>(
        yAddr, (Reg::RegTensor<uint8_t>&)regs.yRegTensor, auxRegs.p3);
}

template <typename xDtype, typename yDtype, RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeSmallTail<xDtype, yDtype, roundMode, calcMode>::PreProcessFP32(
    Reg::RegTensor<float>& in, AuxRegisters& auxRegs)
{
    Reg::Compare<int32_t, CMPMODE::EQ>(
        /*negzero*/ auxRegs.negInfMask, (Reg::RegTensor<int32_t>&)in, auxRegs.negZeroRegTensor,
        auxRegs.p1);
    if constexpr (IsSame<DTYPE_Y, fp4x2_e1m2_t>::value) {
        Reg::Muls(in, in, FOUR, auxRegs.p1);
        Reg::CompareScalar<float, CMPMODE::LT>(/*negvalue*/ auxRegs.specialMask, in, 0, auxRegs.p1);
        Reg::Truncate<float, roundMode>(in, in, auxRegs.p1);
        Reg::Muls(in, in, ONE_FOURTH, auxRegs.p1);
    } else { // fp4x2_e2m1
        Reg::And(
            auxRegs.expFP32RegTensor0, (Reg::RegTensor<int32_t>&)in, auxRegs.maxExpFP32RegTensor,
            auxRegs.p1);
        Reg::ShiftRights(
            auxRegs.expFP32RegTensor0, auxRegs.expFP32RegTensor0, SHR_NUM_FOR_FP32, auxRegs.p1);
        Reg::Adds(auxRegs.expFP32RegTensor0, auxRegs.expFP32RegTensor0, FP32_BIAS_NEG, auxRegs.p1);
        Reg::Maxs(auxRegs.expFP32RegTensor0, auxRegs.expFP32RegTensor0, 0, auxRegs.p1);
        Reg::Adds(auxRegs.expFP32RegTensor0, auxRegs.expFP32RegTensor0, NEG_ONE, auxRegs.p1);
        Reg::Muls(auxRegs.expFP32RegTensor1, auxRegs.expFP32RegTensor0, NEG_ONE, auxRegs.p1);
        Reg::Adds(auxRegs.expFP32RegTensor1, auxRegs.expFP32RegTensor1, FP32_BIAS, auxRegs.p1);
        Reg::ShiftLefts(
            auxRegs.expFP32RegTensor1, auxRegs.expFP32RegTensor1, SHR_NUM_FOR_FP32, auxRegs.p1);

        Reg::Mul(in, in, (Reg::RegTensor<float>&)auxRegs.expFP32RegTensor1, auxRegs.p1);
        Reg::Adds(auxRegs.expFP32RegTensor0, auxRegs.expFP32RegTensor0, FP32_BIAS, auxRegs.p1);
        Reg::ShiftLefts(
            auxRegs.expFP32RegTensor0, auxRegs.expFP32RegTensor0, SHR_NUM_FOR_FP32, auxRegs.p1);
        Reg::CompareScalar<float, CMPMODE::LT>(/*negvalue*/ auxRegs.specialMask, in, 0, auxRegs.p1);
        Reg::Truncate<float, roundMode>(in, in, auxRegs.p1);
        Reg::Mul(in, in, (Reg::RegTensor<float>&)auxRegs.expFP32RegTensor0, auxRegs.p1);
    }
    Reg::CompareScalar<float, CMPMODE::EQ>(auxRegs.zeroMask, in, 0, auxRegs.p1);
    Reg::MaskAnd(auxRegs.zeroMask, auxRegs.specialMask, auxRegs.zeroMask, auxRegs.p1);
    Reg::MaskOr(auxRegs.zeroMask, auxRegs.negInfMask, auxRegs.zeroMask, auxRegs.p1);
    Reg::Select<int32_t>(
        (Reg::RegTensor<int32_t>&)in, auxRegs.negZeroRegTensor,
        (Reg::RegTensor<int32_t>&)in, auxRegs.zeroMask);
}

} // namespace DynamicMxQuant
#endif // DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_HIGH_PERF_H
