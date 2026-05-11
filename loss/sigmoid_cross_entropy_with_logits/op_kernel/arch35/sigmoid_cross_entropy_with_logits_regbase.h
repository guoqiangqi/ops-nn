/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file swiglu_mx_quant_with_dual_axis_regbase.h
 * \brief Fused SwiGLU + grouped dual-axis MX quantization kernel for Ascend950 (regbase)
 *
 * Input x is [M, 2N] (left half [M, N] and right half [M, N] for SwiGLU).
 * group_index is [numGroups] cumsum int64 defining group boundaries.
 * Outputs: y1, mx_scale1 (axis=-1 quantization), y2, mx_scale2 (axis=-2 quantization).
 *
 * Each task = (group, columnBlock). Within a task, iterate over splitBlockH-row chunks.
 */

#ifndef OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_REGBASE_H
#define OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_REGBASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "sigmoid_cross_entropy_with_logits_tiling_key.h"
#include "sigmoid_cross_entropy_with_logits_tilingdata.h"

namespace SigmoidCrossEntropyWithLogits {
using namespace AscendC;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::MaskReg;

static constexpr MicroAPI::CastTrait CAST_X_TO_FP32_ZERO = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN };

static constexpr MicroAPI::CastTrait CAST_FP32_TO_FP16_BF16 = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT };

template <typename T>
class SigmoidCrossEntropyWithLogitsKernel {
public:
    __aicore__ inline SigmoidCrossEntropyWithLogitsKernel(const SigmoidCrossEntropyWithLogitsTilingData *tilingData, TPipe *pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR target, GM_ADDR loss);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t extent, int64_t ubLoopIdx, int64_t gmOffset);
    __aicore__ inline void Compute(int64_t extent, int64_t ubLoopIdx);

private:
    // tiling data
    const SigmoidCrossEntropyWithLogitsTilingData *tilingData_;

    // pipe & queue & buf
    TPipe *pipe_;
    TQue<QuePosition::VECIN, 1> queInPredict_;
    TQue<QuePosition::VECIN, 1> queInTarget_;

    TQue<QuePosition::VECOUT, 1> queOutLoss_;

    // gm
    GlobalTensor<T> predictGm_;
    GlobalTensor<T> targetGm_;
    GlobalTensor<T> lossGm_;

    int32_t blockIdx_ = 0;
    int64_t ubLoopNum_ = 0;
    int64_t ubTail_ = 0;
    int64_t ubLoopNumT_ = 0;
    int64_t ubTailT_ = 0;
    int64_t ubFormer_ = 0;
    int64_t blockFormer_ = 0;
    DataCopyExtParams copyParams_ = { 1, 0, 0, 0, 0 };
    DataCopyPadExtParams<T> padParams_ = { false, 0, 0, 0 };
};


template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogitsKernel<T>::Init(
    GM_ADDR predict, GM_ADDR target, GM_ADDR loss)
{
    blockIdx_ = GetBlockIdx();
    ubLoopNum_ = tilingData_->ubLoopNum;
    ubTail_ = tilingData_->ubTail;
    ubLoopNumT_ = tilingData_->ubLoopNumT;
    ubTailT_ = tilingData_->ubTailT;
    ubFormer_ = tilingData_->ubFormer;
    blockFormer_ = tilingData_->blockFormer;
    // Set Global Memory
    predictGm_.SetGlobalBuffer((__gm__ T*)predict);
    targetGm_.SetGlobalBuffer((__gm__ T*)target);
    lossGm_.SetGlobalBuffer((__gm__ T*)loss);
    
    // Initialize UB buffers with Double Buffer (bufferNum=2)
    constexpr int64_t BUFFER_NUM = 2;  // Double Buffer
    int64_t ubSize = ubFormer_ * sizeof(T);
    
    // 3 UB buffers: input0Ub (predict), input1Ub (target), output0Ub (loss)
    pipe_->InitBuffer(queInPredict_, BUFFER_NUM, ubSize);
    pipe_->InitBuffer(queInTarget_, BUFFER_NUM, ubSize);
    pipe_->InitBuffer(queOutLoss_, BUFFER_NUM, ubSize);
}

// ============================================================================
// Process — outer loop over groups; two core-distribution scenarios:
//   Scenario 1 (nSplitNum < usedCoreNum): groups rotate across core ranges.
//     Each group's blocks are assigned starting from a rotating core offset.
//     e.g. group0: core 0..31, group1: core 32..63, group2: core 0..31, ...
//   Scenario 2 (nSplitNum >= usedCoreNum): each group distributes all its
//     blocks across all usedCoreNum cores (same as dynamic_mx_quant_with_dual_axis).
// ============================================================================
template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogitsKernel<T>::Process()
{
    int64_t ubLoopTimes = blockIdx_ == (GetBlockNum() - 1) ? ubLoopNumT_ : ubLoopNum_;
    int64_t ubNumTail = blockIdx_ == (GetBlockNum() - 1) ? ubTailT_ : ubTail_;
    // Main loop
    for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopTimes; ubLoopIdx++) {
        int64_t extent = (ubLoopIdx == ubLoopTimes - 1) ? ubNumTail : ubFormer_;
        int64_t offset = blockIdx_ * blockFormer_ + ubLoopIdx * ubFormer_;
        CopyIn(extent, ubLoopIdx, offset);
        Compute(extent, ubLoopIdx);
        CopyOut(extent, ubLoopIdx, offset);
    }
}

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogitsKernel<T>::CopyIn(int64_t extent, int64_t ubLoopIdx, int64_t gmOffset) {
    // Allocate UB buffers
    LocalTensor<T> bufferInPredict = queInPredict_.AllocTensor<T>();
    LocalTensor<T> bufferInTarget = queInTarget_.AllocTensor<T>();

    // Data copy from GM to UB
    copyParams_.blockCount = 1;
    copyParams_.blockLen = extent * sizeof(T);

    DataCopyPad(bufferInPredict, predictGm_[gmOffset], copyParams_, padParams_);
    DataCopyPad(bufferInTarget, targetGm_[gmOffset], copyParams_, padParams_);

    // Enqueue
    queInPredict_.EnQue<T>(bufferInPredict);
    queInTarget_.EnQue<T>(bufferInTarget);
}

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogitsKernel<T>::Compute(int64_t extent, int64_t ubLoopIdx) {
    // Dequeue input buffers
    LocalTensor<T> bufferInPredict = queInPredict_.DeQue<T>();
    LocalTensor<T> bufferInTarget = queInTarget_.DeQue<T>();

    // Allocate output buffer
    LocalTensor<T> bufferOutLoss = queOutLoss_.AllocTensor<T>();
    uint32_t size = extent;
    uint16_t vfLoopNum = CeilDivision(extent, 64);
    // Get UB addresses
    __local_mem__ T* bufferInPredictAddr = (__local_mem__ T*)bufferInPredict.GetPhyAddr();
    __local_mem__ T* bufferInTargetAddr = (__local_mem__ T*)bufferInTarget.GetPhyAddr();
    __local_mem__ T* bufferOutLossAddr = (__local_mem__ T*)bufferOutLoss.GetPhyAddr();
    // VF computation
    __VEC_SCOPE__ {
        // Register tensors
        RegTensor<T> vregX;        // predict (original dtype)
        RegTensor<T> vregZ;        // target (original dtype)
        RegTensor<float> vregX_fp32;   // predict (FP32)
        RegTensor<float> vregZ_fp32;   // target (FP32)
        RegTensor<float> vregZero;     // 0.0f
        RegTensor<float> vregMax;      // max(x, 0)
        RegTensor<float> vregAbs;      // abs(x)
        RegTensor<float> vregNegAbs;   // -abs(x)
        RegTensor<float> vregExp;      // exp(-abs(x))
        RegTensor<float> vregAdd1;     // 1 + exp(-abs(x))
        RegTensor<float> vregLog;      // log(1 + exp(-abs(x)))
        RegTensor<float> vregMul;      // x * z
        RegTensor<float> vregSub;      // max(x, 0) - x * z
        RegTensor<float> vregLoss;     // final loss (FP32)
        RegTensor<T> vregOut;      // output (original dtype)
        
        MaskReg mask;
        AscendC::MicroAPI::Duplicate<float>(vregZero, 0);
        for (uint16_t vfIdx = 0; vfIdx < vfLoopNum; vfIdx++) {
            // Update mask for current iteration
            mask = AscendC::MicroAPI::UpdateMask<float>(size);
            MicroAPI::AddrReg srcIdxOffset = MicroAPI::CreateAddrReg<T>(vfIdx, 64);
            
            // Load predict and target from UB
            if constexpr(sizeof(T) == sizeof(float)) {
                AscendC::MicroAPI::DataCopy((MicroAPI::RegTensor<T> &)vregX_fp32, bufferInPredictAddr, srcIdxOffset);
                AscendC::MicroAPI::DataCopy((MicroAPI::RegTensor<T> &)vregZ_fp32, bufferInTargetAddr, srcIdxOffset);
            } else {
                MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregX, bufferInPredictAddr, srcIdxOffset);
                MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregZ, bufferInTargetAddr, srcIdxOffset);

                MicroAPI::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(vregX_fp32, vregX, mask);
                MicroAPI::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(vregZ_fp32, vregZ, mask);
            }
            
            // Compute: max(x, 0)
            AscendC::MicroAPI::Max<float>(vregMax, vregX_fp32, vregZero, mask);
            
            // Compute: abs(x)
            AscendC::MicroAPI::Abs<float>(vregAbs, vregX_fp32, mask);
            
            // Compute: -abs(x)
            AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                vregNegAbs, vregAbs, static_cast<float>(-1), mask);
            
            // Compute: exp(-abs(x))
            AscendC::MicroAPI::Exp<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                vregExp, vregNegAbs, mask);
            
            // Compute: 1 + exp(-abs(x))
            AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                vregAdd1, vregExp, static_cast<float>(1), mask);
            
            // Compute: log(1 + exp(-abs(x)))
            AscendC::MicroAPI::Ln<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                vregLog, vregAdd1, mask);
            
            // Compute: x * z
            AscendC::MicroAPI::Mul<float>(vregMul, vregX_fp32, vregZ_fp32, mask);
            
            // Compute: max(x, 0) - x * z
            AscendC::MicroAPI::Sub<float>(vregSub, vregMax, vregMul, mask);
            
            // Compute: max(x, 0) - x * z + log(...)
            AscendC::MicroAPI::Add<float>(vregLoss, vregSub, vregLog, mask);
            
            // Cast back to original dtype
            
            
            // Store to output UB
            if constexpr(sizeof(T) == sizeof(float)) {
                AscendC::MicroAPI::DataCopy(bufferOutLossAddr, vregLoss, srcIdxOffset, mask);
            } else {
                AscendC::MicroAPI::Cast<T, float, CAST_FP32_TO_FP16_BF16>(vregOut, vregLoss, mask);
                AscendC::MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(bufferOutLossAddr, vregOut, srcIdxOffset, mask);
            }
            
        }
    }
    // Enqueue output buffer
    queOutLoss_.EnQue<T>(bufferOutLoss);

    // Release input buffers
    queInPredict_.FreeTensor(bufferInPredict);
    queInTarget_.FreeTensor(bufferInTarget);
}

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogitsKernel<T>::CopyOut(int64_t extent, int64_t ubLoopIdx, int64_t gmOffset) {
    // Dequeue output buffer
    LocalTensor<DTYPE> bufferOutLoss = queOutLoss_.DeQue<DTYPE>();
    
    // Data copy from UB to GM
    copyParams_.blockCount = 1;
    copyParams_.blockLen = extent * sizeof(DTYPE);
    
    DataCopyPad(lossGm_[gmOffset], bufferOutLoss, copyParams_);
    
    // Release output buffer
    queOutLoss_.FreeTensor(bufferOutLoss);
}
} // namespace SigmoidCrossEntropyWithLogits

#endif // OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_REGBASE_H
