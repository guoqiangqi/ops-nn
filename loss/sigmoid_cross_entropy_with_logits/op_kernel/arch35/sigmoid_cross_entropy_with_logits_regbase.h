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
 * \file sigmoid_cross_entropy_with_logits_regbase.h
 * \brief SigmoidCrossEntropyWithLogits kernel implementation using regbase VF API (Ascend950)
 */

#ifndef OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_REGBASE_H
#define OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_REGBASE_H

#include "kernel_operator.h"
#include "sigmoid_cross_entropy_with_logits_tilingdata.h"

namespace SigmoidCrossEntropyWithLogits {

using namespace AscendC;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::GlobalTensor;
using AscendC::MicroAPI::LocalTensor;
using AscendC::MicroAPI::TPipe;
using AscendC::MicroAPI::TQue;
using AscendC::MicroAPI::TBuf;

// Cast traits for FP16 <-> FP32 conversion
constexpr auto castTrait0 = AscendC::MicroAPI::CastTrait::FP16_TO_FP32;
constexpr auto castTrait1 = AscendC::MicroAPI::CastTrait::FP32_TO_FP16;

template <typename DTYPE>
class SigmoidCrossEntropyWithLogitsKernel {
public:
    __aicore__ inline SigmoidCrossEntropyWithLogitsKernel() {}

    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR target, GM_ADDR loss, 
                                  GM_ADDR workspace, const SigmoidCrossEntropyWithLogitsTilingData* tilingDataPtr, TPipe* pipePtr) {
        pipePtr_ = pipePtr;
        tilingDataPtr_ = tilingDataPtr;
        blockIdx_ = GetBlockIdx();
        ubLoopNum_ = tilingDataPtr_->ubLoopNum;
        ubTail_ = tilingDataPtr_->ubTail;
        ubLoopNumT_ = tilingDataPtr_->ubLoopNumT;
        ubTailT_ = tilingDataPtr_->ubTailT;
        ubFormer_ = tilingDataPtr_->ubFormer;
        blockFormer_ = tilingDataPtr_->blockFormer;
        // Set Global Memory
        inputGmPredict_.SetGlobalBuffer((__gm__ DTYPE*)predict);
        inputGmTarget_.SetGlobalBuffer((__gm__ DTYPE*)target);
        outputGmLoss_.SetGlobalBuffer((__gm__ DTYPE*)loss);
        
        // Initialize UB buffers with Double Buffer (bufferNum=2)
        constexpr int64_t BUFFER_NUM = 2;  // Double Buffer
        int64_t ubSize = ubFormer_ * sizeof(DTYPE);
        
        // 3 UB buffers: input0Ub (predict), input1Ub (target), output0Ub (loss)
        pipePtr_->InitBuffer(queInPredict_, BUFFER_NUM, ubSize);
        pipePtr_->InitBuffer(queInTarget_, BUFFER_NUM, ubSize);
        pipePtr_->InitBuffer(queOutLoss_, BUFFER_NUM, ubSize);
    }

    __aicore__ inline void Process() {
        // Determine loop count and tail based on block index
        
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

private:
    __aicore__ inline void CopyIn(int64_t extent, int64_t ubLoopIdx, int64_t gmOffset) {
        // Allocate UB buffers
        LocalTensor<DTYPE> bufferInPredict_ = queInPredict_.AllocTensor<DTYPE>();
        LocalTensor<DTYPE> bufferInTarget_ = queInTarget_.AllocTensor<DTYPE>();
        
        // Data copy from GM to UB
        DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = 1;
        dataCopyExtParams.blockLen = extent * sizeof(DTYPE);
        
        DataCopyPadExtParams<DTYPE> dataCopyPadExtParams;
        
        DataCopyPad(bufferInPredict_[0], inputGmPredict_[gmOffset], dataCopyExtParams, dataCopyPadExtParams);
        DataCopyPad(bufferInTarget_[0], inputGmTarget_[gmOffset], dataCopyExtParams, dataCopyPadExtParams);
        
        // Enqueue
        queInPredict_.EnQue<DTYPE>(bufferInPredict_);
        queInTarget_.EnQue<DTYPE>(bufferInTarget_);
    }

    __aicore__ inline void Compute(int64_t extent, int64_t ubLoopIdx) {
        // Dequeue input buffers
        LocalTensor<DTYPE> bufferInPredict_ = queInPredict_.DeQue<DTYPE>();
        LocalTensor<DTYPE> bufferInTarget_ = queInTarget_.DeQue<DTYPE>();
        
        // Allocate output buffer
        LocalTensor<DTYPE> bufferOutLoss_ = queOutLoss_.AllocTensor<DTYPE>();
        uint32_t size = extent;
        uint16_t vfLoopNum = CeilDivision(extent, 64);
        // Get UB addresses
        __local_mem__ DTYPE* bufferInPredictAddr = (__local_mem__ DTYPE*)bufferInPredict_.GetPhyAddr();
        __local_mem__ DTYPE* bufferInTargetAddr = (__local_mem__ DTYPE*)bufferInTarget_.GetPhyAddr();
        __local_mem__ DTYPE* bufferOutLossAddr = (__local_mem__ DTYPE*)bufferOutLoss_.GetPhyAddr();
        // VF computation
        __VEC_SCOPE__ {
            // Register tensors
            RegTensor<DTYPE> vregX;        // predict (original dtype)
            RegTensor<DTYPE> vregZ;        // target (original dtype)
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
            RegTensor<DTYPE> vregOut;      // output (original dtype)
            
            MaskReg mask;
            AscendC::MicroAPI::Duplicate<float>(vregZero, 0);
            for (uint16_t vfIdx = 0; vfIdx < vfLoopNum; vfIdx++) {
                // Update mask for current iteration
                mask = AscendC::MicroAPI::UpdateMask<float>(size);
                int64_t offset = vfIdx * (AscendC::VECTOR_REG_WIDTH / sizeof(DTYPE));
                MicroAPI::AddrReg srcIdxOffset = MicroAPI::CreateAddrReg<DTYPE>(vfIdx, 64);
                
                // Load predict and target from UB
                if constexpr(sizeof(DTYPE) == sizeof(float)) {
                    AscendC::MicroAPI::DataCopy((MicroAPI::RegTensor<DTYPE> &)vregX_fp32, bufferInPredictAddr, srcIdxOffset);
                    AscendC::MicroAPI::DataCopy((MicroAPI::RegTensor<DTYPE> &)vregZ_fp32, bufferInTargetAddr, srcIdxOffset);
                } else {
                    MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregX, bufferInPredictAddr, srcIdxOffset);
                    MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregZ, bufferInTargetAddr, srcIdxOffset);

                    MicroAPI::Cast<float, xDtype, castTrait0>(vregX_fp32, vregX, mask);
                    MicroAPI::Cast<float, xDtype, castTrait0>(vregZ_fp32, vregZ, mask);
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
                AscendC::MicroAPI::Cast<DTYPE, float, castTrait1>(vregOut, vregLoss, mask);
                
                // Store to output UB
                AscendC::MicroAPI::DataCopy<DTYPE, MicroAPI::StoreDist::DIST_PACK_B32>(bufferOutLossAddr, vregOut, srcIdxOffset, mask);
            }
        }
        
        // Enqueue output buffer
        queOutLoss_.EnQue<DTYPE>(bufferOutLoss_);
        
        // Release input buffers
        queInPredict_.FreeTensor(bufferInPredict_);
        queInTarget_.FreeTensor(bufferInTarget_);
    }

    __aicore__ inline void CopyOut(int64_t extent, int64_t ubLoopIdx, int64_t gmOffset) {
        // Dequeue output buffer
        LocalTensor<DTYPE> bufferOutLoss_ = queOutLoss_.DeQue<DTYPE>();
        
        // Data copy from UB to GM
        DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = 1;
        dataCopyExtParams.blockLen = extent * sizeof(DTYPE);
        
        DataCopyPad(outputGmLoss_[gmOffset], bufferOutLoss_[0], dataCopyExtParams);
        
        // Release output buffer
        queOutLoss_.FreeTensor(bufferOutLoss_);
    }

private:
    TPipe* pipePtr_;
    const SigmoidCrossEntropyWithLogitsTilingData* tilingDataPtr_;
    
    // Global Memory
    GlobalTensor<DTYPE> inputGmPredict_;
    GlobalTensor<DTYPE> inputGmTarget_;
    GlobalTensor<DTYPE> outputGmLoss_;
    
    // UB Queues (Double Buffer)
    TQue<TBufPosition::VECIN, 1> queInPredict_;   // input0Ub (predict)
    TQue<TBufPosition::VECIN, 1> queInTarget_;    // input1Ub (target)
    TQue<TBufPosition::VECOUT, 1> queOutLoss_;    // output0Ub (loss)
    int32_t blockIdx_ = 0;
    int64_t ubLoopNum_ = 0;
    int64_t ubTail_ = 0;
    int64_t ubLoopNumT_ = 0;
    int64_t ubTailT_ = 0;
    int64_t ubFormer_ = 0;
    int64_t blockFormer_ = 0;
    
    // Local Tensor buffers
   // LocalTensor<DTYPE> bufferInPredict_;
   // LocalTensor<DTYPE> bufferInTarget_;
   // LocalTensor<DTYPE> bufferOutLoss_;
};

} // namespace SigmoidCrossEntropyWithLogits

#endif // OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_REGBASE_H