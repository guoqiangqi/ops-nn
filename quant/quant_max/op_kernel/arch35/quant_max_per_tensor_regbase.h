/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#ifndef QUANT_MAX_PER_TENSOR_REGBASE_H
#define QUANT_MAX_PER_TENSOR_REGBASE_H

#include "kernel_operator.h"
#include "quant_max_tiling_data.h"
#include "quant_max_common.h"

namespace QuantMax {
using namespace AscendC;

template <typename T, typename U, uint64_t RoundMode>
class QuantMaxPerTensorRegbase : public QuantMaxBase<T, U, RoundMode>{
public:
    __aicore__ inline QuantMaxPerTensorRegbase(const QuantMaxTilingData* tilingData): tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
                                GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInScale();
    __aicore__ inline void CopyXAndCompute(int64_t dataCount, int64_t offset, LocalTensor<float>& sLocal);
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount, LocalTensor<float>& sLocal);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);
//     __aicore__ inline void CopyOut(uint64_t gmOffset, uint32_t count);
//     __aicore__ inline void WriteAmaxToWorkspace();
//     __aicore__ inline void MergeAmax();

private:
    constexpr static int32_t bufferNum_ = 2;
    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueScale_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;

    const QuantMaxTilingData* tilingData_;
    int32_t blockIdx_ = 0;
    int64_t gmXOffset_ = 0;
    int64_t blockLen_ = 1;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace)
{
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));

    if (blockIdx_ == tilingData_->numCore - 1) {
        blockLen_ = tilingData_->blockTailFactor;
    } else {
        blockLen_ = tilingData_->blockFactor;
    }

    // calc n size to alloc queue
    pipe_.InitBuffer(inQueueX_, bufferNum_, tilingData_->baseLen * sizeof(T));
    pipe_.InitBuffer(inQueueScale_, bufferNum_, this->BLOCK_SIZE);
    pipe_.InitBuffer(outQueueY_, bufferNum_, tilingData_->baseLen * sizeof(U));
    pipe_.InitBuffer(inQueueScale_, bufferNum_, this->BLOCK_SIZE);
}


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::Process()
{
    if (blockIdx_ >= tilingData_->numCore) {
        return;
    }

    gmXOffset_ = blockIdx_ * tilingData_->blockFactor;

    int64_t lenLoopNum = blockLen_ / tilingData_->baseLen;
    int64_t lenLoopTail = blockLen_ % tilingData_->baseLen;

    CopyInScale();
    LocalTensor<float> sLocal = inQueueScale_.DeQue<float>();
    for (int64_t i = 0; i < lenLoopNum; ++i) {
        CopyXAndCompute(tilingData_->baseLen, gmXOffset_ + i * tilingData_->baseLen, sLocal);
    }
    if (lenLoopTail != 0) {
        CopyXAndCompute(lenLoopTail, gmXOffset_ + lenLoopNum * tilingData_->baseLen, sLocal);
    }

    inQueueScale_.FreeTensor(sLocal);
//     // 等待最后一次 CopyOut 完成
//     PipeBarrier<PIPE_ALL>();
//     WriteAmaxToWorkspace();
//     MergeAmax();
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::CopyInScale(){
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = sizeof(float);
    copyParams.dstStride = 0;
    copyParams.srcStride = 0;
    copyParams.rsv = 0;
    LocalTensor<float> sLocal = inQueueScale_.AllocTensor<float>();
    DataCopyPad(sLocal, scaleGm_, copyParams, {false, 0, 0, 0});
    inQueueScale_.EnQue(sLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::CopyXAndCompute(
    int64_t dataCount, int64_t offset, LocalTensor<float>& sLocal)
{
    CopyInX(dataCount, offset);
    Compute(dataCount, sLocal);
    CopyOutY(dataCount, offset);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::CopyInX(
    int64_t xLen, int64_t xInOffset)
{  
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    DataCopyExtParams copyParams;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    this->GetXInCopyParams(tilingData_, xLen, copyParams);
    DataCopyPad<T>(xLocal, xGm_[xInOffset], copyParams, padParams);
    inQueueX_.EnQue(xLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::Compute(
    int64_t dataCount, LocalTensor<float>& sLocal)
{  
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    LocalTensor<U> outLocal = outQueueY_.AllocTensor<U>();

    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ float* scaleLocalAddr = (__local_mem__ float*)sLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();

    uint16_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint16_t vfLoopNum = (dataCount + VL - 1) / VL;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vregX;
        AscendC::Reg::RegTensor<float> vregFloatX;
        AscendC::Reg::RegTensor<float> vregS;
        AscendC::Reg::RegTensor<float> vregFloatY;
        AscendC::Reg::RegTensor<U> vregY;

        AscendC::Reg::MaskReg mask;

        mask = AscendC::Reg::CreateMask<float>();
        uint32_t count = dataCount;
        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::Reg::UpdateMask<float>(count);
            // ld and cast for x
            if constexpr (IsSameType<T, float>::value) {
                // fp32
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    vregFloatX, xLocalAddr + i * VL);
            } else if constexpr (IsSameType<T, half>::value) {
                // fp16
                AscendC::Reg::DataCopy<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL);
                AscendC::Reg::Cast<float, half, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, mask);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                // bf16
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }

            // compute     
            AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

            // cast and sd for y
            if constexpr (IsSameType<U, hifloat8_t>::value) {
                // hifp8
                AscendC::Reg::Cast<U, float, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                // fp8_e5m2
                AscendC::Reg::Cast<U, float, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                // fp8_e4m3
                AscendC::Reg::Cast<U, float, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL, vregY, mask);
            }
        }
    }
    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
{

    LocalTensor<U> outLocal = outQueueY_.DeQue<U>();
    DataCopyExtParams copyParams;
    this->GetOutCopyParams(tilingData_, yLen, copyParams);
    DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    outQueueY_.FreeTensor(outLocal);
}

// // ================================================================
// // WriteAmaxToWorkspace: 局部 amax → workspace[blockIdx]
// // ================================================================
// template <typename T_IN, int DST_TYPE>
// __aicore__ inline void QuantMax<T_IN, DST_TYPE>::WriteAmaxToWorkspace()
// {
//     scalarBuf_.SetValue(0, localAmax_);
//     PipeBarrier<PIPE_ALL>();
//     DataCopyParams cp{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
//     DataCopyPad(gmWorkspace_[GetBlockIdx()], scalarBuf_, cp);
//     PipeBarrier<PIPE_MTE3>();
// }

// // ================================================================
// // MergeAmax: AtomicCas 票据 → 最后一个核 reduce → 写全局 amax
// // ================================================================
// template <typename T_IN, int DST_TYPE>
// __aicore__ inline void QuantMax<T_IN, DST_TYPE>::MergeAmax()
// {
//     __gm__ uint32_t* counterAddr = (__gm__ uint32_t*)gmCounter_.GetPhyAddr();
//     uint32_t expected = 0;
//     uint32_t ticket;
//     while (true) {
//         ticket = AtomicCas(counterAddr, expected, expected + 1);
//         if (ticket == expected) break;
//         expected = ticket;
//     }

//     if (ticket != coreNum_ - 1) return;

//     // 最后一个核: reduce 所有局部 amax
//     float globalAmax = 0.0f;
//     DataCopyParams readCp{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
//     DataCopyPadParams readPad{false, 0, 0, 0};
//     for (uint32_t i = 0; i < coreNum_; i++) {
//         DataCopyPad(scalarBuf_, gmWorkspace_[i], readCp, readPad);
//         PipeBarrier<PIPE_MTE2>();
//         float val = scalarBuf_.GetValue(0);
//         globalAmax = (val > globalAmax) ? val : globalAmax;
//     }

//     if constexpr (std::is_same_v<T_IN, float>) {
//         scalarBuf_.SetValue(0, globalAmax);
//         PipeBarrier<PIPE_ALL>();
//         DataCopyParams wCp{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
//         DataCopyPad(gmAmax_.template ReinterpretCast<float>()[0], scalarBuf_, wCp);
//     } else {
//         scalarBuf_.SetValue(0, globalAmax);
//         PipeBarrier<PIPE_ALL>();
//         LocalTensor<T_IN> castDst = reduceTmpBuf_.template ReinterpretCast<T_IN>();
//         Cast(castDst, scalarBuf_, RoundMode::CAST_ROUND, 1);
//         PipeBarrier<PIPE_V>();
//         DataCopyParams wCp{1, static_cast<uint16_t>(sizeof(T_IN)), 0, 0};
//         DataCopyPad(gmAmax_[0], castDst, wCp);
//     }
//     PipeBarrier<PIPE_MTE3>();
// }

}  // namespace QuantMax
#endif
