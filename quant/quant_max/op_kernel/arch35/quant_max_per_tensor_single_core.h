/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You can not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file quant_max_per_tensor_single_core.h
 * @brief QuantMax Per-Tensor Single-Core Kernel for small input
 *
 */

#ifndef QUANT_MAX_PER_TENSOR_SINGLE_CORE_H
#define QUANT_MAX_PER_TENSOR_SINGLE_CORE_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "quant_max_tiling_data.h"
#include "quant_max_common.h"

namespace QuantMax {
using namespace AscendC;

constexpr int64_t SMALL_DATA_THRESHOLD = 4096;

template <typename T, typename U, uint64_t RoundMode>
class QuantMaxPerTensorSingleCore : public QuantMaxBase<T, U, RoundMode>{
public:
    __aicore__ inline QuantMaxPerTensorSingleCore(const QuantMaxTilingData* tilingData): tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax);
    __aicore__ inline void Process();
    __aicore__ inline void ComputeAmax();

private:
    __aicore__ inline void CopyXAndCompute(int64_t dataCount, int64_t offset);
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    constexpr static int32_t bufferNum_ = 2;

    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
    TBuf<TPosition::VECCALC> tileMaxBuf_;
    TBuf<TPosition::VECCALC> amaxBuf_;
    TBuf<TPosition::VECCALC> reduceDstBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;

    const QuantMaxTilingData* tilingData_;
    float scaleValue_ = 0.0f;
    uint16_t VL = 0;
};


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorSingleCore<T, U, RoundMode>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax)
{
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));

    scaleValue_ = (reinterpret_cast<__gm__ float*>(scale))[0];

    pipe_.InitBuffer(inQueueX_, bufferNum_, tilingData_->baseLen * sizeof(T));
    pipe_.InitBuffer(outQueueY_, bufferNum_, tilingData_->baseLen * sizeof(U));

    pipe_.InitBuffer(tileMaxBuf_, VECTOR_REG_WIDTH);
    LocalTensor<float> initLocal = tileMaxBuf_.Get<float>();
    Duplicate<float>(initLocal, -1.0f, VECTOR_REG_WIDTH / sizeof(float));
    pipe_.InitBuffer(amaxBuf_, 64 * sizeof(float));
    pipe_.InitBuffer(reduceDstBuf_, this->BLOCK_SIZE);
    VL = VECTOR_REG_WIDTH / sizeof(float);
}


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorSingleCore<T, U, RoundMode>::Process()
{


    int64_t totalLen = tilingData_->dim0;
    int64_t lenLoopNum = totalLen / tilingData_->baseLen;
    int64_t lenLoopTail = totalLen % tilingData_->baseLen;

    for (int64_t i = 0; i < lenLoopNum; ++i) {
        CopyXAndCompute(tilingData_->baseLen, i * tilingData_->baseLen);
    }
    if (lenLoopTail != 0) {
        CopyXAndCompute(lenLoopTail, lenLoopNum * tilingData_->baseLen);
    }
    ComputeAmax();
}


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorSingleCore<T, U, RoundMode>::CopyXAndCompute(
    int64_t dataCount, int64_t offset)
{
    CopyInX(dataCount, offset);
    Compute(dataCount);
    CopyOutY(dataCount, offset);
}


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorSingleCore<T, U, RoundMode>::CopyInX(
    int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(xLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad<T>(xLocal, xGm_[xInOffset], copyParams, padParams);
    inQueueX_.EnQue(xLocal);
}


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorSingleCore<T, U, RoundMode>::Compute(
    int64_t dataCount)
{
    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.AllocTensor<U>();
    LocalTensor<float> tileMaxLocal = tileMaxBuf_.Get<float>();

    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();
    __local_mem__ float* tileMaxLocalAddr = (__local_mem__ float*)tileMaxLocal.GetPhyAddr();

    uint16_t vfLoopNum = (dataCount + VL - 1) / VL;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vregX;
        AscendC::Reg::RegTensor<float> vregFloatAbsT;
        AscendC::Reg::RegTensor<float> vregTileMaxFp32;
        AscendC::Reg::RegTensor<float> vregFloatX;
        AscendC::Reg::RegTensor<float> vregS;
        AscendC::Reg::RegTensor<float> vregFloatY;
        AscendC::Reg::RegTensor<U> vregY;

        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
            vregTileMaxFp32, tileMaxLocalAddr);

        AscendC::Reg::Duplicate<float>(vregS, scaleValue_, mask);

        uint32_t count = dataCount;
        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::Reg::UpdateMask<float>(count);

            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    vregFloatX, xLocalAddr + i * VL);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::DataCopy<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL);
                AscendC::Reg::Cast<float, half, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, mask);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }

            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Max<float>(vregTileMaxFp32, vregTileMaxFp32, vregFloatAbsT, mask);
            AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

            if constexpr (IsSameType<U, hifloat8_t>::value) {
                AscendC::Reg::Cast<U, float, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                AscendC::Reg::Cast<U, float, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                AscendC::Reg::Cast<U, float, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL, vregY, mask);
            }
        }

        // Reduce tileMax to single value
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, mask);
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(
            tileMaxLocalAddr, vregTileMaxFp32, mask);
    }

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorSingleCore<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
{
    LocalTensor<U> outLocal = outQueueY_.DeQue<U>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(yLen * sizeof(U)), 0, 0, 0};
    DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    outQueueY_.FreeTensor(outLocal);
}


template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorSingleCore<T, U, RoundMode>::ComputeAmax()
{
    LocalTensor<float> tileMaxLocal = tileMaxBuf_.Get<float>();
    
    PipeBarrier<PIPE_ALL>();

    if constexpr (IsSameType<T, float>::value) {
        DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(amaxGm_, tileMaxLocal, amaxCopyParams);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        LocalTensor<T> amaxBf16Local = amaxBuf_.Get<T>();
        AscendC::Cast<T, float>(amaxBf16Local, tileMaxLocal, RoundMode::CAST_RINT, 1);
        DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(amaxGm_, amaxBf16Local, amaxCopyParams);
    }
}

}  // namespace QuantMax
#endif