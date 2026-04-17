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
    __aicore__ inline void CopyXAndCompute(int64_t dataCount, int64_t offset);
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);
    __aicore__ inline void MergeAmax();

private:
    constexpr static int32_t bufferNum_ = 2;
    constexpr static int32_t REDUCE_TMP_SIZE = 8 * 1024;  // ReduceMax 临时空间 8KB
    constexpr static int64_t WS_RESERVE = 1024 * 1024;    // 跳过框架预留的 workspace 头部
    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
    TBuf<TPosition::VECCALC> tileMaxBuf_;         // Compute中累积tile max (fp32)
    TBuf<TPosition::VECCALC> amaxBuf_;            // MergeAmax中存储各核amax (fp32)
    TBuf<TPosition::VECCALC> reduceDstBuf_;       // ReduceMax输出 (1个float)
    TBuf<TPosition::VECCALC> reduceTmpBuf_;       // ReduceMax临时buffer
    GlobalTensor<T> xGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> gmWorkspaceFp32_;         // workspace (各核局部amax，统一用fp32)
    GlobalTensor<float> gmLocalAmax_;             // workspace 中本核的 amax 暂存（1个float）
    GlobalTensor<uint32_t> gmCounter_;            // AtomicAdd票据计数器

    const QuantMaxTilingData* tilingData_;
    int32_t blockIdx_ = 0;
    int64_t gmXOffset_ = 0;
    int64_t blockLen_ = 1;
    float scaleValue_ = 0.0f;                     // scale 标量值，Init 中读取一次
    float localAmaxFp32_ = 0.0f;                  // 局部amax，统一用fp32累积
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace)
{
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));

    gmWorkspaceFp32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace), 64);
    gmCounter_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace  + 64 * sizeof(float)), 1);

    scaleValue_ = (reinterpret_cast<__gm__ float*>(scale))[0];

    if (blockIdx_ == tilingData_->numCore - 1) {
        blockLen_ = tilingData_->blockTailFactor;
    } else {
        blockLen_ = tilingData_->blockFactor;
    }

    // Buffer初始化
    pipe_.InitBuffer(inQueueX_, bufferNum_, tilingData_->baseLen * sizeof(T));
    pipe_.InitBuffer(outQueueY_, bufferNum_, tilingData_->baseLen * sizeof(U));
    pipe_.InitBuffer(tileMaxBuf_, AscendC::VECTOR_REG_WIDTH);  // Reg::DataCopy 写整个寄存器宽度
    int64_t amaxBufSize = tilingData_->numCore * static_cast<int64_t>(sizeof(float));
    amaxBufSize = amaxBufSize < this->BLOCK_SIZE ? this->BLOCK_SIZE : amaxBufSize;
    pipe_.InitBuffer(amaxBuf_, amaxBufSize);  // 至少32字节对齐
    pipe_.InitBuffer(reduceDstBuf_, this->BLOCK_SIZE);   // ReduceMax输出，1个float
    pipe_.InitBuffer(reduceTmpBuf_, REDUCE_TMP_SIZE); // ReduceMax临时空间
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

    for (int64_t i = 0; i < lenLoopNum; ++i) {
        CopyXAndCompute(tilingData_->baseLen, gmXOffset_ + i * tilingData_->baseLen);
    }
    if (lenLoopTail != 0) {
        CopyXAndCompute(lenLoopTail, gmXOffset_ + lenLoopNum * tilingData_->baseLen);
    }

    // 等待所有计算完成
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    gmWorkspaceFp32_.SetValue(blockIdx_, localAmaxFp32_);

    // 等待 SetValue 完成，刷 D-cache 保证其他核 MTE2 可见
    int32_t eventIDSToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3);
    SetFlag<AscendC::HardEvent::S_MTE3>(eventIDSToMTE3);
    WaitFlag<AscendC::HardEvent::S_MTE3>(eventIDSToMTE3);
    DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(gmWorkspaceFp32_);

    MergeAmax();
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::CopyXAndCompute(
    int64_t dataCount, int64_t offset)
{
    CopyInX(dataCount, offset);
    Compute(dataCount);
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
    int64_t dataCount)
{
    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.AllocTensor<U>();

    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();

    uint16_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint16_t vfLoopNum = (dataCount + VL - 1) / VL;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vregX;
        AscendC::Reg::RegTensor<float> vregFloatAbsT;   // Abs结果(fp32)
        AscendC::Reg::RegTensor<float> vregTileMaxFp32; // 累积的局部amax(fp32)
        AscendC::Reg::RegTensor<float> vregIterMaxFp32; // 当前迭代的amax(fp32临时)
        AscendC::Reg::RegTensor<float> vregFloatX;
        AscendC::Reg::RegTensor<float> vregS;
        AscendC::Reg::RegTensor<float> vregFloatY;
        AscendC::Reg::RegTensor<U> vregY;

        AscendC::Reg::MaskReg mask;
        mask = AscendC::Reg::CreateMask<float>();

        AscendC::Reg::Duplicate<float>(vregTileMaxFp32, localAmaxFp32_, mask);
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

            // Abs在fp32上（bf16不支持直接比较）
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregIterMaxFp32, vregFloatAbsT, mask);
            AscendC::Reg::Max<float>(vregTileMaxFp32, vregTileMaxFp32, vregIterMaxFp32, mask);
            // compute: fp32 * scale → fp32
            AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

            // Cast fp32→输出类型(fp8)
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

        // 存储累积的 tile max（vregTileMaxFp32 首元素有效）
        LocalTensor<float> tileMaxLocal = tileMaxBuf_.Get<float>();
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(
            (__local_mem__ float*)tileMaxLocal.GetPhyAddr(), vregTileMaxFp32, mask);
    }

    // V→S同步：确保Reg写入UB完成
    int32_t eventIDVToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(eventIDVToS);
    WaitFlag<AscendC::HardEvent::V_S>(eventIDVToS);

    localAmaxFp32_ = tileMaxBuf_.Get<float>().GetValue(0);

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

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::MergeAmax()
{
    __gm__ uint32_t* counterAddr = (__gm__ uint32_t*)gmCounter_.GetPhyAddr();
    uint32_t value = 1;
    uint32_t ticket = AtomicAdd(counterAddr, value);
    event_t eventIdSToMte2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_MTE2>());
    SetFlag<HardEvent::S_MTE2>(eventIdSToMte2);
    WaitFlag<HardEvent::S_MTE2>(eventIdSToMte2);
    if (ticket != tilingData_->numCore - 1) return;

    LocalTensor<float> amaxFp32Local = amaxBuf_.Get<float>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(tilingData_->numCore * sizeof(float)), 0, 0, 0};
    DataCopyPad(amaxFp32Local, gmWorkspaceFp32_[0], copyParams, {false, 0, 0, 0});

    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

    LocalTensor<float> dstLocal = reduceDstBuf_.Get<float>();
    LocalTensor<float> tmpLocal = reduceTmpBuf_.Get<float>();
    ReduceMax<float>(dstLocal, amaxFp32Local, tmpLocal,
                     static_cast<int32_t>(tilingData_->numCore), false);

    int32_t eventIDVToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(eventIDVToS);
    WaitFlag<AscendC::HardEvent::V_S>(eventIDVToS);

    if constexpr (IsSameType<T, float>::value) {
        float globalAmaxFp32 = dstLocal.GetValue(0);
        amaxGm_.SetValue(0, globalAmaxFp32);
        DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(amaxGm_);
    } else if constexpr (IsSameType<T, half>::value) {
        float globalAmaxFp32 = dstLocal.GetValue(0);
        amaxGm_.SetValue(0, static_cast<half>(globalAmaxFp32));
        DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(amaxGm_);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        LocalTensor<T> amaxCastLocal = dstLocal.ReinterpretCast<T>();
        AscendC::Cast<T, float>(amaxCastLocal, dstLocal, RoundMode::CAST_RINT, 1);
        int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
        SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
        WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
        DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(amaxGm_, amaxCastLocal, amaxCopyParams);
    }

    int32_t eventIDMTE3End = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3End);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3End);
}

}  // namespace QuantMax
#endif