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
    __aicore__ inline void WriteAmaxToWorkspace();
    __aicore__ inline void MergeAmax();

private:
    constexpr static int32_t bufferNum_ = 2;
    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueScale_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
    TBuf<TPosition::VECCALC> amaxBuf_;        // 标量buffer (amax存储)
    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<T> gmWorkspace_;             // workspace (各核局部amax，类型与x一致)
    GlobalTensor<uint32_t> gmCounter_;        // AtomicCas票据计数器

    const QuantMaxTilingData* tilingData_;
    int32_t blockIdx_ = 0;
    int64_t gmXOffset_ = 0;
    int64_t blockLen_ = 1;
    T localAmax_ = static_cast<T>(0);         // 局部amax标量，类型与输入一致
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

    // workspace布局: coreNum个T(各核局部amax) + 1个uint32_t(票据计数器)
    gmWorkspace_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace));
    gmCounter_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace + tilingData_->numCore * sizeof(T)));

    if (blockIdx_ == tilingData_->numCore - 1) {
        blockLen_ = tilingData_->blockTailFactor;
    } else {
        blockLen_ = tilingData_->blockFactor;
    }

    // calc n size to alloc queue
    pipe_.InitBuffer(inQueueX_, bufferNum_, tilingData_->baseLen * sizeof(T));
    pipe_.InitBuffer(inQueueScale_, bufferNum_, this->BLOCK_SIZE);
    pipe_.InitBuffer(outQueueY_, bufferNum_, tilingData_->baseLen * sizeof(U));
    pipe_.InitBuffer(amaxBuf_, this->BLOCK_SIZE);  // 标量存储，32字节对齐

    localAmax_ = static_cast<T>(0);  // 初始化局部amax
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

    // Phase3: 写局部amax到workspace
    PipeBarrier<PIPE_ALL>();
    WriteAmaxToWorkspace();

    // Phase4: 跨核合并 (AtomicCas票据机制)
    MergeAmax();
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

    // 用于存储tile内累加的amax（原始类型）
    LocalTensor<T> tileMaxLocal = amaxBuf_.Get<T>();
    tileMaxLocal.SetValue(0, localAmax_);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vregX;
        AscendC::Reg::RegTensor<T> vregAbsT;
        AscendC::Reg::RegTensor<T> vregTileMax;       // 累积的局部amax（原始类型）
        AscendC::Reg::RegTensor<T> vregIterMax;       // 当前迭代的amax（临时）
        AscendC::Reg::RegTensor<float> vregFloatAbsT; // bf16时fp32上的Abs结果
        AscendC::Reg::RegTensor<float> vregIterMaxFp32; // bf16时当前迭代的amax（fp32临时）
        AscendC::Reg::RegTensor<float> vregFloatX;
        AscendC::Reg::RegTensor<float> vregS;
        AscendC::Reg::RegTensor<float> vregFloatY;
        AscendC::Reg::RegTensor<U> vregY;

        AscendC::Reg::MaskReg mask;
        mask = AscendC::Reg::CreateMask<float>();
        // 初始化vregTileMax为当前核已累积的localAmax_
        AscendC::Reg::Duplicate<T>(vregTileMax, localAmax_, mask);

        uint32_t count = dataCount;
        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::Reg::UpdateMask<float>(count);

            // ============ 数据加载 + amax路径 + Cast(量化路径) ============
            if constexpr (IsSameType<T, float>::value) {
                // fp32: 直接加载
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    vregFloatX, xLocalAddr + i * VL);
                // Abs在fp32上，存入临时寄存器
                AscendC::Reg::Abs<float>(vregAbsT, vregFloatX, mask);
                // 当前迭代内Reduce求max，存入vregIterMax
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregIterMax, vregAbsT, mask);
                // 与累积的vregTileMax比较取最大值
                AscendC::Reg::Max<T>(vregTileMax, vregTileMax, vregIterMax, mask);
            } else if constexpr (IsSameType<T, half>::value) {
                // fp16: 加载到half寄存器
                AscendC::Reg::DataCopy<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL);
                // Abs在原始half类型上，存入临时寄存器
                AscendC::Reg::Abs<half>(vregAbsT, vregX, mask);
                // 当前迭代内Reduce求max，存入vregIterMax
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregIterMax, vregAbsT, mask);
                // 与累积的vregTileMax比较取最大值
                AscendC::Reg::Max<T>(vregTileMax, vregTileMax, vregIterMax, mask);
                // Cast half→fp32 (量化路径)
                AscendC::Reg::Cast<float, half, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, mask);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                // bf16: 加载到bf16寄存器
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL);
                // Cast bf16→fp32 (量化路径)
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
                // Abs在fp32上（bf16不支持直接比较）
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
                // 当前迭代内Reduce求max（在fp32上）
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregIterMaxFp32, vregFloatAbsT, mask);
                // Cast fp32→bf16 存入vregIterMax
                AscendC::Reg::Cast<T, float, QuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_BF16>(
                    vregIterMax, vregIterMaxFp32, mask);
                // 与累积的vregTileMax比较取最大值
                AscendC::Reg::Max<T>(vregTileMax, vregTileMax, vregIterMax, mask);
            }

            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                    vregFloatS, scaleLocalAddr);
                    
            // compute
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

        // 将累积的tile max存回UB
        AscendC::Reg::DataCopy<T, AscendC::Reg::StoreDist::DIST_NORM>(
            (__local_mem__ T*)tileMaxLocal.GetPhyAddr(), vregTileMax, mask);
    }

    // 更新当前核的局部amax
    localAmax_ = tileMaxLocal.GetValue(0);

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

// ================================================================
// WriteAmaxToWorkspace: 局部amax(T) → workspace[blockIdx](T)
// ================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::WriteAmaxToWorkspace()
{
    LocalTensor<T> amaxLocal = amaxBuf_.Get<T>();
    amaxLocal.SetValue(0, localAmax_);
    PipeBarrier<PIPE_ALL>();

    DataCopyParams cp{1, static_cast<uint16_t>(sizeof(T)), 0, 0};
    DataCopyPad(gmWorkspace_[blockIdx_], amaxLocal, cp);
    PipeBarrier<PIPE_MTE3>();
}

// ================================================================
// MergeAmax: AtomicCas票据 → 最后一个核遍历workspace(T)
//         → 全局amax(T) → GM(amax)
// ================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxPerTensorRegbase<T, U, RoundMode>::MergeAmax()
{
    __gm__ uint32_t* counterAddr = (__gm__ uint32_t*)gmCounter_.GetPhyAddr();
    uint32_t expected = 0;
    uint32_t ticket;

    // AtomicCas票据计数器
    while (true) {
        ticket = AtomicCas(counterAddr, expected, expected + 1);
        if (ticket == expected) break;
        expected = ticket;
    }

    // 不是最后一个完成的核，直接退出
    if (ticket != tilingData_->numCore - 1) return;

    // bf16不支持直接比较，需要用float进行整个比较过程
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        // bf16路径：使用float进行比较
        LocalTensor<bfloat16_t> amaxBf16 = amaxBuf_.Get<bfloat16_t>();
        LocalTensor<float> amaxFloat = amaxBuf_.Get<float>();  // 复用同一块buffer

        float globalAmaxFp32 = 0.0f;

        DataCopyParams readCp{1, static_cast<uint16_t>(sizeof(bfloat16_t)), 0, 0};
        DataCopyPadParams readPad{false, 0, 0, 0};

        for (uint32_t i = 0; i < tilingData_->numCore; i++) {
            DataCopyPad(amaxBf16, gmWorkspace_[i], readCp, readPad);
            PipeBarrier<PIPE_MTE2>();
            // Cast bf16 -> float
            Cast(amaxFloat, amaxBf16, RoundMode::CAST_NONE, 1);
            PipeBarrier<PIPE_V>();
            float valFp32 = amaxFloat.GetValue(0);
            globalAmaxFp32 = (valFp32 > globalAmaxFp32) ? valFp32 : globalAmaxFp32;
        }

        // 写全局amax到GM：float -> bf16
        amaxFloat.SetValue(0, globalAmaxFp32);
        PipeBarrier<PIPE_ALL>();
        Cast(amaxBf16, amaxFloat, RoundMode::CAST_RINT, 1);
        PipeBarrier<PIPE_V>();
        DataCopyParams wCp{1, static_cast<uint16_t>(sizeof(bfloat16_t)), 0, 0};
        DataCopyPad(amaxGm_[0], amaxBf16, wCp);
        PipeBarrier<PIPE_MTE3>();
    } else {
        // fp32/fp16路径：直接在T类型上比较
        T globalAmax = static_cast<T>(0);
        LocalTensor<T> amaxLocal = amaxBuf_.Get<T>();

        DataCopyParams readCp{1, static_cast<uint16_t>(sizeof(T)), 0, 0};
        DataCopyPadParams readPad{false, 0, 0, 0};

        for (uint32_t i = 0; i < tilingData_->numCore; i++) {
            DataCopyPad(amaxLocal, gmWorkspace_[i], readCp, readPad);
            PipeBarrier<PIPE_MTE2>();
            T val = amaxLocal.GetValue(0);
            globalAmax = (val > globalAmax) ? val : globalAmax;
        }

        // 写全局amax到GM
        amaxLocal.SetValue(0, globalAmax);
        PipeBarrier<PIPE_ALL>();
        DataCopyParams wCp{1, static_cast<uint16_t>(sizeof(T)), 0, 0};
        DataCopyPad(amaxGm_[0], amaxLocal, wCp);
        PipeBarrier<PIPE_MTE3>();
    }
}

}  // namespace QuantMax
#endif
