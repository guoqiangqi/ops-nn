/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file grouped_quant_max_per_tensor_regbase.h
 * @brief GroupedQuantMax Per-Tensor Kernel
 *
 */

#ifndef GROUPED_QUANT_MAX_PER_TENSOR_REGBASE_H
#define GROUPED_QUANT_MAX_PER_TENSOR_REGBASE_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "grouped_quant_max_tiling_data.h"
#include "grouped_quant_max_common.h"

namespace GroupedQuantMax {
using namespace AscendC;

template <typename T, typename U, uint64_t RoundMode>
class GroupedQuantMaxRegbase : public GroupedQuantMaxBase<T, U, RoundMode> {
public:
    __aicore__ inline GroupedQuantMaxRegbase(const GroupedQuantMaxTilingData* tilingData) : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR workspace);
    __aicore__ inline void Process();
    __aicore__ inline void MergeAmax();

private:
    __aicore__ inline void CopyXAndCompute(int64_t dataCount, int64_t offset, int64_t groupIndex);
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    constexpr static int32_t bufferNum_ = 2;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int32_t REDUCE_TMP_SIZE = 8 * 1024;

    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> groupListBuf_;
    TBuf<TPosition::VECCALC> amaxBuf_;
    TBuf<TPosition::VECCALC> reduceDstBuf_;
    TBuf<TPosition::VECCALC> groupMaxBuf_; 

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<int64_t> groupListGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> gmWorkspaceFp32_;
    GlobalTensor<uint32_t> gmCounter_;

    const GroupedQuantMaxTilingData* tilingData_;
    int32_t coreIdx_ = 0;
    int64_t gmXOffset_ = 0;
    int64_t blockLen_ = 1;
    float scaleValue_ = 0.0f;
    int64_t numGroups_ = 0;
    int64_t blockSize_ = 0;
    uint16_t VL = 0;

};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR workspace)
{
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    numGroups_ = tilingData_->numGroups;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    gmWorkspaceFp32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE), numGroups_ * tilingData_->actualCoreNum);

    if (coreIdx_ == tilingData_->actualCoreNum - 1) {
        blockLen_ = tilingData_->blockTailFactor;
    } else {
        blockLen_ = tilingData_->blockFactor;
    }

    pipe_.InitBuffer(inQueueX_, bufferNum_, tilingData_->ubFactor * sizeof(T));
    pipe_.InitBuffer(outQueueY_, bufferNum_, tilingData_->ubFactor * sizeof(U));

    pipe_.InitBuffer(scaleBuf_, numGroups_ * sizeof(float));
    LocalTensor<float> scaleLocal = scaleBuf_.Get<float>();
    DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleLocal, scaleGm_[0], scaleCopyParams, {false, 0, 0, 0});

    pipe_.InitBuffer(groupListBuf_, numGroups_ * sizeof(int64_t));
    LocalTensor<int64_t> groupListLocal = groupListBuf_.Get<int64_t>();
    DataCopyExtParams glCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(groupListLocal, groupListGm_[0], glCopyParams, {false, 0, 0, 0});

    pipe_.InitBuffer(groupMaxBuf_, numGroups_ * sizeof(float));
    LocalTensor<float> groupMaxLocal = groupMaxBuf_.Get<float>();
    Duplicate<float>(groupMaxLocal, 0.0f, numGroups_);

    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

    pipe_.InitBuffer(amaxBuf_, tilingData_->actualCoreNum * numGroups_ * sizeof(float));
    pipe_.InitBuffer(reduceDstBuf_, this->BLOCK_SIZE);
    // VECTOR_REG_WIDTH
    VL = VECTOR_REG_WIDTH / sizeof(float);  
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Process()
{
    if (coreIdx_ >= tilingData_->actualCoreNum) {
        return;
    }

    LocalTensor<int64_t> groupListLocal = groupListBuf_.Get<int64_t>();
    LocalTensor<float> scaleLocal = scaleBuf_.Get<float>();
    LocalTensor<float> groupMaxLocal = groupMaxBuf_.Get<float>();

    blockSize_ = tilingData_->blockSize;
    int64_t coreStart = coreIdx_ * tilingData_->blockFactor;
    int64_t coreEnd = coreStart + blockLen_;

    int64_t firstGroup = -1;
    int64_t lastGroup = -1;

    // 确定当前核处理的 group 范围 : [firstGroup, lastGroup]
    for (int64_t g = 0; g < numGroups_; ++g) {                                                                                                                                                                                  
        int64_t groupEnd = groupListLocal.GetValue(g) * blockSize_;                                                                                                                                                              
        if (firstGroup == -1 && groupEnd > coreStart) {                                                                                                                                                                         
            firstGroup = g;                                                                                                                                                                                                     
        }                                                                                                                                                                                                                       
        if (groupEnd >= coreEnd) {                                                                                                                                                                                              
            lastGroup = g;                                                                                                                                                                                                      
            break;                                                                                                                                                                                                              
        }                                                                                                                                                                                                                       
    }

    // 当前核所需要处理的每个group 所对应的元素范围，及对应的 scale 值
    for (int64_t g = firstGroup; g <= lastGroup; ++g) {
        int64_t groupStart = (g == 0) ? 0 : groupListLocal.GetValue(g - 1) * blockSize;
        int64_t groupEnd = groupListLocal.GetValue(g) * blockSize;

        int64_t segStart = (coreStart > groupStart) ? coreStart : groupStart;
        int64_t segEnd = (coreEnd < groupEnd) ? coreEnd : groupEnd;
        int64_t segLen = segEnd - segStart;
                                                                                                                                                                                                                                
        if (segLen <= 0) continue;

        scaleValue_ = scaleLocal.GetValue(g);

        // 按 ubFactor 循环
        int64_t ubFactor = tilingData_->ubFactor;
        int64_t loopNum = segLen / ubFactor;
        int64_t loopTail = segLen % ubFactor;

        for (int64_t i = 0; i < loopNum; ++i) {
            CopyXAndCompute(ubFactor, segStart + i * ubFactor, g);
        }
        if (loopTail != 0) {
            CopyXAndCompute(loopTail, segStart + loopNum * ubFactor, g);
        }
    }

    LocalTensor<float> tileMaxLocal = tileMaxBuf_.Get<float>();

    // V → MTE3 同步
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);                                                                                                                                           
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    for (int64_t g = firstGroup; g <= lastGroup; ++g) {
        float localAmax = groupMaxLocal.GetValue(g);
        int64_t wsOffset = g * actualCoreNum + coreIdx_;
        gmWorkspaceFp32_.SetValue(wsOffset, localAmax);
    }

    PipeBarrier<PIPE_ALL>();     
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::CopyXAndCompute(int64_t dataCount, int64_t offset, int64_t groupIndex)
{
    CopyInX(dataCount, offset);
    Compute(dataCount, groupIndex);
    CopyOutY(dataCount, offset);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::CopyInX(int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(xLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad<T>(xLocal, xGm_[xInOffset], copyParams, padParams);
    inQueueX_.EnQue(xLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Compute(int64_t dataCount, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.AllocTensor<U>();
    LocalTensor<float> tileMaxLocal = tileMaxBuf_.Get<float>();
    LocalTensor<float> groupMaxLocal = groupMaxBuf_.Get<float>();

    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();
    __local_mem__ float* tileMaxLocalAddr = (__local_mem__ float*)tileMaxLocal.GetPhyAddr();

    // Ub往VF搬运的次数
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
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(vregTileMaxFp32, tileMaxLocalAddr);

        AscendC::Reg::Duplicate<float>(vregS, scaleValue_, mask);

        // 获取当前计算的 group，并初始化为0
        float currentGroupMax = groupMaxLocal.GetValue(groupIndex);
        tileMaxLocal.SetValue(0, currentGroupMax);

        // 准备对应的 scale 数据
        AscendC::Reg::Duplicate<float>(vregS, scaleValue_, mask);

        uint32_t count = dataCount;
        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::Reg::UpdateMask<float>(count);

            // 检查这其中的偏移
            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xLocalAddr + i * VL);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::DataCopy<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xLocalAddr + i * VL);
                AscendC::Reg::Cast<float, half, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, mask);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xLocalAddr + i * VL);
                AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }

            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Max<float>(vregTileMaxFp32, vregTileMaxFp32, vregFloatAbsT, mask);
            AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

            // 检查偏移
            if constexpr (IsSameType<U, hifloat8_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL, vregY, mask);
            }
            // 可以用 updatemask 替换，不用手动计数
            count -= VL_;
        }

        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, mask);
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(tileMaxLocalAddr, vregTileMaxFp32, mask);
    }

    // 写回当前核 计算的当前 group 的amax
    float tileMax = tileMaxLocal.GetValue(0);
    float prevMax = groupMaxLocal.GetValue(groupIndex);
    float newMax = (tileMax > prevMax) ? tileMax : prevMax;
    groupMaxLocal.SetValue(groupIndex, newMax);

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
{
    LocalTensor<U> outLocal = outQueueY_.DeQue<U>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(yLen * sizeof(U)), 0, 0, 0};
    DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    outQueueY_.FreeTensor(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::MergeAmax()
{
    SyncAll();
    if (coreIdx_ != 0)
        return;

    LocalTensor<float> amaxFp32Local = amaxBuf_.Get<float>();
    // 这个需要检查
    LocalTensor<float> dstLocal = reduceDstBuf_.Get<float>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(tilingData_->numCore * sizeof(float)), 0, 0, 0};
    DataCopyPad(amaxFp32Local, gmWorkspaceFp32_[0], copyParams, {false, 0, 0, 0});

    for (int64_t g = 0; g < numGroups_; ++g) {
        int64_t wsOffset = g * actualCoreNum;

        int64_t alignedCount = ((actualCoreNum + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM) * FLOAT_ALIGN_ELEM;
        Duplicate<float>(amaxFp32Local, 0.0f, alignedCount);

        // 从 workspace 搬入当前 group 的所有核 max 值
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(actualCoreNum * sizeof(float)), 0, 0, 0};
        DataCopyPad(amaxFp32Local, gmWorkspaceFp32_[wsOffset], copyParams, {false, 0, 0, 0});

        // MTE2→V 同步
        int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
        SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

        // ReduceMax 获取当前 group 的全局最大值
        ReduceMax<float>(dstLocal, amaxFp32Local, amaxFp32Local,
                         static_cast<int32_t>(actualCoreNum), false);

        // 将结果写出到 GM amax[g]
        if constexpr (IsSameType<T, float>::value) {
            int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
            SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
            WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

            DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(amaxGm_[g], dstLocal, amaxCopyParams);
        } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            // amax dtype == x dtype，需从 FP32 Cast 回 T
            LocalTensor<T> amaxCastLocal = amaxBuf_.Get<T>();
            Cast<T, float>(amaxCastLocal, dstLocal, RoundMode::CAST_RINT, 1);

            int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
            SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
            WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

            DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPad(amaxGm_[g], amaxCastLocal, amaxCopyParams);
        }
    }
}

} // namespace GroupedQuantMax
#endif