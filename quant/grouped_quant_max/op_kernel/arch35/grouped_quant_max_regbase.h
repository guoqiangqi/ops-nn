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

#ifndef GROUPED_QUANT_MAX_REGBASE_H
#define GROUPED_QUANT_MAX_REGBASE_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "grouped_quant_max_tiling_data.h"
#include "grouped_quant_max_common.h"
#include "../inc/platform.h"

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
    __aicore__ inline void Compute(int64_t dataCount, int64_t groupIndex);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    constexpr static int32_t bufferNum_ = 2;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float);  // 8

    TPipe pipe_;
    // xLocal / yLocal (double-buffered)
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
    // scale: per-group scale values
    TBuf<TPosition::VECCALC> scaleBuf_;
    // groupList: cumulative group boundaries
    TBuf<TPosition::VECCALC> groupListBuf_;
    // max: 当前核维护的各group对应x的绝对值最大值(amax)
    // 末尾预留一个VF向量宽度(64B)作为Reg::DataCopy的scratch区
    TBuf<TPosition::VECCALC> maxBuf_;
    // GroupMax: MergeAmax阶段，从GM一次性搬入所有group对应所有核的max数据
    // 布局与GM coreGroupMax一致: [numGroups][actualCoreNum]
    TBuf<TPosition::VECCALC> groupMaxBuf_;
    // amax: reduceMax最终结果
    TBuf<TPosition::VECCALC> amaxBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<int64_t> groupListGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    // coreGroupMax (GM workspace): layout [numGroups][actualCoreNum]
    GlobalTensor<float> coreGroupMaxGm_;

    const GroupedQuantMaxTilingData* tilingData_;
    int32_t coreIdx_ = 0;
    int64_t blockLen_ = 1;
    float scaleValue_ = 0.0f;
    int64_t numGroups_ = 0;
    int64_t blockSize_ = 0;
    uint16_t VL_ = 0;
    int64_t coreNumAligned_ = 0;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR workspace)
{
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    numGroups_ = tilingData_->numGroups;
    blockSize_ = tilingData_->blockSize;

    // VF 寄存器宽度: 256字节 = 64个float
    VL_ = VF_BYTES / sizeof(float);

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));

    // coreGroupMax: 布局 [numGroups][actualCoreNum]，总元素 = numGroups * actualCoreNum
    coreGroupMaxGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
        numGroups_ * tilingData_->totalCoreNum);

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
    DataCopyExtParams groupListCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(groupListLocal, groupListGm_[0], groupListCopyParams, {false, 0, 0, 0});

    pipe_.InitBuffer(maxBuf_, numGroups_ * sizeof(float));
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();
    Duplicate<float>(maxLocal, 0.0f, numGroups_);

    // MTE2→V 同步: 确保 scale/groupList 搬运完成
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

    // GroupMax: MergeAmax阶段从GM一次性搬入所有group对应所有核的数据
    int64_t groupMaxBufBytes = numGroups_ * tilingData_->totalCoreNum * sizeof(float);
    pipe_.InitBuffer(groupMaxBuf_, groupMaxBufBytes);

    pipe_.InitBuffer(amaxBuf_, numGroups_ * sizeof(float));

    // 对 coreGroupMaxGm_ 清零
    if (coreIdx_ == 0) {                                                                                                                                                                                                        
        Fill<float>(coreGroupMaxGm_, numGroups_ * tilingData_->totalCoreNum, 0.0f);                                                                                                                                      
        PipeBarrier<PIPE_ALL>();                                                                                                                                                                                                
    }                                                                                                                                                                                                                           
    SyncAll();    
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Process()
{
    if (coreIdx_ >= tilingData_->actualCoreNum) {
        return;
    }

    LocalTensor<int64_t> groupListLocal = groupListBuf_.Get<int64_t>();
    LocalTensor<float> scaleLocal = scaleBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();

    int64_t coreStart = coreIdx_ * tilingData_->blockFactor;
    int64_t coreEnd = coreStart + blockLen_;

    int64_t firstGroup = -1;
    int64_t lastGroup = -1;

    // 确定当前核处理的 group 范围: [firstGroup, lastGroup]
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

    // 逐 group 处理当前核负责的数据段
    for (int64_t g = firstGroup; g <= lastGroup; ++g) {
        int64_t groupStart = (g == 0) ? 0 : groupListLocal.GetValue(g - 1) * blockSize_;
        int64_t groupEnd = groupListLocal.GetValue(g) * blockSize_;

        // 确定数据块的起始和终止位置
        int64_t segStart = (coreStart > groupStart) ? coreStart : groupStart;
        int64_t segEnd = (coreEnd < groupEnd) ? coreEnd : groupEnd;
        int64_t segLen = segEnd - segStart;

        if (segLen <= 0) continue;

        scaleValue_ = scaleLocal.GetValue(g);

        // 按 ubFactor 循环搬运计算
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

    // 将当前核计算的各group max写入GM coreGroupMax
    // GM布局: [numGroups][actualCoreNum], offset = g * actualCoreNum + coreIdx
    for (int64_t g = firstGroup; g <= lastGroup; ++g) {
        float localAmax = maxLocal.GetValue(g);
        int64_t wsOffset = g * tilingData_->totalCoreNum + coreIdx_;
        coreGroupMaxGm_.SetValue(wsOffset, localAmax);
    }

    PipeBarrier<PIPE_ALL>();
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::CopyXAndCompute(
    int64_t dataCount, int64_t offset, int64_t groupIndex)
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
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Compute(int64_t dataCount, int64_t groupIndex)
{
    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.AllocTensor<U>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();

    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();
    __local_mem__ float* maxAddr = (__local_mem__ float*)maxLocal.GetPhyAddr();

    uint16_t vfLoopNum = (dataCount + VL_ - 1) / VL_;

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
        AscendC::Reg::MaskReg mask1 = AscendC::Reg::CreateMask<float>();

        // 取出 UB 内已有的当前 group 的 amax值
        float currentGroupMax = maxLocal.GetValue(groupIndex);
        AscendC::Reg::Duplicate<float>(vregTileMaxFp32, currentGroupMax, mask);

        // 准备 scale 向量
        AscendC::Reg::Duplicate<float>(vregS, scaleValue_, mask);

        uint32_t count = dataCount;
        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::Reg::UpdateMask<float>(count);

            // Load x 并转换为 FP32
            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xLocalAddr + i * VL_);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xLocalAddr + i * VL_);
                AscendC::Reg::Cast<float, half, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, mask);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xLocalAddr + i * VL_);
                AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }

            // |x| 并更新 tile max
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Max<float>(vregTileMaxFp32, vregTileMaxFp32, vregFloatAbsT, mask);

            // y = x * scale
            AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

            // Cast FP32 → FP8 output
            if constexpr (IsSameType<U, hifloat8_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL_, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL_, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL_, vregY, mask);
            }
        }

        AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, mask1);
        AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(((__local_mem__ float*)maxAddr + groupIndex), vregTileMaxFp32, mask1);
    }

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
    auto actualCoreNum_ = tilingData_->actualCoreNum;
    // 不参与计算的核直接返回
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    // 1. 按核序号均分 group
    int64_t groupsPerCore = (numGroups_ + actualCoreNum_ - 1) / actualCoreNum_;
    int64_t gStart = coreIdx_ * groupsPerCore;
    int64_t gEnd = gStart + groupsPerCore;
    if (gEnd > numGroups_) {
        gEnd = numGroups_;
    }
    int64_t localNumGroups = gEnd - gStart;
    if (localNumGroups <= 0) {
        return;
    }

    LocalTensor<float> groupMaxLocal = groupMaxBuf_.Get<float>();
    LocalTensor<float> amaxLocal = amaxBuf_.Get<float>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(numGroups_ * tilingData_->totalCoreNum * sizeof(float)), 0, 0, 0};
    DataCopyPad(groupMaxLocal, coreGroupMaxGm_[gStart * 64], copyParams, {false, 0, 0, 0});

    // MTE2→V 同步: 确保搬运完成
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

    // 3. 逐 group 做 ReduceMax
    for (int64_t i = 0; i < localNumGroups; ++i) {
        LocalTensor<float> groupSlice = groupMaxLocal[i * 64];
        LocalTensor<float> amaxSlice = amaxLocal[i];
        ReduceMax<float>(amaxSlice, groupSlice, groupSlice,
                         static_cast<int32_t>(64), false);
    }

    // V→MTE3 同步: ReduceMax(V单元)写完amaxLocal后，MTE3才能读取搬出
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    // 4. 每个核将自己负责的 group 结果搬出到 amaxGm_ 对应偏移
    if constexpr (IsSameType<T, float>::value) {
        DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
        DataCopyPad(amaxGm_[gStart], amaxLocal, amaxCopyParams);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        LocalTensor<T> amaxCastLocal = amaxBuf_.template Get<T>();
        Cast<T, float>(amaxCastLocal, amaxLocal, RoundMode::CAST_RINT, localNumGroups);
        DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(T)), 0, 0, 0};
        DataCopyPad(amaxGm_[gStart], amaxCastLocal, amaxCopyParams);
    }
}

} // namespace GroupedQuantMax
#endif // GROUPED_QUANT_MAX_REGBASE_H
