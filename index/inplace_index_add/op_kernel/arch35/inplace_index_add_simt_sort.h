/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_add_simt_sort.h
 * \brief inplace_index_add
 */
#ifndef ASCENDC_INPLACE_INDEX_ADD_SIMT_SORT_H_
#define ASCENDC_INPLACE_INDEX_ADD_SIMT_SORT_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "inplace_index_add_common.h"
#include "simt_api/device_warp_functions.h"

namespace InplaceIndexAdd {
using namespace AscendC;

#ifdef __DAV_FPGA__
constexpr uint32_t USED_THREAD_SORT = 256;
#else
constexpr uint32_t USED_THREAD_SORT = 2048;
#endif
constexpr float SIMT_SORT_HIST_THRESHOLD = 0.01f;
// maxScore 超过该阈值说明 index 重复度很高，进入组内多 lane 并行累加路径
constexpr float SIMT_DUP_PARALLEL_THRESHOLD = 0.1f;
constexpr uint32_t DUP_WARP_SIZE = 32;
// 每个 lane 目标处理的重复值个数，与 scatter_elements_v2 SelectAdaptiveGroupShift 的目标一致
constexpr uint32_t DUP_UPDATES_PER_LANE = 4;
// 组内 lane 数上限为一个 warp（32），跨 warp 归约需要共享内存同步，收益低不做
constexpr uint32_t MAX_DUP_GROUP_SHIFT = 5;
constexpr uint32_t MAX_AFTER_THREAD_LIMIT = 512;

template <typename T>
__aicore__ inline void CopyIn(LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint32_t nBurst,
                              uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;               // 连续传输块个数
    dataCoptExtParams.blockLen = copyLen * sizeof(T);    // 每块大小
    dataCoptExtParams.srcStride = srcStride * sizeof(T); // 源地址相邻块间隔
    dataCoptExtParams.dstStride = dstStride * sizeof(T); // 目的地址相邻块间隔
    DataCopyPad(dstLocal, srcGm[offset], dataCoptExtParams, dataCopyPadExtParams);
}

template <typename T>
__aicore__ inline void CopyOut(GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint32_t nBurst,
                               uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = dstStride * sizeof(T);
    DataCopyPad(dstGm[offset], srcLocal, dataCoptExtParams);
}

template <typename IDX_T, typename CAST_T, uint32_t castType>
__aicore__ inline void IndicesSortCastSimt(LocalTensor<IDX_T> indicesLocal, LocalTensor<CAST_T> indicesCastLocal,
                                           LocalTensor<int32_t> indicesCastTmpLocal, uint32_t indicesCount)
{
    if constexpr (castType == CAST_4) { // int32 Cast uint8
        CompareScalar(indicesCastLocal, indicesLocal, static_cast<IDX_T>(0), CMPMODE::GE, indicesCount);
        Select(indicesLocal, indicesCastLocal, indicesLocal, static_cast<IDX_T>(MASK_UINT8),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, indicesCount);
        Cast<CAST_T, IDX_T>(indicesCastLocal, indicesLocal, RoundMode::CAST_NONE, indicesCount);
    } else if constexpr (castType == CAST_3) { // int64 Cast int16
        Cast<int32_t, IDX_T>(indicesCastTmpLocal, indicesLocal, RoundMode::CAST_NONE, indicesCount);
        Cast<CAST_T, int32_t>(indicesCastLocal, indicesCastTmpLocal, RoundMode::CAST_NONE, indicesCount);
    } else if constexpr (castType == CAST_5) { // int64 Cast uint8
        CompareScalar(indicesCastLocal, indicesLocal, static_cast<IDX_T>(0), CMPMODE::GE, indicesCount);
        Select(indicesLocal, indicesCastLocal, indicesLocal, static_cast<IDX_T>(MASK_UINT8),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, indicesCount);
        Cast<int32_t, IDX_T>(indicesCastTmpLocal, indicesLocal, RoundMode::CAST_NONE, indicesCount);
        Cast<CAST_T, int32_t>(indicesCastLocal, indicesCastTmpLocal, RoundMode::CAST_NONE, indicesCount);
    } else { // CAST_1 + CAST_2, int32 Cast int16 + int64 Cast int32
        Cast<CAST_T, IDX_T>(indicesCastLocal, indicesLocal, RoundMode::CAST_NONE, indicesCount);
    }
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
class InplaceIndexAddSimtSort : InplaceIndexAddBase<VAR_T, IDX_T, CAST_MODE> {
public:
    using CAST_T = typename InplaceIndexAddBase<VAR_T, IDX_T, CAST_MODE>::CAST_T;
    __aicore__ inline InplaceIndexAddSimtSort(const InplaceIndexAddSimtSortTilingData& tilingData, TPipe& pipe)
        : td_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR alpha, GM_ADDR workspace);
    __aicore__ inline void CopyInIndices(int64_t loopIdx, uint32_t indicesCount);
    __aicore__ inline void CopyInUpdates(int64_t loopIdx, int64_t preIdx, uint32_t indicesCount,
                                         uint32_t updatesPreNum);
    __aicore__ inline void Compute(uint32_t uniqueIdNum, int64_t preIdx, uint32_t indicesCount, uint32_t updatesPreNum,
                                   float maxScore);
    __aicore__ inline void ComputeNoSort(int64_t loopIdx, uint32_t indicesCount, LocalTensor<IDX_T> indicesLocal);
    __aicore__ inline void Process();

private:
    static __simt_vf__ __aicore__ inline void SimtComputeNoSort(COMP_T varInAxis, uint32_t afterAxis, COMP_T preAxis,
                                                                COMP_T updatesInAxis, COMP_T indicesOffset,
                                                                uint32_t indicesCount, __ubuf__ IDX_T* indicesLocalAddr,
                                                                __gm__ VAR_T* varAddr, __gm__ VAR_T* updatesAddr,
                                                                __gm__ VAR_T* alpha, uint32_t m1, uint32_t shift1);

private:
    GlobalTensor<VAR_T> var_;
    GlobalTensor<IDX_T> indices_;
    GlobalTensor<VAR_T> updates_;
    GlobalTensor<VAR_T> alpha_;

    TQue<QuePosition::VECIN, 1> indicesInQueue_;
    TQue<QuePosition::VECIN, 1> updatesInQueue_;
    TBuf<QuePosition::VECCALC> castIndicesQue_;
    TBuf<QuePosition::VECCALC> sortIndicesQue_;
    TBuf<QuePosition::VECCALC> updatesOriginIdexQue_;
    TBuf<QuePosition::VECCALC> uniqueIdCountQue_;
    TBuf<QuePosition::VECCALC> sharedTmpBuf_;
    TBuf<QuePosition::VECCALC> hashBuffer_;
    TPipe& pipe_;
    const InplaceIndexAddSimtSortTilingData& td_;

    COMP_T blockIdx_;
    COMP_T blockNum_;
    int64_t normBlockData_{0};
    int64_t usedCoreNum_{0};
    int64_t loopNum_{0};
    int64_t indicesTailLoopLength_{0};
    int64_t indicesLoopCount_{0};
    static constexpr uint32_t shiftOffset_ = platform::GetUbBlockSize() / sizeof(CAST_T);
};

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__aicore__ inline void InplaceIndexAddSimtSort<VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS, CAST_MODE>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR alpha, GM_ADDR workspace)
{
    blockIdx_ = GetBlockIdx();
    var_.SetGlobalBuffer((__gm__ VAR_T*)(var));
    indices_.SetGlobalBuffer((__gm__ IDX_T*)(indices));
    updates_.SetGlobalBuffer((__gm__ VAR_T*)(updates));
    alpha_.SetGlobalBuffer((__gm__ VAR_T*)(alpha));

    pipe_.InitBuffer(indicesInQueue_, 1, ops::CeilAlign(td_.indicesUbFactor * sizeof(IDX_T), UB_AGLIN_VALUE));
    pipe_.InitBuffer(
        updatesInQueue_, 1,
        ops::CeilAlign(td_.indicesUbFactor * td_.afterAxis * sizeof(VAR_T), UB_AGLIN_VALUE) * td_.normalUpdatesPreNum);
    pipe_.InitBuffer(updatesOriginIdexQue_, ops::CeilAlign(td_.indicesUbFactor * sizeof(uint32_t), UB_AGLIN_VALUE));
    pipe_.InitBuffer(uniqueIdCountQue_, ops::CeilAlign(td_.indicesUbFactor * sizeof(int32_t), UB_AGLIN_VALUE) +
                                            SORT_PAD_NUM * UB_AGLIN_VALUE);
    pipe_.InitBuffer(sharedTmpBuf_, ops::Aligned(static_cast<uint64_t>(td_.sortShareBufSize), UB_AGLIN_VALUE));
    pipe_.InitBuffer(hashBuffer_, HASH_SCORE_BUF_SIZE * sizeof(float));
    if constexpr (CAST_MODE == CAST_0) {
        pipe_.InitBuffer(sortIndicesQue_, ops::CeilAlign(td_.indicesUbFactor * sizeof(IDX_T), UB_AGLIN_VALUE) +
                                              SORT_PAD_NUM * UB_AGLIN_VALUE);
    } else {
        pipe_.InitBuffer(sortIndicesQue_, ops::CeilAlign(td_.indicesUbFactor * sizeof(CAST_T), UB_AGLIN_VALUE) +
                                              SORT_PAD_NUM * UB_AGLIN_VALUE);
        pipe_.InitBuffer(castIndicesQue_, ops::CeilAlign(td_.indicesUbFactor * sizeof(CAST_T), UB_AGLIN_VALUE));
    }

    if (blockIdx_ == td_.usedCoreNum - 1) {
        indicesLoopCount_ = td_.tailBlockIndicesLoopSize;
        indicesTailLoopLength_ = td_.indiceAxisTailNum;
    } else {
        indicesLoopCount_ = td_.indicesLoopSize;
        indicesTailLoopLength_ = td_.indicesUbFactor;
    }
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__aicore__ inline void InplaceIndexAddSimtSort<VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS,
                                               CAST_MODE>::CopyInIndices(int64_t loopIdx, uint32_t indicesCount)
{
    LocalTensor<IDX_T> indicesLocal = indicesInQueue_.AllocTensor<IDX_T>();
    uint64_t offset = blockIdx_ * td_.eachCoreIndexCount + loopIdx * td_.indicesUbFactor;
    if constexpr (IS_CONTIGUOUS) {
        CopyIn<IDX_T>(indicesLocal, indices_, offset, 1, indicesCount);
    } else {
        CopyInNoContiguous<IDX_T>(indicesLocal, indices_[offset * td_.indicesStride], indicesCount, 1,
                                  td_.indicesStride - 1);
    }
    indicesInQueue_.EnQue<IDX_T>(indicesLocal);
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__aicore__ inline void InplaceIndexAddSimtSort<VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS,
                                               CAST_MODE>::CopyInUpdates(int64_t loopIdx, int64_t preIdx,
                                                                         uint32_t indicesCount, uint32_t updatesPreNum)
{
    LocalTensor<VAR_T> updatesLocal = updatesInQueue_.AllocTensor<VAR_T>();
    uint64_t offset = preIdx * td_.updatesInAxis * td_.afterAxis + blockIdx_ * td_.eachCoreIndexCount * td_.afterAxis +
                      loopIdx * td_.indicesUbFactor * td_.afterAxis;
    uint32_t copyLen = indicesCount * td_.afterAxis;
    uint32_t srcStride = td_.updatesInAxis * td_.afterAxis - indicesCount * td_.afterAxis;
    CopyIn<VAR_T>(updatesLocal, updates_, offset, updatesPreNum, copyLen, srcStride, 0);
    updatesInQueue_.EnQue<VAR_T>(updatesLocal);
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD_SORT) inline void SimtCompute(
    COMP_T varInAxis, uint32_t afterAxis, uint32_t uniqueIdNum, uint32_t updatesPreNum, uint32_t updatesStride,
    int64_t preIdx, __ubuf__ IDX_T* sortedAddr, __ubuf__ uint32_t* updatesOriginIdxAddr,
    __ubuf__ int32_t* uniqueIdCountAddr, __ubuf__ VAR_T* updatesLocalAddr, __gm__ VAR_T* varAddr, __gm__ VAR_T* alpha,
    uint32_t m0, uint32_t shift0)
{
    COMP_T varStride = varInAxis * afterAxis;
    VAR_T alphaValue = 1;
    if constexpr (WITH_ALPHA) {
        alphaValue = alpha[0];
    }
    float alphaValueFloat = static_cast<float>(alphaValue);

    uint32_t threadBlockIdx = threadIdx.y;
    uint32_t threadBlockNum = blockDim.y;
    uint32_t innerOffset = threadIdx.x;

    for (uint32_t i = threadBlockIdx; i < uniqueIdNum * updatesPreNum;
         i += threadBlockNum) {                                 // 每个循环对应多个pre中其中一行updates
        uint32_t preInternalIdx = Simt::UintDiv(i, m0, shift0); // 计算当前线程处于当前pre循环第几个pre
        uint32_t idx = i - uniqueIdNum * preInternalIdx; // 计算当前线程对应排序后无重复indices的第几个
        if (sortedAddr[uniqueIdCountAddr[idx]] < 0 || sortedAddr[uniqueIdCountAddr[idx]] >= varInAxis) {
            continue;
        }

        VAR_T result = 0;
        float reslut_f = 0;
        for (int32_t tid = 0; tid < uniqueIdCountAddr[idx + 1] - uniqueIdCountAddr[idx];
             tid++) { // 每个循环遍历重复的indices
            int32_t srcOffset = updatesOriginIdxAddr[uniqueIdCountAddr[idx] + tid] * afterAxis +
                                innerOffset; // 获取当前update在当前pre的偏移
            srcOffset = srcOffset + updatesStride * preInternalIdx;

            if constexpr (WITH_ALPHA) {
                if constexpr (IsSameType<VAR_T, bfloat16_t>::value || IsSameType<VAR_T, half>::value) {
                    reslut_f += (static_cast<float>(updatesLocalAddr[srcOffset]) * alphaValueFloat);
                } else {
                    result += (updatesLocalAddr[srcOffset] * alphaValue);
                }
            } else {
                result += (updatesLocalAddr[srcOffset]);
            }
        }

        int64_t gmDstOffset = varStride * (preIdx + preInternalIdx) + sortedAddr[uniqueIdCountAddr[idx]] * afterAxis +
                              innerOffset;
        if constexpr (IsSameType<VAR_T, bfloat16_t>::value || IsSameType<VAR_T, half>::value) {
            asc_atomic_add(varAddr + gmDstOffset, static_cast<VAR_T>(reslut_f));
        } else {
            asc_atomic_add(varAddr + gmDstOffset, result);
        }
    }
}

// 参考 scatter_elements_v2 SelectAdaptiveGroupShift 的自适应分组：目标每个 lane 处理
// DUP_UPDATES_PER_LANE 个重复值，组内 lane 数为 1 << groupShift（上限一个 warp）。
// 区别在于此处 uniqueIdNum 在标量侧已知，无需在 VF 内采样估计；且 blockDim 必须在
// asc_vf_call 前确定，因此 groupShift 在标量侧直接算出
__aicore__ inline uint32_t SelectDupGroupShift(uint32_t indicesCount, uint32_t uniqueIdNum, uint32_t afterAxis)
{
    if (uniqueIdNum == 0 || afterAxis >= MAX_AFTER_THREAD_LIMIT) {
        return 0;
    }
    const uint32_t avgDup = (indicesCount + uniqueIdNum - 1) / uniqueIdNum;
    uint32_t groupShift = 0;
    while (groupShift < MAX_DUP_GROUP_SHIFT && avgDup > (DUP_UPDATES_PER_LANE << groupShift)) {
        ++groupShift;
    }
    // x 维线程数 afterAxis << groupShift 不能超过单线程块线程上限
    while (groupShift > 0 && (afterAxis << groupShift) > USED_THREAD_SORT) {
        --groupShift;
    }
    return groupShift;
}

// 组内归约：参考 scatter_elements_v2 ReduceAdaptiveGroup 的 butterfly shuffle，
// width = groupSize 的 shuffle 分段天然不跨行、不跨 warp（blockDim.x 为 groupSize 的倍数）
template <typename T>
__simt_callee__ __aicore__ inline T ReduceDupGroup(T value, uint32_t groupShift)
{
    const uint32_t groupSize = 1U << groupShift;
    if constexpr (IsSameType<T, float>::value) {
        if (groupSize == DUP_WARP_SIZE) {
            return asc_reduce_add(value);
        }
    }
    const uint32_t lane = threadIdx.x & (groupSize - 1U);
    for (uint32_t delta = groupSize >> 1; delta > 0; delta >>= 1) {
        // 未分到重复值的 lane 贡献为 0，但必须全员参与 shuffle 集合通信
        const T other = asc_shfl_down(value, delta, groupSize);
        if (lane < delta) {
            value += other;
        }
    }
    return value;
}

// 重复度高时的多线程版本：y 维（外层）线程仍按 SimtCompute 的方式遍历不同的 index 值；
// x 维扩展为 afterAxis << groupShift，低 groupShift 位的多个 lane 分摊同一个值的重复项，
// 组内 ReduceDupGroup 归约后仅 lane0 对 GM 做一次原子加
template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD_SORT) inline void SimtComputeWarpDup(
    COMP_T varInAxis, uint32_t afterAxis, uint32_t uniqueIdNum, uint32_t updatesPreNum, uint32_t updatesStride,
    int64_t preIdx, __ubuf__ IDX_T* sortedAddr, __ubuf__ uint32_t* updatesOriginIdxAddr,
    __ubuf__ int32_t* uniqueIdCountAddr, __ubuf__ VAR_T* updatesLocalAddr, __gm__ VAR_T* varAddr, __gm__ VAR_T* alpha,
    uint32_t m0, uint32_t shift0, uint32_t groupShift)
{
    COMP_T varStride = varInAxis * afterAxis;
    VAR_T alphaValue = 1;
    if constexpr (WITH_ALPHA) {
        alphaValue = alpha[0];
    }
    float alphaValueFloat = static_cast<float>(alphaValue);

    const uint32_t groupSize = 1U << groupShift;
    const uint32_t lane = threadIdx.x & (groupSize - 1U);
    const uint32_t innerOffset = threadIdx.x >> groupShift;

    uint32_t threadBlockIdx = threadIdx.y;
    uint32_t threadBlockNum = blockDim.y;

    for (uint32_t i = threadBlockIdx; i < uniqueIdNum * updatesPreNum; i += threadBlockNum) {
        uint32_t preInternalIdx = Simt::UintDiv(i, m0, shift0); // 计算当前线程处于当前pre循环第几个pre
        uint32_t idx = i - uniqueIdNum * preInternalIdx; // 计算当前线程对应排序后无重复indices的第几个
        const int32_t dupStart = uniqueIdCountAddr[idx];
        const int32_t dupEnd = uniqueIdCountAddr[idx + 1];
        // 该判断只依赖 y 维数据，组内所有 lane 走同一分支，保证归约时全员参与
        if (sortedAddr[dupStart] < 0 || sortedAddr[dupStart] >= varInAxis) {
            continue;
        }

        VAR_T result = 0;
        float reslut_f = 0;
        // 内层：多个 lane 以 groupSize 为步进分摊该值的重复项，代替单线程串行累加
        for (int32_t tid = dupStart + static_cast<int32_t>(lane); tid < dupEnd;
             tid += static_cast<int32_t>(groupSize)) {
            int32_t srcOffset = updatesOriginIdxAddr[tid] * afterAxis + innerOffset; // 获取当前update在当前pre的偏移
            srcOffset = srcOffset + updatesStride * preInternalIdx;

            if constexpr (WITH_ALPHA) {
                if constexpr (IsSameType<VAR_T, bfloat16_t>::value || IsSameType<VAR_T, half>::value) {
                    reslut_f += (static_cast<float>(updatesLocalAddr[srcOffset]) * alphaValueFloat);
                } else {
                    result += (updatesLocalAddr[srcOffset] * alphaValue);
                }
            } else {
                result += (updatesLocalAddr[srcOffset]);
            }
        }

        int64_t gmDstOffset = varStride * (preIdx + preInternalIdx) + sortedAddr[dupStart] * afterAxis + innerOffset;
        if constexpr (IsSameType<VAR_T, bfloat16_t>::value || IsSameType<VAR_T, half>::value) {
            float lanePartial = 0;
            if constexpr (WITH_ALPHA) {
                lanePartial = reslut_f;
            } else {
                lanePartial = static_cast<float>(result);
            }
            const float groupSum = ReduceDupGroup(lanePartial, groupShift);
            if (lane == 0) {
                asc_atomic_add(varAddr + gmDstOffset, static_cast<VAR_T>(groupSum));
            }
        } else {
            const VAR_T groupSum = ReduceDupGroup(result, groupShift);
            if (lane == 0) {
                asc_atomic_add(varAddr + gmDstOffset, groupSum);
            }
        }
    }
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD_SORT) inline void InplaceIndexAddSimtSort<
    VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS, CAST_MODE>::SimtComputeNoSort(COMP_T varInAxis, uint32_t afterAxis,
                                                                                   COMP_T preAxis, COMP_T updatesInAxis,
                                                                                   COMP_T indicesOffset,
                                                                                   uint32_t indicesCount,
                                                                                   __ubuf__ IDX_T* indicesLocalAddr,
                                                                                   __gm__ VAR_T* varAddr,
                                                                                   __gm__ VAR_T* updatesAddr,
                                                                                   __gm__ VAR_T* alpha, uint32_t m1,
                                                                                   uint32_t shift1)
{
    COMP_T varStride = varInAxis * afterAxis;
    COMP_T updatesStride = updatesInAxis * afterAxis;
    VAR_T alphaValue = 1;
    if constexpr (WITH_ALPHA) {
        alphaValue = alpha[0];
    }
    float alphaValueFloat = static_cast<float>(alphaValue);

    uint32_t threadBlockIdx = threadIdx.y;
    uint32_t threadBlockNum = blockDim.y;
    uint32_t innerOffset = threadIdx.x;

    for (uint32_t i = threadBlockIdx; i < indicesCount * preAxis; i += threadBlockNum) { // 每个循环对应其中一行updates
        uint32_t preIdx = Simt::UintDiv(i, m1, shift1);       // 计算当前线程处于第几个pre
        uint32_t indicesLocalIdx = i - indicesCount * preIdx; // 计算当前线程对应第几个indices

        if (indicesLocalAddr[indicesLocalIdx] < 0 || indicesLocalAddr[indicesLocalIdx] >= varInAxis) {
            continue;
        }
        VAR_T result = 0;
        float reslut_f = 0;

        int32_t srcOffset = (indicesLocalIdx + indicesOffset) * afterAxis +
                            innerOffset;                // 获取当前updates在当前pre的偏移
        srcOffset = srcOffset + updatesStride * preIdx; // 当前updates总偏移
        if constexpr (WITH_ALPHA) {
            if constexpr (IsSameType<VAR_T, bfloat16_t>::value || IsSameType<VAR_T, half>::value) {
                reslut_f += (static_cast<float>(updatesAddr[srcOffset]) * alphaValueFloat);
            } else {
                result += (updatesAddr[srcOffset] * alphaValue);
            }
        } else {
            result += (updatesAddr[srcOffset]);
        }

        int64_t gmDstOffset = varStride * preIdx + indicesLocalAddr[indicesLocalIdx] * afterAxis + innerOffset;
        if constexpr (IsSameType<VAR_T, bfloat16_t>::value || IsSameType<VAR_T, half>::value) {
            asc_atomic_add(varAddr + gmDstOffset, static_cast<VAR_T>(reslut_f));
        } else {
            asc_atomic_add(varAddr + gmDstOffset, result);
        }
    }
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__aicore__ inline void InplaceIndexAddSimtSort<VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS, CAST_MODE>::Compute(
    uint32_t uniqueIdNum, int64_t preIdx, uint32_t indicesCount, uint32_t updatesPreNum, float maxScore)
{
    uint32_t afterAxis = td_.afterAxis;
    COMP_T varInAxis = td_.varInAxis;
    uint32_t updatesLocalStride = ops::CeilAlign(
        indicesCount * afterAxis,
        static_cast<uint32_t>(UB_AGLIN_VALUE / sizeof(VAR_T))); // 每次处理的indices数量对应1个pre的updates对齐的数量

    LocalTensor<VAR_T> updatesLocal = updatesInQueue_.DeQue<VAR_T>();
    LocalTensor<CAST_T> indicesSortedLocal = sortIndicesQue_.Get<CAST_T>();
    LocalTensor<uint32_t> updatesOriginIdxLocal = updatesOriginIdexQue_.Get<uint32_t>();
    LocalTensor<int32_t> uniqueIdCountLocal = uniqueIdCountQue_.Get<int32_t>();
    LocalTensor<uint8_t> sharedTmpBuffer = sharedTmpBuf_.Get<uint8_t>();

    __ubuf__ CAST_T* indicesSortedPtr = (__ubuf__ CAST_T*)(indicesSortedLocal.GetPhyAddr()) + shiftOffset_;
    __ubuf__ VAR_T* updatesLocalPtr = (__ubuf__ VAR_T*)(updatesLocal.GetPhyAddr());
    __ubuf__ uint32_t* updatesOriginIdxPtr = (__ubuf__ uint32_t*)(updatesOriginIdxLocal.GetPhyAddr());
    __ubuf__ int32_t* uniqueIdCountPtr = (__ubuf__ int32_t*)(uniqueIdCountLocal.GetPhyAddr());

    uint32_t m0 = 1;
    uint32_t shift0 = 1;
    GetUintDivMagicAndShift(m0, shift0, uniqueIdNum);

    // maxScore 大于阈值说明重复度很高：外层线程遍历不同的值，内层多个 lane 分摊每个值的重复项
    uint32_t groupShift = 0;
    if (maxScore > SIMT_DUP_PARALLEL_THRESHOLD) {
        groupShift = SelectDupGroupShift(indicesCount, uniqueIdNum, afterAxis);
    }

    if (groupShift > 0) {
        uint32_t threadPerRow = afterAxis << groupShift;
        uint32_t maxThreadBlock = USED_THREAD_SORT / threadPerRow; // threadPerRow 已被约束不超过线程上限
        uint32_t threadBlock = maxThreadBlock < uniqueIdNum * updatesPreNum ? maxThreadBlock :
                                                                              uniqueIdNum * updatesPreNum;
        asc_vf_call<SimtComputeWarpDup<VAR_T, CAST_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS, CAST_MODE>>(
            dim3({threadPerRow, threadBlock}), varInAxis, afterAxis, uniqueIdNum, updatesPreNum, updatesLocalStride,
            preIdx, indicesSortedPtr, updatesOriginIdxPtr, uniqueIdCountPtr, updatesLocalPtr,
            (__gm__ VAR_T*)(var_.GetPhyAddr()), (__gm__ VAR_T*)(alpha_.GetPhyAddr()), m0, shift0, groupShift);
    } else {
        COMP_T calcCount = afterAxis * uniqueIdNum * updatesPreNum;
        uint32_t currentMaxThread = calcCount >= USED_THREAD_SORT ? USED_THREAD_SORT : calcCount;
        uint32_t threadBlock = currentMaxThread / afterAxis;
        threadBlock = threadBlock < uniqueIdNum * updatesPreNum ? threadBlock : uniqueIdNum * updatesPreNum;

        asc_vf_call<SimtCompute<VAR_T, CAST_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS, CAST_MODE>>(
            dim3({afterAxis, threadBlock}), varInAxis, afterAxis, uniqueIdNum, updatesPreNum, updatesLocalStride,
            preIdx, indicesSortedPtr, updatesOriginIdxPtr, uniqueIdCountPtr, updatesLocalPtr,
            (__gm__ VAR_T*)(var_.GetPhyAddr()), (__gm__ VAR_T*)(alpha_.GetPhyAddr()), m0, shift0);
    }

    updatesInQueue_.FreeTensor(updatesLocal);
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__aicore__ inline void InplaceIndexAddSimtSort<VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS,
                                               CAST_MODE>::ComputeNoSort(int64_t loopIdx, uint32_t indicesCount,
                                                                         LocalTensor<IDX_T> indicesLocal)
{
    uint32_t afterAxis = td_.afterAxis;
    COMP_T preAxis = td_.preAxis;
    COMP_T varInAxis = td_.varInAxis;
    COMP_T updatesInAxis = td_.updatesInAxis;
    COMP_T indicesOffset = loopIdx * td_.indicesUbFactor + blockIdx_ * td_.eachCoreIndexCount;

    __ubuf__ IDX_T* indicesLocalPtr = (__ubuf__ IDX_T*)(indicesLocal.GetPhyAddr());

    uint32_t m1 = 1;
    uint32_t shift1 = 1;
    GetUintDivMagicAndShift(m1, shift1, indicesCount);

    COMP_T calaUpdatesCount = indicesCount * preAxis * afterAxis;
    uint32_t currentMaxThread = calaUpdatesCount >= USED_THREAD_SORT ? USED_THREAD_SORT : calaUpdatesCount;
    uint32_t threadBlock = currentMaxThread / afterAxis;
    threadBlock = threadBlock < indicesCount * preAxis ? threadBlock : indicesCount * preAxis;

    asc_vf_call<InplaceIndexAddSimtSort<VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS, CAST_MODE>::SimtComputeNoSort>(
        dim3({afterAxis, threadBlock}), varInAxis, afterAxis, preAxis, updatesInAxis, indicesOffset, indicesCount,
        indicesLocalPtr, (__gm__ VAR_T*)(var_.GetPhyAddr()), (__gm__ VAR_T*)(updates_.GetPhyAddr()),
        (__gm__ VAR_T*)(alpha_.GetPhyAddr()), m1, shift1);
}

template <typename VAR_T, typename IDX_T, typename COMP_T, bool WITH_ALPHA, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
__aicore__ inline void InplaceIndexAddSimtSort<VAR_T, IDX_T, COMP_T, WITH_ALPHA, IS_CONTIGUOUS, CAST_MODE>::Process()
{
    uint32_t indicesCount = 0;
    for (int64_t idx = 0; idx < indicesLoopCount_; idx++) {
        indicesCount = (idx == indicesLoopCount_ - 1) ? static_cast<uint32_t>(indicesTailLoopLength_) :
                                                        static_cast<uint32_t>(td_.indicesUbFactor);
        CopyInIndices(idx, indicesCount);
        LocalTensor<IDX_T> indicesLocal = indicesInQueue_.DeQue<IDX_T>();
        LocalTensor<float> hashLocal = hashBuffer_.Get<float>();
        float maxScore = 0.0f;
        if constexpr (IsSameType<IDX_T, int32_t>::value) {
            IndexStatisticInt32<IDX_T>(indicesLocal, hashLocal, maxScore, static_cast<int64_t>(indicesCount),
                                       td_.afterAxis);
        } else {
            IndexStatisticInt64<IDX_T>(indicesLocal, hashLocal, maxScore, static_cast<int64_t>(indicesCount),
                                       td_.afterAxis);
        }

        if (maxScore > SIMT_SORT_HIST_THRESHOLD) {
            LocalTensor<uint32_t> updatesOriginIdxLocal = updatesOriginIdexQue_.Get<uint32_t>();
            LocalTensor<int32_t> uniqueIdCountLocal = uniqueIdCountQue_.Get<int32_t>();
            LocalTensor<uint8_t> sharedTmpBuffer = sharedTmpBuf_.Get<uint8_t>();
            uint32_t uniqueIdNum = 0;
            if constexpr (CAST_MODE == CAST_0) {
                LocalTensor<IDX_T> indicesSortedLocal = sortIndicesQue_.Get<IDX_T>();
                uniqueIdNum = this->SortAndComputeUniqueIdx(indicesCount, indicesLocal, indicesSortedLocal,
                                                            uniqueIdCountLocal, updatesOriginIdxLocal, sharedTmpBuffer);
            } else {
                LocalTensor<CAST_T> indicesSortedLocal = sortIndicesQue_.Get<CAST_T>();
                LocalTensor<CAST_T> indicesCastLocal = castIndicesQue_.Get<CAST_T>();
                IndicesSortCastSimt<IDX_T, CAST_T, CAST_MODE>(indicesLocal, indicesCastLocal, uniqueIdCountLocal,
                                                              indicesCount);
                uniqueIdNum = this->SortAndComputeUniqueIdx(indicesCount, indicesCastLocal, indicesSortedLocal,
                                                            uniqueIdCountLocal, updatesOriginIdxLocal, sharedTmpBuffer);
            }
            uint32_t updatesPreNum = 0;
            for (int64_t preLoopIdx = 0; preLoopIdx < td_.updatesPreLoop; preLoopIdx++) {
                updatesPreNum = (preLoopIdx == td_.updatesPreLoop - 1) ? static_cast<uint32_t>(td_.tailUpdatesPreNum) :
                                                                         static_cast<uint32_t>(td_.normalUpdatesPreNum);
                CopyInUpdates(idx, preLoopIdx * td_.normalUpdatesPreNum, indicesCount, updatesPreNum);
                Compute(uniqueIdNum, preLoopIdx * td_.normalUpdatesPreNum, indicesCount, updatesPreNum, maxScore);
            }
        } else {
            ComputeNoSort(idx, indicesCount, indicesLocal);
        }

        indicesInQueue_.FreeTensor(indicesLocal);
    }
}
} // namespace InplaceIndexAdd

#endif
