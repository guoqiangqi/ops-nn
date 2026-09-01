/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_broadcast.h
 * \brief Ascendc index broadcast kernel
 */

#ifndef ASCENDC_INDEX_BROADCAST_H_
#define ASCENDC_INDEX_BROADCAST_H_

#include "index.h"

template <typename T>
struct BroadcastCalcParams {
    uint64_t indexedDimStride_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t nonIndexedStride_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t fusedNonIndexedStride_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    T indexedShape_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t indexList_[8];
    T shift_[3];
    T m_[3];

    // runtime loop bounds
    T indexedDimNum_ = 0;
    T nonIndexedDimNum_ = 0;
    T broadcastDimNum_ = 0;
    // broadcast coordinate decomposition: broadcastCumStride_[d] = product(broadcastShape[d+1 .. dimNum-1])
    T broadcastCumStride_[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    T broadcastM_[8] = {0};
    T broadcastShift_[8] = {0};
    // effectiveStride_[j][d] = indexOriginalStride_[j][d] * broadcastMask_[j][d], 0 means broadcast dim
    T effectiveStride_[8][8] = {{0}};
};

namespace Index {

/*
occasion 1: those indexed dimensions are continuous (broadcast scenario)
    x shape = (a, b, c, d)
    only 2 dims in the middle are indexed
        Index1 shape: (e, f)
        Index2 shape: (e, 1) -> broadcast to (e, f)
    y = x[:, index1, index2, :]
    output shape (a, e, f, d)

compute logic:
    for (n = 0; n < a; ++n) {
        for (i = 0; i < e*f; ++i) {
            for (j = 0; j < d; ++j) {
                localIdx1 = i; localIdx2 = i / f;
                y[n * e*f*d + i * d + j] =
                    x[n * b*c*d + index1[localIdx1] * stride1 + index2[localIdx2] * stride2 + j]
            }
        }
    }
*/
template <typename T, typename F, typename P, typename T2, uint16_t LAUNCH_BOUND_LIMIT>
__simt_vf__ __aicore__ LAUNCH_BOUND(LAUNCH_BOUND_LIMIT) inline void SimtComputeBroadcastContinue(
    uint32_t blockId_, T2 outputLength_, uint32_t blockNums_, uint32_t secondThirdLoopLength_, T2 formerNonIndexStride_,
    uint32_t thirdLoopLength_, __gm__ T* outputGm_, __gm__ T* inputXGm_, __ubuf__ BroadcastCalcParams<T2>* calcParamsPtr_)
{
    const uint32_t indexedDimNum = static_cast<uint32_t>(calcParamsPtr_->indexedDimNum_);
    const uint32_t broadcastDimNum = static_cast<uint32_t>(calcParamsPtr_->broadcastDimNum_);

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 remLength = i;
        if (formerNonIndexStride_ != 1) {
            // quick div for i / secondThirdLoopLength_
            T2 firstLoopIdx = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->m_[0], calcParamsPtr_->shift_[0]);

            inputIndex += firstLoopIdx * formerNonIndexStride_;
            remLength = remLength - firstLoopIdx * secondThirdLoopLength_;
        }

        // quick div for remLength / thirdLoopLength_
        T2 secondLoopIdx = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->m_[1], calcParamsPtr_->shift_[1]);

        T2 thirdLoopIdx = remLength - thirdLoopLength_ * secondLoopIdx;

        // decompose secondLoopIdx to broadcast coordinates, row-major by cumulative strides
        T2 coord[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        T2 remIdx = secondLoopIdx;
        for (uint32_t d = 0; d < broadcastDimNum; ++d) {
            coord[d] = AscendC::Simt::UintDiv(remIdx, calcParamsPtr_->broadcastM_[d], calcParamsPtr_->broadcastShift_[d]);
            remIdx -= coord[d] * calcParamsPtr_->broadcastCumStride_[d];
        }

        // gather each index tensor value at its own (broadcast-aware) local offset
        for (uint32_t j = 0; j < indexedDimNum; ++j) {
            T2 localIdx = 0;
            for (uint32_t d = 0; d < broadcastDimNum; ++d) {
                localIdx += coord[d] * calcParamsPtr_->effectiveStride_[j][d];
            }
            const __gm__ P* indexGm = reinterpret_cast<const __gm__ P*>(calcParamsPtr_->indexList_[j]);
            int64_t curIdx = indexGm[localIdx];
            if (curIdx < 0) {
                curIdx += calcParamsPtr_->indexedShape_[j];
            }
            inputIndex += static_cast<T2>(curIdx) * calcParamsPtr_->indexedDimStride_[j];
        }
        inputIndex += thirdLoopIdx;
        F()(outputGm_, inputXGm_, i, inputIndex);
    }
}

/*
occasion 2: those indexed dimensions are not continuous (broadcast scenario)
    x shape = (a, b, c, d)
    the first and the third dim are indexed
        Index1 shape: (e, f)
        Index2 shape: (e, 1) -> broadcast to (e, f)
    y = x[index1, :, index2, :]
    output shape (e, f, b, d)

compute logic:
    for (i = 0; i < e*f; ++i) {
        for (j = 0; j < b; ++j) {
            for (k = 0; k < d; ++) {
                localIdx1 = i; localIdx2 = i / f;
                y[i * b*d + j * d + k] =
                    x[index1[localIdx1] * b*c*d + j * c*d + index2[localIdx2] * d + k]
            }
        }
    }
*/
template <typename T, typename F, typename P, typename T2, uint16_t LAUNCH_BOUND_LIMIT>
__simt_vf__ __aicore__ LAUNCH_BOUND(LAUNCH_BOUND_LIMIT) inline void SimtComputeBroadcastNonContinue(
    uint32_t blockId_, T2 outputLength_, uint32_t blockNums_, T2 innerLoopLength_, T2 m3_, T2 shift3_,
    __gm__ T* outputGm_, __gm__ T* inputXGm_, __ubuf__ BroadcastCalcParams<T2>* calcParamsPtr_)
{
    const uint32_t indexedDimNum = static_cast<uint32_t>(calcParamsPtr_->indexedDimNum_);
    const uint32_t nonIndexedDimNum = static_cast<uint32_t>(calcParamsPtr_->nonIndexedDimNum_);
    const uint32_t broadcastDimNum = static_cast<uint32_t>(calcParamsPtr_->broadcastDimNum_);

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        // quick div for i / innerLoopLength_
        T2 outLoopIdx = AscendC::Simt::UintDiv(i, m3_, shift3_);

        // decompose outLoopIdx to broadcast coordinates, row-major by cumulative strides
        T2 coord[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        T2 remIdx = outLoopIdx;
        for (uint32_t d = 0; d < broadcastDimNum; ++d) {
            coord[d] = AscendC::Simt::UintDiv(remIdx, calcParamsPtr_->broadcastM_[d], calcParamsPtr_->broadcastShift_[d]);
            remIdx -= coord[d] * calcParamsPtr_->broadcastCumStride_[d];
        }

        T2 inputIndex = 0;
        for (uint32_t j = 0; j < indexedDimNum; ++j) {
            T2 localIdx = 0;
            for (uint32_t d = 0; d < broadcastDimNum; ++d) {
                localIdx += coord[d] * calcParamsPtr_->effectiveStride_[j][d];
            }
            const __gm__ P* indexGm = reinterpret_cast<const __gm__ P*>(calcParamsPtr_->indexList_[j]);
            int64_t curIdx = indexGm[localIdx];
            if (curIdx < 0) {
                curIdx += calcParamsPtr_->indexedShape_[j];
            }
            inputIndex += static_cast<T2>(curIdx) * calcParamsPtr_->indexedDimStride_[j];
        }

        // expand the non-indexed dimensions of the output element
        T2 remLength = i - outLoopIdx * innerLoopLength_;
        for (uint32_t k = 0; k < nonIndexedDimNum; ++k) {
            T2 currentLoopIdx = remLength / calcParamsPtr_->fusedNonIndexedStride_[k];
            inputIndex += currentLoopIdx * calcParamsPtr_->nonIndexedStride_[k];
            remLength = remLength - currentLoopIdx * calcParamsPtr_->fusedNonIndexedStride_[k];
        }
        F()(outputGm_, inputXGm_, i, inputIndex);
    }
}

template <typename T, typename F, typename P, typename T2>
class KernelIndexBroadcast {
public:
    __aicore__ inline KernelIndexBroadcast(){};
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, IndexSimtTilingData tilingData, GM_ADDR value = nullptr);
    __aicore__ inline void ComputeStrides(IndexSimtTilingData tilingData);

    __aicore__ inline void Process();
    __aicore__ inline __gm__ P* GetInputTensorAddr(uint16_t index);

private:
    TPipe pipe;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::GlobalTensor<T> inputXGm_;
    AscendC::GlobalTensor<int64_t> indexedDim_;
    TBuf<TPosition::VECCALC> Buf_;

    GM_ADDR inTensorPtr_ = nullptr;

    uint64_t inputLength_{1};
    uint64_t outputLength_{1};
    uint32_t indexedDimNum_{1};
    uint64_t indexSize_{1};
    uint32_t nonIndexedDimNum_{0};
    uint32_t indexedSizesNum_{0};
    uint32_t indexContinue_{1};
    uint64_t formerNonIndexStride_{1};
    uint32_t threadDim_{1};
    uint32_t smallThreadDim_{1};
    uint32_t blockId_;
    uint32_t blockNums_;
    bool isSmallIndexSize{false};

    T2 thirdLoopLength_{0};
    T2 firstLoopLength_{1};
    T2 secondThirdLoopLength_{0};
    T2 innerLoopLength_{0};

    T2 shift1_{0};
    T2 shift2_{0};
    T2 shift3_{0};
    T2 m1_{0};
    T2 m2_{0};
    T2 m3_{0};

    __ubuf__ BroadcastCalcParams<T2>* calcParamsPtr_;
};

template <typename T, typename F, typename P, typename T2>
__aicore__ inline __gm__ P* KernelIndexBroadcast<T, F, P, T2>::GetInputTensorAddr(uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr; // The offset of the data address from the first address.
    // Moving 3 bits to the right means dividing by sizeof(uint64 t).
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexBroadcast<T, F, P, T2>::ComputeStrides(IndexSimtTilingData tilingData)
{
    // compute different kinds of strides
    uint64_t currentStride = 1;
    uint64_t fusedStride = 1;
    int32_t firstIndexedDim = -1;
    uint32_t nonContinueNum = 0;
    uint32_t nonIndexedNum = nonIndexedDimNum_;
    uint32_t indexedNum = tilingData.indexedDimNum;

    for (int i = tilingData.inputDimNum - 1; i >= 0; --i) {
        if (i >= indexedSizesNum_ || !indexedDim_(i)) {
            calcParamsPtr_->nonIndexedStride_[nonIndexedNum - 1] = currentStride;
            // the strides of the new tensor formed by those dim that are not indexed
            calcParamsPtr_->fusedNonIndexedStride_[nonIndexedNum - 1] = fusedStride;
            fusedStride *= tilingData.inputShape[i];
            --nonIndexedNum;
        } else {
            calcParamsPtr_->indexedShape_[indexedNum - 1] = tilingData.inputShape[i];
            calcParamsPtr_->indexedDimStride_[indexedNum - 1] = currentStride;
            --indexedNum;
            firstIndexedDim = i;
            if (i == tilingData.inputDimNum - 1 || (i > indexedSizesNum_) || !indexedDim_(i + 1)) {
                ++nonContinueNum;
            }
        }
        currentStride *= tilingData.inputShape[i];
    }
    if (nonContinueNum > 1) {
        indexContinue_ = 0;
    }

    // for the continuous occasion whose highest dimension is not indexed, acquire those dimensions' lowest strides
    if (indexContinue_ && (indexedSizesNum_ == 0 || !indexedDim_(0))) {
        formerNonIndexStride_ = calcParamsPtr_->indexedDimStride_[0] * tilingData.inputShape[firstIndexedDim];
    }
    thirdLoopLength_ = outputLength_ / indexSize_;
    // the highest dim is not indexed, update the first loop length and second loop length
    if (formerNonIndexStride_ != 1) {
        firstLoopLength_ = inputLength_ / formerNonIndexStride_;
    }
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexBroadcast<T, F, P, T2>::Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes,
                                                               GM_ADDR indexedStrides, GM_ADDR indices,
                                                               IndexSimtTilingData tilingData, GM_ADDR value)
{
    inputXGm_.SetGlobalBuffer((__gm__ T*)(inputX), tilingData.inputLength);
    outputGm_.SetGlobalBuffer((__gm__ T*)(output), tilingData.outputLength);
    indexedDim_.SetGlobalBuffer((__gm__ int64_t*)(indexedSizes), tilingData.inputDimNum);
    pipe.InitBuffer(Buf_, sizeof(BroadcastCalcParams<T2>));
    LocalTensor<int64_t> calcParamsUb = Buf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ BroadcastCalcParams<T2>*)calcParamsUb.GetPhyAddr();
    // get dynamic input tensor
    inTensorPtr_ = indices;
    for (size_t i = 0; i < tilingData.indexedDimNum; ++i) {
        calcParamsPtr_->indexList_[i] = (uint64_t)GetInputTensorAddr(i);
    }
    inputLength_ = tilingData.inputLength;
    outputLength_ = tilingData.outputLength;
    indexedDimNum_ = tilingData.indexedDimNum;
    indexSize_ = tilingData.indexSize;
    nonIndexedDimNum_ = tilingData.inputDimNum - tilingData.indexedDimNum;
    indexedSizesNum_ = tilingData.indexedSizesNum;
    this->blockId_ = GetBlockIdx();
    this->blockNums_ = GetBlockNum();

    isSmallIndexSize = indexSize_ < INDEX_THRESHOLD;
    if (isSmallIndexSize) {
        threadDim_ = THREAD_DIM_SMALL;
        smallThreadDim_ = SMALL_THREAD_DIM;
    } else {
        threadDim_ = THREAD_DIM;
        smallThreadDim_ = SMALL_THREAD_DIM_LAUNCH_BOUND;
    }

    ComputeStrides(tilingData);
    thirdLoopLength_ /= firstLoopLength_;
    secondThirdLoopLength_ = outputLength_ / firstLoopLength_;
    innerLoopLength_ = outputLength_ / indexSize_;

    GetUintDivMagicAndShift(m1_, shift1_, secondThirdLoopLength_);
    GetUintDivMagicAndShift(m2_, shift2_, thirdLoopLength_);
    GetUintDivMagicAndShift(m3_, shift3_, innerLoopLength_);
    calcParamsPtr_->shift_[INDEX_ZERO] = shift1_;
    calcParamsPtr_->shift_[INDEX_ONE] = shift2_;
    calcParamsPtr_->shift_[INDEX_TWO] = shift3_;
    calcParamsPtr_->m_[INDEX_ZERO] = m1_;
    calcParamsPtr_->m_[INDEX_ONE] = m2_;
    calcParamsPtr_->m_[INDEX_TWO] = m3_;

    // init runtime loop bounds for broadcast vf functions
    calcParamsPtr_->indexedDimNum_ = static_cast<T2>(indexedDimNum_);
    calcParamsPtr_->nonIndexedDimNum_ = static_cast<T2>(nonIndexedDimNum_);
    calcParamsPtr_->broadcastDimNum_ = static_cast<T2>(tilingData.broadcastDimNum);

    // compute cumulative strides for row-major coordinate decomposition:
    // cumStride[d] = product(broadcastShape[d+1 .. dimNum-1]), cumStride[dimNum-1] = 1
    const uint32_t bDim = tilingData.broadcastDimNum;
    T2 cumStride[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    for (int32_t d = static_cast<int32_t>(bDim) - 1; d >= 0; --d) {
        if (d == static_cast<int32_t>(bDim) - 1) {
            cumStride[d] = 1;
        } else {
            cumStride[d] = cumStride[d + 1] * static_cast<T2>(tilingData.broadcastShape[d + 1]);
        }
    }
    for (uint32_t d = 0; d < DIM_NUMS_EIGHT; ++d) {
        T2 divisor = (d < bDim) ? cumStride[d] : 1;
        T2 m = 0;
        T2 shift = 0;
        GetUintDivMagicAndShift(m, shift, divisor);
        calcParamsPtr_->broadcastM_[d] = m;
        calcParamsPtr_->broadcastShift_[d] = shift;
        calcParamsPtr_->broadcastCumStride_[d] = divisor;
    }

    // effectiveStride = originalStride * mask, 0 stride means the dim is broadcast
    for (uint32_t j = 0; j < tilingData.indexedDimNum; ++j) {
        for (uint32_t d = 0; d < DIM_NUMS_EIGHT; ++d) {
            T2 stride = static_cast<T2>(tilingData.indexOriginalStride[j][d]);
            T2 mask = static_cast<T2>(tilingData.broadcastMask[j][d]);
            calcParamsPtr_->effectiveStride_[j][d] = stride * mask;
        }
    }
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexBroadcast<T, F, P, T2>::Process()
{
    DataSyncBarrier<MemDsbT::UB>();
    if (indexContinue_) {
        if (indexedDimNum_ < DIM_NUMS_FIVE) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeBroadcastContinue<T, F, P, T2, THREAD_DIM_SMALL>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeBroadcastContinue<T, F, P, T2, THREAD_DIM>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeBroadcastContinue<T, F, P, T2, SMALL_THREAD_DIM>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeBroadcastContinue<T, F, P, T2, SMALL_THREAD_DIM_LAUNCH_BOUND>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        }
    } else {
        asc_vf_call<SimtComputeBroadcastNonContinue<T, F, P, T2, THREAD_DIM>>(
            dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    }
}
} // namespace Index

#endif // ASCENDC_INDEX_BROADCAST_H_
