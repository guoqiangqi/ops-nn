/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index.h
 * \brief Ascendc index kernel
 */

#ifndef ASCENDC_INDEX_SIMT_H_
#define ASCENDC_INDEX_SIMT_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "index_tiling_data.h"

#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
template <typename T>
struct calcParams {
    uint64_t indexedDimStride_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t nonIndexedStride_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t fusedNonIndexedStride_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    T indexedShape_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t indexList_[8];
    T shift_[3];
    T m_[3];
};

namespace Index {
using namespace AscendC;

#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_DIM = 128;
constexpr uint32_t SMALL_THREAD_DIM = 64;
constexpr uint32_t THREAD_DIM_LAUNCH_BOUND = 512;
constexpr uint32_t SMALL_THREAD_DIM_LAUNCH_BOUND = 256;
#else
constexpr uint32_t THREAD_DIM = 1024;
constexpr uint32_t THREAD_DIM_SMALL = 512;
constexpr uint32_t SMALL_THREAD_DIM = 256;
constexpr uint32_t THREAD_DIM_LAUNCH_BOUND = 512;
constexpr uint32_t SMALL_THREAD_DIM_LAUNCH_BOUND = 512;
#endif

constexpr uint32_t DIM_NUMS_ONE = 1;
constexpr uint32_t DIM_NUMS_TWO = 2;
constexpr uint32_t DIM_NUMS_THREE = 3;
constexpr uint32_t DIM_NUMS_FOUR = 4;
constexpr uint32_t DIM_NUMS_FIVE = 5;
constexpr uint32_t DIM_NUMS_SIX = 6;
constexpr uint32_t DIM_NUMS_SEVEN = 7;
constexpr uint32_t DIM_NUMS_EIGHT = 8;
constexpr uint32_t INDEX_ZERO = 0;
constexpr uint32_t INDEX_ONE = 1;
constexpr uint32_t INDEX_TWO = 2;
constexpr uint32_t INDEX_THRESHOLD = 1024;

typedef int32_t int4 __attribute__((ext_vector_type(4)));

template <typename Tp, Tp v>
struct integral_constant {
    static constexpr Tp value = v;
};
using true_type = integral_constant<bool, true>;
using false_type = integral_constant<bool, false>;
template <typename, typename>
struct is_same : public false_type {};
template <typename Tp>
struct is_same<Tp, Tp> : public true_type {};

// index assignment function
template <typename T, typename T2>
struct IndexAssign {
    __simt_callee__ __aicore__ inline IndexAssign() {}
    __simt_callee__ __aicore__ inline void operator()(__gm__ T* output, __gm__ T* input, T2 i, T2 idx)
    {
        output[i] = input[idx];
    }
};

// indexPut assignment function
template <typename T>
struct IndexPutAssign {
    __simt_callee__ __aicore__ inline IndexPutAssign() {}
    __simt_callee__ __aicore__ inline void operator()(__gm__ T* output, __gm__ T* input, uint64_t i, uint64_t idx)
    {
        output[idx] = input[i];
    }
};

// indexPut add function for accumulate mode
template <typename T>
struct IndexPutAdd {
    __simt_callee__ __aicore__ inline IndexPutAdd() {}
    __simt_callee__ __aicore__ inline void operator()(__gm__ T* output, __gm__ T* input, uint64_t i, uint64_t idx)
    {
        if constexpr (is_same<bool, T>::value) {
            if (input[i]) {
                output[idx] = true;
            }
        } else {
            asc_atomic_add(output + idx, input[i]);
        }
    }
};

constexpr uint32_t INT16_WORKSPACE_THREAD_NUM = 512;

struct IndexPutAddInt16ViaUint32 {
    __simt_callee__ __aicore__ inline void operator()(__gm__ int16_t* output, __gm__ int16_t* input, uint64_t i,
                                                    uint64_t idx)
    {
        auto* workspace = reinterpret_cast<__gm__ uint32_t*>(output);
        auto* valueBits = reinterpret_cast<__gm__ uint16_t*>(input);
        asc_atomic_add(workspace + idx, static_cast<uint32_t>(valueBits[i]));
    }
};

template <bool INIT_WORKSPACE>
__simt_vf__ __aicore__ LAUNCH_BOUND(INT16_WORKSPACE_THREAD_NUM) inline void ConvertInt16WorkspaceUb(
    __ubuf__ uint16_t* bits16, __ubuf__ uint32_t* bits32, uint32_t length, uint32_t step16, uint32_t step32)
{
    for (uint32_t i = threadIdx.x; i < length; i += blockDim.x) {
        if constexpr (INIT_WORKSPACE) {
            bits32[i * step32] = static_cast<uint32_t>(bits16[i * step16]);
        } else {
            bits16[i * step16] = static_cast<uint16_t>(bits32[i * step32]);
        }
    }
}

// Shared by the contiguous and strided paths. GM data is accessed only by MTE;
// the conversion VF sees UB pointers, so atomic updates cannot leave a stale SIMT load.
class Int16WorkspaceDma {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(bits16Buf_, INT16_WORKSPACE_TILE_ELEMENTS * sizeof(uint16_t));
        pipe.InitBuffer(bits32Buf_, INT16_WORKSPACE_TILE_ELEMENTS * sizeof(uint32_t));
        mte2ToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        vToMte3_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        mte3ToS_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    }

    __aicore__ static inline uint32_t TileElements(uint64_t stride)
    {
        if (stride == 1) {
            return INT16_WORKSPACE_TILE_ELEMENTS;
        }
        // Use a conservative 32-bit byte gap, including with older toolchains.
        // Larger gaps use one block and a 64-bit GM base instead of truncating stride.
        return stride == 0 || stride - 1 > UINT32_MAX / sizeof(uint32_t) ?
                   1 : INT16_WORKSPACE_SCATTER_ELEMENTS;
    }

    template <bool INIT_WORKSPACE>
    __aicore__ inline void Copy(GM_ADDR self, GM_ADDR workspace, uint64_t physical, uint32_t length, uint64_t stride)
    {
        if (length == 0) {
            return;
        }
        GlobalTensor<uint16_t> selfBits;
        GlobalTensor<uint32_t> accum;
        selfBits.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(self) + physical);
        accum.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace) + physical);
        LocalTensor<uint16_t> bits16 = bits16Buf_.Get<uint16_t>();
        LocalTensor<uint32_t> bits32 = bits32Buf_.Get<uint32_t>();
        const bool dense = stride == 1;
        const uint16_t blocks = dense ? 1 : static_cast<uint16_t>(length);
        const uint32_t len16 = dense ? length * sizeof(uint16_t) : sizeof(uint16_t);
        const uint32_t len32 = dense ? length * sizeof(uint32_t) : sizeof(uint32_t);
        const uint32_t gap16 = !dense && length > 1 ? static_cast<uint32_t>((stride - 1) * sizeof(uint16_t)) : 0;
        const uint32_t gap32 = !dense && length > 1 ? static_cast<uint32_t>((stride - 1) * sizeof(uint32_t)) : 0;
        // Normal mode aligns each scatter block to 32B in UB, not in GM.
        const uint32_t step16 = dense ? 1 : 32 / sizeof(uint16_t);
        const uint32_t step32 = dense ? 1 : 32 / sizeof(uint32_t);
        if constexpr (INIT_WORKSPACE) {
            DataCopyPad(bits16, selfBits, DataCopyExtParams{blocks, len16, gap16, 0, 0},
                        DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
        } else {
            DataCopyPad(bits32, accum, DataCopyExtParams{blocks, len32, gap32, 0, 0},
                        DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        asc_vf_call<ConvertInt16WorkspaceUb<INIT_WORKSPACE>>(
            dim3{INT16_WORKSPACE_THREAD_NUM}, reinterpret_cast<__ubuf__ uint16_t*>(bits16.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(bits32.GetPhyAddr()), length, step16, step32);
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        if constexpr (INIT_WORKSPACE) {
            DataCopyPad(accum, bits32, DataCopyExtParams{blocks, len32, 0, gap32, 0});
        } else {
            DataCopyPad(selfBits, bits16, DataCopyExtParams{blocks, len16, 0, gap16, 0});
        }
        // Finish writes before recycling either UB tile or reaching the inter-core barrier.
        SetFlag<HardEvent::MTE3_S>(mte3ToS_);
        WaitFlag<HardEvent::MTE3_S>(mte3ToS_);
    }

private:
    TBuf<TPosition::VECIN> bits16Buf_;
    TBuf<TPosition::VECOUT> bits32Buf_;
    event_t mte2ToV_;
    event_t vToMte3_;
    event_t mte3ToS_;
};

/*
occasion 1: those indexed dimensions are continuous
    x shape = (a, b, c, d)
    only 2 dims in the middle are indexed
        Index1 shape: (e, f)
        Index2 shape: (e, f)
    y = x[:, index1, index2, :]
    output shape （a, e, f, d)

    stride1 = c*d

compute logic：
    for (n = 0; n < a; ++n) {
        for (i = 0; i < e*f; ++i) {
            for (j = 0; j < d; ++j) {
                y[n * e*f*d + i * d + j] = x[n * b*c*d + index1[i] * stride1 + index2[i] * stride2 + j]
            }
        }
    }
*/
template <typename T, typename F, typename P, int Dim, typename T2, uint16_t LAUNCH_BOUND_LIMIT>
__simt_vf__ __aicore__ LAUNCH_BOUND(LAUNCH_BOUND_LIMIT) inline void SimtComputeContinue(
    uint32_t blockId_, T2 outputLength_, uint32_t blockNums_, uint32_t secondThirdLoopLength_, T2 formerNonIndexStride_,
    uint32_t thirdLoopLength_, __gm__ T* outputGm_, __gm__ T* inputXGm_, __ubuf__ calcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[Dim];
    T2 localIndexedShape[Dim];
    T2 localIndexedDimStride[Dim];

#pragma unroll
    for (uint16_t i = 0; i < Dim; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
        localIndexedShape[i] = calcParamsPtr_->indexedShape_[i];
        localIndexedDimStride[i] = calcParamsPtr_->indexedDimStride_[i];
    }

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

#pragma unroll
        for (uint16_t j = 0; j < Dim; ++j) {
            int64_t curIdx = localIndexList[j][secondLoopIdx];
            if (curIdx < 0) {
                curIdx += localIndexedShape[j];
            }
            inputIndex += curIdx * localIndexedDimStride[j];
        }
        inputIndex += thirdLoopIdx;
        F()(outputGm_, inputXGm_, i, inputIndex);
    }
    if constexpr (is_same<F, IndexPutAddInt16ViaUint32>::value) {
        asc_threadfence();
    }
}

/*
occasion 2: those indexed dimensions are not continuous
    x shape = (a, b, c, d)
    the first and the third dim are indexed
        Index1 shape: (e, f)
        Index2 shape: (e, f)
    y = x[index1, :, index2, :]
    output shape （e, f, b, d)

compute logic：
    for (i = 0; i < e*f; ++i) {
        for (j = 0; j < b; ++j) {
            for (k = 0; k < d; ++) {
                y[i * b*d + j * d + k] = x[index1[i] * b*c*d + j * c*d + index2[i] * d + k]
            }
        }
    }
*/
template <typename T, typename F, typename P, int IndexedDim, int NoneIndexedDim, typename T2,
          uint16_t LAUNCH_BOUND_LIMIT>
__simt_vf__ __aicore__ LAUNCH_BOUND(LAUNCH_BOUND_LIMIT) inline void SimtComputeNonContinue(
    uint32_t blockId_, T2 outputLength_, uint32_t blockNums_, T2 innerLoopLength_, T2 m3_, T2 shift3_,
    __gm__ T* outputGm_, __gm__ T* inputXGm_, __ubuf__ calcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IndexedDim];
    T2 localIndexedShape[IndexedDim];
    T2 localIndexedDimStride[IndexedDim];
    T2 localFusedNonIndexedStride[NoneIndexedDim];
    T2 localNonIndexedStride[NoneIndexedDim];
#pragma unroll
    for (uint16_t i = 0; i < IndexedDim; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
        localIndexedShape[i] = calcParamsPtr_->indexedShape_[i];
        localIndexedDimStride[i] = calcParamsPtr_->indexedDimStride_[i];
    }

#pragma unroll
    for (uint16_t i = 0; i < NoneIndexedDim; ++i) {
        localFusedNonIndexedStride[i] = calcParamsPtr_->fusedNonIndexedStride_[i];
        localNonIndexedStride[i] = calcParamsPtr_->nonIndexedStride_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        // quick div for i / innerLoopLength_
        T2 outLoopIdx = AscendC::Simt::UintDiv(i, m3_, shift3_);

        T2 inputIndex = 0;

#pragma unroll
        for (uint16_t j = 0; j < IndexedDim; ++j) {
            int64_t curIdx = localIndexList[j][outLoopIdx];
            if (curIdx < 0) {
                curIdx += localIndexedShape[j];
            }
            inputIndex += curIdx * localIndexedDimStride[j];
        }

        T2 remLength = i - outLoopIdx * innerLoopLength_;
#pragma unroll
        for (uint16_t k = 0; k < NoneIndexedDim; ++k) {
            T2 current_loop_idx = remLength / localFusedNonIndexedStride[k];
            inputIndex += current_loop_idx * localNonIndexedStride[k];
            remLength = remLength - current_loop_idx * localFusedNonIndexedStride[k];
        }
        F()(outputGm_, inputXGm_, i, inputIndex);
    }
    if constexpr (is_same<F, IndexPutAddInt16ViaUint32>::value) {
        asc_threadfence();
    }
}

template <typename T, typename F, typename P, typename T2>
class KernelIndex {
public:
    __aicore__ inline KernelIndex(){};
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, IndexSimtTilingData tilingData, GM_ADDR value = nullptr);
    __aicore__ inline void ComputeStrides(IndexSimtTilingData tilingData);

    __aicore__ inline void Process();
    template <bool INIT_WORKSPACE>
    __aicore__ inline void ProcessInt16WorkspaceDma(GM_ADDR self, GM_ADDR workspace);
    __aicore__ inline __gm__ P* GetInputTensorAddr(uint16_t index);

private:
    TPipe pipe;
    Int16WorkspaceDma int16WorkspaceDma_;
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

    bool isIndexPut_{false};
    bool accumulateMode_{false};
    __ubuf__ calcParams<T2>* calcParamsPtr_;
};

template <typename T, typename F, typename P, typename T2>
__aicore__ inline __gm__ P* KernelIndex<T, F, P, T2>::GetInputTensorAddr(uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr; // The offset of the data address from the first address.
    // Moving 3 bits to the right means dividing by sizeof(uint64 t).
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndex<T, F, P, T2>::ComputeStrides(IndexSimtTilingData tilingData)
{
    // cpmpute different kinds of strides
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
__aicore__ inline void KernelIndex<T, F, P, T2>::Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes,
                                                      GM_ADDR indexedStrides, GM_ADDR indices,
                                                      IndexSimtTilingData tilingData, GM_ADDR value)
{
    if (value != nullptr) {
        isIndexPut_ = true;
        accumulateMode_ = tilingData.accumulateMode;
        inputXGm_.SetGlobalBuffer((__gm__ T*)(value), tilingData.outputLength);
        outputGm_.SetGlobalBuffer((__gm__ T*)(output), tilingData.inputLength);
    } else {
        inputXGm_.SetGlobalBuffer((__gm__ T*)(inputX), tilingData.inputLength);
        outputGm_.SetGlobalBuffer((__gm__ T*)(output), tilingData.outputLength);
    }
    indexedDim_.SetGlobalBuffer((__gm__ int64_t*)(indexedSizes), tilingData.inputDimNum);
    pipe.InitBuffer(Buf_, sizeof(calcParams<T2>));
    LocalTensor<int64_t> calcParamsUb = Buf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ calcParams<T2>*)calcParamsUb.GetPhyAddr();
    // get dynamci input tensor
    inTensorPtr_ = indices;
    for (size_t i = 0; i < tilingData.indexedDimNum; ++i) {
        // indexList_[i].SetGlobalBuffer((__gm__ P *)(GetInputTensorAddr(i)), tilingData.indexSize);
        calcParamsPtr_->indexList_[i] = (uint64_t)GetInputTensorAddr(i);
    }
    if constexpr (is_same<F, IndexPutAddInt16ViaUint32>::value) {
        static_assert(sizeof(calcParams<T2>) <= INT16_WORKSPACE_PARAMS_BYTES);
        int16WorkspaceDma_.Init(pipe);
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
}

template <typename T, typename F, typename P, typename T2>
template <bool INIT_WORKSPACE>
__aicore__ inline void KernelIndex<T, F, P, T2>::ProcessInt16WorkspaceDma(GM_ADDR self, GM_ADDR workspace)
{
    constexpr uint64_t alignElements = 128;
    uint64_t perCore = inputLength_ / blockNums_ + (inputLength_ % blockNums_ != 0);
    perCore = (perCore / alignElements + (perCore % alignElements != 0)) * alignElements;
    const uint64_t begin = static_cast<uint64_t>(blockId_) * perCore;
    const uint64_t end = begin < inputLength_ && perCore < inputLength_ - begin ? begin + perCore : inputLength_;
    for (uint64_t offset = begin; offset < end;) {
        const uint64_t remaining = end - offset;
        const uint32_t length = remaining < INT16_WORKSPACE_TILE_ELEMENTS ?
                                    static_cast<uint32_t>(remaining) : INT16_WORKSPACE_TILE_ELEMENTS;
        int16WorkspaceDma_.template Copy<INIT_WORKSPACE>(self, workspace, offset, length, 1);
        offset += length;
    }
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndex<T, F, P, T2>::Process()
{
    DataSyncBarrier<MemDsbT::UB>();
    if (indexContinue_) {
        if (indexedDimNum_ == DIM_NUMS_ONE) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_ONE, T2, THREAD_DIM_SMALL>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else if (indexedDimNum_ == DIM_NUMS_TWO) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_TWO, T2, THREAD_DIM_SMALL>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_TWO, T2, THREAD_DIM>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else if (indexedDimNum_ == DIM_NUMS_THREE) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_THREE, T2, THREAD_DIM_SMALL>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_THREE, T2, THREAD_DIM>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else if (indexedDimNum_ == DIM_NUMS_FOUR) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_FOUR, T2, THREAD_DIM_SMALL>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_FOUR, T2, THREAD_DIM>>(
                    dim3{threadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else if (indexedDimNum_ == DIM_NUMS_FIVE) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_FIVE, T2, SMALL_THREAD_DIM>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_FIVE, T2, SMALL_THREAD_DIM_LAUNCH_BOUND>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else if (indexedDimNum_ == DIM_NUMS_SIX) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_SIX, T2, SMALL_THREAD_DIM>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_SIX, T2, SMALL_THREAD_DIM_LAUNCH_BOUND>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else if (indexedDimNum_ == DIM_NUMS_SEVEN) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_SEVEN, T2, SMALL_THREAD_DIM>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_SEVEN, T2, SMALL_THREAD_DIM_LAUNCH_BOUND>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        } else if (indexedDimNum_ == DIM_NUMS_EIGHT) {
            if (isSmallIndexSize) {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_EIGHT, T2, SMALL_THREAD_DIM>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            } else {
                asc_vf_call<SimtComputeContinue<T, F, P, DIM_NUMS_EIGHT, T2, SMALL_THREAD_DIM_LAUNCH_BOUND>>(
                    dim3{smallThreadDim_}, blockId_, outputLength_, blockNums_, secondThirdLoopLength_,
                    formerNonIndexStride_, thirdLoopLength_, (__gm__ T*)outputGm_.GetPhyAddr(),
                    (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
            }
        }
    } else {
        if (indexedDimNum_ == DIM_NUMS_ONE && nonIndexedDimNum_ == DIM_NUMS_ONE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_ONE, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_ONE && nonIndexedDimNum_ == DIM_NUMS_TWO) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_ONE, DIM_NUMS_TWO, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_ONE && nonIndexedDimNum_ == DIM_NUMS_THREE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_ONE, DIM_NUMS_THREE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_ONE && nonIndexedDimNum_ == DIM_NUMS_FOUR) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_ONE, DIM_NUMS_FOUR, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_TWO && nonIndexedDimNum_ == DIM_NUMS_ONE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_TWO, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_TWO && nonIndexedDimNum_ == DIM_NUMS_TWO) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_TWO, DIM_NUMS_TWO, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_TWO && nonIndexedDimNum_ == DIM_NUMS_THREE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_TWO, DIM_NUMS_THREE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_TWO && nonIndexedDimNum_ == DIM_NUMS_FOUR) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_TWO, DIM_NUMS_FOUR, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_THREE && nonIndexedDimNum_ == DIM_NUMS_ONE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_THREE, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_THREE && nonIndexedDimNum_ == DIM_NUMS_TWO) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_THREE, DIM_NUMS_TWO, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_THREE && nonIndexedDimNum_ == DIM_NUMS_THREE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_THREE, DIM_NUMS_THREE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_THREE && nonIndexedDimNum_ == DIM_NUMS_FOUR) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_THREE, DIM_NUMS_FOUR, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_FOUR && nonIndexedDimNum_ == DIM_NUMS_ONE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_FOUR, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_FOUR && nonIndexedDimNum_ == DIM_NUMS_TWO) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_FOUR, DIM_NUMS_TWO, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_FOUR && nonIndexedDimNum_ == DIM_NUMS_THREE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_FOUR, DIM_NUMS_THREE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_FOUR && nonIndexedDimNum_ == DIM_NUMS_FOUR) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_FOUR, DIM_NUMS_FOUR, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_FIVE && nonIndexedDimNum_ == DIM_NUMS_TWO) {
            // add missing non-continuous scenarios
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_FIVE, DIM_NUMS_TWO, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_FIVE && nonIndexedDimNum_ == DIM_NUMS_THREE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_FIVE, DIM_NUMS_THREE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_THREE && nonIndexedDimNum_ == DIM_NUMS_FIVE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_THREE, DIM_NUMS_FIVE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_TWO && nonIndexedDimNum_ == DIM_NUMS_FIVE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_TWO, DIM_NUMS_FIVE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_TWO && nonIndexedDimNum_ == DIM_NUMS_SIX) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_TWO, DIM_NUMS_SIX, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_SIX && nonIndexedDimNum_ == DIM_NUMS_TWO) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_SIX, DIM_NUMS_TWO, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_SIX && nonIndexedDimNum_ == DIM_NUMS_ONE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_SIX, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_SEVEN && nonIndexedDimNum_ == DIM_NUMS_ONE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_SEVEN, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        } else if (indexedDimNum_ == DIM_NUMS_FIVE && nonIndexedDimNum_ == DIM_NUMS_ONE) {
            asc_vf_call<SimtComputeNonContinue<T, F, P, DIM_NUMS_FIVE, DIM_NUMS_ONE, T2, THREAD_DIM>>(
                dim3{THREAD_DIM}, blockId_, outputLength_, blockNums_, innerLoopLength_, m3_, shift3_,
                (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
        }
    }
    if constexpr (is_same<F, IndexPutAddInt16ViaUint32>::value) {
        const event_t event = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
    }
}
} // namespace Index

#endif // ASCENDC_INDEX_SIMT_H_
