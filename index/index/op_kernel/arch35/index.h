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
    uint64_t workspaceGmAddr_{0};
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
constexpr uint32_t WS_DB_BUFFER = 1;
constexpr uint32_t WS_UB_FACTOR = 2048;
constexpr int64_t WS_LEAST_DEAL_SIZE = 512;
constexpr uint32_t WS_VL_B32 = 256;

static constexpr MicroAPI::CastTrait wsCastTraitB16ToB32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                            MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename T>
__aicore__ inline void WsCopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, int64_t dataLen)
{
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(T)),
                                    static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
    DataCopyPad(dstTensor, srcTensor, copyParams, padParams);
}

template <typename T>
__aicore__ inline void WsCopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, int64_t dataLen)
{
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(T)),
                                    static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(dstTensor, srcTensor, copyParams);
}

template <typename T, typename CAST_T>
__simd_vf__ inline void WsCastToInt32Vf(__ubuf__ T* srcAddr, __ubuf__ CAST_T* dstAddr, uint16_t loopTimes,
                                        uint32_t dataLen)
{
    MicroAPI::RegTensor<T> srcValue;
    MicroAPI::RegTensor<CAST_T> dstValue;
    MicroAPI::MaskReg preg;
    uint32_t sregMask = dataLen;
    for (uint16_t j = 0; j < loopTimes; j++) {
        auto srcReg = MicroAPI::CreateAddrReg<T>(j, static_cast<uint16_t>(WS_VL_B32));
        auto dstReg = MicroAPI::CreateAddrReg<CAST_T>(j, static_cast<uint16_t>(WS_VL_B32));
        preg = MicroAPI::UpdateMask<uint32_t>(sregMask);
        if constexpr (is_same<int16_t, T>::value) {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(srcValue, srcAddr, srcReg);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK4_B8>(srcValue, srcAddr, srcReg);
        }
        MicroAPI::Cast<CAST_T, T, wsCastTraitB16ToB32>(dstValue, srcValue, preg);
        MicroAPI::DataCopy<CAST_T, MicroAPI::StoreDist::DIST_NORM>(dstAddr, dstValue, dstReg, preg);
    }
}

template <typename T, typename CAST_T>
__aicore__ inline void WsCastToInt32(LocalTensor<CAST_T>& dstLocal, LocalTensor<T>& srcLocal, uint32_t dataLen)
{
    __local_mem__ T* srcAddr = (__local_mem__ T*)srcLocal.GetPhyAddr();
    __local_mem__ CAST_T* dstAddr = (__local_mem__ CAST_T*)dstLocal.GetPhyAddr();
    uint16_t loopTimes = (dataLen + WS_VL_B32 - 1) / WS_VL_B32;
    WsCastToInt32Vf<T, CAST_T>(srcAddr, dstAddr, loopTimes, dataLen);
}

template <typename T, typename CAST_T>
__simd_vf__ inline void WsCastToOriginVf(__ubuf__ CAST_T* srcAddr, __ubuf__ T* dstAddr, uint16_t loopTimes,
                                         uint32_t dataLen)
{
    MicroAPI::RegTensor<CAST_T> srcValue;
    MicroAPI::MaskReg preg;
    uint32_t sregMask = dataLen;
    for (uint16_t j = 0; j < loopTimes; j++) {
        auto srcReg = MicroAPI::CreateAddrReg<CAST_T>(j, static_cast<uint16_t>(WS_VL_B32));
        auto dstReg = MicroAPI::CreateAddrReg<T>(j, static_cast<uint16_t>(WS_VL_B32));
        preg = MicroAPI::UpdateMask<uint32_t>(sregMask);
        MicroAPI::DataCopy<CAST_T, MicroAPI::LoadDist::DIST_NORM>(srcValue, srcAddr, srcReg);
        if constexpr (is_same<int16_t, T>::value) {
            MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(dstAddr, (MicroAPI::RegTensor<T>&)srcValue,
                                                                     dstReg, preg);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK4_B32>(dstAddr, (MicroAPI::RegTensor<T>&)srcValue,
                                                                      dstReg, preg);
        }
    }
}

template <typename T, typename CAST_T>
__aicore__ inline void WsCastToOrigin(LocalTensor<T>& dstLocal, LocalTensor<CAST_T>& srcLocal, uint32_t dataLen)
{
    __local_mem__ CAST_T* srcAddr = (__local_mem__ CAST_T*)srcLocal.GetPhyAddr();
    __local_mem__ T* dstAddr = (__local_mem__ T*)dstLocal.GetPhyAddr();
    uint16_t loopTimes = (dataLen + WS_VL_B32 - 1) / WS_VL_B32;
    WsCastToOriginVf<T, CAST_T>(srcAddr, dstAddr, loopTimes, dataLen);
}

template <typename T, typename T2>
struct IndexAssign {
    __simt_callee__ __aicore__ inline IndexAssign()
    {}
    __simt_callee__ __aicore__ inline void operator()(__gm__ T* output, __gm__ T* input, T2 i, T2 idx,
                                                       uint64_t workspaceAddr)
    {
        output[i] = input[idx];
    }
};

// indexPut assignment function
template <typename T>
struct IndexPutAssign {
    __simt_callee__ __aicore__ inline IndexPutAssign()
    {}
    __simt_callee__ __aicore__ inline void operator()(__gm__ T* output, __gm__ T* input, uint64_t i, uint64_t idx,
                                                       uint64_t workspaceAddr)
    {
        output[idx] = input[i];
    }
};

// indexPut add function for accumulate mode
template <typename T, bool CAST_INT32 = false>
struct IndexPutAdd {
    __simt_callee__ __aicore__ inline IndexPutAdd()
    {}
    __simt_callee__ __aicore__ inline void operator()(__gm__ T* output, __gm__ T* input, uint64_t i, uint64_t idx,
                                                       uint64_t workspaceAddr)
    {
        if constexpr (is_same<bool, T>::value) {
            if (input[i]) {
                output[idx] = true;
            }
        } else if constexpr (CAST_INT32 && is_same<int16_t, T>::value) {
            asc_atomic_add(reinterpret_cast<__gm__ int32_t*>(workspaceAddr) + idx,
                           static_cast<int32_t>(input[i]));
        } else {
            asc_atomic_add(output + idx, input[i]);
        }
    }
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
        F()(outputGm_, inputXGm_, i, inputIndex, calcParamsPtr_->workspaceGmAddr_);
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
        F()(outputGm_, inputXGm_, i, inputIndex, calcParamsPtr_->workspaceGmAddr_);
    }
}

template <typename T, typename F, typename P, typename T2, bool CAST_INT32 = false>
class KernelIndex {
public:
    __aicore__ inline KernelIndex(){};
    __aicore__ inline void Init(
        GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
        IndexSimtTilingData tilingData, GM_ADDR value = nullptr, GM_ADDR workspace = nullptr);
    __aicore__ inline void ComputeStrides(IndexSimtTilingData tilingData);
    __aicore__ inline void CopyVarToWsPerLoop(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyWsToVarPerLoop(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyVarToWs();
    __aicore__ inline void CopyWsToVar();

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

    bool isIndexPut_{false};
    bool accumulateMode_{false};
    __ubuf__ calcParams<T2>* calcParamsPtr_;

    AscendC::GlobalTensor<int32_t> wsGm_;
    TQue<QuePosition::VECIN, WS_DB_BUFFER> wsVarQue_;
    TQue<QuePosition::VECIN, WS_DB_BUFFER> wsCastQue_;
    int64_t wsNormBlockData_{0};
    int64_t wsUsedCoreNum_{0};
    int64_t wsLoopNum_{0};
    int64_t wsTailLoopLength_{0};
    bool needWorkspace_{false};
};

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline __gm__ P* KernelIndex<T, F, P, T2, CAST_INT32>::GetInputTensorAddr(uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr; // The offset of the data address from the first address.
    // Moving 3 bits to the right means dividing by sizeof(uint64 t).
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline void KernelIndex<T, F, P, T2, CAST_INT32>::ComputeStrides(IndexSimtTilingData tilingData)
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

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline void KernelIndex<T, F, P, T2, CAST_INT32>::Init(
    GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
    IndexSimtTilingData tilingData, GM_ADDR value,
    GM_ADDR workspace)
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

    if constexpr (CAST_INT32) {
        needWorkspace_ = isIndexPut_ && accumulateMode_ && (workspace != nullptr);
        if (needWorkspace_) {
            wsGm_.SetGlobalBuffer((__gm__ int32_t*)workspace, inputLength_);
            calcParamsPtr_->workspaceGmAddr_ = (uint64_t)wsGm_.GetPhyAddr();
            int64_t totalData = static_cast<int64_t>(inputLength_);
            wsNormBlockData_ = (totalData + static_cast<int64_t>(blockNums_) - 1) /
                               static_cast<int64_t>(blockNums_);
            int64_t minDealNum = WS_LEAST_DEAL_SIZE / sizeof(T);
            wsNormBlockData_ = wsNormBlockData_ > minDealNum ? wsNormBlockData_ : minDealNum;
            wsUsedCoreNum_ = (totalData + wsNormBlockData_ - 1) / wsNormBlockData_;
            int64_t tailBlockData = totalData - (wsUsedCoreNum_ - 1) * wsNormBlockData_;
            int64_t curCoreData = static_cast<int64_t>(blockId_) != (wsUsedCoreNum_ - 1)
                                  ? wsNormBlockData_ : tailBlockData;
            wsLoopNum_ = curCoreData / WS_UB_FACTOR;
            wsTailLoopLength_ = curCoreData - wsLoopNum_ * WS_UB_FACTOR;
            pipe.InitBuffer(wsVarQue_, WS_DB_BUFFER, WS_UB_FACTOR * sizeof(T));
            pipe.InitBuffer(wsCastQue_, WS_DB_BUFFER, WS_UB_FACTOR * sizeof(int32_t));
        }
    }
}

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline void KernelIndex<T, F, P, T2, CAST_INT32>::CopyVarToWsPerLoop(int64_t offset, int64_t dataLen)
{
    LocalTensor<T> xLocal = wsVarQue_.template AllocTensor<T>();
    WsCopyIn<T>(xLocal, outputGm_[offset], dataLen);
    wsVarQue_.EnQue(xLocal);

    event_t eventMte3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMte3toV);
    WaitFlag<HardEvent::MTE3_V>(eventMte3toV);

    LocalTensor<T> yLocal = wsVarQue_.template DeQue<T>();
    LocalTensor<int32_t> castDst = wsCastQue_.template AllocTensor<int32_t>();
    WsCastToInt32<T, int32_t>(castDst, yLocal, static_cast<uint32_t>(dataLen));
    wsCastQue_.EnQue(castDst);

    event_t eventVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventVtoMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventVtoMTE3);

    LocalTensor<int32_t> dstLocal = wsCastQue_.template DeQue<int32_t>();
    WsCopyOut<int32_t>(wsGm_[offset], dstLocal, dataLen);
    wsVarQue_.FreeTensor(yLocal);
    wsCastQue_.FreeTensor(dstLocal);
}

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline void KernelIndex<T, F, P, T2, CAST_INT32>::CopyWsToVarPerLoop(int64_t offset, int64_t dataLen)
{
    LocalTensor<int32_t> xLocal = wsCastQue_.template AllocTensor<int32_t>();
    WsCopyIn<int32_t>(xLocal, wsGm_[offset], dataLen);
    wsCastQue_.EnQue(xLocal);

    event_t eventMte3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMte3toV);
    WaitFlag<HardEvent::MTE3_V>(eventMte3toV);

    LocalTensor<int32_t> yLocal = wsCastQue_.template DeQue<int32_t>();
    LocalTensor<T> castDst = wsVarQue_.template AllocTensor<T>();
    WsCastToOrigin<T, int32_t>(castDst, yLocal, static_cast<uint32_t>(dataLen));
    wsVarQue_.EnQue(castDst);

    event_t eventVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventVtoMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventVtoMTE3);

    LocalTensor<T> dstLocal = wsVarQue_.template DeQue<T>();
    WsCopyOut<T>(outputGm_[offset], dstLocal, dataLen);
    wsCastQue_.FreeTensor(yLocal);
    wsVarQue_.FreeTensor(dstLocal);
}

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline void KernelIndex<T, F, P, T2, CAST_INT32>::CopyVarToWs()
{
    int64_t blockOffset = static_cast<int64_t>(blockId_) * wsNormBlockData_;
    for (int64_t idx = 0; idx < wsLoopNum_; idx++) {
        int64_t offset = blockOffset + idx * WS_UB_FACTOR;
        CopyVarToWsPerLoop(offset, WS_UB_FACTOR);
    }
    if (wsTailLoopLength_ > 0) {
        int64_t offset = blockOffset + wsLoopNum_ * WS_UB_FACTOR;
        CopyVarToWsPerLoop(offset, wsTailLoopLength_);
    }
}

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline void KernelIndex<T, F, P, T2, CAST_INT32>::CopyWsToVar()
{
    int64_t blockOffset = static_cast<int64_t>(blockId_) * wsNormBlockData_;
    for (int64_t idx = 0; idx < wsLoopNum_; idx++) {
        int64_t offset = blockOffset + idx * WS_UB_FACTOR;
        CopyWsToVarPerLoop(offset, WS_UB_FACTOR);
    }
    if (wsTailLoopLength_ > 0) {
        int64_t offset = blockOffset + wsLoopNum_ * WS_UB_FACTOR;
        CopyWsToVarPerLoop(offset, wsTailLoopLength_);
    }
}

template <typename T, typename F, typename P, typename T2, bool CAST_INT32>
__aicore__ inline void KernelIndex<T, F, P, T2, CAST_INT32>::Process()
{
    DataSyncBarrier<MemDsbT::UB>();
    if constexpr (CAST_INT32) {
        if (needWorkspace_) {
            if (static_cast<int64_t>(blockId_) < wsUsedCoreNum_) {
                CopyVarToWs();
            }
            SyncAll();
        }
    }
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
    if constexpr (CAST_INT32) {
        if (needWorkspace_) {
            SyncAll();
            if (static_cast<int64_t>(blockId_) < wsUsedCoreNum_) {
                CopyWsToVar();
            }
        }
    }
}
} // namespace Index

#endif // ASCENDC_INDEX_SIMT_H_
