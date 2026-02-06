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
 * \file index_perf.h
 * \brief Ascendc index_perf kernel
 */

#ifndef INDEX_PERF_NO_CONTINUOUS_H_
#define INDEX_PERF_NO_CONTINUOUS_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "kernel_operator_list_tensor_intf.h"

struct simtParams {
    uint64_t indexedStride[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0},
                                        {0, 0, 0, 0}, {0, 0, 0, 0}};
    int64_t indexShape[4] = {0, 0, 0, 0};
    int64_t xShape[4] = {0, 0, 0, 0};
    int64_t xStride[4] = {0, 0, 0, 0};
};

namespace Index {
using namespace AscendC;

constexpr uint32_t NOCON_IDX_MAX_DIM_NUM = 4;
constexpr uint32_t INPUTDIMNUMTWO = 2;
constexpr uint32_t INPUTDIMNUMTHREE = 3;
constexpr uint32_t INPUTDIMNUMFOUR = 4;
constexpr uint32_t INDEX_DIM_NUM_ONE = 1;
constexpr uint32_t INDEX_DIM_NUM_TWO = 2;
constexpr uint32_t INDEX_DIM_NUM_THREE = 3;
constexpr uint32_t INDEX_DIM_NUM_FOUR = 4;

template <typename T, typename P, typename T2, int IdxDim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM_LAUNCH_BOUND) inline void SimtDim2Compute(
    __gm__ T* outputGm_, __gm__ T* inputXGm_, __gm__ P* indexTensor0, __gm__ P* indexTensor1,
    __ubuf__ simtParams *simtParamsPtr_, uint64_t outputLength)
{
    for (T2 i = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); i < outputLength;
         i = i + Simt::GetBlockNum() * Simt::GetThreadNum()) {
        T2 indexDim[NOCON_IDX_MAX_DIM_NUM] = {0, 0, 0, 0};
        T2 offset = i;
        T2 inputIndex = 0;
        for (uint32_t j = 0; j < IdxDim; j++) {
            T2 stride = 1;
            for (uint32_t k = j + 1; k < IdxDim; k++) {
                stride *= simtParamsPtr_->indexShape[k];
            }
            indexDim[j] = offset / stride;
            offset = offset - indexDim[j] * stride;
        }

        T2 idx1 = 0;
        T2 idx2 = 0;
        for (uint32_t j = 0; j < IdxDim; j++) {
            idx1 += indexDim[j] * simtParamsPtr_->indexedStride[0][j];
        }
        int64_t indexValue1 = indexTensor0[idx1];
        if (indexValue1 < 0) {
            indexValue1 += simtParamsPtr_->xShape[0];
        }

        for (uint32_t j = 0; j < IdxDim; j++) {
            idx2 += indexDim[j] * simtParamsPtr_->indexedStride[1][j];
        }
        int64_t indexValue2 = indexTensor1[idx2];
        if (indexValue2 < 0) {
            indexValue2 += simtParamsPtr_->xShape[1];
        }

        inputIndex = indexValue1 * simtParamsPtr_->xStride[0] + indexValue2 * simtParamsPtr_->xStride[1];
        outputGm_[i] = inputXGm_[inputIndex];
    }
}

template <typename T, typename P, typename T2, int IdxDim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM_LAUNCH_BOUND) inline void SimtDim3Compute(
    __gm__ T* outputGm_, __gm__ T* inputXGm_, __gm__ P* indexTensor0, __gm__ P* indexTensor1,
    __gm__ P* indexTensor2, __ubuf__ simtParams *simtParamsPtr_, uint64_t computeNum, int64_t outputOffset)
{
    for (T2 i = Simt::GetThreadIdx(); i < computeNum; i += Simt::GetThreadNum()) {
        // T2 indexDim[NOCON_IDX_MAX_DIM_NUM] = {0, 0, 0, 0};
        // T2 offset = i;
        T2 inputIndex = 0;
        // for (uint32_t j = 0; j < IdxDim; j++) {
        //     T2 stride = 1;
        //     for (uint32_t k = j + 1; k < IdxDim; k++) {
        //         stride *= simtParamsPtr_->indexShape[k];
        //     }
        //     indexDim[j] = offset / stride;
        //     offset = offset - indexDim[j] * stride;
        // }

        // T2 idx1 = 0;
        // T2 idx2 = 0;
        // T2 idx3 = 0;
        // for (uint32_t j = 0; j < IdxDim; j++) {
        //     idx1 += indexDim[j] * simtParamsPtr_->indexedStride[0][j];
        // }
        // int64_t indexValue1 = indexTensor0[idx1];
        // if (indexValue1 < 0) {
        //     indexValue1 += simtParamsPtr_->xShape[0];
        // }

        // for (uint32_t j = 0; j < IdxDim; j++) {
        //     idx2 += indexDim[j] * simtParamsPtr_->indexedStride[1][j];
        // }
        // int64_t indexValue2 = indexTensor1[idx2];
        // if (indexValue2 < 0) {
        //     indexValue2 += simtParamsPtr_->xShape[1];
        // }

        // for (uint32_t j = 0; j < IdxDim; j++) {
        //     idx3 += indexDim[j] * simtParamsPtr_->indexedStride[2][j];
        // }
        // int64_t indexValue3 = indexTensor2[idx3];
        // if (indexValue3 < 0) {
        //     indexValue3 += simtParamsPtr_->xShape[2];
        // }

        int64_t indexValue1 = indexTensor0[index1OffsetPtr[i]];
        int64_t indexValue2 = indexTensor1[index2OffsetPtr[i]];
        int64_t indexValue3 = indexTensor2[index3OffsetPtr[i]];

        inputIndex = indexValue1 * simtParamsPtr_->xStride[0] + indexValue2 * simtParamsPtr_->xStride[1] +
                     indexValue3 * simtParamsPtr_->xStride[2];
        outputGm_[outputOffset] = inputXGm_[inputIndex];
        outputOffset += i;
    }
}

template <typename T, typename P, typename T2, int IdxDim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM_LAUNCH_BOUND) inline void SimtDim4Compute(
    __gm__ T* outputGm_, __gm__ T* inputXGm_, __gm__ P* indexTensor0, __gm__ P* indexTensor1,
    __gm__ P* indexTensor2, __gm__ P* indexTensor3, __ubuf__ simtParams *simtParamsPtr_,
    uint64_t outputLength)
{
    for (T2 i = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); i < outputLength;
         i = i + Simt::GetBlockNum() * Simt::GetThreadNum()) {
        T2 indexDim[NOCON_IDX_MAX_DIM_NUM] = {0, 0, 0, 0};
        T2 offset = i;
        T2 inputIndex = 0;
        for (uint32_t j = 0; j < IdxDim; j++) {
            T2 stride = 1;
            for (uint32_t k = j + 1; k < IdxDim; k++) {
                stride *= simtParamsPtr_->indexShape[k];
            }
            indexDim[j] = offset / stride;
            offset = offset - indexDim[j] * stride;
        }

        T2 idx1 = 0;
        T2 idx2 = 0;
        T2 idx3 = 0;
        T2 idx4 = 0;
        for (uint32_t j = 0; j < IdxDim; j++) {
            idx1 += indexDim[j] * simtParamsPtr_->indexedStride[0][j];
        }
        int64_t indexValue1 = indexTensor0[idx1];
        if (indexValue1 < 0) {
            indexValue1 += simtParamsPtr_->xShape[0];
        }

        for (uint32_t j = 0; j < IdxDim; j++) {
            idx2 += indexDim[j] * simtParamsPtr_->indexedStride[1][j];
        }
        int64_t indexValue2 = indexTensor1[idx2];
        if (indexValue2 < 0) {
            indexValue2 += simtParamsPtr_->xShape[1];
        }

        for (uint32_t j = 0; j < IdxDim; j++) {
            idx3 += indexDim[j] * simtParamsPtr_->indexedStride[2][j];
        }
        int64_t indexValue3 = indexTensor2[idx3];
        if (indexValue3 < 0) {
            indexValue3 += simtParamsPtr_->xShape[2];
        }

        for (uint32_t j = 0; j < IdxDim; j++) {
            idx4 += indexDim[j] * simtParamsPtr_->indexedStride[3][j];
        }
        int64_t indexValue4 = indexTensor3[idx4];
        if (indexValue4 < 0) {
            indexValue4 += simtParamsPtr_->xShape[3];
        }

        inputIndex = indexValue1 * simtParamsPtr_->xStride[0] + indexValue2 * simtParamsPtr_->xStride[1] +
                     indexValue3 * simtParamsPtr_->xStride[2] + indexValue4 * simtParamsPtr_->xStride[3];
        outputGm_[i] = inputXGm_[inputIndex];
    }
}

template <typename T, typename P, typename T2>
class KernelIndexNoContiguousPerf {
public:
    __aicore__ inline KernelIndexNoContiguousPerf(TPipe& pipe, const IndexNonContinuousTilingData& tilingData)
    : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indices, IndexNonContinuousTilingData tilingData);
    __aicore__ inline void Process();
    __aicore__ inline __gm__ P* GetInputTensorAddr(GM_ADDR indices, uint16_t index);
    __aicore__ inline void ComputeParameter(IndexNonContinuousTilingData tilingData);
    __aicore__ inline void ComputeIndexInfo(int64_t computeNum, int64_t loopNum)

private:
    TPipe pipe_;
    const IndexNonContinuousTilingData& tilingData_;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::GlobalTensor<T> inputXGm_;
    TBuf<TPosition::VECCALC> Buf_;
    TBuf<TPosition::VECCALC> index1Buf_;
    TBuf<TPosition::VECCALC> index2Buf_;
    TBuf<TPosition::VECCALC> index3Buf_;

    GM_ADDR indices_ = nullptr;
    __ubuf__ simtParams *simtParamsPtr_;
    __ubuf__ int64_t *index1OffsetPtr;
    __ubuf__ int64_t *index2OffsetPtr;
    __ubuf__ int64_t *index3OffsetPtr;

    uint64_t outputLength_ = 0;
    uint64_t indexedDimNum_ = 0;
    uint64_t inputDimNum_ = 0;
};

template <typename T, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguousPerf<T, P, T2>::Init(
    GM_ADDR output, GM_ADDR inputX, GM_ADDR indices, IndexNonContinuousTilingData tilingData)
{
    uint32_t blockSize = Ops::Base::GetUbBlockSize();
    inputXGm_.SetGlobalBuffer((__gm__ T*)(inputX));
    outputGm_.SetGlobalBuffer((__gm__ T*)(output));
    pipe_.InitBuffer(Buf_, Ops::Base::CeilAlign(sizeof(simtParams), static_cast<uint64_t>(blockSize)));
    pipe_.InitBuffer(index1Buf_, Ops::Base::CeilAlign(tilingData.normalFactor * sizeof(int64_t), static_cast<uint64_t>(blockSize)));
    pipe_.InitBuffer(index2Buf_, Ops::Base::CeilAlign(tilingData.normalFactor * sizeof(int64_t), static_cast<uint64_t>(blockSize)));
    pipe_.InitBuffer(index3Buf_, Ops::Base::CeilAlign(tilingData.normalFactor * sizeof(int64_t), static_cast<uint64_t>(blockSize)));
    LocalTensor<int64_t> simtParamsUb = Buf_.Get<int64_t>();
    LocalTensor<int64_t> index1OffsetUb = index1Buf_.Get<int64_t>();
    LocalTensor<int64_t> index2OffsetUb = index2Buf_.Get<int64_t>();
    LocalTensor<int64_t> index3OffsetUb = index3Buf_.Get<int64_t>();
    simtParamsPtr_ = (__ubuf__ simtParams*)simtParamsUb.GetPhyAddr();
    index1OffsetPtr = (__ubuf__ int64_t*)index1OffsetUb.GetPhyAddr();
    index2OffsetPtr = (__ubuf__ int64_t*)index2OffsetUb.GetPhyAddr();
    index3OffsetPtr = (__ubuf__ int64_t*)index3OffsetUb.GetPhyAddr();
    indices_ = indices;
    outputLength_ = tilingData.outputLength;
    indexedDimNum_ = tilingData.indexedDimNum;
    inputDimNum_ = tilingData.inputDimNum;
    ComputeParameter(tilingData);
}

template <typename T, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguousPerf<T, P, T2>::ComputeParameter(IndexNonContinuousTilingData tilingData)
{
    for (uint16_t i = 0; i < indexedDimNum_; i++) {
        simtParamsPtr_->indexedStride[0][i] = tilingData.indexStride1[i];
        simtParamsPtr_->indexedStride[1][i] = tilingData.indexStride2[i];
        simtParamsPtr_->indexedStride[2][i] = tilingData.indexStride3[i];
        simtParamsPtr_->indexedStride[3][i] = tilingData.indexStride4[i];
    }
    for (uint16_t i = 0; i < NOCON_IDX_MAX_DIM_NUM; i++) {
        simtParamsPtr_->indexShape[i] = tilingData.indexShape[i];
        simtParamsPtr_->xShape[i] = tilingData.xShape[i];
        simtParamsPtr_->xStride[i] = tilingData.xStride[i];
    }
}

template <typename T, typename P, typename T2>
__aicore__ inline __gm__ P* KernelIndexNoContiguousPerf<T, P, T2>::GetInputTensorAddr(GM_ADDR indices, uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(indices);
    uint64_t tensorPtrOffset = *dataAddr; // The offset of the data address from the first address.
                                          // Moving 3 bits to the right means dividing by sizeof(uint64 t).
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> OFFSET);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename P, typename T2>
__aicore__ inline void kernelIndexNoContiguousPerf<T, P, T2>::ComputeIndexInfo(int64_t computeNum, int64_t loopNum)
{
    uint16_t oneRepeatSize =  GetVecLen() / 8;
    uint16_t repeatNum = CeilDivision(computeNum, oneRepeatSize);

    T2 outputOffset = GetBlockIdx() * tilingData_.normalFactor + loopNum * computeNum;
    __ubuf__ int64_t* index1Offset = index1OffsetPtr;
    __ubuf__ int64_t* index2Offset = index2OffsetPtr;
    __ubuf__ int64_t* index3Offset = index3OffsetPtr;
    int64_t stride1 = tilingData_.indexShape[1] * tilingData_.indexShape[2];
    int64_t stride2 = tilingData_.indexShape[2];
    int64_t stride11 = tilingData_.indexStride1[0];
    int64_t stride12 = tilingData_.indexStride1[1];
    int64_t stride13 = tilingData_.indexStride1[2];
    int64_t stride21 = tilingData_.indexStride2[0];
    int64_t stride22 = tilingData_.indexStride2[1];
    int64_t stride23 = tilingData_.indexStride2[2];
    int64_t stride31 = tilingData_.indexStride3[0];
    int64_t stride32 = tilingData_.indexStride3[1];
    int64_t stride33 = tilingData_.indexStride3[2];
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int64_t> RegArange;
        MicroAPI::RegTensor<int64_t> RegIdxStride;
        MicroAPI::RegTensor<int64_t> Regtmp;
        MicroAPI::RegTensor<int64_t> Regidx;
        MicroAPI::RegTensor<int64_t> RegIdxDim1;
        MicroAPI::RegTensor<int64_t> RegIdxDim2;
        MicroAPI::RegTensor<int64_t> RegIdxDim3;
        MicroAPI::RegTensor<int64_t> RegIdxOriDim1;
        MicroAPI::RegTensor<int64_t> RegIdxOriDim2;
        MicroAPI::RegTensor<int64_t> RegIdxOriDim3;
        MicroAPI::RegTensor<int64_t> RegIdx1Offset;
        MicroAPI::RegTensor<int64_t> RegIdx2Offset;
        MicroAPI::RegTensor<int64_t> RegIdx3Offset;
        MicroAPI::RegTensor<int64_t> maskReg;
        for (uint16_t i = 0; i < repeatNum; i++) {
            index1Offset += i * oneRepeatSize;
            index2Offset += i * oneRepeatSize;
            index3Offset += i * oneRepeatSize;
            maskReg = MicroAPI::UpdateMask<int64_t>(computeNum);
            MicroAPI::Arange(RegArange, outputOffset + i * oneRepeatSize);
            MicroAPI::Duplicate(RegIdxStride, stride1);
            MicroAPI::Div(RegIdxDim1, RegArange, RegIdxStride, maskReg);
            MicroAPI::Mul(Regtmp, RegIdxStride, RegIdxDim1, maskReg);
            MicroAPI::Sub(Regidx, RegArange, Regtmp, maskReg);
            MicroAPI::Duplicate(RegIdxStride, stride2);
            MicroAPI::Div(RegIdxDim2, Regidx, RegIdxStride, maskReg);
            MicroAPI::Mul(Regtmp, RegIdxDim2, RegIdxStride, maskReg);
            MicroAPI::Sub(RegIdxDim3, Regidx, Regtmp, maskReg);
            MicroAPI::Duplicate(RegIdxStride, stride11);
            MicroAPI::Mul(RegIdxOriDim1, RegIdxDim1, RegIdxStride);
            MicroAPI::Duplicate(RegIdxStride, stride12);
            MicroAPI::Mul(RegIdxOriDim2, RegIdxDim2, RegIdxStride);
            MicroAPI::Duplicate(RegIdxStride, stride12);
            MicroAPI::Mul(RegIdxOriDim3, RegIdxDim3, RegIdxStride);
            MicroAPI::Add(RegIdx1Offset, RegIdxOriDim1, RegIdxOriDim2);
            MicroAPI::Add(RegIdx1Offset, RegIdx1Offset, RegIdxOriDim3);
            MicroAPI::Duplicate(RegIdxStride, stride21);
            MicroAPI::Mul(RegIdxOriDim1, RegIdxDim1, RegIdxStride);
            MicroAPI::Duplicate(RegIdxStride, stride22);
            MicroAPI::Mul(RegIdxOriDim2, RegIdxDim2, RegIdxStride);
            MicroAPI::Duplicate(RegIdxStride, stride23);
            MicroAPI::Mul(RegIdxOriDim3, RegIdxDim3, RegIdxStride);
            MicroAPI::Add(RegIdx2Offset, RegIdxOriDim1, RegIdxOriDim2);
            MicroAPI::Add(RegIdx2Offset, RegIdx2Offset, RegIdxOriDim3);
            MicroAPI::Duplicate(RegIdxStride, stride31);
            MicroAPI::Mul(RegIdxOriDim1, RegIdxDim1, RegIdxStride);
            MicroAPI::Duplicate(RegIdxStride, stride32);
            MicroAPI::Mul(RegIdxOriDim2, RegIdxDim2, RegIdxStride);
            MicroAPI::Duplicate(RegIdxStride, stride33);
            MicroAPI::Mul(RegIdxOriDim3, RegIdxDim3, RegIdxStride);
            MicroAPI::Add(RegIdx3Offset, RegIdxOriDim1, RegIdxOriDim2);
            MicroAPI::Add(RegIdx3Offset, RegIdx3Offset, RegIdxOriDim3);
            MicroAPI::DataCopy(index1Offset, RegIdx1Offset, maskReg);
            MicroAPI::DataCopy(index2Offset, RegIdx2Offset, maskReg);
            MicroAPI::DataCopy(index3Offset, RegIdx3Offset, maskReg);
        }
    }
}

template <typename T, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguousPerf<T, P, T2>::Process()
{
    if (GetBlockIdx() >= tilingData_,useCroeNum) {
        return;
    }
    // get dynamci input tensor
    __gm__ P* indexTensor0 = GetInputTensorAddr(indices_, 0);
    __gm__ P* indexTensor1 = GetInputTensorAddr(indices_, 1);
    for (int64_t i = 0; i < tilingData_.loopNum, i++) {
        int64_t conputeNum = i == tilingData_.loopNum - 1 ? tilingData_.tailComputeNum : tilingData_.computeNum;
        ComputeIndexInfo(conputeNum, i);
        int64_t outputOffset = GetBlockIdx() * tilingData_.normalData + i * tilingData_.computeNum;
        if (inputDimNum_ == INPUTDIMNUMTWO) {
            if (indexedDimNum_ == INDEX_DIM_NUM_ONE) {
                AscendC::Simt::VF_CALL<SimtDim2Compute<T, P, T2, INDEX_DIM_NUM_ONE>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, simtParamsPtr_, outputLength_);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_TWO) {
                AscendC::Simt::VF_CALL<SimtDim2Compute<T, P, T2, INDEX_DIM_NUM_TWO>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, simtParamsPtr_, outputLength_);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_THREE) {
                AscendC::Simt::VF_CALL<SimtDim2Compute<T, P, T2, INDEX_DIM_NUM_THREE>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, simtParamsPtr_, outputLength_);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_FOUR) {
                AscendC::Simt::VF_CALL<SimtDim2Compute<T, P, T2, INDEX_DIM_NUM_FOUR>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, simtParamsPtr_, outputLength_);
            }
        } else if (inputDimNum_ == INPUTDIMNUMTHREE) {
            if (indexedDimNum_ == INDEX_DIM_NUM_ONE) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                AscendC::Simt::VF_CALL<SimtDim3Compute<T, P, T2, INDEX_DIM_NUM_ONE>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, simtParamsPtr_, outputLength_, outputOffset);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_TWO) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                AscendC::Simt::VF_CALL<SimtDim3Compute<T, P, T2, INDEX_DIM_NUM_TWO>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, simtParamsPtr_, outputLength_, outputOffset);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_THREE) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                AscendC::Simt::VF_CALL<SimtDim3Compute<T, P, T2, INDEX_DIM_NUM_THREE>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, simtParamsPtr_, conputeNum, outputOffset);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_FOUR) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                AscendC::Simt::VF_CALL<SimtDim3Compute<T, P, T2, INDEX_DIM_NUM_FOUR>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, simtParamsPtr_, outputLength_, outputOffset);
            }
        } else if (inputDimNum_ == INPUTDIMNUMFOUR) {
            if (indexedDimNum_ == INDEX_DIM_NUM_ONE) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                __gm__ P* indexTensor3 = GetInputTensorAddr(indices_, 3);
                AscendC::Simt::VF_CALL<SimtDim4Compute<T, P, T2, INDEX_DIM_NUM_ONE>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, indexTensor3, simtParamsPtr_, outputLength_);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_TWO) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                __gm__ P* indexTensor3 = GetInputTensorAddr(indices_, 3);
                AscendC::Simt::VF_CALL<SimtDim4Compute<T, P, T2, INDEX_DIM_NUM_TWO>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, indexTensor3, simtParamsPtr_, outputLength_);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_THREE) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                __gm__ P* indexTensor3 = GetInputTensorAddr(indices_, 3);
                AscendC::Simt::VF_CALL<SimtDim4Compute<T, P, T2, INDEX_DIM_NUM_THREE>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, indexTensor3, simtParamsPtr_, outputLength_);
            } else if (indexedDimNum_ == INDEX_DIM_NUM_FOUR) {
                __gm__ P* indexTensor2 = GetInputTensorAddr(indices_, 2);
                __gm__ P* indexTensor3 = GetInputTensorAddr(indices_, 3);
                AscendC::Simt::VF_CALL<SimtDim4Compute<T, P, T2, INDEX_DIM_NUM_FOUR>>(
                    AscendC::Simt::Dim3{USED_THREAD}, (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(),
                    indexTensor0, indexTensor1, indexTensor2, indexTensor3, simtParamsPtr_, outputLength_);
            }
        }
    }
}
} // namespace Index

#endif // INDEX_PERF_NO_CONTINUOUS_H_