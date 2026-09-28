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
 * \file index_no_continuous.h
 * \brief Ascendc index kernel
 */

#ifndef ASCENDC_NOCONTINUOUS_INDEX_SIMT_H_
#define ASCENDC_NOCONTINUOUS_INDEX_SIMT_H_

#include "kernel_operator.h"
#include "index.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_sync_functions.h"
#include "op_kernel/platform_util.h"
#include "index_tiling_data.h"

template <typename T>
struct noConcalcParams {
    uint64_t indexedDimStride_[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    uint64_t indexList_[4] = {0, 0, 0, 0};
    uint64_t usedIndexInputShape[4] = {0, 0, 0, 0};
    T inputShift_[4];
    T inputM_[4];
    T indexShift_[4];
    T indexM_[4];
    T valueShift_[8];
    T valueM_[8];
    T inputPara[4] = {0, 0, 0, 0};
    T indexPara[4] = {0, 0, 0, 0};
    uint64_t usedIndexStride_[4] = {0, 0, 0, 0};
    uint64_t nonIndexStride_[4] = {0, 0, 0, 0};
    uint64_t valueStride_[8] = {0, 0, 0, 0};
    uint64_t valueViewStride_[8] = {0, 0, 0, 0};
    bool isIndexPut_{false};
    int32_t valueDimNum_{0};
};

namespace Index {
using namespace AscendC;

constexpr uint32_t NOCON_DIM_NUMS_ONE = 1;
constexpr uint32_t NOCON_DIM_NUMS_TWO = 2;
constexpr uint32_t NOCON_DIM_NUMS_THREE = 3;
constexpr uint32_t NOCON_DIM_NUMS_FOUR = 4;
constexpr uint32_t NOCON_COUNT_NUMS_ONE = 1;
constexpr uint32_t NOCON_COUNT_NUMS_TWO = 2;
constexpr uint32_t NOCON_COUNT_NUMS_THREE = 3;
constexpr uint32_t NOCON_COUNT_NUMS_FOUR = 4;
constexpr uint32_t OFFSET = 3;
constexpr uint32_t NONCON_THREAD_DIM = 256;

template <typename T, typename F, typename P, int IdxCount, int IdxDim, int InputDim, typename T2>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM_LAUNCH_BOUND) inline void SimtComputeNoContinuous(
    uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_, uint32_t firstIndexedDim_, __gm__ T* outputGm_,
    __gm__ T* inputXGm_, __ubuf__ noConcalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[IdxDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 length = i;
        T2 index = calcParamsPtr_->isIndexPut_ == false ? i : 0;

        for (uint32_t j = 0; j < IdxDim; j++) {
            T2 lastIdx = length / calcParamsPtr_->indexPara[j];
            T2 remLength = length - lastIdx * calcParamsPtr_->indexPara[j];
            T2 mulFactor = AscendC::Simt::UintDiv(calcParamsPtr_->indexPara[j], calcParamsPtr_->indexM_[j],
                                                  calcParamsPtr_->indexShift_[j]);
            indexFactor[j] = remLength / mulFactor;
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < IdxDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexedDimStride_[j][k];
            }
            indexValue = localIndexList[j][idx];
            if (indexValue < 0) {
                indexValue += calcParamsPtr_->usedIndexInputShape[j];
            }
            inputIndex += indexValue * calcParamsPtr_->usedIndexStride_[j];
        }
        for (int32_t j = 0; j < InputDim - IdxCount; j++) {
            T2 lastIdx = length / calcParamsPtr_->inputPara[j];
            T2 remLength = length - lastIdx * calcParamsPtr_->inputPara[j];
            T2 mulFactor = AscendC::Simt::UintDiv(calcParamsPtr_->inputPara[j], calcParamsPtr_->inputM_[j],
                                                  calcParamsPtr_->inputShift_[j]);
            indexValue = remLength / mulFactor;
            inputIndex += indexValue * calcParamsPtr_->nonIndexStride_[j];
        }

        if (calcParamsPtr_->isIndexPut_) {
            for (uint32_t j = 0; j < calcParamsPtr_->valueDimNum_; j++) {
                T2 valueFactor = AscendC::Simt::UintDiv(length, calcParamsPtr_->valueM_[j],
                                                        calcParamsPtr_->valueShift_[j]);
                length = length - calcParamsPtr_->valueViewStride_[j] * valueFactor;
                index += valueFactor * calcParamsPtr_->valueStride_[j];
            }
        }
        F()(outputGm_, inputXGm_, index, inputIndex);
    }
    if constexpr (is_same<F, IndexPutAddInt16ViaUint32>::value) {
        asc_threadfence();
    }
}

// Scalar metadata only: reuse the existing rank <= 4 shape/stride tiling fields.
// Collapse physical consecutive axes and enumerate only valid view elements.
class Int16WorkspaceView {
public:
    __aicore__ inline void Init(const int64_t* shape, const int64_t* stride, uint32_t rank, uint64_t length)
    {
        rank_ = rank;
        uint32_t axis = 0;
        for (uint32_t i = 0; i < rank_; ++i) {
            shape_[i] = static_cast<uint64_t>(shape[i]);
            stride_[i] = static_cast<uint64_t>(stride[i]);
            if (shape_[i] > 1 && (shape_[axis] <= 1 || stride_[i] < stride_[axis])) {
                axis = i;
            }
        }
        lineLength_ = shape_[axis];
        lineStride_ = stride_[axis];
        shape_[axis] = 1;
        // At most three further axes can join the chosen line.
        for (uint32_t pass = 1; pass < rank_; ++pass) {
            for (uint32_t i = 0; i < rank_; ++i) {
                if (shape_[i] > 1 && stride_[i] == lineStride_ * lineLength_) {
                    lineLength_ *= shape_[i];
                    shape_[i] = 1;
                }
            }
        }
        tileElements_ = Int16WorkspaceDma::TileElements(lineStride_);
        tilesPerLine_ = lineLength_ / tileElements_ + (lineLength_ % tileElements_ != 0);
        tileCount_ = (length / lineLength_) * tilesPerLine_;
    }

    __aicore__ inline uint64_t TileCount() const { return tileCount_; }
    __aicore__ inline uint64_t Stride() const { return lineStride_; }

    __aicore__ inline void Tile(uint64_t tile, uint64_t& physical, uint32_t& length) const
    {
        uint64_t row = tile / tilesPerLine_;
        const uint64_t start = (tile % tilesPerLine_) * tileElements_;
        physical = start * lineStride_;
        const uint64_t remaining = lineLength_ - start;
        length = remaining < tileElements_ ? static_cast<uint32_t>(remaining) : tileElements_;
        for (uint32_t i = rank_; i > 0; --i) {
            const uint32_t dim = i - 1;
            physical += (row % shape_[dim]) * stride_[dim];
            row /= shape_[dim];
        }
    }

private:
    uint64_t shape_[NOCON_DIM_NUMS_FOUR] = {1, 1, 1, 1};
    uint64_t stride_[NOCON_DIM_NUMS_FOUR] = {0, 0, 0, 0};
    uint64_t lineLength_ = 1;
    uint64_t lineStride_ = 1;
    uint64_t tilesPerLine_ = 1;
    uint64_t tileCount_ = 0;
    uint32_t tileElements_ = 1;
    uint32_t rank_ = 1;
};

template <typename T, typename F, typename P, typename T2>
class KernelIndexNoContiguous {
public:
    __aicore__ inline KernelIndexNoContiguous(){};
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, IndexNonContinuousTilingData tilingData, GM_ADDR value = nullptr);
    __aicore__ inline void ComputeParameter(IndexNonContinuousTilingData tilingData);

    __aicore__ inline void Process();
    template <bool INIT_WORKSPACE>
    __aicore__ inline void ProcessInt16WorkspaceDma(GM_ADDR self, GM_ADDR workspace);
    __aicore__ inline __gm__ P* GetInputTensorAddr(uint16_t index);

private:
    TPipe pipe;
    Int16WorkspaceDma int16WorkspaceDma_;
    Int16WorkspaceView int16WorkspaceView_;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::GlobalTensor<T> inputXGm_;
    AscendC::GlobalTensor<int64_t> indexedSizeGm_;
    TBuf<TPosition::VECCALC> Buf_;

    GM_ADDR inTensorPtr_ = nullptr;

    uint64_t inputLength_{1};
    uint64_t outputLength_{1};
    uint32_t indexedDimNum_{1};
    uint32_t inputDimNum_{1};
    uint32_t valueDimNum_{1};
    uint32_t blockId_;
    uint32_t blockNums_;
    uint32_t firstIndexedDim_{0};
    uint32_t indexedNum_{0};
    uint32_t indexContinue_{1};
    uint32_t indexedSizesNum_{0};
    bool isIndexPut_{false};

    __ubuf__ noConcalcParams<T2>* calcParamsPtr_;
};

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes,
                                                                  GM_ADDR indexedStrides, GM_ADDR indices,
                                                                  IndexNonContinuousTilingData tilingData,
                                                                  GM_ADDR value)
{
    if (value != nullptr) {
        isIndexPut_ = true;
        inputXGm_.SetGlobalBuffer((__gm__ T*)(value));
        outputGm_.SetGlobalBuffer((__gm__ T*)(output));
    } else {
        inputXGm_.SetGlobalBuffer((__gm__ T*)(inputX));
        outputGm_.SetGlobalBuffer((__gm__ T*)(output));
    }
    indexedSizeGm_.SetGlobalBuffer((__gm__ int64_t*)(indexedSizes));
    pipe.InitBuffer(Buf_, sizeof(noConcalcParams<T2>));
    LocalTensor<int64_t> calcParamsUb = Buf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ noConcalcParams<T2>*)calcParamsUb.GetPhyAddr();

    calcParamsPtr_->isIndexPut_ = false;
    inTensorPtr_ = indices;
    if constexpr (is_same<F, IndexPutAddInt16ViaUint32>::value) {
        static_assert(sizeof(noConcalcParams<T2>) <= INT16_WORKSPACE_PARAMS_BYTES);
        inputLength_ = tilingData.inputLength;
        int16WorkspaceDma_.Init(pipe);
        int16WorkspaceView_.Init(tilingData.xShape, tilingData.xStride, tilingData.inputDimNum, inputLength_);
    }
    outputLength_ = tilingData.outputLength;
    indexedDimNum_ = tilingData.indexedDimNum;
    inputDimNum_ = tilingData.inputDimNum;
    indexedNum_ = tilingData.indexSize;
    indexedSizesNum_ = tilingData.indexedSizesNum;
    valueDimNum_ = tilingData.valueDimNum;
    blockId_ = GetBlockIdx();
    blockNums_ = GetBlockNum();

    ComputeParameter(tilingData);
    for (size_t i = 0; i < indexedNum_; ++i) {
        calcParamsPtr_->indexList_[i] = (uint64_t)GetInputTensorAddr(i);
    }
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::ComputeParameter(IndexNonContinuousTilingData tilingData)
{
    T2 m;
    T2 shift;
    T2 factor;
    uint32_t nonContinueNum = 0;

    for (int32_t i = inputDimNum_ - 1; i >= 0; --i) {
        if (i < indexedSizesNum_ && indexedSizeGm_(i) != 0) {
            firstIndexedDim_ = i;
            if (i == tilingData.inputDimNum - 1 || (i > indexedSizesNum_) || !indexedSizeGm_(i + 1)) {
                ++nonContinueNum;
            }
        }
    }

    if (nonContinueNum > 1) {
        indexContinue_ = 0;
    }

    for (uint16_t i = 0; i < indexedDimNum_; i++) {
        calcParamsPtr_->indexedDimStride_[0][i] = tilingData.indexStride1[i];
        calcParamsPtr_->indexedDimStride_[1][i] = tilingData.indexStride2[i];
        calcParamsPtr_->indexedDimStride_[2][i] = tilingData.indexStride3[i];
        calcParamsPtr_->indexedDimStride_[3][i] = tilingData.indexStride4[i];
        factor = tilingData.indexShape[i];
        GetUintDivMagicAndShift(m, shift, factor);
        calcParamsPtr_->indexM_[i] = m;
        calcParamsPtr_->indexShift_[i] = shift;
    }

    T2 mulFactor = outputLength_;
    uint32_t idN{0};
    uint32_t nonIdN{0};
    if (indexContinue_ == 0) {
        for (uint16_t i = 0; i < indexedDimNum_; i++) {
            calcParamsPtr_->indexPara[i] = mulFactor;
            mulFactor /= tilingData.indexShape[i];
        }
    }
    for (uint16_t i = 0; i < inputDimNum_; i++) {
        if (indexContinue_ != 0 && i == firstIndexedDim_) {
            for (uint16_t j = 0; j < indexedDimNum_; j++) {
                calcParamsPtr_->indexPara[j] = mulFactor;
                mulFactor /= tilingData.indexShape[j];
            }
        }
        if (i >= indexedSizesNum_ || indexedSizeGm_(i) == 0) {
            calcParamsPtr_->inputPara[nonIdN] = mulFactor;
            mulFactor /= tilingData.xShape[i];
            factor = tilingData.xShape[i];
            GetUintDivMagicAndShift(m, shift, factor);
            calcParamsPtr_->inputM_[nonIdN] = m;
            calcParamsPtr_->inputShift_[nonIdN] = shift;
            calcParamsPtr_->nonIndexStride_[nonIdN] = tilingData.xStride[i];
            nonIdN++;
        } else {
            calcParamsPtr_->usedIndexStride_[idN] = tilingData.xStride[i];
            calcParamsPtr_->usedIndexInputShape[idN] = tilingData.xShape[i];
            idN++;
        }
    }

    if (isIndexPut_) {
        T2 viewStride = 1;
        calcParamsPtr_->isIndexPut_ = true;
        calcParamsPtr_->valueDimNum_ = valueDimNum_;
        for (int32_t i = valueDimNum_ - 1; i >= 0; --i) {
            factor = viewStride;
            calcParamsPtr_->valueViewStride_[i] = viewStride;
            GetUintDivMagicAndShift(m, shift, factor);
            calcParamsPtr_->valueM_[i] = m;
            calcParamsPtr_->valueShift_[i] = shift;
            viewStride *= tilingData.valueShape[i];
            calcParamsPtr_->valueStride_[i] = tilingData.valueStride[i];
        }
    }
}

template <typename T, typename F, typename P, typename T2>
template <bool INIT_WORKSPACE>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::ProcessInt16WorkspaceDma(GM_ADDR self, GM_ADDR workspace)
{
    const uint64_t tileCount = int16WorkspaceView_.TileCount();
    for (uint64_t tile = blockId_; tile < tileCount; tile += blockNums_) {
        uint64_t physical;
        uint32_t length;
        int16WorkspaceView_.Tile(tile, physical, length);
        int16WorkspaceDma_.template Copy<INIT_WORKSPACE>(
            self, workspace, physical, length, int16WorkspaceView_.Stride());
    }
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline __gm__ P* KernelIndexNoContiguous<T, F, P, T2>::GetInputTensorAddr(uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr; // The offset of the data address from the first address.
    // Moving 3 bits to the right means dividing by sizeof(uint64 t).
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> OFFSET);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::Process()
{
    DataSyncBarrier<MemDsbT::UB>();
    if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
        inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    }
    if constexpr (is_same<F, IndexPutAddInt16ViaUint32>::value) {
        const event_t event = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
    }
}

} // namespace Index

#endif
