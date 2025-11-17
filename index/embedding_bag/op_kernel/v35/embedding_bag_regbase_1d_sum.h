/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_bag_regbase_1d_sum.h
 * \brief embedding_bag_regbase_1d_sum
 */

#ifndef EMBEDDING_BAG_1D_SUM_H
#define EMBEDDING_BAG_1D_SUM_H

#include <cstdint>
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "embedding_bag_regbase_common.h"

namespace EmbeddingBag {

using namespace AscendC;
using namespace ops;

template <typename T, typename U, typename E, typename I>
class EmbeddingBagRegBaseIndx1dSum : public EmbeddingBagRegBaseIndx1dBase<T, U, E, I>
{
public:
    __aicore__ inline EmbeddingBagRegBaseIndx1dSum(const EmbeddingBagTilingData& tilingData, TPipe& pipe)
        : pipe_(pipe), tiling_(tilingData){};

    __aicore__ inline void Init(GM_ADDR gmParam[TENSOR_COUNT])
    {
        this->weightGm_.SetGlobalBuffer((__gm__ T*)(gmParam[WEIGHT_INPUT_IDX]));
        this->indicesGm_.SetGlobalBuffer((__gm__ U*)(gmParam[INDICES_INPUT_IDX]));
        this->offsetsGm_.SetGlobalBuffer((__gm__ E*)(gmParam[OFFSETS_INPUT_IDX]));
        this->perSampleWeightsGm_.SetGlobalBuffer((__gm__ T*)(gmParam[PERSAMPWEIGHT_INPUT_IDX]));
        this->yGm_.SetGlobalBuffer((__gm__ T*)(gmParam[Y_OUTPUT_IDX]));
        this->offset2bagGm_.SetGlobalBuffer((__gm__ U*)(gmParam[OFFSET2BAG_OUTPUT_IDX]));
        this->bagSizeGm_.SetGlobalBuffer((__gm__ E*)(gmParam[BAGSIZE_OUTPUT_IDX]));
        this->maxIndicesGm_.SetGlobalBuffer((__gm__ U*)(gmParam[MAXINDICES_OUTPUT_IDX]));

        if (GetBlockIdx() >= tiling_.usedCoreNum) {
            return;
        }

        this->offsetStart_ = GetBlockIdx() / tiling_.colTileNum * tiling_.rowNormalNum;
        this->weightCoreOfset_ = (GetBlockIdx() % tiling_.colTileNum) * tiling_.colNormalNum;
        this->curCoreBag_ =
            (GetBlockIdx() / tiling_.colTileNum == tiling_.rowTileNum - 1) ? tiling_.rowTailNum : tiling_.rowNormalNum;

        this->curCoreEmbedDim_ =
            (GetBlockIdx() % tiling_.colTileNum == tiling_.colTileNum - 1) ? tiling_.colTailNum : tiling_.colNormalNum;

        this->weightLoop_ = ops::CeilDiv(this->curCoreEmbedDim_, tiling_.weightDimFactor);
        this->tailLoopWeightNmber_ = this->curCoreEmbedDim_ - (this->weightLoop_ - 1) * tiling_.weightDimFactor;
        this->embeddingDim_ = tiling_.embeddingDim;
        this->weightDimFactor_ = tiling_.weightDimFactor;

        if (tiling_.isNeedSampleWeight == 1) {
            pipe_.InitBuffer(this->inQueueWeight_, 1, tiling_.weightDimFactor * sizeof(T));
            pipe_.InitBuffer(this->inQueueperSampleWeights_, 1, tiling_.indicesFactor * sizeof(T));
        }else {
            pipe_.InitBuffer(this->inQueueWeight_, 1, tiling_.indicesLimit * tiling_.weightDimFactor * sizeof(T));
        }

        pipe_.InitBuffer(this->inQueueIndices_, 1, tiling_.indicesFactor * sizeof(U));
        pipe_.InitBuffer(this->inQueueOffsets_, 1, (tiling_.offsetsFactor + 1) * sizeof(E));

        pipe_.InitBuffer(this->outQueueY_, 1, tiling_.weightDimFactor * sizeof(T));
        pipe_.InitBuffer(this->outQueueOffset2bag_, 1, tiling_.indicesFactor * sizeof(U));
        pipe_.InitBuffer(this->outQueueBagSize_, 1, (tiling_.offsetsFactor + 1) * sizeof(E));
    }

    __aicore__ inline void SimdAllocTensor()
    {
        // param
        LocalTensor<E> offsetsLocal_ = this->inQueueOffsets_.template AllocTensor<E>();
        this->inQueueOffsets_.template EnQue(offsetsLocal_);
        LocalTensor<T> weightLocal_ = this->inQueueWeight_.template AllocTensor<T>();
        this->inQueueWeight_.template EnQue(weightLocal_);
        LocalTensor<U> indicesLocal_ = this->inQueueIndices_.template AllocTensor<U>();
        this->inQueueIndices_.template EnQue(indicesLocal_);
        if (tiling_.isNeedSampleWeight == 1) {
            LocalTensor<T> perSampleWeightsLocal_ = this->inQueueperSampleWeights_.template AllocTensor<T>();
            this->inQueueperSampleWeights_.template EnQue(perSampleWeightsLocal_);
        }
        LocalTensor<T> outYLocal_ = this->outQueueY_.template AllocTensor<T>();
        this->outQueueY_.template EnQue(outYLocal_);
        LocalTensor<E> bagSizeLocal_ = this->outQueueBagSize_.template AllocTensor<E>();
        this->outQueueBagSize_.template EnQue(bagSizeLocal_);
        LocalTensor<U> offset2bagLocal_ = this->outQueueOffset2bag_.template AllocTensor<U>();
        this->outQueueOffset2bag_.template EnQue(offset2bagLocal_);
    }

    __aicore__ inline void SimdFree() {
        LocalTensor<E> offsetsLocal_ = this->inQueueOffsets_.template DeQue<E>();
        this->inQueueOffsets_.template FreeTensor(offsetsLocal_);
        if (tiling_.isNeedSampleWeight == 1) {
            LocalTensor<T> perSampleWeightsLocal_ = this->inQueueperSampleWeights_.template DeQue<T>();
            this->inQueueperSampleWeights_.template FreeTensor(perSampleWeightsLocal_);
        }

        LocalTensor<U> indicesLocal_ = this->inQueueIndices_.template DeQue<U>();
        this->inQueueIndices_.template FreeTensor(indicesLocal_);
        LocalTensor<T> weightLocal_ = this->inQueueWeight_.template DeQue<T>();
        this->inQueueWeight_.template FreeTensor(weightLocal_);

        LocalTensor<T> outYLocal_ = this->outQueueY_.template DeQue<T>();
        this->outQueueY_.template FreeTensor(outYLocal_);
        LocalTensor<E> bagSizeLocal_  = this->outQueueBagSize_.template DeQue<E>();
        this->outQueueBagSize_.template FreeTensor(bagSizeLocal_);
        LocalTensor<U> offset2bagLocal_ = this->outQueueOffset2bag_.template DeQue<U>();
        this->outQueueOffset2bag_.template FreeTensor(offset2bagLocal_);
    }

    __aicore__ inline void HandleBagSum(int64_t curBagIndiceNumber, int64_t bagIndiceStart, int64_t curOffsetStart, int64_t bagIdx){
        int64_t indicesLoop = ops::CeilDiv(curBagIndiceNumber, tiling_.indicesFactor);
        int64_t tailLoopIndicesNumber = curBagIndiceNumber - (indicesLoop - 1) * tiling_.indicesFactor;

        int64_t paddingCount = 0;
        int64_t weightOfset = this->weightCoreOfset_;
        for (uint64_t weightLoopIdx = 0; weightLoopIdx < this->weightLoop_; ++weightLoopIdx) {
            int32_t eventIDMTE3ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
            WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
            LocalTensor<T> outYLocal_ = this->outQueueY_.template DeQue<T>();
            Duplicate(outYLocal_, static_cast<T>(0), static_cast<int32_t>(tiling_.weightDimFactor));
            this->outQueueY_.template EnQue(outYLocal_);
            int64_t curWeightNumber =
                weightLoopIdx == this->weightLoop_ - 1 ? this->tailLoopWeightNmber_ : tiling_.weightDimFactor;
            int64_t indiceStart = bagIndiceStart;
            for (uint64_t indicesLoopIdx = 0; indicesLoopIdx < indicesLoop; ++indicesLoopIdx) {
                int64_t curIndicesNumber =
                    indicesLoopIdx == indicesLoop - 1 ? tailLoopIndicesNumber : tiling_.indicesFactor;
                if (weightLoopIdx == 0) {
                    this->CopyOffset2bagToGm(indiceStart, curIndicesNumber, curOffsetStart);
                }
                this->CopyIndicesFromGm(indiceStart, curIndicesNumber);
                this->CopyPerSampleWeightsFromGm(indiceStart, curIndicesNumber);

                int32_t eventIDMTE2ToS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
                SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
                WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
                LocalTensor<U> indicesLocal_ = this->inQueueIndices_.template DeQue<U>();
                for (uint64_t indicesIdx = 0; indicesIdx < curIndicesNumber; ++indicesIdx) {
                    int32_t eventIDVToS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                    SetFlag<HardEvent::V_S>(eventIDVToS);
                    WaitFlag<HardEvent::V_S>(eventIDVToS);
                    U weightIndex = indicesLocal_(indicesIdx);
                    if (weightIndex == tiling_.paddingIdx) {
                        paddingCount = weightLoopIdx == 0 ? paddingCount + 1 : paddingCount;
                        continue;
                    }
                    int64_t weightOffset = weightIndex * tiling_.embeddingDim + weightOfset;
                    this->CopyWeightFromGm(weightOffset, curWeightNumber);
                    this->ComputeWeightAdd(curWeightNumber, indicesIdx);
                }
                this->inQueueIndices_.template EnQue(indicesLocal_);
                indiceStart = indiceStart + curIndicesNumber;
            }
            int64_t outYOfset = curOffsetStart * tiling_.embeddingDim + weightOfset;
            this->CopyYToGm(outYOfset, curWeightNumber);
            weightOfset = weightOfset + curWeightNumber;
        }

        LocalTensor<E> bagSizeLocal_  = this->outQueueBagSize_.template DeQue<E>();
        bagSizeLocal_(bagIdx) = bagSizeLocal_(bagIdx) - paddingCount;
        this->outQueueBagSize_.template EnQue(bagSizeLocal_);
    }

    __aicore__ inline void HandleBagSumNoPerSample(int64_t curBagIndiceNumber, int64_t bagIndiceStart, int64_t curOffsetStart, int64_t bagIdx){
        int64_t indicesLoop = ops::CeilDiv(curBagIndiceNumber, tiling_.indicesFactor);
        int64_t tailLoopIndicesNumber = curBagIndiceNumber - (indicesLoop - 1) * tiling_.indicesFactor;

        int64_t paddingCount = 0;

        int64_t weightOfset = this->weightCoreOfset_;

        for (uint64_t weightLoopIdx = 0; weightLoopIdx < this->weightLoop_; ++weightLoopIdx) {
            int32_t eventIDMTE3ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
            WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
            LocalTensor<T> outYLocal_ = this->outQueueY_.template DeQue<T>();
            Duplicate(outYLocal_, static_cast<T>(0), static_cast<int32_t>(tiling_.weightDimFactor));
            this->outQueueY_.template EnQue(outYLocal_);
            int64_t curWeightNumber =
                weightLoopIdx == this->weightLoop_ - 1 ? this->tailLoopWeightNmber_ : tiling_.weightDimFactor;

            int64_t indiceStart = bagIndiceStart;
            int64_t validIndicesFactorNumber = curBagIndiceNumber;

            for (uint64_t indicesLoopIdx = 0; indicesLoopIdx < indicesLoop; ++indicesLoopIdx) {
                int64_t curIndicesNumber =
                    indicesLoopIdx == indicesLoop - 1 ? tailLoopIndicesNumber : tiling_.indicesFactor;
                if (weightLoopIdx == 0) {
                    this->CopyOffset2bagToGm(indiceStart, curIndicesNumber, curOffsetStart);
                }
                this->CopyIndicesFromGm(indiceStart, curIndicesNumber);
                int32_t eventIDMTE2ToS1 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
                SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS1);
                WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS1);
                LocalTensor<U> indicesLocal_ = this->inQueueIndices_.template DeQue<U>();

                int64_t weightLocalOffset = 0;
                for (uint64_t indicesIdx = 0; indicesIdx < curIndicesNumber; ++indicesIdx) {
                    U weightIndex = indicesLocal_(indicesIdx);
                    if (weightIndex == tiling_.paddingIdx) {
                        paddingCount = weightLoopIdx == 0 ? paddingCount + 1 : paddingCount;
                        validIndicesFactorNumber = validIndicesFactorNumber - 1;
                        continue;
                    }
                    int64_t weightOffset = weightIndex * tiling_.embeddingDim + weightOfset;

                    this->CopyWeightNoPerSampleFromGm(weightOffset, curWeightNumber, weightLocalOffset);
                    weightLocalOffset = weightLocalOffset + tiling_.weightDimFactor;
                    }
                this->ComputeAdd(curWeightNumber, (uint16_t)validIndicesFactorNumber);
                this->inQueueIndices_.template EnQue(indicesLocal_);
                indiceStart = indiceStart + curIndicesNumber;
            }
            int64_t outYOfset = curOffsetStart * tiling_.embeddingDim + weightOfset;
            this->CopyYToGm(outYOfset, curWeightNumber);
            weightOfset = weightOfset + curWeightNumber;
        }

        LocalTensor<E> bagSizeLocal_  = this->outQueueBagSize_.template DeQue<E>();
        bagSizeLocal_(bagIdx) = bagSizeLocal_(bagIdx) - paddingCount;
        this->outQueueBagSize_.template EnQue(bagSizeLocal_);
    }

    __aicore__ inline void ProcessPerSample(){
        SimdAllocTensor();
        int64_t curOffsetStart = this->offsetStart_;
        int64_t outBagSizeStart = this->offsetStart_;

        int64_t offsetsLoop = ops::CeilDiv(this->curCoreBag_, tiling_.offsetsFactor);
        int64_t tailOffsetsFactor = this->curCoreBag_ - (offsetsLoop - 1) * tiling_.offsetsFactor;
        for (uint64_t offsetsLoopIdx = 0; offsetsLoopIdx < offsetsLoop; ++offsetsLoopIdx) {
            int64_t curLoopOffsetsNumber = offsetsLoopIdx == offsetsLoop - 1 ? tailOffsetsFactor : tiling_.offsetsFactor;
            this->CopyOffsetsFromGm(curOffsetStart, curLoopOffsetsNumber + 1);
            LocalTensor<E> offsetsLocal_ = this->inQueueOffsets_.template DeQue<E>();
            // indice
            offsetsLocal_(curLoopOffsetsNumber) = GetBlockIdx() / tiling_.colTileNum == tiling_.rowTileNum - 1  && offsetsLoopIdx == offsetsLoop - 1
                                                      ? tiling_.indicesNumel
                                                      : offsetsLocal_(curLoopOffsetsNumber);
            this->inQueueOffsets_.template EnQue(offsetsLocal_);
            this->ComputeBagSize(curLoopOffsetsNumber + 1);

            for (uint64_t bagIdx = 0; bagIdx < curLoopOffsetsNumber; ++bagIdx) {
                LocalTensor<E> bagSizeLocal_  = this->outQueueBagSize_.template DeQue<E>();
                int64_t curBagIndiceNumber = (int64_t)bagSizeLocal_(bagIdx);
                this->outQueueBagSize_.template EnQue(bagSizeLocal_);
                if (curBagIndiceNumber == 0) {
                    int64_t outYofset = curOffsetStart * tiling_.embeddingDim + this->weightCoreOfset_;
                    uint64_t dimNumber = (uint64_t)this->curCoreEmbedDim_;
                    GlobalTensor<T> yOutGm_ = this->yGm_[outYofset];
                    InitGlobalMemory(yOutGm_, dimNumber, (T)0);
                    curOffsetStart = curOffsetStart + 1;
                    continue;
                }
                LocalTensor<E> offsetsLocal_ = this->inQueueOffsets_.template DeQue<E>();
                int64_t indiceStart = offsetsLocal_(bagIdx);
                this->inQueueOffsets_.template EnQue(offsetsLocal_);
                HandleBagSum(curBagIndiceNumber, indiceStart, curOffsetStart, bagIdx);
                curOffsetStart = curOffsetStart + 1;
            }
            LocalTensor<E> bagSizeLocal_  = this->outQueueBagSize_.template DeQue<E>();
            DataCopyExtParams copyParam{1, static_cast<uint32_t>(curLoopOffsetsNumber * sizeof(E)), 0, 0, 0};
            DataCopyPad(this->bagSizeGm_[outBagSizeStart], bagSizeLocal_, copyParam);
            this->outQueueBagSize_.template EnQue(bagSizeLocal_);
            outBagSizeStart = outBagSizeStart + curLoopOffsetsNumber;
        }
        SimdFree();
    }

    __aicore__ inline void ProcessNoPerSample(){
        SimdAllocTensor();
        int64_t curOffsetStart = this->offsetStart_;
        int64_t outBagSizeStart = this->offsetStart_;

        int64_t offsetsLoop = ops::CeilDiv(this->curCoreBag_, tiling_.offsetsFactor);
        int64_t tailOffsetsFactor = this->curCoreBag_ - (offsetsLoop - 1) * tiling_.offsetsFactor;
        for (uint64_t offsetsLoopIdx = 0; offsetsLoopIdx < offsetsLoop; ++offsetsLoopIdx) {
            int64_t curLoopOffsetsNumber = offsetsLoopIdx == offsetsLoop - 1 ? tailOffsetsFactor : tiling_.offsetsFactor;
            this->CopyOffsetsFromGm(curOffsetStart, curLoopOffsetsNumber + 1);
            LocalTensor<E> offsetsLocal_ = this->inQueueOffsets_.template DeQue<E>();
            offsetsLocal_(curLoopOffsetsNumber) = GetBlockIdx() / tiling_.colTileNum == tiling_.rowTileNum - 1  && offsetsLoopIdx == offsetsLoop - 1
                                                      ? tiling_.indicesNumel
                                                      : offsetsLocal_(curLoopOffsetsNumber);
            this->inQueueOffsets_.template EnQue(offsetsLocal_);
            this->ComputeBagSize(curLoopOffsetsNumber + 1);
            for (uint64_t bagIdx = 0; bagIdx < curLoopOffsetsNumber; ++bagIdx) {
                LocalTensor<E> bagSizeLocal_  = this->outQueueBagSize_.template DeQue<E>();
                int64_t curBagIndiceNumber = (int64_t)bagSizeLocal_(bagIdx);
                this->outQueueBagSize_.template EnQue(bagSizeLocal_);
                if (curBagIndiceNumber == 0) {
                    int64_t outYofset = curOffsetStart * tiling_.embeddingDim + this->weightCoreOfset_;
                    uint64_t dimNumber = (uint64_t)this->curCoreEmbedDim_;
                    GlobalTensor<T> yOutGm_ = this->yGm_[outYofset];
                    InitGlobalMemory(yOutGm_, dimNumber, (T)0);
                    curOffsetStart = curOffsetStart + 1;
                    continue;
                }
                LocalTensor<E> offsetsLocal_ = this->inQueueOffsets_.template DeQue<E>();
                int64_t indiceStart = offsetsLocal_(bagIdx);
                this->inQueueOffsets_.template EnQue(offsetsLocal_);
                HandleBagSumNoPerSample(curBagIndiceNumber, indiceStart, curOffsetStart, bagIdx);
                curOffsetStart = curOffsetStart + 1;
            }
            LocalTensor<E> bagSizeLocal_  = this->outQueueBagSize_.template DeQue<E>();
            DataCopyExtParams copyParam{1, static_cast<uint32_t>(curLoopOffsetsNumber * sizeof(E)), 0, 0, 0};
            DataCopyPad(this->bagSizeGm_[outBagSizeStart], bagSizeLocal_, copyParam);
            this->outQueueBagSize_.template EnQue(bagSizeLocal_);
            outBagSizeStart = outBagSizeStart + curLoopOffsetsNumber;
        }
        SimdFree();
    }

    __aicore__ inline void Process(){
        if (tiling_.isNeedSampleWeight == 1) {
            ProcessPerSample();
        }else {
            ProcessNoPerSample();
        }
    }

private:
    TPipe& pipe_;
    const EmbeddingBagTilingData& tiling_;
};
} // namespace EmbeddingBag
#endif
;
