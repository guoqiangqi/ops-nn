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
 * \file embedding_bag_regbase_common.h
 * \brief
 */

#ifndef EMBEDDING_BAG_REGBASE_COMMON_H
#define EMBEDDING_BAG_REGBASE_COMMON_H

#include "../inc/load_store_utils.h"
using namespace AscendC;

constexpr uint32_t TENSOR_COUNT = 8;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t MODE_SUM = 0;
constexpr uint32_t MODE_MEAN = 1;
constexpr uint32_t MODE_MAX = 2;

constexpr uint64_t UB_AGLIN_VALUE = 32;
constexpr uint32_t WEIGHT_INPUT_IDX = 0;
constexpr uint32_t INDICES_INPUT_IDX = 1;
constexpr uint32_t OFFSETS_INPUT_IDX = 2;
constexpr uint32_t PERSAMPWEIGHT_INPUT_IDX = 3;
constexpr uint32_t Y_OUTPUT_IDX = 4;
constexpr uint32_t OFFSET2BAG_OUTPUT_IDX = 5;
constexpr uint32_t BAGSIZE_OUTPUT_IDX = 6;
constexpr uint32_t MAXINDICES_OUTPUT_IDX = 7;

template <typename T>
__aicore__ inline void DuplicateNegInf(LocalTensor<T>& localTensor, int32_t dataLen)
{
     // -inf
    constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
    constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
    constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
    using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;

    if constexpr(std::is_same<T, float>::value) {
        Duplicate(localTensor.template ReinterpretCast<computeType>(), (FLOAT32_NEG_INF), dataLen);
    } else if constexpr(std::is_same<T, half>::value) {
        Duplicate(localTensor.template ReinterpretCast<computeType>(), (FLOAT16_NEG_INF), dataLen);
    } else {
        Duplicate(localTensor.template ReinterpretCast<computeType>(), (BFLOAT16_NEG_INF), dataLen);
    }
}


template <typename T>
__aicore__ inline void DivForMean(
    LocalTensor<T> sumLocal, int64_t count, int64_t dataLen)
{
    __local_mem__ T* sumAddr = (__local_mem__ T*)sumLocal.GetPhyAddr();

    uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    uint16_t loopSize = ops::CeilDiv(static_cast<uint32_t>(dataLen), vfLen);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> castReg;
        AscendC::MicroAPI::RegTensor<float> countReg;
        AscendC::MicroAPI::MaskReg maskReg;
        uint32_t maskLen = static_cast<uint32_t>(dataLen);
        AscendC::MicroAPI::MaskReg countMask = AscendC::MicroAPI::CreateMask<float>();
        AscendC::MicroAPI::Duplicate(countReg, static_cast<float>(count), countMask);
        for (uint16_t j = 0; j < static_cast<uint16_t>(loopSize); j++) {
            maskReg = AscendC::MicroAPI::UpdateMask<float>(maskLen);
            auto sumAddrOffet = j * vfLen;
            ops::LoadOneTensorForDtypeT<T>(sumAddr, castReg, maskReg, sumAddrOffet);
            AscendC::MicroAPI::Div(castReg, castReg, countReg, maskReg);
            ops::StoreOneTensorForDtypeT<T>(sumAddr, castReg, maskReg, sumAddrOffet);
        }
    }
}

template <typename T, typename U, typename E, typename I>
class EmbeddingBagRegBaseIndx1dBase
{
public:
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueWeight_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueIndices_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueOffsets_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueperSampleWeights_;

    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueY_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueOffset2bag_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueBagSize_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueMaxIndices_;

    TBuf<QuePosition::VECCALC> maxIndicesCalcBuf_;
    TBuf<QuePosition::VECCALC> compareMaskBuf_;

    GlobalTensor<T> weightGm_;
    GlobalTensor<U> indicesGm_;
    GlobalTensor<E> offsetsGm_;
    GlobalTensor<T> perSampleWeightsGm_;

    GlobalTensor<T> yGm_;
    GlobalTensor<U> offset2bagGm_;
    GlobalTensor<E> bagSizeGm_;
    GlobalTensor<U> maxIndicesGm_;
    static constexpr uint32_t vfOffsetsNum_ = platform::GetVRegSize() / sizeof(E);
    static constexpr uint32_t vfOutYNum_ = platform::GetVRegSize() / sizeof(T);

    int64_t blockId_{0};
    int64_t blockNums_{0};

    int64_t embeddingDim_{0};
    int64_t indicesSize_{0};

    int64_t weightDimFactor_{0};
    int64_t indiceFactor_{0};
    int64_t offsetsFactor_{0};

    int64_t curCoreEmbedDim_{0};
    int64_t curCoreBag_{0};

    int64_t weightCoreOfset_{0};
    int64_t offsetStart_{0};

    int64_t indicesOfset_{0};

    int64_t indicesNumel_{0};

    int64_t numBags_{0};

    int64_t weightLoop_{0};
    int64_t tailLoopWeightNmber_{0};

    __aicore__ inline void CopyOffsetsFromGm(int64_t offsen, int64_t offsenNumber)
    {
        LocalTensor<E> offsetsLocal_ = inQueueOffsets_.DeQue<E>();
        DataCopyExtParams copyExtParamsGrad;
        copyExtParamsGrad.blockCount = 1;
        copyExtParamsGrad.blockLen = static_cast<uint32_t>(offsenNumber * sizeof(E));
        copyExtParamsGrad.srcStride = 0;
        copyExtParamsGrad.dstStride = 0;
        DataCopyPadExtParams<E> padParamsGrad{false, 0, 0, 0};
        DataCopyPad(offsetsLocal_, offsetsGm_[offsen], copyExtParamsGrad, padParamsGrad);
        inQueueOffsets_.EnQue(offsetsLocal_);
    }

    __aicore__ inline void CopyIndicesFromGm(int64_t indiceOffsen, int64_t indicesFactorNumber)
    {
        LocalTensor<U> indicesLocal_ = inQueueIndices_.DeQue<U>();
        DataCopyExtParams copyExtParamsGrad;
        copyExtParamsGrad.blockCount = 1;
        copyExtParamsGrad.blockLen = static_cast<uint32_t>(indicesFactorNumber * sizeof(U));
        copyExtParamsGrad.srcStride = 0;
        copyExtParamsGrad.dstStride = 0;
        DataCopyPadExtParams<U> padParamsGrad{false, 0, 0, 0};
        DataCopyPad(indicesLocal_, indicesGm_[indiceOffsen], copyExtParamsGrad, padParamsGrad);
        inQueueIndices_.EnQue(indicesLocal_);
    }

    __aicore__ inline void CopyPerSampleWeightsFromGm(int64_t indiceOffsen, int64_t indicesFactorNumber)
    {
        LocalTensor<T> perSampleWeightsLocal_ = inQueueperSampleWeights_.DeQue<T>();
        DataCopyExtParams copyExtParamsGrad;
        copyExtParamsGrad.blockCount = 1;
        copyExtParamsGrad.blockLen = static_cast<uint32_t>(indicesFactorNumber * sizeof(T));
        copyExtParamsGrad.srcStride = 0;
        copyExtParamsGrad.dstStride = 0;
        DataCopyPadExtParams<T> padParamsGrad{false, 0, 0, 0};
        DataCopyPad(perSampleWeightsLocal_, perSampleWeightsGm_[indiceOffsen], copyExtParamsGrad, padParamsGrad);
        inQueueperSampleWeights_.EnQue(perSampleWeightsLocal_);
    }

    __aicore__ inline void CopyWeightFromGm(int64_t weightOffset, int64_t colNormalNum)
    {
        LocalTensor<T> weightLocal_ = inQueueWeight_.DeQue<T>();
        DataCopyExtParams copyExtParamsGrad;
        copyExtParamsGrad.blockCount = 1;
        copyExtParamsGrad.blockLen = static_cast<uint32_t>(colNormalNum * sizeof(T));
        copyExtParamsGrad.srcStride = 0;
        copyExtParamsGrad.dstStride = 0;
        DataCopyPadExtParams<T> padParamsGrad{false, 0, 0, 0};
        DataCopyPad(weightLocal_, weightGm_[weightOffset], copyExtParamsGrad, padParamsGrad);
        inQueueWeight_.EnQue(weightLocal_);
    }

    __aicore__ inline void CopyWeightNoPerSampleFromGm(int64_t weightOffset, int64_t colNormalNum, int64_t weightLocalOffset)
    {
        LocalTensor<T> weightLocal_ = inQueueWeight_.DeQue<T>();
        DataCopyExtParams copyExtParamsGrad;
        copyExtParamsGrad.blockCount = 1;
        copyExtParamsGrad.blockLen = static_cast<uint32_t>(colNormalNum * sizeof(T));
        copyExtParamsGrad.srcStride = 0;
        copyExtParamsGrad.dstStride = 0;
        DataCopyPadExtParams<T> padParamsGrad{false, 0, 0, 0};
        DataCopyPad(weightLocal_[weightLocalOffset], weightGm_[weightOffset], copyExtParamsGrad, padParamsGrad);
        inQueueWeight_.EnQue(weightLocal_);
    }

    __aicore__ inline void CopyOffset2bagToGm(int64_t offset2bagOffset, int64_t outOffset2bagNumber, int64_t curOffsetStart)
    {
        LocalTensor<U> offset2bagLocal_ = outQueueOffset2bag_.DeQue<U>();
        Duplicate(offset2bagLocal_, static_cast<U>(curOffsetStart), static_cast<int32_t>(outOffset2bagNumber));
        int32_t eventIDVToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
        DataCopyExtParams copyParam{1, static_cast<uint32_t>(outOffset2bagNumber * sizeof(U)), 0, 0, 0};
        DataCopyPad(offset2bagGm_[offset2bagOffset], offset2bagLocal_, copyParam);
        outQueueOffset2bag_.EnQue(offset2bagLocal_);
    }

    __aicore__ inline void ComputeBagSize(int64_t number)
    {
        LocalTensor<E> offsetsLocal_ = inQueueOffsets_.DeQue<E>();
        LocalTensor<E> bagSizeLocal_ = outQueueBagSize_.DeQue<E>();
        __local_mem__ E* offsetsLocalAddr = (__ubuf__ E*)offsetsLocal_.GetPhyAddr();
        __local_mem__ E* bagSizeLocalAddr = (__ubuf__ E*)bagSizeLocal_.GetPhyAddr();
        uint16_t loopCnt = (uint16_t)((number + vfOffsetsNum_) / vfOffsetsNum_);

        int32_t scalar = 0;
        uint32_t counter = number + 1;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<E> offsetsReg;
            AscendC::MicroAPI::RegTensor<E> offsetsShiftOneReg;

            AscendC::MicroAPI::MaskReg maskRegUpdate;
            AscendC::MicroAPI::UnalignReg u0;

            for (uint16_t i = 0; i < loopCnt; ++i) {
                auto offsetsLocalAddrUpdate = offsetsLocalAddr + i * vfOffsetsNum_;
                auto bagSizeLocalAddrUpdate = bagSizeLocalAddr + i * vfOffsetsNum_;
                maskRegUpdate = AscendC::MicroAPI::UpdateMask<E>(counter);
                AscendC::MicroAPI::DataCopy(offsetsReg, offsetsLocalAddrUpdate);
                AscendC::MicroAPI::DataCopyUnAlignPre(u0, offsetsLocalAddrUpdate + 1);
                AscendC::MicroAPI::DataCopyUnAlign<E>(offsetsShiftOneReg, u0, offsetsLocalAddrUpdate + 1);
                AscendC::MicroAPI::Sub<E, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    offsetsShiftOneReg, offsetsShiftOneReg, offsetsReg, maskRegUpdate);
                AscendC::MicroAPI::DataCopy(bagSizeLocalAddrUpdate, offsetsShiftOneReg, maskRegUpdate);
            }
        }
        inQueueOffsets_.EnQue(offsetsLocal_);
        outQueueBagSize_.EnQue(bagSizeLocal_);
    }

    __aicore__ inline void ComputeAdd(int64_t number, uint16_t indicesNumber)
    {
        LocalTensor<T> weightLocal_ = inQueueWeight_.DeQue<T>();
        LocalTensor<T> outYLocal_ = outQueueY_.DeQue<T>();
        __local_mem__ T* weightLocalAddr = (__ubuf__ T*)weightLocal_.GetPhyAddr();

        __local_mem__ T* outYLocalAddr = (__ubuf__ T*)outYLocal_.GetPhyAddr();

        uint16_t loopCnt = (uint16_t)((number + vfOutYNum_) / vfOutYNum_);

        uint32_t counter = number;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T> weightReg;
            AscendC::MicroAPI::RegTensor<T> outYReg;
            AscendC::MicroAPI::MaskReg maskRegUpdate;
            for (uint16_t i = 0; i < loopCnt; ++i) {
                auto outYLocalAddrUpdate = outYLocalAddr + i * vfOutYNum_;
                maskRegUpdate = AscendC::MicroAPI::UpdateMask<T>(counter);
                AscendC::MicroAPI::DataCopy(outYReg, outYLocalAddrUpdate);
                for (uint16_t j = 0; j < indicesNumber; ++j) {
                    auto weightLocalAddrUpdate = weightLocalAddr + i * vfOutYNum_ + j * weightDimFactor_;
                    AscendC::MicroAPI::DataCopy(weightReg, weightLocalAddrUpdate);
                    AscendC::MicroAPI::Add<T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                        outYReg, weightReg, outYReg, maskRegUpdate);
                }
                AscendC::MicroAPI::DataCopy(outYLocalAddrUpdate, outYReg, maskRegUpdate);
            }
        }
        inQueueWeight_.EnQue(weightLocal_);
        outQueueY_.EnQue(outYLocal_);
    }

    __aicore__ inline void ComputeMax(int64_t number, uint16_t indicesNumber)
    {
        LocalTensor<T> weightLocal_ = inQueueWeight_.DeQue<T>();
        LocalTensor<T> outYLocal_ = outQueueY_.DeQue<T>();
        LocalTensor<U> maxIndicesLocal_ = outQueueMaxIndices_.DeQue<U>();
        LocalTensor<U> maxIndicesCalcLocal_ = this->maxIndicesCalcBuf_.template Get<U>();
        __local_mem__ T* weightLocalAddr = (__ubuf__ T*)weightLocal_.GetPhyAddr();
        __local_mem__ T* outYLocalAddr = (__ubuf__ T*)outYLocal_.GetPhyAddr();
        __local_mem__ U* maxIndicesLocalAddr = (__ubuf__ U*)maxIndicesLocal_.GetPhyAddr();
        __local_mem__ U* maxIndicesCalcLocalAddr = (__ubuf__ U*)maxIndicesCalcLocal_.GetPhyAddr();
        uint16_t loopCnt = (uint16_t)((number + vfOutYNum_) / vfOutYNum_);
        uint32_t counter = number;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T> weightReg;
            AscendC::MicroAPI::RegTensor<T> outYReg;
            AscendC::MicroAPI::RegTensor<U> maxIndicesCalcReg;
            AscendC::MicroAPI::RegTensor<U> maxIndicesReg;
            AscendC::MicroAPI::MaskReg cmpMask;
            AscendC::MicroAPI::MaskReg maskRegUpdate;
            for (uint16_t i = 0; i < loopCnt; ++i) {
                auto outYLocalAddrUpdate = outYLocalAddr + i * vfOutYNum_;
                maskRegUpdate = AscendC::MicroAPI::UpdateMask<T>(counter);
                AscendC::MicroAPI::DataCopy(outYReg, outYLocalAddrUpdate);
                auto maxIndicesLocalAddrUpdate = maxIndicesLocalAddr + i * vfOutYNum_;
                AscendC::MicroAPI::DataCopy(maxIndicesReg, maxIndicesLocalAddrUpdate);
                for (uint16_t j = 0; j < indicesNumber; ++j) {
                    auto weightLocalAddrUpdate = weightLocalAddr + i * vfOutYNum_ + j * weightDimFactor_;
                    AscendC::MicroAPI::DataCopy(weightReg, weightLocalAddrUpdate);
                    AscendC::MicroAPI::Duplicate(maxIndicesCalcReg, maxIndicesCalcLocalAddr[j], maskRegUpdate);
                    AscendC::MicroAPI::Compare<T, CMPMODE::GE>(cmpMask, outYReg, weightReg, maskRegUpdate);
                    AscendC::MicroAPI::Select(maxIndicesReg, maxIndicesReg, maxIndicesCalcReg, cmpMask);
                    AscendC::MicroAPI::Max<T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                        outYReg, weightReg, outYReg, maskRegUpdate);
                }
                AscendC::MicroAPI::DataCopy(outYLocalAddrUpdate, outYReg, maskRegUpdate);
                AscendC::MicroAPI::DataCopy(maxIndicesLocalAddrUpdate, maxIndicesReg, maskRegUpdate);
            }
        }
        inQueueWeight_.EnQue(weightLocal_);
        outQueueY_.EnQue(outYLocal_);
        outQueueMaxIndices_.EnQue(maxIndicesLocal_);
    }

    __aicore__ inline void ComputeWeightAdd(int64_t weightNumber, int64_t updateIndiceOffsen)
    {
        LocalTensor<T> weightLocal_ = inQueueWeight_.DeQue<T>();
        LocalTensor<T> perSampleWeightsLocal_ = inQueueperSampleWeights_.DeQue<T>();
        LocalTensor<T> outYLocal_ = outQueueY_.DeQue<T>();
        int32_t eventIDMTE2ToS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
        T perSampleWeights = perSampleWeightsLocal_(updateIndiceOffsen);

        AscendC::Muls(weightLocal_, weightLocal_, perSampleWeights, weightNumber);
        AscendC::Add(outYLocal_, weightLocal_, outYLocal_, weightNumber);
        inQueueWeight_.EnQue(weightLocal_);
        inQueueperSampleWeights_.EnQue(perSampleWeightsLocal_);
        outQueueY_.EnQue(outYLocal_);
    }

    __aicore__ inline void ComputeWeightMax(int64_t weightNumber, int64_t weightIdx)
    {
        LocalTensor<T> outYLocal_ = outQueueY_.DeQue<T>();
        LocalTensor<T> weightLocal_ = inQueueWeight_.DeQue<T>();
        LocalTensor<U> maxIndicesLocal_ = outQueueMaxIndices_.DeQue<U>();

        LocalTensor<uint8_t> compareMaskBufLocal_ = compareMaskBuf_.Get<uint8_t>();
        LocalTensor<U> maxIndicesCalcLocal_  = maxIndicesCalcBuf_.Get<U>();
        AscendC::Duplicate(maxIndicesCalcLocal_, static_cast<U>(weightIdx), static_cast<int32_t>(weightNumber));
        AscendC::Compare(compareMaskBufLocal_, weightLocal_, outYLocal_, CMPMODE::GE, weightNumber);
        AscendC::Select(maxIndicesLocal_,
            compareMaskBufLocal_,
            maxIndicesCalcLocal_,
            maxIndicesLocal_,
            SELMODE::VSEL_TENSOR_TENSOR_MODE,
            weightNumber);
        AscendC::Max(outYLocal_, weightLocal_, outYLocal_, weightNumber);
        outQueueY_.EnQue(outYLocal_);
        inQueueWeight_.EnQue(weightLocal_);
        outQueueMaxIndices_.EnQue(maxIndicesLocal_);
    }

    __aicore__ inline void ComputeWeightMean(int64_t weightNumber)
    {
        LocalTensor<T> weightLocal_ = inQueueWeight_.DeQue<T>();
        LocalTensor<T> outYLocal_ = outQueueY_.DeQue<T>();

        AscendC::Add(outYLocal_, weightLocal_, outYLocal_, weightNumber);
        inQueueWeight_.EnQue(weightLocal_);
        outQueueY_.EnQue(outYLocal_);
    }

    __aicore__ inline void CopyYToGm(int64_t weightOffset, int64_t weightNumber)
    {
        LocalTensor<T> outYLocal_ = outQueueY_.DeQue<T>();
        DataCopyExtParams copyParam{1, static_cast<uint32_t>(weightNumber * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[weightOffset], outYLocal_, copyParam);
        outQueueY_.EnQue(outYLocal_);
    }

    __aicore__ inline void CopyMaxIndicesToGm(int64_t weightOffset, int64_t weightNumber)
    {
        LocalTensor<U> maxIndicesLocal_ = outQueueMaxIndices_.DeQue<U>();
        DataCopyExtParams copyParam{1, static_cast<uint32_t>(weightNumber * sizeof(U)), 0, 0, 0};
        DataCopyPad(maxIndicesGm_[weightOffset], maxIndicesLocal_, copyParam);
        outQueueMaxIndices_.EnQue(maxIndicesLocal_);
    }
};

#endif // EMBEDDING_BAG_H_REGBASE_COMMON_H
