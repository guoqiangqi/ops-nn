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
 * \file linear_index_v2.h
 * \brief
 */
#ifndef LINEAR_INDEX_V2_H
#define LINEAR_INDEX_V2_H
#include <limits>
#include "kernel_operator.h"
#define IS_CAST_INT (isSame<T, int64_t>::value)
using namespace AscendC;

template <typename Tp, Tp v>
struct integralConstant {
    static constexpr Tp value = v;
};
using true_type = integralConstant<bool, true>;
using false_type = integralConstant<bool, false>;
template <typename, typename>
struct isSame : public false_type {};
template <typename Tp>
struct isSame<Tp, Tp> : public true_type {};

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t BLOCK_SIZE = 32;

template <typename T>
class LinearIndexKernelV2 {
public:
    __aicore__ inline LinearIndexKernelV2() = delete;
    __aicore__ inline LinearIndexKernelV2(GM_ADDR indexList, GM_ADDR stride, GM_ADDR valueSize, GM_ADDR output,
                                          GM_ADDR workSpace, const LinearIndexV2TilingData& tiling, TPipe& pipe)
    {
        InitParams(tiling, indexList);
        SetGmAddr(stride, valueSize, output, tiling);
        InitBuffers(pipe);
    }

    __aicore__ inline void Process()
    {
        for (int i = 0; i < tensorId_; i++) {
            indexGm_.SetGlobalBuffer(GetTensorAddr(indexList_, i) + idxAddrOffset_);
            for (int j = 0; j < formerTime_; j++) {
                CopyIn(i, j, true);
                Compute(true);
                CopyOut(j, true);
            }
            for (int j = 0; j < tailTime_; j++) {
                CopyIn(i, j, false);
                Compute(false);
                CopyOut(j, false);
            }
        }
    }

private:
    static constexpr int32_t INT32_SIGN_BIT = std::numeric_limits<int32_t>::digits;
    static constexpr int32_t FP32_FRACTION_BITS = std::numeric_limits<float>::digits - 1;
    static constexpr int32_t FP32_HALF_INTEGER_LIMIT = int32_t{1} << FP32_FRACTION_BITS;
    static constexpr float INDEX_CENTER_OFFSET = 0.5f;
    static constexpr float INT32_MAGNITUDE_LIMIT = -static_cast<float>(std::numeric_limits<int32_t>::min());

    __aicore__ inline void InitParams(const LinearIndexV2TilingData& tiling, GM_ADDR indexList)
    {
        indexList_ = indexList;
        blockIdx_ = GetBlockIdx();
        formerCoreNum_ = tiling.params.formerCoreNum;
        tensorId_ = tiling.params.tensorId;
        if (blockIdx_ < formerCoreNum_) {
            dataNum_ = tiling.params.formerCoreDataNum;
            formerDataNum_ = tiling.params.formerCoreFormerDataNum;
            tailDataNum_ = tiling.params.formerCoreTailDataNum;
            formerTime_ = tiling.params.formerCoreFormerTime;
            tailTime_ = tiling.params.formerCoreTailTime;
            idxAddrOffset_ = tiling.params.formerCoreDataNum * blockIdx_;
        } else {
            dataNum_ = tiling.params.tailCoreDataNum;
            formerDataNum_ = tiling.params.tailCoreFormerDataNum;
            tailDataNum_ = tiling.params.tailCoreTailDataNum;
            formerTime_ = tiling.params.tailCoreFormerTime;
            tailTime_ = tiling.params.tailCoreTailTime;
            idxAddrOffset_ = tiling.params.formerCoreDataNum * formerCoreNum_ +
                             tiling.params.tailCoreDataNum * (blockIdx_ - formerCoreNum_);
        }
    }

    __aicore__ inline void InitBuffers(TPipe& pipe)
    {
        uint32_t strideAlign = BLOCK_SIZE / sizeof(int);
        uint32_t idxInBlock = BLOCK_SIZE / sizeof(T);
        uint32_t idxAlignNum = ((formerDataNum_ + idxInBlock - 1) / idxInBlock) * idxInBlock;
        pipe.InitBuffer(strideQue_, BUFFER_NUM, strideAlign * sizeof(int));
        pipe.InitBuffer(valueSizeQue_, BUFFER_NUM, strideAlign * sizeof(int));
        pipe.InitBuffer(indexInQue_, BUFFER_NUM, idxAlignNum * sizeof(T));
        pipe.InitBuffer(indexOutQue_, BUFFER_NUM, idxAlignNum * sizeof(int));
        pipe.InitBuffer(remainQue_, BUFFER_NUM, idxAlignNum * sizeof(float));
    }

    __aicore__ inline void SetGmAddr(GM_ADDR stride, GM_ADDR valueSize, GM_ADDR output,
                                     const LinearIndexV2TilingData& tiling)
    {
        valueSizeGm_.SetGlobalBuffer((__gm__ int*)valueSize);
        strideGm_.SetGlobalBuffer((__gm__ int*)stride);
        outputGm_.SetGlobalBuffer((__gm__ int*)output + idxAddrOffset_, dataNum_);
        InitGlobalMemory(outputGm_, dataNum_, 0);
        SyncAll();
    }

    __aicore__ inline void CopyIn(const int64_t progress, const int curTimes, const bool formerFlag)
    {
        LocalTensor<T> indexLocal = indexInQue_.AllocTensor<T>();
        LocalTensor<int> strideLocal = strideQue_.AllocTensor<int>();
        LocalTensor<int> valueSizeLocal = valueSizeQue_.AllocTensor<int>();
        uint32_t copyNum = formerFlag ? formerDataNum_ : tailDataNum_;
        int64_t addrOffset = formerFlag ? formerDataNum_ * curTimes :
                                          formerDataNum_ * formerTime_ + tailDataNum_ * curTimes;
        DataCopyExtParams idxCopyParams{1, static_cast<uint32_t>(copyNum * sizeof(T)), 0, 0, 0};
        DataCopyExtParams strideCopyParams{1, static_cast<uint32_t>(sizeof(int)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padParams{true, 0, 0, 0};
        if constexpr (IS_CAST_INT) {
            DataCopyPadExtParams<uint32_t> uPadParams{true, 0, 0, 0};
            DataCopyPadGm2UBImpl((__ubuf__ uint32_t*)indexLocal.GetPhyAddr(),
                                 (__gm__ uint32_t*)indexGm_[addrOffset].GetPhyAddr(), idxCopyParams, uPadParams);
        } else {
            DataCopyPadExtParams<T> uPadParams{true, 0, 0, 0};
            DataCopyPad(indexLocal, indexGm_[addrOffset], idxCopyParams, uPadParams);
        }
        DataCopyPad(valueSizeLocal, valueSizeGm_[progress], strideCopyParams, padParams);
        DataCopyPad(strideLocal, strideGm_[progress], strideCopyParams, padParams);
        valueSizeQue_.EnQue<int>(valueSizeLocal);
        indexInQue_.EnQue<T>(indexLocal);
        strideQue_.EnQue<int>(strideLocal);
    }

    __aicore__ inline void CastIndex(const LocalTensor<int>& output, const LocalTensor<T>& input, uint32_t count)
    {
        if constexpr (IS_CAST_INT) {
            Cast<int, T>(output, input, RoundMode::CAST_NONE, count);
        } else {
            Adds(output, input, 0, count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void NormalizeIndex(const LocalTensor<int>& output, const LocalTensor<T>& input,
                                          const LocalTensor<int>& scratch, int32_t size, uint32_t count)
    {
        CastIndex(output, input, count);
        ShiftRight(scratch, output, INT32_SIGN_BIT, count);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, size, count);
        PipeBarrier<PIPE_V>();
        Sub(output, output, scratch, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanNormalizeIndex(const LocalTensor<T>& input, const LocalTensor<int>& output,
                                             const LocalTensor<int>& scratch, int32_t size, uint32_t count)
    {
        if (size < 0) {
            return false;
        }
        auto floatScratch = scratch.ReinterpretCast<float>();
        auto reduceWork = output.ReinterpretCast<float>();
        if constexpr (IS_CAST_INT) {
            Cast<float, T>(floatScratch, input, RoundMode::CAST_RINT, count);
        } else {
            Cast<float, T>(floatScratch, input, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
        if (size <= FP32_HALF_INTEGER_LIMIT) {
            Adds(floatScratch, floatScratch, INDEX_CENTER_OFFSET, count);
            PipeBarrier<PIPE_V>();
        }
        Abs(floatScratch, floatScratch, count);
        PipeBarrier<PIPE_V>();
        ReduceMax(floatScratch, floatScratch, reduceWork, count, false);
        const auto eventVToS = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventVToS);
        WaitFlag<HardEvent::V_S>(eventVToS);
        const float maxAbs = floatScratch.GetValue(0);
        bool canNormalize = size <= FP32_HALF_INTEGER_LIMIT ? maxAbs < static_cast<float>(size) :
                                                              maxAbs <= static_cast<float>(size);
        if constexpr (IS_CAST_INT) {
            canNormalize = canNormalize && maxAbs < INT32_MAGNITUDE_LIMIT;
        }
        const auto eventSToV = GetTPipePtr()->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(eventSToV);
        WaitFlag<HardEvent::S_V>(eventSToV);
        return canNormalize;
    }

    __aicore__ inline void CorrectBoundary(const LocalTensor<int>& output, const LocalTensor<int>& scratch,
                                           int32_t size, uint32_t count)
    {
        ShiftRight(scratch, output, INT32_SIGN_BIT, count);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, size, count);
        PipeBarrier<PIPE_V>();
        Sub(output, output, scratch, count);
        PipeBarrier<PIPE_V>();
        Adds(scratch, output, -size, count);
        PipeBarrier<PIPE_V>();
        ShiftRight(scratch, scratch, INT32_SIGN_BIT, count);
        PipeBarrier<PIPE_V>();
        Adds(scratch, scratch, 1, count);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, size, count);
        PipeBarrier<PIPE_V>();
        Sub(output, output, scratch, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeRemainder(const LocalTensor<int>& output, const LocalTensor<T>& input, int32_t size,
                                            uint32_t count)
    {
        const auto eventMte2ToS = GetTPipePtr()->FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(eventMte2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventMte2ToS);
        const auto eventVToS = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventVToS);
        WaitFlag<HardEvent::V_S>(eventVToS);
        for (uint32_t i = 0; i < count; ++i) {
            int64_t remainder = static_cast<int64_t>(input.GetValue(i)) % static_cast<int64_t>(size);
            if (remainder != 0 && ((remainder < 0) != (size < 0))) {
                remainder += size;
            }
            output.SetValue(i, static_cast<int32_t>(remainder));
        }
        const auto eventSToV = GetTPipePtr()->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(eventSToV);
        WaitFlag<HardEvent::S_V>(eventSToV);
    }

    __aicore__ inline void Compute(const bool formerFlag)
    {
        LocalTensor<int> indexOutLocal = indexOutQue_.AllocTensor<int>();
        LocalTensor<T> indexLocal = indexInQue_.DeQue<T>();
        LocalTensor<int> strideLocal = strideQue_.DeQue<int>();
        LocalTensor<int> valueSizeLocal = valueSizeQue_.DeQue<int>();
        uint32_t dataNum = formerFlag ? formerDataNum_ : tailDataNum_;
        int32_t stride = strideLocal.GetValue(0);
        int32_t size = valueSizeLocal.GetValue(0);
        LocalTensor<int> remainLocal = remainQue_.AllocTensor<int>();
        if (size == 0) {
            CastIndex(indexOutLocal, indexLocal, dataNum);
        } else if (size == 1 || size == -1) {
            Duplicate(indexOutLocal, 0, dataNum);
            PipeBarrier<PIPE_V>();
        } else if (dataNum == 1) {
            ComputeRemainder(indexOutLocal, indexLocal, size, dataNum);
        } else if (CanNormalizeIndex(indexLocal, indexOutLocal, remainLocal, size, dataNum)) {
            NormalizeIndex(indexOutLocal, indexLocal, remainLocal, size, dataNum);
            if (size > FP32_HALF_INTEGER_LIMIT) {
                CorrectBoundary(indexOutLocal, remainLocal, size, dataNum);
            }
        } else {
            ComputeRemainder(indexOutLocal, indexLocal, size, dataNum);
        }
        Muls(indexOutLocal, indexOutLocal, stride, dataNum);
        remainQue_.FreeTensor<int>(remainLocal);
        indexInQue_.FreeTensor<T>(indexLocal);
        strideQue_.FreeTensor<int>(strideLocal);
        valueSizeQue_.FreeTensor<int>(valueSizeLocal);
        indexOutQue_.EnQue<int>(indexOutLocal);
    }

    __aicore__ inline void CopyOut(const int curTimes, const bool formerFlag)
    {
        LocalTensor<int> indexOutLocal = indexOutQue_.DeQue<int>();
        uint32_t copyNum = formerFlag ? formerDataNum_ : tailDataNum_;
        int64_t addrOffset = formerFlag ? formerDataNum_ * curTimes :
                                          formerDataNum_ * formerTime_ + tailDataNum_ * curTimes;
        DataCopyExtParams idxCopyParams{1, static_cast<uint32_t>(copyNum * sizeof(int)), 0, 0, 0};
        SetAtomicAdd<int32_t>();
        DataCopyPad(outputGm_[addrOffset], indexOutLocal, idxCopyParams);
        SetAtomicNone();
        indexOutQue_.FreeTensor<int>(indexOutLocal);
    }

    __aicore__ inline __gm__ T* GetTensorAddr(GM_ADDR indexListPtr, const int offset)
    {
        // 获取tensorList中tensor的首地址
        __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(indexListPtr);
        uint64_t tensorPtrOffset = *dataAddr;
        __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset / sizeof(uint64_t));
        return reinterpret_cast<__gm__ T*>(*(tensorPtr + offset));
    }

private:
    GM_ADDR indexList_;
    GlobalTensor<T> indexGm_;
    GlobalTensor<int> valueSizeGm_;
    GlobalTensor<int> strideGm_;
    GlobalTensor<int> outputGm_;

    TQue<TPosition::VECIN, BUFFER_NUM> valueSizeQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> strideQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> remainQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> indexInQue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> indexOutQue_;

    uint64_t idxAddrOffset_;
    uint64_t blockIdx_;
    uint64_t tensorId_;
    uint64_t dataNum_;
    uint64_t formerCoreNum_;
    uint64_t formerDataNum_;
    uint64_t tailDataNum_;
    uint64_t formerTime_;
    uint64_t tailTime_;
};

#endif // LINEAR_INDEX_V2_H
