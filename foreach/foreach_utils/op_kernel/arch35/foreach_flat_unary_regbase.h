/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file foreach_flat_unary_regbase.h
 * \brief Common RegBase transport for same-position unary foreach operators.
 */

#ifndef FOREACH_FLAT_UNARY_REGBASE_H
#define FOREACH_FLAT_UNARY_REGBASE_H

#include "foreach_regbase_common.h"
#include "foreach_flat_tiling_data.h"

namespace ForeachFlatRegbase {
using namespace AscendC;

/**
 * Dtype-independent tensor-list dispatcher. It converts the flat core range in
 * ForeachSoloTilingDataRegbase into per-tensor segments and delegates storage
 * and compute work to a typed mover.
 */
template <typename Tiling>
class TensorListUnaryDispatcher {
public:
    __aicore__ inline void Init(const Tiling* tilingData)
    {
        const uint32_t blockIdx = GetBlockIdx();
        tensorDataCountList_ = const_cast<int64_t*>(tilingData->tensorDataCountList);
        tensorStart_ = tilingData->tensorStartList[blockIdx];
        tensorEnd_ = tilingData->tensorEndList[blockIdx];
        tensorStartOffset_ = tilingData->tensorStartOffsetList[blockIdx];
        tensorEndOffset_ = tilingData->tensorEndOffsetList[blockIdx];
    }

    template <typename TypedMover>
    __aicore__ inline void Process(GM_ADDR inputs, GM_ADDR outputs, TypedMover& mover)
    {
        // Reject out-of-range tensor ranges so corrupt/stale tiling cannot wrap the uint16 loop.
        if (tensorStart_ > tensorEnd_ || tensorEnd_ >= FOREACH_FLAT_MAX_TENSOR_COUNT) {
            return;
        }
        ListTensorDesc inputDesc(reinterpret_cast<__gm__ void*>(inputs));
        ListTensorDesc outputDesc(reinterpret_cast<__gm__ void*>(outputs));
        for (uint16_t tensorIdx = tensorStart_;; ++tensorIdx) {
            int64_t cursorStart = tensorIdx == tensorStart_ ? tensorStartOffset_ : 0;
            int64_t cursorEnd = tensorIdx == tensorEnd_ ? tensorEndOffset_ : tensorDataCountList_[tensorIdx] - 1;
            int64_t dataCount = cursorEnd - cursorStart + 1;
            // Empty tensors are valid. Do not resolve their data pointers or issue a zero/negative DMA.
            if (dataCount > 0) {
                mover.ProcessTensor(inputDesc, outputDesc, tensorIdx, cursorStart, dataCount);
            }
            if (tensorIdx == tensorEnd_) {
                break;
            }
        }
    }

private:
    int64_t* tensorDataCountList_ = nullptr;
    uint16_t tensorStart_ = 0;
    uint16_t tensorEnd_ = 0;
    int64_t tensorStartOffset_ = 0;
    int64_t tensorEndOffset_ = -1;
};

/**
 * Typed storage mover. This is the only layer that owns TQue resources and it
 * allocates exactly one double-buffered queue per input/output flow. ComputePolicy
 * receives LocalTensor handles only and therefore cannot add TBuf/UB allocations.
 */
template <typename InT, typename OutT, typename ComputePolicy>
class TypedUnaryMover {
public:
    __aicore__ inline void Init(uint32_t tileElements, TPipe* pipe)
    {
        tileElements_ = tileElements;
        pipe->InitBuffer(inputQueue_, BUFFER_NUM, tileElements_ * sizeof(InT));
        pipe->InitBuffer(outputQueue_, BUFFER_NUM, tileElements_ * sizeof(OutT));
        if constexpr (ComputePolicy::kExtraFloatBuffers >= 1U) {
            pipe->InitBuffer(extraSrcBuf_, tileElements_ * sizeof(float));
        }
        if constexpr (ComputePolicy::kExtraFloatBuffers >= 2U) {
            pipe->InitBuffer(extraDstBuf_, tileElements_ * sizeof(float));
        }
    }

    __aicore__ inline void ProcessTensor(ListTensorDesc& inputDesc, ListTensorDesc& outputDesc, uint16_t tensorIdx,
                                         int64_t cursorStart, int64_t dataCount)
    {
        // A zero tile size or a non-positive count would never advance tileOffset.
        if (tileElements_ == 0U || dataCount <= 0) {
            return;
        }
        inputGlobal_.SetGlobalBuffer(inputDesc.GetDataPtr<__gm__ InT>(tensorIdx) + cursorStart);
        outputGlobal_.SetGlobalBuffer(outputDesc.GetDataPtr<__gm__ OutT>(tensorIdx) + cursorStart);
        int64_t tileOffset = 0;
        while (tileOffset < dataCount) {
            uint32_t currentCount = static_cast<uint32_t>(
                dataCount - tileOffset < tileElements_ ? dataCount - tileOffset : tileElements_);
            CopyIn(tileOffset, currentCount);
            Compute(currentCount);
            CopyOut(tileOffset, currentCount);
            tileOffset += currentCount;
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t tileOffset, uint32_t dataCount)
    {
        LocalTensor<InT> inputLocal = inputQueue_.template AllocTensor<InT>();
        DataCopyPadExtParams<InT> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = 0;
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = dataCount * sizeof(InT);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(inputLocal, inputGlobal_[tileOffset], copyParams, padParams);
        inputQueue_.EnQue(inputLocal);
    }

    __aicore__ inline void Compute(uint32_t dataCount)
    {
        LocalTensor<InT> inputLocal = inputQueue_.template DeQue<InT>();
        LocalTensor<OutT> outputLocal = outputQueue_.template AllocTensor<OutT>();
        if constexpr (ComputePolicy::kExtraFloatBuffers >= 2U) {
            ComputePolicy::Run(inputLocal, outputLocal, extraSrcBuf_.template Get<float>(),
                               extraDstBuf_.template Get<float>(), dataCount);
        } else if constexpr (ComputePolicy::kExtraFloatBuffers == 1U) {
            ComputePolicy::Run(inputLocal, outputLocal, extraSrcBuf_.template Get<float>(), dataCount);
        } else {
            ComputePolicy::Run(inputLocal, outputLocal, dataCount);
        }
        inputQueue_.FreeTensor(inputLocal);
        outputQueue_.EnQue(outputLocal);
    }

    __aicore__ inline void CopyOut(int64_t tileOffset, uint32_t dataCount)
    {
        LocalTensor<OutT> outputLocal = outputQueue_.template DeQue<OutT>();
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = dataCount * sizeof(OutT);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(outputGlobal_[tileOffset], outputLocal, copyParams);
        outputQueue_.FreeTensor(outputLocal);
    }

    static constexpr int32_t BUFFER_NUM = 2;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;
    GlobalTensor<InT> inputGlobal_;
    GlobalTensor<OutT> outputGlobal_;
    TBuf<QuePosition::VECCALC> extraSrcBuf_;
    TBuf<QuePosition::VECCALC> extraDstBuf_;
    uint32_t tileElements_ = 0;
};

/**
 * Reusable Flow<1> kernel facade. The Host template may be shared by Flow<M>;
 * this facade deliberately specializes only the unary transport implemented here.
 */
template <typename InT, typename OutT, typename Tiling, typename ComputePolicy>
class FlatUnaryKernel {
public:
    __aicore__ inline void Init(const Tiling* tilingData, TPipe* pipe)
    {
        dispatcher_.Init(tilingData);
        mover_.Init(tilingData->tileElems, pipe);
    }

    __aicore__ inline void Process(GM_ADDR inputs, GM_ADDR outputs) { dispatcher_.Process(inputs, outputs, mover_); }

private:
    TensorListUnaryDispatcher<Tiling> dispatcher_;
    TypedUnaryMover<InT, OutT, ComputePolicy> mover_;
};
} // namespace ForeachFlatRegbase

#endif // FOREACH_FLAT_UNARY_REGBASE_H
