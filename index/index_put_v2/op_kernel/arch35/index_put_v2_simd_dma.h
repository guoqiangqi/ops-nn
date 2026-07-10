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
 * \file index_put_v2_simd_dma.h
 * \brief IndexPutV2 SIMD DMA kernel, inherits IndexPutV2Simd and adapts
 *        GetIndices with GatherDataCopy and CopyOut loop with ScatterDataCopy.
 */

#ifndef INDEX_PUT_V2_SIMD_DMA
#define INDEX_PUT_V2_SIMD_DMA

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "index_put_v2_tiling_data.h"
#include "index_put_v2_simd.h"

#ifndef SCATTER_GATHER_DATA_COPY_API
#define SCATTER_GATHER_DATA_COPY_API

struct ScatterParams {
    uint16_t offsetNum;
    uint32_t burstLen;
    uint32_t srcStride;
};

struct GatherParams {
    uint16_t offsetNum;
    uint32_t burstLen;
    uint32_t dstStride;
};

enum class GatherPadSelect {
    NONE = 0,
    CONSTANT = 1,
};

template <typename T>
struct GatherPadParams {
    GatherPadSelect padSelect;
    T paddingValue;
};

template <typename T, typename U>
__aicore__ inline void ScatterDataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                       const LocalTensor<U>& offset, ScatterParams& scatterParams);

template <typename T, typename U>
__aicore__ inline void GatherDataCopy(LocalTensor<T> dst, GlobalTensor<T> src, LocalTensor<U>& offset,
                                      GatherParams& gatherParams, GatherPadParams<T>& gatherPadParam);

#endif // SCATTER_GATHER_DATA_COPY_API

namespace IndexPutV2 {
using namespace AscendC;

constexpr uint64_t ubBlockSizeDma = 32;

template <typename TX, typename TIDX, bool IsAtomicAdd>
class IndexPutV2SimdDma : public IndexPutV2Simd<TX, TIDX, IsAtomicAdd> {
public:
    __aicore__ inline IndexPutV2SimdDma(){};
    __aicore__ inline void Init(GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, IndexPutV2SimdTilingData tilingData_);
    __aicore__ inline void Process();
    __aicore__ inline void GetIndices(int64_t curRows);

private:
    TBuf<QuePosition::VECCALC> scatterOffsetBuf_;
    TBuf<QuePosition::VECCALC> gatherOffsetBuf_;
};

template <typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2SimdDma<TX, TIDX, IsAtomicAdd>::Init(
    GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
    IndexPutV2SimdTilingData tilingData)
{
    IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::Init(inputX, value, indexedSizes, indexedStrides, indices, tilingData);

    if (this->blockIdx_ >= this->needCoreNum_) {
        return;
    }

    uint64_t scatterOffsetBufSize = Ops::Base::CeilAlign(this->rowsFactor_ * sizeof(int64_t), ubBlockSizeDma);
    uint64_t gatherOffsetBufSize = Ops::Base::CeilAlign(MAX_DIM_NUM * sizeof(int64_t), ubBlockSizeDma);
    this->pipe_.InitBuffer(scatterOffsetBuf_, scatterOffsetBufSize);
    this->pipe_.InitBuffer(gatherOffsetBuf_, gatherOffsetBufSize);
}

template <typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2SimdDma<TX, TIDX, IsAtomicAdd>::GetIndices(int64_t curRows)
{
    LocalTensor<TIDX> indicesLocal = this->indicesQue_.AllocTensor<TIDX>();
    LocalTensor<int64_t> gatherOffset = gatherOffsetBuf_.Get<int64_t>();

    __gm__ TIDX* basePtr = this->indicesList_.GetDataPtr<TIDX>(0);

    for (uint32_t i = 0; i < this->tilingData_.indexedDimNum; i++) {
        __gm__ TIDX* curPtr = this->indicesList_.GetDataPtr<TIDX>(i);
        int64_t byteOffset = (curPtr - basePtr + static_cast<int64_t>(this->indicesOffsetBase_)) * sizeof(TIDX);
        gatherOffset.SetValue(i, byteOffset);
    }

    event_t eventIDSToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
    SetFlag<HardEvent::S_MTE2>(eventIDSToMte2);
    WaitFlag<HardEvent::S_MTE2>(eventIDSToMte2);

    GlobalTensor<TIDX> indicesGm;
    indicesGm.SetGlobalBuffer(basePtr);

    GatherParams gatherParams;
    gatherParams.offsetNum = static_cast<uint16_t>(this->tilingData_.indexedDimNum);
    gatherParams.burstLen = static_cast<uint32_t>(curRows * sizeof(TIDX));
    gatherParams.dstStride = static_cast<uint32_t>(
        Ops::Base::CeilAlign(this->rowsFactor_ * sizeof(TIDX), ubBlockSizeDma));

    GatherPadParams<TIDX> gatherPadParams;
    gatherPadParams.padSelect = GatherPadSelect::NONE;
    gatherPadParams.paddingValue = static_cast<TIDX>(0);

    GatherDataCopy(indicesLocal, indicesGm, gatherOffset, gatherParams, gatherPadParams);

    this->indicesQue_.EnQue(indicesLocal);
    this->indicesOffsetBase_ += curRows;
}

template <typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2SimdDma<TX, TIDX, IsAtomicAdd>::Process()
{
    if (this->blockIdx_ >= this->tilingData_.coreNum) {
        return;
    }

    for (uint16_t rowId = 0; rowId < this->rowsUbLoop; rowId++) {
        int64_t curRows = (rowId == this->rowsUbLoop - 1) ?
            (this->actualRowsNum_ - rowId * this->rowsFactor_) :
            static_cast<int64_t>(this->rowsFactor_);

        GetIndices(curRows);
        this->HandleIndices(curRows);

        LocalTensor<TIDX> tmpLocal = this->linearIndexBuf_.Get<TIDX>();
        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);

        bool hasInvalid = false;
        for (int64_t i = 0; i < curRows; i++) {
            int64_t linearIdx = static_cast<int64_t>(tmpLocal.GetValue(i));
            if (linearIdx == this->invalidIndex) {
                hasInvalid = true;
                break;
            }
        }

        for (uint16_t colId = 0; colId < this->colsUbLoop; colId++) {
            int64_t curCols = (colId == this->colsUbLoop - 1) ?
                (this->actualColsNum_ - colId * this->colsFactor_) :
                static_cast<int64_t>(this->colsFactor_);

            int64_t valueGmOffset = this->blockOffset_ +
                rowId * this->rowsFactor_ * this->tilingData_.nonIndexedLength +
                colId * this->colsFactor_;

            this->CopyInValue(curRows, curCols, valueGmOffset);
            PipeBarrier<PIPE_MTE2>();
            LocalTensor<TX> valueLocal = this->valueQue_.DeQue<TX>();

            int64_t colOffset = this->colGmOffset_ + colId * this->colsFactor_;
            uint32_t srcStride = static_cast<uint32_t>(
                Ops::Base::CeilAlign(curCols * sizeof(TX), ubBlockSizeDma));

            if (!hasInvalid) {
                LocalTensor<int64_t> scatterOffset = scatterOffsetBuf_.Get<int64_t>();
                for (int64_t i = 0; i < curRows; i++) {
                    int64_t linearIdx = static_cast<int64_t>(tmpLocal.GetValue(i));
                    int64_t byteOffset = (linearIdx + colOffset) * sizeof(TX);
                    scatterOffset.SetValue(i, byteOffset);
                }

                event_t eventIDSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
                SetFlag<HardEvent::S_MTE3>(eventIDSToMte3);
                WaitFlag<HardEvent::S_MTE3>(eventIDSToMte3);

                ScatterParams scatterParams;
                scatterParams.offsetNum = static_cast<uint16_t>(curRows);
                scatterParams.burstLen = static_cast<uint32_t>(curCols * sizeof(TX));
                scatterParams.srcStride = srcStride;

                if constexpr (IsAtomicAdd) {
                    SetAtomicAdd<TX>();
                    ScatterDataCopy(this->inputGM_, valueLocal, scatterOffset, scatterParams);
                    SetAtomicNone();
                } else {
                    ScatterDataCopy(this->inputGM_, valueLocal, scatterOffset, scatterParams);
                }
            } else {
                for (int64_t i = 0; i < curRows; i++) {
                    int64_t linearIdx = static_cast<int64_t>(tmpLocal.GetValue(i));
                    if (linearIdx == this->invalidIndex) {
                        continue;
                    }
                    int64_t inputGmTarget = linearIdx + colOffset;
                    int64_t ubRowOffset = i * srcStride / sizeof(TX);
                    if constexpr (IsAtomicAdd) {
                        SetAtomicAdd<TX>();
                        this->CopyOut(valueLocal, ubRowOffset, inputGmTarget, curCols);
                        SetAtomicNone();
                    } else {
                        this->CopyOut(valueLocal, ubRowOffset, inputGmTarget, curCols);
                    }
                }
            }

            this->valueQue_.FreeTensor(valueLocal);
        }
    }
}

} // namespace IndexPutV2

#endif // INDEX_PUT_V2_SIMD_DMA
