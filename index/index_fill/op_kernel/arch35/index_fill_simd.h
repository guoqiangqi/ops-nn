/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_fill_simd.h
 * \brief simd kernel of index_fill
 */

#ifndef INDEX_FILL_SIMD_IMPL_H
#define INDEX_FILL_SIMD_IMPL_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "index_fill_struct.h"

namespace IndexFillNS {
using namespace AscendC;

constexpr int32_t DOUBLE_BUFFER = 2;


template<DTYPE_X, DTYPE_INDICES>
class IndexFillSimdImpl {
public:
    __aicore__ inline IndexFillSimdImpl(const IndexFillSimdTilingData& tilingData, TPipe& pipe) :
        tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    static __simt_vf__ __aicore__ inline void IndexFillSimtMaskFill(__gm__ DTYPE_INDICES* indices, __gm__ int8_t* mask);
    __aicore__ inline void ProcessCopy();
    __aicore__ inline int8_t GetMask(uint64_t startIdx, uint64_t endIdx);

private:
    AscendC::GlobalTensor<DTYPE_X> xGm_;
    AscendC::GlobalTensor<DTYPE_INDICES> indicesGm_;
    AscendC::GlobalTensor<V> varGm_; 
    AscendC::GlobalTensor<DTYPE_X> yGm_;
    AscendC::GlobalTensor<int8_t> maskGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> valueQueue_;
    TBuf<QuePosition::VECIN> indicesBuf_;
    TPipe& pipe_;
    const IndexFillSimdTilingData& tilingData_;
    uint64_t blockIdx_;
    uint64_t indicesOffsetBase_;
    uint64_t curIndexSize_;
};

inline static int64_t Div(uint64_t value, uint64_t factor)
{
    if (factor == 0) {
        return 0;
    }
    return value / factor;
}

template<DTYPE_X, DTYPE_INDICES>
__aicore__ inline void IndexFillSimdImpl<DTYPE_X, DTYPE_INDICES>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace)
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ DTYPE_X*)(x));
    indicesGm_.SetGlobalBuffer((__gm__ DTYPE_INDICES*)(indices));
    varGm_.SetGlobalBuffer((__gm__ V*)(value));
    yGm_.SetGlobalBuffer((__gm__ DTYPE_X*)(y));
    maskGm_.SetGlobalBuffer((__gm__ int8_t*)(workspace), tilingData_.n * sizeof(int8_t));
    blockIdx_ = GetBlockIdx();
    indicesOffsetBase_ = -1;
    curIndexSize_ = 0;

    AscendC::Fill(maskGm_, tilingData_.n, static_cast<int8_t>(0));
    pipe_.InitBuffer(xQueue_, DOUBLE_BUFFER, tilingData_.blockFactorUbFactorQ * sizeof(DTYPE_X));
    pipe_.InitBuffer(valueQueue_, 1, tilingData_.blockFactorUbFactorQ * sizeof(V));
    pipe_.InitBuffer(indicesBuf_, 1, tilingData_.blockFactorUbBufferMask * sizeof(int8_t));  //分配固定大小索引缓冲区
    SyncAll();
}

template<DTYPE_X, DTYPE_INDICES>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtMaskFill(__gm__ DTYPE_INDICES* indices, __gm__ int8_t* mask, uint64_t n)
{   
    for (DTYPE_INDICES idx = Simt::GetThreadIdx() + GetBlockIdx() * Simt::GetThreadNum(); idx < n; 
        idx += GetBlockNum() * Simt::GetThreadNum()) {
        DTYPE_INDICES indices_value = indices[idx];
        if (indices_value < 0) {
            indices_value = indices_value + n;
        }
        if ((0 <= indices_value) && (indices_value < n)) {
            mask[indices_value] = static_cast<int8_t>(1);
        }
    }
}

template <typename DTYPE_X>
__aicore__ inline void CommonCopyIn(LocalTensor<DTYPE_X> dstLocal, GlobalTensor<DTYPE_X> srcGm, uint64_t offset, uint64_t copyLen)
{
    DataCopyExtParams dataCoptExtParams{1, static_cast<uint32_t>(copyLen * sizeof(DTYPE_X)), 0, 0, 0};
    DataCopyPad(dstLocal, srcGm[offset], dataCoptExtParams);
}

template <typename DTYPE_X>
__aicore__ inline void CommonCopyOut(GlobalTensor<DTYPE_X> dstGm, LocalTensor<DTYPE_X> srcLocal, uint64_t offset, uint64_t copyLen)
{
    DataCopyExtParams dataCoptExtParams{1, static_cast<uint32_t>(copyLen * sizeof(DTYPE_X)), 0, 0, 0};
    DataCopyPad(dstGm[offset], srcLocal, dataCoptExtParams);
}

template<DTYPE_X, DTYPE_INDICES>
__aicore__ inline int8_t IndexFillSimdImpl<DTYPE_X, DTYPE_INDICES>::GetMask(uint64_t startIdx, uint64_t endIdx)
{
    //UB中没有所需索引，需重新拷贝
    if (startIdx >= indicesOffsetBase_ + curIndexSize_ || startIdx < indicesOffsetBase_) {
        uint64_t startPIdx = Div(startIdx, tilingData_.n);
        uint64_t startNIdx = startIdx % tilingData_.n;
        uint64_t endPIdx = Div(endIdx, tilingData_.n);
        uint64_t endNIdx = endIdx % tilingData_.n;
        uint64_t copyLen = 0;
        if (tilingData_.blockFactorUbBufferMask >= tilingData_.n) {
            //拷贝全部索引
            if (endPIdx == startPIdx) {
                copyLen = endNIdx - startNIdx + 1;
                indicesOffsetBase_ = startNIdx;
            } else if ((endPIdx == startPIdx + 1) && (endNIdx < startNIdx)) {
                copyLen = tilingData_.n - startNIdx;
                indicesOffsetBase_ = startNIdx;
            } else {
                copyLen = tilingData_.n;
                indicesOffsetBase_ = 0;
            }
        } else {
            //拷贝部分索引
            if (endPIdx == startPIdx) {
                copyLen = min(endNIdx - startNIdx + 1, tilingData_.blockFactorUbBufferMask);
                indicesOffsetBase_ = startNIdx;
            } else {
                copyLen = min(tilingData_.n - startNIdx, tilingData_.blockFactorUbBufferMask);
                indicesOffsetBase_ = startNIdx;
            }
        }

        curIndexSize_ = copyLen;
        LocalTensor<DTYPE_INDICES> tmpLocal = indicesBuf_.Get<DTYPE_INDICES>();
        CommonCopyIn(tmpLocal, maskGm_, indicesOffsetBase_, copyLen);

        event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    }
    LocalTensor<DTYPE_INDICES> indicesLocal = indicesBuf_.Get<DTYPE_INDICES>();
    return indicesLocal.GetValue(startIdx - indicesOffsetBase_);
}

template<DTYPE_X, DTYPE_INDICES>
__aicore__ inline void IndexFillSimdImpl<DTYPE_X, DTYPE_INDICES>::ProcessCopy()
{
    LocalTensor<V> valLocal = valueQueue_.AllocTensor<V>();
    V valScalar = static_cast<V>(((__gm__ V*)(varGm_.GetPhyAddr()))[0]);
    Duplicate(valLocal, valScalar,  tilingData_.blockFactorUbFactorQ);
    valueQueue_.EnQue<V>(valLocal);

    valLocal = valueQueue_.DeQue<V>();
    if (tilingData_.splitQ) {
        uint64_t qCoreId = blockIdx_ % tilingData_.usedCoreNumQ;
        uint64_t pnIdx = Div(blockIdx_, tilingData_.usedCoreNumQ);
        uint64_t nIdx = Div(pnIdx, tilingData_.n);
        uint64_t dstOffset = pnIdx * tilingData_.q + qCoreId * tilingData_.blockFactorQ;
        if (maskGm_.GetValue(nIdx) == 1) {
            for (uint64_t i = 0; i < tilingData_.blockFactorTileNumQ - 1; i++) {
                dstOffset += tilingData_.blockFactorUbFactorQ;
                CommonCopyOut(yGm_, valLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
            }
            dstOffset += tilingData_.blockFactorUbFactorQ;
            CommonCopyOut(yGm_, valLocal, dstOffset, tilingData_.blockFactorUbTailQ);
        } else {
            for (uint64_t i = 0; i < tilingData_.blockFactorTileNumQ - 1; i++) {
                dstOffset += tilingData_.blockFactorUbFactorQ;
                LocalTensor<DTYPE_X> xLocal = xQueue_.AllocTensor<DTYPE_X>();
                CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbFactorQ);
                xQueue_.EnQue<DTYPE_X>(xLocal);

                xLocal = xQueue_.DeQue<DTYPE_X>();
                CommonCopyOut(yGm_, xLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
                xQueue_.FreeTensor(xLocal);
            }
            dstOffset += tilingData_.blockFactorUbFactorQ;
            LocalTensor<DTYPE_X> xLocal = xQueue_.AllocTensor<DTYPE_X>();
            CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbTailQ);
            xQueue_.EnQue<DTYPE_X>(xLocal);

            xLocal = xQueue_.DeQue<DTYPE_X>();
            CommonCopyOut(yGm_, xLocal, dstOffset, tilingData_.blockFactorUbTailQ);
            xQueue_.FreeTensor(xLocal);
        }
    } else {
        uint64_t endIdx = 0;
        uint64_t startIdx = 0;
        if (blockIdx_ < tilingData_.tailBlockNum) {
            startIdx = blockIdx_ * (tilingData_.perCorePreBlockNum + 1);
            endIdx = startIdx + tilingData_.perCorePreBlockNum + 1;
        } else {
            startIdx = tilingData_.tailBlockNum * (tilingData_.perCorePreBlockNum + 1) + (blockIdx_ - tilingData_.tailBlockNum) * tilingData_.perCorePreBlockNum;
            endIdx = startIdx + tilingData_.perCorePreBlockNum;
        }
         
        for (uint64_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t pnIdx = Div(idx, tilingData_.n);
            uint64_t nIdx = idx % tilingData_.n;
            uint64_t dstOffset = idx * tilingData_.q;
            int8_t needReplace = GetMask(idx, endIdx);
            if (needReplace == 1) {
                for (uint64_t i = 0; i < tilingData_.blockFactorTileNumQ; i++) {
                    dstOffset += tilingData_.blockFactorUbFactorQ;
                    CommonCopyOut(yGm_, valLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
                }
            } else {
                for (uint64_t i = 0; i < tilingData_.blockFactorTileNumQ; i++) {
                    dstOffset += tilingData_.blockFactorUbFactorQ;
                    LocalTensor<DTYPE_X> xLocal = xQueue_.AllocTensor<DTYPE_X>();
                    CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbFactorQ);
                    xQueue_.EnQue<DTYPE_X>(xLocal);

                    xLocal = xQueue_.DeQue<DTYPE_X>();
                    CommonCopyOut(yGm_, xLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
                    xQueue_.FreeTensor(xLocal);
                }
            }
        }
    }
}

template<DTYPE_X, DTYPE_INDICES>
__aicore__ inline void IndexFillSimdImpl<DTYPE_X, DTYPE_INDICES>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    uint64_t n = tilingData_.n;
    AscendC::Simt::VF_CALL<IndexFillSimdImpl<DTYPE_X, DTYPE_INDICES>::IndexFillSimtMaskFill>(
        AscendC::Simt::Dim3(THREAD_NUM), (__gm__ DTYPE_INDICES*)(indicesGm_.GetPhyAddr()), (__gm__ int8_t*)(maskGm_.GetPhyAddr()), uint64_t n);
    SyncAll();
    ProcessCopy();
}
}
#endif  // INDEX_FILL_SIMD_IMPL_H