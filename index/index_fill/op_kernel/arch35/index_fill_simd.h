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
constexpr uint32_t THREAD_NUM = 512;


template<typename T, typename INDICES_TYPE, typename V>
class IndexFillSimdImpl {
public:
    __aicore__ inline IndexFillSimdImpl(const IndexFillSimdTilingData& tilingData, TPipe& pipe) :
        tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    static __simt_vf__ __aicore__ inline void IndexFillSimtMaskFill(__gm__ INDICES_TYPE* indices, __gm__ int8_t* mask);
    __aicore__ inline void ProcessCopy();
    __aicore__ inline int8_t GetMask(uint64_t startIdx, uint64_t endIdx);

private:
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<INDICES_TYPE> indicesGm_;
    AscendC::GlobalTensor<V> varGm_; 
    AscendC::GlobalTensor<T> yGm_;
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

template<typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace)
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ T*)(x));
    indicesGm_.SetGlobalBuffer((__gm__ INDICES_TYPE*)(indices));
    varGm_.SetGlobalBuffer((__gm__ V*)(value));
    yGm_.SetGlobalBuffer((__gm__ T*)(y));
    maskGm_.SetGlobalBuffer((__gm__ int8_t*)(workspace), tilingData_.n * sizeof(int8_t));
    blockIdx_ = GetBlockIdx();
    indicesOffsetBase_ = -1;
    curIndexSize_ = 0

    AscendC::Fill(maskGm_, tilingData_.n, static_cast<int8_t>(0));
    pipe_.InitBuffer(xQueue_, DOUBLE_BUFFER, tilingData_.blockFactorUbFactorQ * sizeof(T));
    pipe_.InitBuffer(valueQueue_, tilingData_.blockFactorUbFactorQ * sizeof(V));
    pipe_.InitBuffer(indicesBuf_, tilingData_.blockFactorUbBufferMask * sizeof(int8_t));  //分配固定大小索引缓冲区
    SyncAll();
}

template<typename T, typename INDICES_TYPE, typename V>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtMaskFill(__gm__ INDICES_TYPE* indices, __gm__ int8_t* mask)
{   
    for (INDICES_TYPE idx = Simt::GetThreadIdx() + GetBlockIdx() * Simt::GetThreadNum(); idx < tilingData_.n; 
        idx += GetBlockNum() * Simt::GetThreadNum()) {
        INDICES_TYPE indices_value = indices[idx];
        if (indices_value < 0) {
            indices_value = indices_value + tiingData_.n;
        }
        if ((0 <= indices_value) && (indices_value < tilingData_.n)) {
            mask[indices_value] = static_cast<int8_t>(1);
        }
    }
}

template <typename T>
__aicore__ inline void CommonCopyIn(LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint64_t copyLen)
{
    DataCopyExtParams dataCoptExtParams{1, static_cast<uint32_t>(copyLen * sizeof(T)), 0, 0, 0};
    DataCopyPad(dstLocal, srcGm[offset], dataCoptExtParams);
}

template <typename T>
__aicore__ inline void CommonCopyOut(GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint64_t copyLen)
{
    DataCopyExtParams dataCoptExtParams{1, static_cast<uint32_t>(copyLen * sizeof(T)), 0, 0, 0};
    DataCopyPad(dstGm[offset], srcLocal, dataCoptExtParams);
}

template<typename T, typename INDICES_TYPE, typename V>
__aicore__ inline int8_t IndexFillSimdImpl<T, INDICES_TYPE, V>::GetMask(uint64_t startIdx, uint64_t endIdx)
{
    //UB中没有所需索引，需重新拷贝
    if (startIdx >= indicesOffsetBase_ + curIndexSize_ || startIdx < indicesOffsetBase_) {
        uint64_t startPIdx = startIdx / tilingData_.n;
        uint64_t startNIdx = startIdx % tilingData_.n;
        uint64_t endPIdx = endIdx / tilingData_.n;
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
        LocalTensor<INDICES_TYPE> tmpLocal = indicesBuf_.Get<INDICES_TYPE>();
        CommonCopyIn(tmpLocal, maskGm_, indicesOffsetBase_, copyLen);

        event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    }
    LocalTensor<INDICES_TYPE> indicesLocal = indicesBuf_.Get<INDICES_TYPE>();
    return indicesLocal.GetValue(startIdx - indicesOffsetBase_);
}

template<typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::ProcessCopy()
{
    LocalTensor<V> valLocal = valueQueue_.AllocTensor<V>();
    V valScalar = static_cast<V>(((__gm__ V*)(varGm_.GetPhyAddr()))[0]);
    Duplicate(valLocal, valScalar,  tilingData_.blockFactorUbFactorQ);
    valueQueue_.EnQue<V>(valLocal);

    valLocal = valueQueue_.DeQue<V>();
    if (tilingData_.splitQ) {
        uint64_t qCoreId = blockIdx_ % tilingData_.usedCoreNumQ;
        uint64_t pnIdx = blockIdx_ / tilingData_.usedCoreNumQ;
        uint64_t nIdx = pnIdx / tilingData_.n;
        uint64_t dstOffset = pnIdx * tilingData_.q + qCoreId * tilingData_.blockFactorQ_;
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
                LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
                CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbFactorQ);
                xQueue_.EnQue<T>(xLocal);

                xLocal = xQueue_.DeQue<T>();
                CommonCopyOut(yGm_, xLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
                xQueue_.FreeTensor(xLocal);
            }
            dstOffset += tilingData_.blockFactorUbFactorQ;
            LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
            CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbTailQ);
            xQueue_.EnQue<T>(xLocal);

            xLocal = xQueue_.DeQue<T>();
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
            uint64_t pnIdx = idx / tilingData_.n;
            uint64_t nIdx = idx % tilingData_.n;
            uint64_t dstOffset = idx * tilingData_.q;
            int8_t needReplace = Getmask(idx, endIdx);
            if (needReplace == 1) {
                for (uint64_t i = 0; i < tilingData_.blockFactorTileNumQ; i++) {
                    dstOffset += tilingData_.blockFactorUbFactorQ;
                    CommonCopyOut(yGm_, valLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
                }
            } else {
                for (uint64_t i = 0; i < tilingData_.blockFactorTileNumQ; i++) {
                    dstOffset += tilingData_.blockFactorUbFactorQ;
                    LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
                    CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbFactorQ);
                    xQueue_.EnQue<T>(xLocal);

                    xLocal = xQueue_.DeQue<T>();
                    CommonCopyOut(yGm_, xLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
                    xQueue_.FreeTensor(xLocal);
                }
            }
        }
    }
}

template<typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    AscendC::Simt::VF_CALL<IndexFillSimdImpl<T, INDICES_TYPE, V>::IndexFillSimtMaskFill>(
        AscendC::Simt::Dim3(USED_THREAD), (__gm__ INDICES_TYPE*)(indicesGm_.GetPhyAddr()), (__gm__ int8_t*)(maskGm_.GetPhyAddr()));
    SyncAll();
    ProcessCopy();
}
}
#endif  // INDEX_FILL_SIMD_IMPL_H