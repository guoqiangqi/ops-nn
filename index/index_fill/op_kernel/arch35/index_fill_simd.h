/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "../inc/kernel_utils.h"
#include "index_fill_common.h"

namespace IndexFill {
using namespace AscendC;

constexpr int32_t DOUBLE_BUFFER = 2;
constexpr uint32_t CMP_ALIGN_ELEMS = 128;

template<typename T, typename INDEX_TYPE, typename COM_T>
class IndexFillSimdImpl : public IndexFillCommonBase<T, INDEX_TYPE, COM_T> {
public:
    __aicore__ inline IndexFillSimdImpl(const IndexFillSimdTilingData& tilingData, TPipe& pipe) :
        tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    static __simt_vf__ __aicore__ inline void IndexFillSimtMaskFill(uint64_t blockIdx, uint64_t blockNum, __gm__ INDEX_TYPE* indices, __gm__ int8_t* mask, COM_T indicesNum, uint64_t n);
    __aicore__ inline void InitMask(uint64_t length);
    __aicore__ inline void ProcessCopy();
    __aicore__ inline void CopyInX(uint64_t offset, uint64_t len);
    __aicore__ inline void SelectAndCopyOut(uint64_t offset, uint64_t len, T fillValue, event_t eventIdVMte3);
    __aicore__ inline void GenerateCmpMask(uint64_t nIdx, uint64_t cmpAlignedCount, event_t eventIdSV);

private:
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> varGm_;
    AscendC::GlobalTensor<T> yGm_;

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DOUBLE_BUFFER> xQueue_;
    TBuf<QuePosition::VECCALC> wsBuf_;
    TBuf<QuePosition::VECCALC> cmpMaskBuf_;
    TPipe& pipe_;
    const IndexFillSimdTilingData& tilingData_;
    uint64_t blockIdx_;
    uint64_t blockNum_;
};

__aicore__ inline static uint64_t Div(uint64_t value, uint64_t factor)
{
    if (factor == 0) {
        return 0;
    }
    return value / factor;
}

__aicore__ inline static uint64_t Mod(uint64_t value, uint64_t factor)
{
    if (factor == 0) {
        return 0;
    }
    return value % factor;
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::InitMask(uint64_t length)
{
    __gm__ int8_t* basePtr = (__gm__ int8_t*)this->maskGm_.GetPhyAddr();

    int8_t zero = 0;
    if (length <= MASK_THRESHPLD) {
        AscendC::Fill(this->maskGm_, length, zero);
        return;
    }

    uint64_t usedCoreNum = blockNum_;
    uint64_t numelPerCore = length / usedCoreNum;
    uint64_t tailBlockNum = length - numelPerCore * usedCoreNum;
    if (numelPerCore <= 0) {
        usedCoreNum = tailBlockNum;
    }

    if (blockIdx_ >= usedCoreNum) {
        return;
    }

    uint64_t offset = 0;
    uint64_t len = 0;
    GlobalTensor<int8_t> subMask;
    if (blockIdx_ < tailBlockNum) {
        len = numelPerCore + 1;
        offset = blockIdx_ * (numelPerCore + 1);
    } else {
        len = numelPerCore;
        offset = tailBlockNum * (numelPerCore + 1) + (blockIdx_ - tailBlockNum) * numelPerCore;
    }

    subMask.SetGlobalBuffer(basePtr + offset, len);
    AscendC::Fill(subMask, len, zero);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace)
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ T*)(x));
    this->indices_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    varGm_.SetGlobalBuffer((__gm__ T*)(value));
    yGm_.SetGlobalBuffer((__gm__ T*)(y));
    this->maskGm_.SetGlobalBuffer((__gm__ int8_t*)(workspace), tilingData_.n * sizeof(int8_t));
    blockIdx_ = GetBlockIdx();
    blockNum_ = GetBlockNum();

    InitMask(tilingData_.n);
    SyncAll();
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::IndexFillSimtMaskFill(uint64_t blockIdx, uint64_t blockNum,
__gm__ INDEX_TYPE* indices, __gm__ int8_t* mask, COM_T indicesNum, uint64_t n)
{
    COM_T threadIdxLocal = static_cast<COM_T>(blockIdx * blockDim.x + threadIdx.x);
    COM_T threadNumLocal = static_cast<COM_T>(blockNum * blockDim.x);
    for (COM_T idx = threadIdxLocal; idx < indicesNum; idx += threadNumLocal) {
        INDEX_TYPE nIdx = static_cast<INDEX_TYPE>(indices[idx]);
        nIdx = nIdx >= 0 ? nIdx : nIdx + n;
        if (nIdx < 0 || nIdx >= n) {
            continue;
        }
        mask[nIdx] = static_cast<int8_t>(1);
    }
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::CopyInX(uint64_t offset, uint64_t len)
{
    LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
    DataCopyExtParams params = {1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[offset], params, padParams);
    xQueue_.EnQue(xLocal);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::SelectAndCopyOut(uint64_t offset, uint64_t len, T fillValue, event_t eventIdVMte3)
{
    LocalTensor<T> xLocal = xQueue_.DeQue<T>();
    LocalTensor<uint8_t> cmpMaskLocal = cmpMaskBuf_.Get<uint8_t>();
    Select(xLocal, cmpMaskLocal, xLocal, fillValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, len);
    SetFlag<HardEvent::V_MTE3>(eventIdVMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVMte3);
    DataCopyExtParams params = {1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
    DataCopyPad(yGm_[offset], xLocal, params);
    xQueue_.FreeTensor(xLocal);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::GenerateCmpMask(uint64_t nIdx, uint64_t cmpAlignedCount, event_t eventIdSV)
{
    LocalTensor<half> wsLocal = wsBuf_.Get<half>();
    LocalTensor<uint8_t> cmpMaskLocal = cmpMaskBuf_.Get<uint8_t>();
    int8_t maskVal = static_cast<int8_t>(this->maskGm_.GetValue(nIdx));
    SetFlag<HardEvent::S_V>(eventIdSV);
    WaitFlag<HardEvent::S_V>(eventIdSV);
    Duplicate(wsLocal, static_cast<half>(maskVal), cmpAlignedCount);
    CompareScalar(cmpMaskLocal, wsLocal, static_cast<half>(0), CMPMODE::EQ, cmpAlignedCount);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::ProcessCopy()
{
    pipe_.Reset();
    uint64_t cmpAlignedUbFactorQ = ops::CeilAlign(tilingData_.blockFactorUbFactorQ, static_cast<int64_t>(CMP_ALIGN_ELEMS));
    pipe_.InitBuffer(xQueue_, DOUBLE_BUFFER, tilingData_.blockFactorUbFactorQ * sizeof(T));
    pipe_.InitBuffer(wsBuf_, cmpAlignedUbFactorQ * sizeof(half));
    pipe_.InitBuffer(cmpMaskBuf_, cmpAlignedUbFactorQ);

    event_t eventIdSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    event_t eventIdVMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

    T fillValue = varGm_.GetValue(0);
    SetFlag<HardEvent::S_V>(eventIdSV);
    WaitFlag<HardEvent::S_V>(eventIdSV);

    if (tilingData_.splitQ) {
        uint64_t qCoreId = blockIdx_ % tilingData_.usedCoreNumQ;
        uint64_t pnIdx = Div(blockIdx_, tilingData_.usedCoreNumQ);
        uint64_t nIdx = Mod(pnIdx, tilingData_.n);
        uint64_t dstOffset = pnIdx * tilingData_.q + qCoreId * tilingData_.blockFactorQ;

        int64_t tileNumQ = tilingData_.blockFactorTileNumQ;
        int64_t ubFactorQ = tilingData_.blockFactorUbFactorQ;
        int64_t ubFactorTailQ = tilingData_.blockFactorUbTailQ;
        if (qCoreId == tilingData_.usedCoreNumQ - 1) {
            // 如果是Q的尾核
            tileNumQ = tilingData_.blockTailTileNumQ;
            ubFactorQ = tilingData_.blockTailUbFactorQ;
            ubFactorTailQ = tilingData_.blockTailUbTailQ;
        }

        uint64_t cmpAlignedCount = ops::CeilAlign(ubFactorQ, static_cast<int64_t>(CMP_ALIGN_ELEMS));
        GenerateCmpMask(nIdx, cmpAlignedCount, eventIdSV);

        if (tileNumQ <= 0) {
            return;
        }
        if (tileNumQ == 1) {
            CopyInX(dstOffset, ubFactorTailQ);
            SelectAndCopyOut(dstOffset, ubFactorTailQ, fillValue, eventIdVMte3);
            return;
        }

        CopyInX(dstOffset, ubFactorQ);
        for (int64_t i = 1; i < tileNumQ - 1; i++) {
            CopyInX(dstOffset + i * ubFactorQ, ubFactorQ);
            SelectAndCopyOut(dstOffset + (i - 1) * ubFactorQ, ubFactorQ, fillValue, eventIdVMte3);
        }

        CopyInX(dstOffset + (tileNumQ - 1) * ubFactorQ, ubFactorTailQ);
        SelectAndCopyOut(dstOffset + (tileNumQ - 2) * ubFactorQ, ubFactorQ, fillValue, eventIdVMte3);
        SelectAndCopyOut(dstOffset + (tileNumQ - 1) * ubFactorQ, ubFactorTailQ, fillValue, eventIdVMte3);
    } else {
        uint64_t startIdx = 0;
        uint64_t endIdx = 0;
        if (blockIdx_ < tilingData_.tailBlockNumPN) {
            startIdx = blockIdx_ * (tilingData_.blockFactorPN + 1);
            endIdx = startIdx + tilingData_.blockFactorPN + 1;
        } else {
            startIdx = tilingData_.tailBlockNumPN * (tilingData_.blockFactorPN + 1) + (blockIdx_ - tilingData_.tailBlockNumPN) * tilingData_.blockFactorPN;
            endIdx = startIdx + tilingData_.blockFactorPN;
        }

        int64_t tileNumQ = tilingData_.blockFactorTileNumQ;
        int64_t ubFactorQ = tilingData_.blockFactorUbFactorQ;
        int64_t ubFactorTailQ = tilingData_.blockFactorUbTailQ;

        if (tileNumQ <= 0) {
            return;
        }

        uint64_t rows = endIdx - startIdx;
        if (rows <= 0) {
            return;
        }

        if (tileNumQ == 1) {
            // 开启跨行double buff流水优化
            uint64_t firstNIdx = startIdx % tilingData_.n;
            uint64_t firstDstOffset = startIdx * tilingData_.q;
            uint64_t cmpAlignedCount = ops::CeilAlign(ubFactorQ, static_cast<int64_t>(CMP_ALIGN_ELEMS));
            GenerateCmpMask(firstNIdx, cmpAlignedCount, eventIdSV);

            CopyInX(firstDstOffset, ubFactorTailQ);
            for (uint64_t idx = startIdx + 1; idx < endIdx; idx++) {
                uint64_t dstOffset = idx * tilingData_.q;
                uint64_t prevDstOffset = (idx - 1) * tilingData_.q;

                CopyInX(dstOffset, ubFactorTailQ);
                SelectAndCopyOut(prevDstOffset, ubFactorTailQ, fillValue, eventIdVMte3);

                uint64_t nIdx = idx % tilingData_.n;
                GenerateCmpMask(nIdx, cmpAlignedCount, eventIdSV);
            }

            SelectAndCopyOut((endIdx - 1) * tilingData_.q, ubFactorTailQ, fillValue, eventIdVMte3);
            return;
        }

        // 开启行内double buffer流水优化
        for (uint64_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t nIdx = idx % tilingData_.n;
            uint64_t dstOffset = idx * tilingData_.q;
            uint64_t cmpAlignedCount = ops::CeilAlign(ubFactorQ, static_cast<int64_t>(CMP_ALIGN_ELEMS));
            GenerateCmpMask(nIdx, cmpAlignedCount, eventIdSV);

            CopyInX(dstOffset, ubFactorQ);
            for (int64_t i = 1; i < tileNumQ - 1; i++) {
                CopyInX(dstOffset + i * ubFactorQ, ubFactorQ);
                SelectAndCopyOut(dstOffset + (i - 1) * ubFactorQ, ubFactorQ, fillValue, eventIdVMte3);
            }

            CopyInX(dstOffset + (tileNumQ - 1) * ubFactorQ, ubFactorTailQ);
            SelectAndCopyOut(dstOffset + (tileNumQ - 2) * ubFactorQ, ubFactorQ, fillValue, eventIdVMte3);
            SelectAndCopyOut(dstOffset + (tileNumQ - 1) * ubFactorQ, ubFactorTailQ, fillValue, eventIdVMte3);
        }
    }
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }

    if (tilingData_.indicesNum * sizeof(INDEX_TYPE) > 512 && tilingData_.indicesNum >= tilingData_.n * 10) {
        this->BuildIndicesMask(pipe_, tilingData_.indicesUbFactor, tilingData_.indicesNum, tilingData_.n);
    } else {
        COM_T indicesNum = static_cast<COM_T>(tilingData_.indicesNum);
        asc_vf_call<IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::IndexFillSimtMaskFill>(
            dim3(THREAD_NUM), blockIdx_, blockNum_, (__gm__ INDEX_TYPE*)(this->indices_.GetPhyAddr()), (__gm__ int8_t*)(this->maskGm_.GetPhyAddr()), indicesNum, tilingData_.n);
    }

    SyncAll();

    ProcessCopy();
}
}
#endif  // INDEX_FILL_SIMD_IMPL_H