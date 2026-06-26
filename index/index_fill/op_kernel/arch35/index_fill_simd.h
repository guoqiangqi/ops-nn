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
constexpr uint32_t COMPARE_ALIGN_BYTES = 256;

template<typename T, typename INDEX_TYPE, typename COM_T>
class IndexFillSimdImpl : public IndexFillCommonBase<T, INDEX_TYPE, COM_T> {
public:
    __aicore__ inline IndexFillSimdImpl(const IndexFillSimdTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    static __simt_vf__ __aicore__ inline void IndexFillSimtMaskFill(uint64_t blockIdx, uint64_t blockNum,
                                                                    __gm__ INDEX_TYPE* indices, __gm__ int8_t* mask,
                                                                    COM_T indicesNum, uint64_t n);
    __aicore__ inline void InitMask(uint64_t length);
    __aicore__ inline void ProcessCopy();
    __aicore__ inline void LoadMaskChunk(uint64_t nIdx);
    __aicore__ inline int8_t ReadMaskValue(uint64_t nIdx);

private:
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> varGm_;
    AscendC::GlobalTensor<T> yGm_;

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DOUBLE_BUFFER> xQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> valueQueue_;
    TBuf<QuePosition::VECCALC> maskBuf_;
    TBuf<QuePosition::VECCALC> maskTBuf_;
    TBuf<QuePosition::VECCALC> maskBroadcastBuf_;
    TBuf<QuePosition::VECCALC> cmpResultBuf_;
    TPipe& pipe_;
    const IndexFillSimdTilingData& tilingData_;
    uint64_t blockIdx_;
    uint64_t blockNum_;
    uint64_t maskTOffsetBase_;
    uint64_t maskTChunkSize_;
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

__aicore__ inline static uint64_t Min(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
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

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value,
                                                                     GM_ADDR y, GM_ADDR workspace)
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
    maskTOffsetBase_ = 0;
    maskTChunkSize_ = 0;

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

template <typename T>
__aicore__ inline void CommonCopyIn(LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint64_t copyLen)
{
    DataCopyExtParams dataCoptExtParams = {1, static_cast<uint32_t>(copyLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyPad(dstLocal, srcGm[offset], dataCoptExtParams, dataCopyPadExtParams);
}

template <typename T>
__aicore__ inline void CommonCopyOut(GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint64_t copyLen)
{
    DataCopyExtParams dataCoptExtParams = {1, static_cast<uint32_t>(copyLen * sizeof(T)), 0, 0, 0};
    DataCopyPad(dstGm[offset], srcLocal, dataCoptExtParams);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::LoadMaskChunk(uint64_t nIdx)
{
    uint64_t chunkSize = tilingData_.blockFactorUbBufferMask;
    uint64_t alignedBase = Div(nIdx, chunkSize) * chunkSize;
    uint64_t actualSize = Min(chunkSize, tilingData_.n - alignedBase);
    if (alignedBase == maskTOffsetBase_ && actualSize == maskTChunkSize_) {
        return;
    }

    maskTOffsetBase_ = alignedBase;
    maskTChunkSize_ = actualSize;

    LocalTensor<int8_t> maskLocal = maskBuf_.Get<int8_t>();
    DataCopyExtParams copyParams = {1, static_cast<uint32_t>(maskTChunkSize_), 0, 0, 0};
    DataCopyPadExtParams<int8_t> padParams = {false, 0, 0, 0};
    DataCopyPad(maskLocal, this->maskGm_[maskTOffsetBase_], copyParams, padParams);
    PIPE_MTE2_S();

    LocalTensor<T> maskTLocal = maskTBuf_.Get<T>();
    Cast(maskTLocal, maskLocal, RoundMode::CAST_NONE, maskTChunkSize_);
    PIPE_V_S();
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline int8_t IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::ReadMaskValue(uint64_t nIdx)
{
    if (maskTChunkSize_ == 0 || nIdx >= maskTOffsetBase_ + maskTChunkSize_ || nIdx < maskTOffsetBase_) {
        LoadMaskChunk(nIdx);
    }
    LocalTensor<int8_t> maskLocal = maskBuf_.Get<int8_t>();
    return maskLocal.GetValue(nIdx - maskTOffsetBase_);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline int8_t IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::ReadMaskValue(uint64_t nIdx)
{
    if (nIdx >= maskOffsetBase_ + maskChunkSize_ || nIdx < maskOffsetBase_) {
        LoadMaskChunk(nIdx);
    }
    LocalTensor<int8_t> maskLocal = maskBuf_.Get<int8_t>();
    return maskLocal.GetValue(nIdx - maskOffsetBase_);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdImpl<T, INDEX_TYPE, COM_T>::ProcessCopy()
{
    int64_t compareAlignElements = static_cast<int64_t>(COMPARE_ALIGN_BYTES / sizeof(T));

    pipe_.Reset();
    pipe_.InitBuffer(xQueue_, DOUBLE_BUFFER, tilingData_.blockFactorUbFactorQ * sizeof(T));
    pipe_.InitBuffer(valueQueue_, 1, tilingData_.blockFactorUbFactorQ * sizeof(T));
    pipe_.InitBuffer(maskBuf_, tilingData_.blockFactorUbBufferMask * sizeof(int8_t));
    pipe_.InitBuffer(maskTBuf_, tilingData_.blockFactorUbBufferMask * sizeof(T));
    pipe_.InitBuffer(maskBroadcastBuf_, (tilingData_.blockFactorUbFactorQ + compareAlignElements) * sizeof(T));
    pipe_.InitBuffer(cmpResultBuf_, tilingData_.blockFactorUbFactorQ + COMPARE_ALIGN_BYTES);

    maskTOffsetBase_ = 0;
    maskTChunkSize_ = 0;
    if (tilingData_.blockFactorUbBufferMask >= tilingData_.n) {
        maskTChunkSize_ = tilingData_.n;

        LocalTensor<int8_t> maskLocal = maskBuf_.Get<int8_t>();
        DataCopyExtParams preloadParams = {1, static_cast<uint32_t>(tilingData_.n), 0, 0, 0};
        DataCopyPadExtParams<int8_t> preloadPadParams = {false, 0, 0, 0};
        DataCopyPad(maskLocal, this->maskGm_[0], preloadParams, preloadPadParams);
        PIPE_MTE2_S();

        LocalTensor<T> maskTLocal = maskTBuf_.Get<T>();
        Cast(maskTLocal, maskLocal, RoundMode::CAST_NONE, maskTChunkSize_);
        PIPE_V_S();
    }

    T valScalar = varGm_.GetValue(0);
    PIPE_S_V();

    LocalTensor<T> valLocal = valueQueue_.AllocTensor<T>();
    Duplicate(valLocal, valScalar, tilingData_.blockFactorUbFactorQ);
    valueQueue_.EnQue<T>(valLocal);
    valLocal = valueQueue_.DeQue<T>();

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

        T maskTVal = static_cast<T>(ReadMaskValue(nIdx));
        int64_t alignedCount = ops::CeilAlign(ubFactorQ, compareAlignElements);
        for (uint64_t i = 0; i < tileNumQ - 1; i++) {
            LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
            CommonCopyIn(xLocal, xGm_, dstOffset, ubFactorQ);
            xQueue_.EnQue<T>(xLocal);
            xLocal = xQueue_.DeQue<T>();

            LocalTensor<T> maskBroadcastLocal = maskBroadcastBuf_.Get<T>();
            Duplicate(maskBroadcastLocal, maskTVal, alignedCount);

            LocalTensor<uint8_t> selMask = cmpResultBuf_.Get<uint8_t>();
            CompareScalar(selMask, maskBroadcastLocal, (T)0, CMPMODE::EQ, alignedCount);

            LocalTensor<T> resultLocal = maskBroadcastBuf_.Get<T>();
            Select(resultLocal, selMask, xLocal, valLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, ubFactorQ);
            PIPE_V_MTE3();

            CommonCopyOut(yGm_, resultLocal, dstOffset, ubFactorQ);
            PIPE_MTE3_V();
            xQueue_.FreeTensor(xLocal);
            dstOffset += ubFactorQ;
        }

        LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
        CommonCopyIn(xLocal, xGm_, dstOffset, ubFactorTailQ);
        xQueue_.EnQue<T>(xLocal);
        xLocal = xQueue_.DeQue<T>();

        int64_t alignedTailCount = ops::CeilAlign(ubFactorTailQ, compareAlignElements);
        LocalTensor<T> maskBroadcastLocal = maskBroadcastBuf_.Get<T>();
        Duplicate(maskBroadcastLocal, maskTVal, alignedTailCount);

        LocalTensor<uint8_t> selMask = cmpResultBuf_.Get<uint8_t>();
        CompareScalar(selMask, maskBroadcastLocal, (T)0, CMPMODE::EQ, alignedTailCount);

        LocalTensor<T> resultLocal = maskBroadcastBuf_.Get<T>();
        Select(resultLocal, selMask, xLocal, valLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, ubFactorTailQ);
        PIPE_V_MTE3();

        CommonCopyOut(yGm_, resultLocal, dstOffset, ubFactorTailQ);
        PIPE_MTE3_V();
        xQueue_.FreeTensor(xLocal);
    } else {
        uint64_t endIdx = 0;
        uint64_t startIdx = 0;
        if (blockIdx_ < tilingData_.tailBlockNumPN) {
            startIdx = blockIdx_ * (tilingData_.blockFactorPN + 1);
            endIdx = startIdx + tilingData_.blockFactorPN + 1;
        } else {
            startIdx = tilingData_.tailBlockNumPN * (tilingData_.blockFactorPN + 1) +
                       (blockIdx_ - tilingData_.tailBlockNumPN) * tilingData_.blockFactorPN;
            endIdx = startIdx + tilingData_.blockFactorPN;
        }

        int64_t alignedCountQ = ops::CeilAlign(tilingData_.blockFactorUbFactorQ, compareAlignElements);
        for (uint64_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t nIdx = idx % tilingData_.n;
            uint64_t dstOffset = idx * tilingData_.q;
            T maskTVal = static_cast<T>(ReadMaskValue(nIdx));

            for (uint64_t i = 0; i < tilingData_.blockFactorTileNumQ - 1; i++) {
                LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
                CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbFactorQ);
                xQueue_.EnQue<T>(xLocal);
                xLocal = xQueue_.DeQue<T>();

                LocalTensor<T> maskBroadcastLocal = maskBroadcastBuf_.Get<T>();
                Duplicate(maskBroadcastLocal, maskTVal, alignedCountQ);

                LocalTensor<uint8_t> selMask = cmpResultBuf_.Get<uint8_t>();
                CompareScalar(selMask, maskBroadcastLocal, (T)0, CMPMODE::EQ, alignedCountQ);

                LocalTensor<T> resultLocal = maskBroadcastBuf_.Get<T>();
                Select(resultLocal, selMask, xLocal, valLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, tilingData_.blockFactorUbFactorQ);
                PIPE_V_MTE3();

                CommonCopyOut(yGm_, resultLocal, dstOffset, tilingData_.blockFactorUbFactorQ);
                PIPE_MTE3_V();
                xQueue_.FreeTensor(xLocal);
                dstOffset += tilingData_.blockFactorUbFactorQ;
            }

            LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
            CommonCopyIn(xLocal, xGm_, dstOffset, tilingData_.blockFactorUbTailQ);
            xQueue_.EnQue<T>(xLocal);
            xLocal = xQueue_.DeQue<T>();

            int64_t alignedTailCountQ = ops::CeilAlign(tilingData_.blockFactorUbTailQ, compareAlignElements);
            LocalTensor<T> maskBroadcastLocal = maskBroadcastBuf_.Get<T>();
            Duplicate(maskBroadcastLocal, maskTVal, alignedTailCountQ);

            LocalTensor<uint8_t> selMask = cmpResultBuf_.Get<uint8_t>();
            CompareScalar(selMask, maskBroadcastLocal, (T)0, CMPMODE::EQ, alignedTailCountQ);

            LocalTensor<T> resultLocal = maskBroadcastBuf_.Get<T>();
            Select(resultLocal, selMask, xLocal, valLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, tilingData_.blockFactorUbTailQ);
            PIPE_V_MTE3();

            CommonCopyOut(yGm_, resultLocal, dstOffset, tilingData_.blockFactorUbTailQ);
            PIPE_MTE3_V();
            xQueue_.FreeTensor(xLocal);
        }
    }
}

template <typename T, typename INDEX_TYPE, typename COM_T>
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
} // namespace IndexFill
#endif // INDEX_FILL_SIMD_IMPL_H