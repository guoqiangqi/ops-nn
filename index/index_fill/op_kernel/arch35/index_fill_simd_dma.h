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

#ifndef INDEX_FILL_SIMD_DMA_IMPL_H
#define INDEX_FILL_SIMD_DMA_IMPL_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "index_fill_struct.h"
#include "simt_api/asc_simt.h"

namespace IndexFill {
using namespace AscendC;

template <typename T, typename INDEX_TYPE, typename COM_T>
class IndexFillSimdDmaImpl {
public:
    __aicore__ inline IndexFillSimdDmaImpl(const IndexFillSimdDmaTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    static __simt_vf__ __aicore__ inline void IndexFillSimtMaskFill(uint64_t blockIdx, uint64_t blockNum,
                                                                    __gm__ INDEX_TYPE* indices, __gm__ int8_t* mask,
                                                                    COM_T indicesNum, uint64_t n);
    __aicore__ inline void InitMask(uint64_t length);
    __aicore__ inline void ProcessCopy();
    __aicore__ inline int8_t GetMask(uint64_t startIdx, uint64_t endIdx);

private:
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<INDEX_TYPE> indicesGm_;
    AscendC::GlobalTensor<T> varGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<int8_t> maskGm_;

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DOUBLE_BUFFER> xQueue_;
    // todo：这里应该是搬运流水线gatherdma要等待计算流水线计算完indices
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> indicesQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> valueQueue_;
    TBuf<QuePosition::VECCALC> indicesBuf_;
    TPipe& pipe_;
    const IndexFillSimdDmaTilingData& tilingData_;
    uint64_t blockIdx_;
    uint64_t blockNum_;
    uint64_t indicesOffsetBase_;
    uint64_t curIndexSize_;
    uint64_t blockQNumLoop_;
    uint64_t blockQNumtail_;
    uint64_t blockQNum_;
};

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdDmaImpl<T, INDEX_TYPE, COM_T>::InitMask(uint64_t length)
{
    __gm__ int8_t* basePtr = (__gm__ int8_t*)maskGm_.GetPhyAddr();

    int8_t zero = 0;
    if (length <= MASK_THRESHPLD) {
        AscendC::Fill(maskGm_, length, zero);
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
__aicore__ inline void IndexFillSimdDmaImpl<T, INDEX_TYPE, COM_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value,
                                                                        GM_ADDR y, GM_ADDR workspace)
{
    // todo：GetBlockNum() 应该使用 usedCoreNum 进行替换。
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ T*)(x));
    indicesGm_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    varGm_.SetGlobalBuffer((__gm__ T*)(value));
    yGm_.SetGlobalBuffer((__gm__ T*)(y));
    maskGm_.SetGlobalBuffer((__gm__ int8_t*)(workspace), tilingData_.n * sizeof(int8_t));
    blockIdx_ = GetBlockIdx();
    blockNum_ = GetBlockNum();
    indicesOffsetBase_ = -1;
    curIndexSize_ = 0;

    pipe_.InitBuffer(indicesQueue_, DOUBLE_BUFFER, tilingData_.indicesUbFactorSizeAlign);
    pipe_.InitBuffer(xQueue_, DOUBLE_BUFFER, tilingData_.indicesUbFactor * tilingData_.blockFactorAlignQ * sizeof(T));
    pipe_.InitBuffer(valueQueue_, 1, tilingData_.blockFactorAlignQ * sizeof(T));
    pipe_.InitBuffer(indicesBuf_, tilingData_.blockFactorUbBufferMask * sizeof(int8_t)); // 分配固定大小索引缓冲区

    InitMask(tilingData_.n);
    SyncAll();
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__
LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimdDmaImpl<T, INDEX_TYPE, COM_T>::IndexFillSimtMaskFill(
    uint64_t blockIdx, uint64_t blockNum, __gm__ INDEX_TYPE* indices, __gm__ int8_t* mask, COM_T indicesNum, uint64_t n)
{
    COM_T threadIdxLocal = static_cast<COM_T>(blockIdx * blockDim.x + threadIdx.x);
    COM_T threadNum = static_cast<COM_T>(blockNum * blockDim.x);
    for (COM_T idx = threadIdxLocal; idx < indicesNum; idx += threadNum) {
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

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline int8_t IndexFillSimdDmaImpl<T, INDEX_TYPE, COM_T>::GetMask(uint64_t startIdx, uint64_t endIdx)
{
    uint64_t startNIdx = startIdx % tilingData_.n;
    // UB中没有所需索引，需重新拷贝
    if (startNIdx >= indicesOffsetBase_ + curIndexSize_ || startNIdx < indicesOffsetBase_) {
        uint64_t startPIdx = startIdx / tilingData_.n;
        uint64_t endPIdx = endIdx / tilingData_.n;
        uint64_t endNIdx = endIdx % tilingData_.n;
        uint64_t copyLen = 0;
        if (tilingData_.blockFactorUbBufferMask >= tilingData_.n) {
            // 拷贝全部索引
            copyLen = tilingData_.n;
            indicesOffsetBase_ = 0;
        } else {
            // 拷贝部分索引
            if (endPIdx == startPIdx) {
                copyLen = min(static_cast<uint64_t>(endNIdx - startNIdx + 1),
                              static_cast<uint64_t>(tilingData_.blockFactorUbBufferMask));
                indicesOffsetBase_ = startNIdx;
            } else {
                copyLen = min(static_cast<uint64_t>(tilingData_.n - startNIdx),
                              static_cast<uint64_t>(tilingData_.blockFactorUbBufferMask));
                indicesOffsetBase_ = startNIdx;
            }
        }

        curIndexSize_ = copyLen;
        LocalTensor<int8_t> tmpLocal = indicesBuf_.Get<int8_t>();
        CommonCopyIn<int8_t>(tmpLocal, maskGm_, indicesOffsetBase_, copyLen);

        event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    }
    LocalTensor<int8_t> indicesLocal = indicesBuf_.Get<int8_t>();
    return indicesLocal.GetValue(startNIdx - indicesOffsetBase_);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdDmaImpl<T, INDEX_TYPE, COM_T>::ProcessCopy()
{
    T valScalar = varGm_.GetValue(0);
    event_t eventIdStoV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdStoV);
    WaitFlag<HardEvent::S_V>(eventIdStoV);

    LocalTensor<T> valLocal = valueQueue_.AllocTensor<T>();
    Duplicate(valLocal, valScalar, tilingData_.blockFactorAlignQ);
    valueQueue_.EnQue<T>(valLocal);
    valLocal = valueQueue_.DeQue<T>();

    uint64_t endIdx = 0;
    uint64_t startIdx = 0;
    if (blockIdx_ < tilingData_.tailBlockNumPN) {
        startIdx = blockIdx_ * (tilingData_.blockFactorPN + 1);
        endIdx = startIdx + tilingData_.blockFactorPN + 1;
        blockQNumLoop_ = tilingData_.normBlockQNumLoop;
        blockQNumtail_ = tilingData_.normBlockQNumTail;
    } else {
        startIdx = tilingData_.tailBlockNumPN + blockIdx_ * tilingData_.blockFactorPN;
        endIdx = startIdx + tilingData_.blockFactorPN;
        blockQNumLoop_ = tilingData_.tailBlockQNumLoop;
        blockQNumtail_ = tilingData_.tailBlockQNumTail;
    }

    // todo：这里需要tiling 按照 blockFactorPN
    // 进行计算，确定一次ub可以搬运多少，然后多少次ub可以搬完。然后这里进行循环处理，对于每次ub需要使用regbase计算多个地址，然后进行gatherdma，然后遍历其中的-1，赋值valLocal，最后整块搬运出去即可。
    // todo：for循环中的同步必须使用删除进行确认是否需要这三个同步
    for (uint64_t loop = 0; loop < blockQNumLoop_; loop++) {
        blockQNum_ = loop == blockQNumLoop_ - 1 ? blockQNumtail_ : tilingData_.indicesUbFactor;
        LocalTensor<uint64_t> dstIndicesLocal = indicesQueue_.AllocTensor<uint64_t>();
        uint64_t dstOffset = (startIdx + loop * tilingData_.indicesUbFactor) * tilingData_.q;
        LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
        for (uint64_t idx = startIdx + loop * tilingData_.indicesUbFactor;
             idx < startIdx + loop * tilingData_.indicesUbFactor + blockQNum_; idx++) {
            uint64_t pnIdx = idx / tilingData_.n;
            uint64_t nIdx = idx % tilingData_.n;
            uint64_t srcOffset = idx * tilingData_.q;
            int8_t needReplace = GetMask(idx, endIdx);
            // todo：应该使用regbase对
            // dstIndicesLocal计算位置，然后循环判断-1进行赋值。思考了下，对于每个idx来讲，都需要判断getmask，那么循环就省不了，判断getmask没办法像regbase方法一样修改，因此这里只能使用循环了。
            uint64_t curIndicesDst = idx - startIdx + loop * tilingData_.indicesUbFactor;
            dstIndicesLocal[curIndicesDst] = srcOffset;
            if (needReplace) {
                dstIndicesLocal[curIndicesDst] = -1;
                // todo：优化点：1、使用 simt 计算 dstIndicesLocal； 2、 ub
                // 中直接使用val值进行填充，可以避免这里的单行搬运
                event_t eventIdMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::V_MTE3>(eventIdMte3ToV);
                WaitFlag<HardEvent::V_MTE3>(eventIdMte3ToV);
                DataCopy(xLocal[curIndicesDst * tilingData_.q], valLocal, tilingData_.q);
            }
        }
        event_t eventIdSToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
        SetFlag<HardEvent::S_V>(eventIdSToMte2);
        WaitFlag<HardEvent::S_V>(eventIdSToMte2);
        indicesQueue_.EnQue<uint64_t>(dstIndicesLocal);
        dstIndicesLocal = indicesQueue_.DeQue<uint64_t>();
        // // todo：必须使用对齐搬入，然后统一搬出。
        // todo：先进行单次搬入搬出的验证
        for (uint64_t i = 0; i < blockQNum_; i++) {
            if (dstIndicesLocal[i] != -1) {
                CommonCopyIn(xLocal, xGm_, dstIndicesLocal[i], tilingData_.q);
            }
        }
        // // GatherDMA<>();
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        xQueue_.EnQue<T>(xLocal);
        xLocal = xQueue_.DeQue<T>();
        // // todo：这里确认下到底用什么？是scatterdma还是copyout？ 直接copyout就可以
        CommonCopyOut(yGm_, xLocal, dstOffset, blockQNum_ * tilingData_.q);
        xQueue_.FreeTensor(xLocal);
        indicesQueue_.FreeTensor(dstIndicesLocal);
    }
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimdDmaImpl<T, INDEX_TYPE, COM_T>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    uint64_t n = tilingData_.n;
    COM_T indicesNum = static_cast<COM_T>(tilingData_.indicesNum);
    asc_vf_call<IndexFillSimdDmaImpl<T, INDEX_TYPE, COM_T>::IndexFillSimtMaskFill>(
        dim3(THREAD_NUM), blockIdx_, blockNum_, (__gm__ INDEX_TYPE*)(indicesGm_.GetPhyAddr()),
        (__gm__ int8_t*)(maskGm_.GetPhyAddr()), indicesNum, n);
    SyncAll();

    ProcessCopy();
}
} // namespace IndexFill
#endif // INDEX_FILL_SIMD_DMA_IMPL_H