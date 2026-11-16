/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * This software is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reverse_sequence_dma.h
 * \brief arch92 (ascend960dt) 专属 Scatter DMA 模板:
 *        BSA/SBA/A1SBA 行级反转形态, 连续搬入 + SIMD 生成目标偏移 + ScatterDataCopy 离散写出,
 *        替代 arch35 的 UB 内 Reg::Gather/多段 DataCopyPad 重排路径.
 *        ScatterParams/ScatterDataCopy 为 arch92 专属 API, 仅可在 arch92 入口的编译单元内使用.
 */
#ifndef REVERSE_SEQUENCE_DMA_KERNEL_H_
#define REVERSE_SEQUENCE_DMA_KERNEL_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../arch35/reverse_sequence_struct.h"

namespace ReverseSequence {

using namespace AscendC;

static constexpr int64_t DMA_BUFFER_NUM = 2;
static constexpr int64_t UB_BLOCK_BYTES = 32;
// 单次 ScatterDataCopy 偏移行数上限(uint16_t), 与 scatter 系列约束一致
static constexpr int64_t SCATTER_DMA_MAX_BLOCK = 4095;

using OffsetRegType = Reg::RegTensor<int64_t, Reg::RegTraitNumTwo>;

// CastTrait 常量须定义于命名空间作用域(函数局部 constexpr 无链接, 不能作为非类型模板实参)
constexpr Reg::CastTrait castTraitB322B64 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                             Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// kernel 侧无 host 库的 Ops::Base::CeilAlign, 使用本地对齐算术
__aicore__ inline int64_t DmaCeilAlign32(int64_t bytes)
{
    return (bytes + UB_BLOCK_BYTES - 1) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
}

template <typename T, typename SeqType>
class ReverseSequenceBSAScatterDMA {
public:
    __aicore__ inline ReverseSequenceBSAScatterDMA(TPipe* pipe, const ReverseSequenceBSADmaTilingData* tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t bIdx, int64_t sStart, int64_t rows);
    __aicore__ inline void ScatterReverse(int64_t bIdx, int64_t sStart, int64_t revRows, int64_t seqLen,
                                          LocalTensor<int8_t> xLocal);
    __aicore__ inline void ScatterPassThrough(int64_t bIdx, int64_t passStart, int64_t copyRows,
                                               LocalTensor<int8_t> xLocal);

    TPipe* pipe_;
    const ReverseSequenceBSADmaTilingData* tilingData_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DMA_BUFFER_NUM> dataQueue_;
    TQue<QuePosition::VECCALC, DMA_BUFFER_NUM> offsetQue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<SeqType> seqGm_;
    GlobalTensor<T> yGm_;
};

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    seqGm_.SetGlobalBuffer((__gm__ SeqType*)seqLengths);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_->InitBuffer(dataQueue_, DMA_BUFFER_NUM, tilingData_->dataUbBytes);
    pipe_->InitBuffer(offsetQue_, DMA_BUFFER_NUM, tilingData_->offsetUbBytes);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::CopyIn(int64_t bIdx, int64_t sStart, int64_t rows){
    LocalTensor<int8_t> xLocal = dataQueue_.AllocTensor<int8_t>();
    DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = rows;
    copyExtParams.blockLen = tilingData_->aLenBytes;
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = (tilingData_->srcStrideBytes - DmaCeilAlign32(tilingData_->aLenBytes)) / 32;
    DataCopyPad(xLocal, xGm_[bIdx * tilingData_->sDim * tilingData_->aDim + sStart * tilingData_->aDim],
                copyExtParams, padParams);
    dataQueue_.EnQue<int8_t>(xLocal);
}

// 反转段偏移: out_s = seqLen - 1 - s (反转段内 s < seqLen 恒成立, 无需比较选择), offset = out_s * aLenBytes
// 全 int64 dual 域, 与 arch92 scatter 的 offset 生成同构
__simd_vf__ inline void GenBsaReverseOffsetImpl(__ubuf__ int64_t* offsetAddr, int64_t seqLen, int64_t sStart,
                                                int64_t revRows, int64_t aLenBytes, uint32_t vfLen)
{
    OffsetRegType idxReg, lenReg, outReg;
    Reg::MaskReg preg;
    for (uint32_t base = 0; base < static_cast<uint32_t>(revRows); base += vfLen) {
        uint32_t dataLen = static_cast<uint32_t>(revRows) - base;
        dataLen = dataLen < vfLen ? dataLen : vfLen;
        preg = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(dataLen);
        Reg::Arange(idxReg, static_cast<int64_t>(sStart + base));
        Reg::Duplicate(lenReg, seqLen - 1, preg);
        Reg::Sub(outReg, lenReg, idxReg, preg);
        Reg::Muls(outReg, outReg, aLenBytes, preg);
        Reg::StoreAlign(offsetAddr + base, outReg, preg);
    }
}

// 直通段偏移: out_s = s (s >= seqLen 区域原位直通), offset = out_s * aLenBytes
__simd_vf__ inline void GenBsaPassOffsetImpl(__ubuf__ int64_t* offsetAddr, int64_t passStart, int64_t passRows,
                                             int64_t aLenBytes, uint32_t vfLen)
{
    OffsetRegType idxReg, outReg;
    Reg::MaskReg preg;
    for (uint32_t base = 0; base < static_cast<uint32_t>(passRows); base += vfLen) {
        uint32_t dataLen = static_cast<uint32_t>(passRows) - base;
        dataLen = dataLen < vfLen ? dataLen : vfLen;
        preg = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(dataLen);
        Reg::Arange(idxReg, static_cast<int64_t>(passStart + base));
        Reg::Muls(outReg, idxReg, aLenBytes, preg);
        Reg::StoreAlign(offsetAddr + base, outReg, preg);
    }
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::ScatterReverse(int64_t bIdx, int64_t sStart,
                                                                                int64_t revRows, int64_t seqLen,
                                                                                LocalTensor<int8_t> xLocal)
{
    LocalTensor<int64_t> offsetLocal = offsetQue_.AllocTensor<int64_t>();
    uint32_t vfLen = platform::GetVRegSize() / sizeof(int64_t);
    GenBsaReverseOffsetImpl((__ubuf__ int64_t*)offsetLocal.GetPhyAddr(), seqLen, sStart, revRows,
                             tilingData_->aLenBytes, vfLen);

    event_t eventV2MT3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventV2MT3);
    WaitFlag<HardEvent::V_MTE3>(eventV2MT3);

    ScatterParams scatterParams(static_cast<uint16_t>(revRows), static_cast<uint32_t>(tilingData_->aLenBytes),
                                static_cast<uint32_t>(tilingData_->srcStrideBytes));
    ScatterDataCopy(yGm_[bIdx * tilingData_->sDim * tilingData_->aDim], xLocal, offsetLocal, scatterParams);

    event_t eventMTE32V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMTE32V);
    WaitFlag<HardEvent::MTE3_V>(eventMTE32V);
    offsetQue_.FreeTensor(offsetLocal);
}

// 960 的 CANN 中 MTE3 方向 DataCopyPad 无 4 参重载, 直通段统一走 ScatterDataCopy(out_s = s 原位直通)
template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::ScatterPassThrough(int64_t bIdx, int64_t passStart,
                                                                                    int64_t copyRows,
                                                                                    LocalTensor<int8_t> xLocal)
{
    LocalTensor<int64_t> offsetLocal = offsetQue_.AllocTensor<int64_t>();
    uint32_t vfLen = platform::GetVRegSize() / sizeof(int64_t);
    GenBsaPassOffsetImpl((__ubuf__ int64_t*)offsetLocal.GetPhyAddr(), passStart, copyRows,
                         tilingData_->aLenBytes, vfLen);

    event_t eventV2MT3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventV2MT3);
    WaitFlag<HardEvent::V_MTE3>(eventV2MT3);

    ScatterParams scatterParams(static_cast<uint16_t>(copyRows), static_cast<uint32_t>(tilingData_->aLenBytes),
                                static_cast<uint32_t>(tilingData_->srcStrideBytes));
    ScatterDataCopy(yGm_[bIdx * tilingData_->sDim * tilingData_->aDim], xLocal, offsetLocal, scatterParams);

    event_t eventMTE32V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMTE32V);
    WaitFlag<HardEvent::MTE3_V>(eventMTE32V);
    offsetQue_.FreeTensor(offsetLocal);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::Process()
{
    if (GetBlockIdx() >= tilingData_->usedCoreNum) {
        return;
    }
    int64_t startIdx = 0;
    int64_t endIdx = 0;
    if (GetBlockIdx() < tilingData_->blockTail) {
        startIdx = GetBlockIdx() * (tilingData_->blockFactor + 1);
        endIdx = startIdx + tilingData_->blockFactor + 1;
    } else {
        startIdx = GetBlockIdx() * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx = startIdx + tilingData_->blockFactor;
    }
    for (int64_t loopIdx = startIdx; loopIdx < endIdx; loopIdx++) {
        int64_t bIdx = loopIdx / tilingData_->sLoop;
        int64_t sIdx = loopIdx % tilingData_->sLoop;
        int64_t sStart = sIdx * tilingData_->ubFactorS;
        int64_t rows = tilingData_->ubFactorS;
        int64_t tail = tilingData_->sDim - sStart;
        if (rows > tail) {
            rows = tail;
        }
        int64_t seqLen = static_cast<int64_t>(seqGm_.GetValue(bIdx));
        if (seqLen < 0) {
            seqLen = 0;
        }
        if (seqLen > tilingData_->sDim) {
            seqLen = tilingData_->sDim;
        }
        int64_t revRows = seqLen - sStart;
        if (revRows < 0) {
            revRows = 0;
        }
        if (revRows > rows) {
            revRows = rows;
        }
        int64_t copyRows = rows - revRows;

        CopyIn(bIdx, sStart, rows);
        LocalTensor<int8_t> xLocal = dataQueue_.DeQue<int8_t>();
        if (revRows > 0) {
            ScatterReverse(bIdx, sStart, revRows, seqLen, xLocal);
        }
        if (copyRows > 0) {
            ScatterPassThrough(bIdx, sStart + revRows, copyRows, xLocal[revRows * tilingData_->srcStrideBytes]);
        }
        dataQueue_.FreeTensor(xLocal);
    }
}

// SBA 形态: seqLengths 仅支持 int32(int64 由 tiling 端回退旧模板), 整段驻留 UB 供 SIMD 按索引读取
template <typename T>
class ReverseSequenceSBAScatterDMA {
public:
    __aicore__ inline ReverseSequenceSBAScatterDMA(TPipe* pipe, const ReverseSequenceSBADmaTilingData* tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInSeqLengths();
    __aicore__ inline void CopyIn(int64_t a1Idx, int64_t sStart, int64_t rows);
    __aicore__ inline void ScatterBlocks(int64_t a1Idx, int64_t sStart, int64_t rows, LocalTensor<int8_t> xLocal);

    TPipe* pipe_;
    const ReverseSequenceSBADmaTilingData* tilingData_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DMA_BUFFER_NUM> dataQueue_;
    TQue<QuePosition::VECCALC, DMA_BUFFER_NUM> offsetQue_;
    TBuf<QuePosition::VECCALC> seqBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<int32_t> seqGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T>::Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    seqGm_.SetGlobalBuffer((__gm__ int32_t*)seqLengths);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_->InitBuffer(dataQueue_, DMA_BUFFER_NUM, tilingData_->dataUbBytes);
    pipe_->InitBuffer(offsetQue_, DMA_BUFFER_NUM, tilingData_->offsetUbBytes);
    pipe_->InitBuffer(seqBuf_, tilingData_->seqUbBytes);
    CopyInSeqLengths();
}

template <typename T>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T>::CopyInSeqLengths()
{
    LocalTensor<int32_t> seqLocal = seqBuf_.Get<int32_t>();
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = 1;
    copyExtParams.blockLen = tilingData_->bDim * static_cast<int64_t>(sizeof(int32_t));
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = 0;
    DataCopyPad(seqLocal, seqGm_, copyExtParams, padParams);
    event_t eventMTE2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventMTE2V);
    WaitFlag<HardEvent::MTE2_V>(eventMTE2V);
}

template <typename T>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T>::CopyIn(int64_t a1Idx, int64_t sStart, int64_t rows)
{
    LocalTensor<int8_t> xLocal = dataQueue_.AllocTensor<int8_t>();
    DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = rows * tilingData_->bDim;
    copyExtParams.blockLen = tilingData_->aLenBytes;
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = (tilingData_->srcStrideBytes - DmaCeilAlign32(tilingData_->aLenBytes)) / 32;
    int64_t gmOffset = a1Idx * tilingData_->sDim * tilingData_->bDim * tilingData_->aDim +
                       sStart * tilingData_->bDim * tilingData_->aDim;
    DataCopyPad(xLocal, xGm_[gmOffset], copyExtParams, padParams);
    dataQueue_.EnQue<int8_t>(xLocal);
}

// SBA 偏移: 块 k = i * bDim + b, s = sStart + i, L = seqLengths[b]
// out_s = (s < L) ? (L - 1 - s) : s, offset = (out_s * bDim + b) * aLenBytes
// 索引分解与比较在 int32 域完成, 字节偏移经命名空间作用域 CastTrait 收敛到 int64
__simd_vf__ inline void GenSbaOffsetImpl(__ubuf__ int64_t* offsetAddr, __ubuf__ int32_t* seqAddr, int64_t sStart,
                                         int64_t blocks, int64_t bDim, int64_t aLenBytes, uint32_t vfLen)
{
    Reg::RegTensor<int32_t> kReg, bDupReg, iReg, tReg, bReg, sReg, revReg, outReg, posReg, seqReg;
    OffsetRegType pos64Reg;
    Reg::MaskReg preg;
    Reg::MaskReg hit;
    for (uint32_t base = 0; base < static_cast<uint32_t>(blocks); base += vfLen) {
        uint32_t dataLen = static_cast<uint32_t>(blocks) - base;
        dataLen = dataLen < vfLen ? dataLen : vfLen;
        preg = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(dataLen);
        Reg::Arange(kReg, static_cast<int32_t>(base));
        Reg::Duplicate(bDupReg, static_cast<int32_t>(bDim), preg);
        Reg::Div(iReg, kReg, bDupReg, preg);
        Reg::Muls(tReg, iReg, static_cast<int32_t>(bDim), preg);
        Reg::Sub(bReg, kReg, tReg, preg);
        Reg::Adds(sReg, iReg, static_cast<int32_t>(sStart), preg);
        // L = seqAddr[b], 按索引离散读 UB 内 seqLengths
        Reg::Gather(seqReg, seqAddr, (Reg::RegTensor<uint32_t>&)bReg, preg);
        // out_s = (s < L) ? (L - 1 - s) : s
        Reg::Compare<int32_t, AscendC::CMPMODE::LT>(hit, sReg, seqReg, preg);
        Reg::Sub(revReg, seqReg, sReg, preg);
        Reg::Adds(revReg, revReg, static_cast<int32_t>(-1), preg);
        Reg::Select<int32_t>(outReg, revReg, sReg, hit);
        // offset = (out_s * bDim + b) * aLenBytes
        Reg::Muls(posReg, outReg, static_cast<int32_t>(bDim), preg);
        Reg::Add(posReg, posReg, bReg, preg);
        Reg::Cast<int64_t, int32_t, castTraitB322B64>(pos64Reg, posReg, preg);
        Reg::Muls(pos64Reg, pos64Reg, aLenBytes, preg);
        Reg::StoreAlign(offsetAddr + base, pos64Reg, preg);
    }
}

template <typename T>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T>::ScatterBlocks(int64_t a1Idx, int64_t sStart, int64_t rows,
                                                                      LocalTensor<int8_t> xLocal)
{
    int64_t blocks = rows * tilingData_->bDim;
    LocalTensor<int64_t> offsetLocal = offsetQue_.AllocTensor<int64_t>();
    uint32_t vfLen = platform::GetVRegSize() / sizeof(int32_t);
    GenSbaOffsetImpl((__ubuf__ int64_t*)offsetLocal.GetPhyAddr(),
                      (__ubuf__ int32_t*)seqBuf_.Get<int32_t>().GetPhyAddr(), sStart, blocks,
                      tilingData_->bDim, tilingData_->aLenBytes, vfLen);

    event_t eventV2MT3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventV2MT3);
    WaitFlag<HardEvent::V_MTE3>(eventV2MT3);

    ScatterParams scatterParams(static_cast<uint16_t>(blocks), static_cast<uint32_t>(tilingData_->aLenBytes),
                                static_cast<uint32_t>(tilingData_->srcStrideBytes));
    ScatterDataCopy(yGm_[a1Idx * tilingData_->sDim * tilingData_->bDim * tilingData_->aDim], xLocal, offsetLocal,
                    scatterParams);

    event_t eventMTE32V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMTE32V);
    WaitFlag<HardEvent::MTE3_V>(eventMTE32V);
    offsetQue_.FreeTensor(offsetLocal);
}

template <typename T>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T>::Process()
{
    if (GetBlockIdx() >= tilingData_->usedCoreNum) {
        return;
    }
    int64_t startIdx = 0;
    int64_t endIdx = 0;
    if (GetBlockIdx() < tilingData_->blockTail) {
        startIdx = GetBlockIdx() * (tilingData_->blockFactor + 1);
        endIdx = startIdx + tilingData_->blockFactor + 1;
    } else {
        startIdx = GetBlockIdx() * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx = startIdx + tilingData_->blockFactor;
    }
    for (int64_t loopIdx = startIdx; loopIdx < endIdx; loopIdx++) {
        int64_t a1Idx = loopIdx / tilingData_->sLoop;
        int64_t sIdx = loopIdx % tilingData_->sLoop;
        int64_t sStart = sIdx * tilingData_->ubFactorS;
        int64_t rows = tilingData_->ubFactorS;
        int64_t tail = tilingData_->sDim - sStart;
        if (rows > tail) {
            rows = tail;
        }
        CopyIn(a1Idx, sStart, rows);
        LocalTensor<int8_t> xLocal = dataQueue_.DeQue<int8_t>();
        ScatterBlocks(a1Idx, sStart, rows, xLocal);
        dataQueue_.FreeTensor(xLocal);
    }
}

} // namespace ReverseSequence

#endif // REVERSE_SEQUENCE_DMA_KERNEL_H_
