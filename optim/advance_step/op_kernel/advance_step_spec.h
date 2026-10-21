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
 * \file advance_step_spec.h
 * \brief
 */

#ifndef ADVANCE_STEP_SPEC_H
#define ADVANCE_STEP_SPEC_H

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "advance_step_common.h"

namespace AdvanceStepNs {
using namespace AscendC;

template <typename T>
class KernelAdvanceStepSpec {
public:
    __aicore__ inline KernelAdvanceStepSpec(){};
    __aicore__ inline void Init(GM_ADDR input_tokens, GM_ADDR sampled_token_ids, GM_ADDR input_positions,
                                GM_ADDR seq_lens, GM_ADDR slot_mapping, GM_ADDR block_tables, GM_ADDR spec_token,
                                GM_ADDR accepted_num, GM_ADDR workspace, const AdvanceStepTilingData* tilingData,
                                TPipe* tPipe);
    __aicore__ inline void Process();
    __aicore__ inline void CopyIn(int64_t loop, int64_t seqsNum);
    __aicore__ inline void Compute(int64_t loop, int64_t seqsNum);
    __aicore__ inline void CopyOut(int64_t loop, int64_t seqsNum);
    __aicore__ inline void ComputeSlotMapping(int64_t loop, int64_t seqsNum);
    __aicore__ inline void GatherChunkVector(const LocalTensor<int32_t>& lanesTensor,
                                             const LocalTensor<int32_t>& scratch, int64_t blockTablesOffset,
                                             int64_t rowStart, int64_t chunkRows, int64_t rowStride);
    __aicore__ inline void GatherRowsScalar(const LocalTensor<int32_t>& lanesTensor, int64_t blockTablesOffset,
                                            int64_t rowStart, int64_t rowCount, int64_t rowStride);
    __aicore__ inline void CopyOutSlotMapping(int64_t loop, int64_t seqsNum);
    __aicore__ inline void CopyInInputTokens(int64_t loop, int64_t seqsNum);
    __aicore__ inline void ComputeInputTokens(int64_t loop, int64_t seqsNum);
    __aicore__ inline void CopyOutInputTokens(int64_t loop, int64_t seqsNum);

private:
    TPipe* pipe_;
    GlobalTensor<T> inputTokensGm_;
    GlobalTensor<T> sampledTokenIdsGm_;
    GlobalTensor<T> inputPositionsGm_;
    GlobalTensor<T> seqLensGm_;
    GlobalTensor<T> slotMappingGm_;
    GlobalTensor<T> blockTablesGm_;
    GlobalTensor<T> specTokenGm_;
    GlobalTensor<T> acceptedNumGm_;

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> buffer1;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> buffer2;
    TQue<QuePosition::VECIN, 1> buffer3;
    TQue<QuePosition::VECIN, 1> tempQue_;
    // blockTables 分块搬运队列（向量 gather 用）：[0, BT_CHUNK_CAP_BYTES) 分块数据，
    // 尾部附加 valid01 掩码草稿区（按 perLoopMaxSeqs × 行步长预留，与 tiling 预算一致）
    TQue<QuePosition::VECIN, 1> btChunkQue_;

    TBuf<QuePosition::VECCALC> sampledTokenIdsBuf_;
    TBuf<QuePosition::VECCALC> outputInt32Buf_;
    int64_t blockIdx_ = 0;
    int64_t blockTablesStride_ = 0;
    int64_t numSeqs_ = 0;
    int64_t numQueries_ = 0;
    int64_t blockSize_ = 0;
    int64_t specNum_ = 0;
    int64_t curCoreSeqs_ = 0;
    int64_t curCoreLoopNum_ = 0;
    int64_t perLoopSeqs_ = 0;
    int64_t perCoreSeqs_ = 0;
    int64_t lastLoopSeqs_ = 0;
    int64_t tokenEachReqs_ = 0;
    bool align = false;
    bool vectorGather_ = false;
};

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::Init(GM_ADDR input_tokens, GM_ADDR sampled_token_ids,
                                                      GM_ADDR input_positions, GM_ADDR seq_lens, GM_ADDR slot_mapping,
                                                      GM_ADDR block_tables, GM_ADDR spec_token, GM_ADDR accepted_num,
                                                      GM_ADDR workspace, const AdvanceStepTilingData* tilingData,
                                                      TPipe* tPipe)
{
    pipe_ = tPipe;
    blockIdx_ = GetBlockIdx();
    // tiling中获取本核处理的seqs数量
    if (blockIdx_ == tilingData->needCoreNum - 1) {
        curCoreSeqs_ = tilingData->lastCoreSeqs;
    } else {
        curCoreSeqs_ = tilingData->perCoreSeqs;
    }
    specNum_ = tilingData->specNum;
    blockSize_ = tilingData->blockSize;
    numSeqs_ = tilingData->numSeqs;
    blockTablesStride_ = tilingData->blockTablesStride;

    // 计算每个loop需要处理的seqs数量、需要多少个loop、以及最后一个loop处理的seqs数量
    perCoreSeqs_ = tilingData->perCoreSeqs;
    perLoopSeqs_ = Min(tilingData->perLoopMaxSeqs, curCoreSeqs_);
    curCoreLoopNum_ = curCoreSeqs_ / perLoopSeqs_;
    lastLoopSeqs_ = curCoreSeqs_ - curCoreLoopNum_ * perLoopSeqs_;

    int64_t seqOffset = blockIdx_ * tilingData->perCoreSeqs;
    tokenEachReqs_ = specNum_ + 1;
    int64_t elementByte32 = AlignBytes(tokenEachReqs_, sizeof(T)) / 2;
    if (elementByte32 % BLOCK_BYTES != 0) {
        align = true;
    }

    inputTokensGm_.SetGlobalBuffer((__gm__ T*)input_tokens + seqOffset * tokenEachReqs_);
    sampledTokenIdsGm_.SetGlobalBuffer((__gm__ T*)sampled_token_ids + seqOffset * tokenEachReqs_);
    inputPositionsGm_.SetGlobalBuffer((__gm__ T*)input_positions + seqOffset * tokenEachReqs_);
    seqLensGm_.SetGlobalBuffer((__gm__ T*)seq_lens + seqOffset * tokenEachReqs_);
    slotMappingGm_.SetGlobalBuffer((__gm__ T*)slot_mapping + seqOffset * tokenEachReqs_);
    blockTablesGm_.SetGlobalBuffer((__gm__ T*)block_tables + seqOffset * blockTablesStride_);
    specTokenGm_.SetGlobalBuffer((__gm__ T*)spec_token + seqOffset * specNum_);
    acceptedNumGm_.SetGlobalBuffer((__gm__ T*)accepted_num + seqOffset);

    pipe_->InitBuffer(buffer1, 1, (AlignBytes(tokenEachReqs_, sizeof(T)) + BLOCK_BYTES) * perLoopSeqs_);
    pipe_->InitBuffer(buffer2, 1, (AlignBytes(tokenEachReqs_, sizeof(T)) + BLOCK_BYTES) * perLoopSeqs_);
    pipe_->InitBuffer(buffer3, 1, (AlignBytes(tokenEachReqs_, sizeof(T)) + BLOCK_BYTES) * perLoopSeqs_);
    pipe_->InitBuffer(tempQue_, 1, (AlignBytes(tokenEachReqs_, sizeof(T)) + BLOCK_BYTES) * perLoopSeqs_);

    pipe_->InitBuffer(sampledTokenIdsBuf_, AlignBytes(tokenEachReqs_ + 1, sizeof(float)));
    pipe_->InitBuffer(outputInt32Buf_, (AlignBytes(tokenEachReqs_, sizeof(int32_t)) + BLOCK_BYTES) * perLoopSeqs_);

    vectorGather_ = (tilingData->vectorGather != 0);
    if (vectorGather_) {
        // 分块缓冲：CAP + valid01 草稿区（perLoopMaxSeqs × 实际行步长 × int32，
        // tiling 侧按 align 上界预留，此处实际值 ≤ 预留值）
        int64_t rowStride = Align(tokenEachReqs_, sizeof(T));
        if (align) {
            rowStride += INT64_ONE_BLOCK_NUM;
        }
        pipe_->InitBuffer(btChunkQue_, 1,
                          BT_CHUNK_CAP_BYTES + tilingData->perLoopMaxSeqs * rowStride * sizeof(int32_t));
    }
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::CopyIn(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> inputPositionsLocal = buffer1.AllocTensor<T>();
    LocalTensor<T> seqLensLocal = buffer2.AllocTensor<T>();
    LocalTensor<T> acceptedNumLocal = buffer3.AllocTensor<T>();
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(seqsNum), static_cast<uint32_t>(tokenEachReqs_ * sizeof(T)),
                                     0, 0, 0};
    if (align) {
        dataCopyParams.dstStride = 1;
    }
    DataCopyPadExtParams<T> dataCopyPadParams{false, 0, 0, 0};
    int64_t offset = loop * perLoopSeqs_ * tokenEachReqs_;
    DataCopyPad(inputPositionsLocal, inputPositionsGm_[offset], dataCopyParams, dataCopyPadParams);
    DataCopyPad(seqLensLocal, seqLensGm_[offset], dataCopyParams, dataCopyPadParams);
    DataCopyExtParams acceptedNumDataCopyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(seqsNum * sizeof(T)), 0,
                                                0, 0};
    offset = loop * perLoopSeqs_;
    DataCopyPad(acceptedNumLocal, acceptedNumGm_[offset], acceptedNumDataCopyParams, dataCopyPadParams);

    buffer1.EnQue(inputPositionsLocal);
    buffer2.EnQue(seqLensLocal);
    buffer3.EnQue(acceptedNumLocal);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::Compute(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> inputPositionsLocalInt64 = buffer1.DeQue<T>();
    LocalTensor<T> seqLensLocalInt64 = buffer2.DeQue<T>();
    LocalTensor<T> acceptedNumLocalInt64 = buffer3.DeQue<T>();
    LocalTensor<int32_t> bufferLocal = tempQue_.AllocTensor<int32_t>();
    LocalTensor<int32_t> seqLensLocal = outputInt32Buf_.Get<int32_t>();
    tempQue_.EnQue(bufferLocal);
    bufferLocal = tempQue_.DeQue<int32_t>();

    int bufOffset = 0;
    int elementNum = seqsNum * Align(tokenEachReqs_, sizeof(T));
    if (align) {
        elementNum = seqsNum * (Align(tokenEachReqs_, sizeof(T)) + INT64_ONE_BLOCK_NUM);
    }

    Cast(bufferLocal, inputPositionsLocalInt64, RoundMode::CAST_NONE, elementNum);
    Cast(seqLensLocal, seqLensLocalInt64, RoundMode::CAST_NONE, elementNum);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);

    // 对acceptedNum进行repeat_interval，每个元素tokenEachReqs_次
    int64_t index = 0;
    for (uint64_t i = 0; i < seqsNum; i++) {
        int32_t acceptedNumI = static_cast<int32_t>(acceptedNumLocalInt64.GetValue(i));
        Adds(bufferLocal[i * elementNum / seqsNum], bufferLocal[i * elementNum / seqsNum], acceptedNumI,
             tokenEachReqs_);
    }
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    PipeBarrier<PIPE_V>();
    ;
    // inputPositions += 1
    Adds(bufferLocal, bufferLocal, 1, elementNum);
    PipeBarrier<PIPE_V>();
    ;
    // seqLens = inputPositions + 1
    Adds(seqLensLocal, bufferLocal, 1, elementNum);
    PipeBarrier<PIPE_V>();
    ;
    Cast(inputPositionsLocalInt64, bufferLocal, RoundMode::CAST_NONE, elementNum);
    Cast(seqLensLocalInt64, seqLensLocal, RoundMode::CAST_NONE, elementNum);
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);

    buffer1.EnQue(inputPositionsLocalInt64);
    buffer2.EnQue(seqLensLocalInt64);
    tempQue_.EnQue(bufferLocal);
    buffer3.EnQue(acceptedNumLocalInt64);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::CopyOut(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> inputPositionsLocal = buffer1.DeQue<T>();
    LocalTensor<T> seqLensLocal = buffer2.DeQue<T>();
    // 搬运inputPositions、seqLens、slotMapping，shape相同，用同一个dataCopyParams
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(seqsNum), static_cast<uint32_t>(tokenEachReqs_ * sizeof(T)),
                                     0, 0, 0};
    if (align) {
        dataCopyParams.srcStride = 1;
    }
    int64_t offset = loop * perLoopSeqs_ * tokenEachReqs_;
    DataCopyPad(inputPositionsGm_[offset], inputPositionsLocal, dataCopyParams);
    DataCopyPad(seqLensGm_[offset], seqLensLocal, dataCopyParams);
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    buffer1.EnQue(inputPositionsLocal);
    buffer2.EnQue(seqLensLocal);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::ComputeSlotMapping(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> slotMappingLocalInt64 = buffer2.DeQue<T>();
    LocalTensor<int32_t> inputPositionsLocal = tempQue_.DeQue<int32_t>();
    LocalTensor<int32_t> bufferLocal = buffer3.DeQue<int32_t>();

    int64_t rowStride = Align(tokenEachReqs_, sizeof(T));
    if (align) {
        rowStride += INT64_ONE_BLOCK_NUM;
    }
    const int32_t elementNum = static_cast<int32_t>(seqsNum * rowStride);
    LocalTensor<int32_t> slotMappingLocal = outputInt32Buf_.Get<int32_t>();
    Cast(slotMappingLocal, slotMappingLocalInt64, RoundMode::CAST_NONE, elementNum);
    PipeBarrier<PIPE_V>();

    // q = inputPositions / blockSize：除数广播到 slotMappingLocal 复用暂存（向量除）
    Duplicate(slotMappingLocal, static_cast<int32_t>(blockSize_), elementNum);
    PipeBarrier<PIPE_V>();
    Div(bufferLocal, inputPositionsLocal, slotMappingLocal, elementNum);
    PipeBarrier<PIPE_V>();

    // flat 下标 = q + blockTablesStride * seq：从 bufferLocal(q) 逐行加行基址写入
    // slotMappingLocal（两者分离，避免 q 被后续运算覆盖——q×bs 误作 flat 的回归即源于此）
    for (int64_t i = 0; i < seqsNum; i++) {
        Adds(slotMappingLocal[i * rowStride], bufferLocal[i * rowStride], static_cast<int32_t>(blockTablesStride_ * i),
             static_cast<int32_t>(rowStride));
    }
    PipeBarrier<PIPE_V>();

    // mod = inputPositions - q * blockSize（q 此后不再需要，bufferLocal 原地转存 mod 供末段相加）
    Muls(bufferLocal, bufferLocal, static_cast<int32_t>(blockSize_), elementNum);
    PipeBarrier<PIPE_V>();
    Sub(bufferLocal, inputPositionsLocal, bufferLocal, elementNum);
    PipeBarrier<PIPE_V>();

    // gather blockTables[flat]：优先分块搬运 + 向量 Gather（int32 低 32 位字，与原实现的
    // int 截断同语义），越界 lane 经 valid01 掩码归零（保持 A5 防护：越界写 0、无 GM 越界读）；
    // 单行超出分块上限（超大 stride）时按行回退标量防护路径
    const int64_t blockTablesOffset = loop * perLoopSeqs_ * blockTablesStride_;
    const bool vectorPath = vectorGather_ &&
                            (blockTablesStride_ * static_cast<int64_t>(sizeof(T)) <= BT_CHUNK_CAP_BYTES);
    int64_t rowStart = 0;
    while (rowStart < seqsNum) {
        int64_t chunkRows = BT_CHUNK_CAP_BYTES / (blockTablesStride_ * static_cast<int64_t>(sizeof(T)));
        const int64_t lanesCap = GATHER_MAX_LANES / rowStride;
        if (lanesCap < chunkRows) {
            chunkRows = lanesCap;
        }
        if (seqsNum - rowStart < chunkRows) {
            chunkRows = seqsNum - rowStart;
        }
        if (vectorPath && chunkRows >= 1) {
            GatherChunkVector(slotMappingLocal, inputPositionsLocal, blockTablesOffset, rowStart, chunkRows, rowStride);
            rowStart += chunkRows;
        } else {
            GatherRowsScalar(slotMappingLocal, blockTablesOffset, rowStart, 1, rowStride);
            rowStart += 1;
        }
    }

    // slot = bt 值 * blockSize + mod（向量）
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    Muls(slotMappingLocal, slotMappingLocal, static_cast<int32_t>(blockSize_), elementNum);
    PipeBarrier<PIPE_V>();
    Add(slotMappingLocal, bufferLocal, slotMappingLocal, elementNum);
    PipeBarrier<PIPE_V>();
    Cast(slotMappingLocalInt64, slotMappingLocal, RoundMode::CAST_NONE, elementNum);
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);

    buffer2.EnQue(slotMappingLocalInt64);
    buffer3.EnQue(bufferLocal);
    tempQue_.FreeTensor(inputPositionsLocal);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::GatherChunkVector(const LocalTensor<int32_t>& lanesTensor,
                                                                   const LocalTensor<int32_t>& scratch,
                                                                   int64_t blockTablesOffset, int64_t rowStart,
                                                                   int64_t chunkRows, int64_t rowStride)
{
    const int64_t chunkElems = chunkRows * blockTablesStride_;
    const int32_t lanes = static_cast<int32_t>(chunkRows * rowStride);
    LocalTensor<int32_t> relSlice = lanesTensor[rowStart * rowStride];

    // 分块搬运 blockTables 行段（MTE2），队列 EnQue/DeQue 保证 MTE2→V 同步
    LocalTensor<T> btChunk = btChunkQue_.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(chunkElems * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(btChunk, blockTablesGm_[blockTablesOffset + rowStart * blockTablesStride_], copyParams, padParams);
    btChunkQue_.EnQue(btChunk);
    LocalTensor<T> btChunkV = btChunkQue_.DeQue<T>();
    LocalTensor<int32_t> btChunkI32 = btChunkV.template ReinterpretCast<int32_t>();
    LocalTensor<int32_t> validBuf = btChunkI32[BT_CHUNK_CAP_BYTES / static_cast<int32_t>(sizeof(int32_t))];

    // rel = flat - 行块基址（元素域）
    Subs(relSlice, relSlice, static_cast<int32_t>(rowStart * blockTablesStride_), lanes);
    PipeBarrier<PIPE_V>();

    // valid01 = 1 + (rel>>31) + ((n-1-rel)>>31)，n=chunkElems：rel∈[0,n) 为 1，越界为 0。
    // (n-1-rel) 经 Subs 取 u=rel-(n-1) 后乘 -1 还原，避免标量反向减法
    ShiftRight(validBuf, relSlice, static_cast<int32_t>(31), lanes);
    PipeBarrier<PIPE_V>();
    Subs(scratch, relSlice, static_cast<int32_t>(chunkElems - 1), lanes);
    PipeBarrier<PIPE_V>();
    Muls(scratch, scratch, static_cast<int32_t>(-1), lanes);
    PipeBarrier<PIPE_V>();
    ShiftRight(scratch, scratch, static_cast<int32_t>(31), lanes);
    PipeBarrier<PIPE_V>();
    Add(validBuf, validBuf, scratch, lanes);
    PipeBarrier<PIPE_V>();
    Adds(validBuf, validBuf, static_cast<int32_t>(1), lanes);
    PipeBarrier<PIPE_V>();

    // 偏移 = rel * valid01（越界→0，保证 Gather 读界内）换算字节后按 uint32 视图 gather
    Mul(scratch, relSlice, validBuf, lanes);
    PipeBarrier<PIPE_V>();
    Muls(scratch, scratch, static_cast<int32_t>(sizeof(T)), lanes);
    PipeBarrier<PIPE_V>();
    Gather(relSlice, btChunkI32, scratch.template ReinterpretCast<uint32_t>(), 0u, static_cast<uint32_t>(lanes));
    PipeBarrier<PIPE_V>();

    // 越界 lane 归零（A5 防护语义：越界写 0）
    Mul(relSlice, relSlice, validBuf, lanes);
    PipeBarrier<PIPE_V>();

    btChunkQue_.FreeTensor(btChunkV);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::GatherRowsScalar(const LocalTensor<int32_t>& lanesTensor,
                                                                  int64_t blockTablesOffset, int64_t rowStart,
                                                                  int64_t rowCount, int64_t rowStride)
{
    // 标量防护路径（超大 stride 单行超出分块上限时逐行回退）：与原 A5 实现一致——
    // 按核内视图长度判界，越界写 0，不发生 GM 越界读
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const int64_t seqOffset = blockIdx_ * perCoreSeqs_;
    const int64_t btViewLen = (numSeqs_ - seqOffset) * blockTablesStride_;
    for (int64_t i = rowStart; i < rowStart + rowCount; ++i) {
        for (int64_t j = 0; j < tokenEachReqs_; ++j) {
            const int64_t index = i * rowStride + j;
            const int64_t offset = lanesTensor.GetValue(index);
            int32_t v = 0;
            if (offset >= 0 && blockTablesOffset + offset < btViewLen) {
                v = static_cast<int32_t>(blockTablesGm_[blockTablesOffset].GetValue(offset));
            }
            lanesTensor.SetValue(index, v);
        }
    }
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::CopyOutSlotMapping(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> slotMappingLocal = buffer2.DeQue<T>();
    int elementNum = seqsNum * tokenEachReqs_;
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(seqsNum), static_cast<uint32_t>(tokenEachReqs_ * sizeof(T)),
                                     0, 0, 0};
    if (align) {
        dataCopyParams.srcStride = 1;
    }
    int64_t offset = loop * perLoopSeqs_ * tokenEachReqs_;
    DataCopyPad(slotMappingGm_[offset], slotMappingLocal, dataCopyParams);
    SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    buffer2.EnQue(slotMappingLocal);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::CopyInInputTokens(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> sampledTokenIdsLocal = buffer1.DeQue<T>();
    LocalTensor<T> specTokenLocal = buffer2.DeQue<T>();

    // 搬运sampledTokenIds，其第2维是specNum+1
    int64_t offset = loop * perLoopSeqs_ * tokenEachReqs_;
    DataCopyExtParams sampledTokenIdsDataCopyParams{static_cast<uint16_t>(seqsNum),
                                                    static_cast<uint32_t>(tokenEachReqs_ * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> sampledTokenIdsDataCopyPadParams{false, 0, 0, 0};
    DataCopyPad(sampledTokenIdsLocal, sampledTokenIdsGm_[offset], sampledTokenIdsDataCopyParams,
                sampledTokenIdsDataCopyPadParams);

    // 搬运specToken，其第2维是specNum
    offset = loop * perLoopSeqs_ * specNum_;
    DataCopyExtParams specTokenDataCopyParams{static_cast<uint16_t>(seqsNum),
                                              static_cast<uint32_t>(specNum_ * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> specTokenDataCopyPadParams{false, 0, 0, 0};
    DataCopyPad(specTokenLocal, specTokenGm_[offset], specTokenDataCopyParams, specTokenDataCopyPadParams);

    buffer1.EnQue(sampledTokenIdsLocal);
    buffer2.EnQue(specTokenLocal);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::ComputeInputTokens(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> sampledTokenIdsLocalInt64 = buffer1.DeQue<T>();
    LocalTensor<T> lastTokensInt64 = buffer3.DeQue<T>();

    LocalTensor<float> sampledTokenIdsLocalFp32 = sampledTokenIdsBuf_.Get<float>();
    uint64_t stride = Align(tokenEachReqs_, sizeof(T));
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    for (uint64_t i = 0; i < seqsNum; ++i) {
        // sampledTokenIds末尾补-1
        Cast(sampledTokenIdsLocalFp32, sampledTokenIdsLocalInt64[i * stride], RoundMode::CAST_RINT, tokenEachReqs_);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        sampledTokenIdsLocalFp32.SetValue(tokenEachReqs_, -1);
        LocalTensor<float> temp = sampledTokenIdsLocalFp32;
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        // 取出sampledTokenIds一行的第一个-1的索引，将lastTokens存放在bufferLocal中
        ReduceMin(temp, temp, temp, specNum_ + 2, true);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        float tempIndex = temp.GetValue(1);
        uint32_t minIndex = *reinterpret_cast<uint32_t*>(&tempIndex);
        // bufferLocal存放的是lastTokens；行首即为-1表示该request无接受token，lastToken为-1
        int64_t lastToken = -1;
        if (minIndex != 0) {
            lastToken = sampledTokenIdsLocalInt64.GetValue(i * stride + minIndex - 1);
        }
        lastTokensInt64.SetValue(Align(1, sizeof(T)) * i, lastToken);
        PipeBarrier<PIPE_V>();
        ;
    }
    // lastTokens 由标量（S 管线）写入，随后在 CopyOutInputTokens 中经 MTE3 拷出，
    // 队列事件不覆盖 S→MTE3 依赖，需显式同步（参照 layer_norm_v4_single_read.h 同步范式）
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    buffer3.EnQue(lastTokensInt64);
    buffer1.FreeTensor(sampledTokenIdsLocalInt64);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::CopyOutInputTokens(int64_t loop, int64_t seqsNum)
{
    LocalTensor<T> specTokenLocal = buffer2.DeQue<T>();
    LocalTensor<T> lastTokensLocal = buffer3.DeQue<T>();
    // 搬运lastToken到inputTokens的第1列
    int64_t offset = loop * perLoopSeqs_ * tokenEachReqs_;
    DataCopyExtParams lastTokenDataCopyParams{static_cast<uint16_t>(seqsNum), static_cast<uint32_t>(sizeof(T)), 0,
                                              static_cast<uint32_t>((specNum_) * sizeof(T)), 0};
    DataCopyPad(inputTokensGm_[offset], lastTokensLocal, lastTokenDataCopyParams);

    // // 搬运specToke到inputTokens的后specNum列
    DataCopyExtParams specTokenDataCopyParams{static_cast<uint16_t>(seqsNum),
                                              static_cast<uint32_t>(specNum_ * sizeof(T)), 0,
                                              static_cast<uint32_t>(sizeof(T)), 0};
    DataCopyPad(inputTokensGm_[offset + 1], specTokenLocal, specTokenDataCopyParams);

    buffer2.FreeTensor(specTokenLocal);
    buffer3.FreeTensor(lastTokensLocal);
}

template <typename T>
__aicore__ inline void KernelAdvanceStepSpec<T>::Process()
{
    // 每个循环处理perLoopSeqs_行
    int64_t i = 0;
    for (; i < curCoreLoopNum_; i++) {
        CopyIn(i, perLoopSeqs_);
        Compute(i, perLoopSeqs_);
        CopyOut(i, perLoopSeqs_);
        ComputeSlotMapping(i, perLoopSeqs_);
        CopyOutSlotMapping(i, perLoopSeqs_);
        CopyInInputTokens(i, perLoopSeqs_);
        ComputeInputTokens(i, perLoopSeqs_);
        CopyOutInputTokens(i, perLoopSeqs_);
    }
    if (lastLoopSeqs_ > 0) {
        CopyIn(i, lastLoopSeqs_);
        Compute(i, lastLoopSeqs_);
        CopyOut(i, lastLoopSeqs_);
        ComputeSlotMapping(i, lastLoopSeqs_);
        CopyOutSlotMapping(i, lastLoopSeqs_);
        CopyInInputTokens(i, lastLoopSeqs_);
        ComputeInputTokens(i, lastLoopSeqs_);
        CopyOutInputTokens(i, lastLoopSeqs_);
    }
}
} // namespace AdvanceStepNs
#endif // ADVANCE_STEP_SPEC_H
