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
 * \file mlp_embedding_grad.h
 * \brief MlpEmbeddingGrad kernel 实现：按 unique id 聚合上游梯度，累加写回词表梯度
 */

#ifndef _MLP_EMBEDDING_GRAD_H_
#define _MLP_EMBEDDING_GRAD_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace EmbeddingGrad {

__aicore__ __inline__ uint32_t Ceil(uint32_t num1, uint32_t num2)
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

template <typename inType, typename idxType>
class MlpEmbeddingGrad {
public:
    __aicore__ MlpEmbeddingGrad(const MlpEmbeddingGradTilingData& tiling) : tiling_(tiling) {}

    __aicore__ void Init(GM_ADDR gradIn, GM_ADDR gradOut, GM_ADDR workspace)
    {
        gradInGm_.SetGlobalBuffer((__gm__ inType*)gradIn);
        gradOutGm_.SetGlobalBuffer((__gm__ inType*)gradOut);
        workspaceGm_.SetGlobalBuffer((__gm__ float*)workspace);

        //  init ub space
        pipe_.InitBuffer(ubBuffer, MAX_UB_USR_SPACE);

        // get block id
        block_idx_ = GetBlockIdx();

        // 输出梯度清零: 只需要做一次
        auto outRowsPerCore = (block_idx_ >= tiling_.outFormerCoreNum ? tiling_.outTailRowSplit : tiling_.outRowSplit);
        auto outCuRows = block_idx_ * tiling_.outRowSplit;
        if (block_idx_ > tiling_.outFormerCoreNum) {
            outCuRows = tiling_.outRowSplit * tiling_.outFormerCoreNum +
                        (block_idx_ - tiling_.outFormerCoreNum) * tiling_.outTailRowSplit;
        }
        InitOutput<inType>(gradOutGm_[outCuRows * tiling_.cols], outRowsPerCore * tiling_.cols, 0);

        // some alignments
        byteOneRow_ = tiling_.cols * sizeof(float);
        byteOneRowAligned_ = (byteOneRow_ + 512 - 1) / 512 * 512;                                // 对齐到512Byte
        colsAligned_ = (tiling_.cols + BLOCK_INPUT_NUM - 1) / BLOCK_INPUT_NUM * BLOCK_INPUT_NUM; // cols align to 32B
        colsFp32Aligned_ = (tiling_.cols + BLOCK_FLOAT_NUM - 1) / BLOCK_FLOAT_NUM *
                           BLOCK_FLOAT_NUM; // cols align to 32B

        // workspace offsets
        workspaceOffset_ = block_idx_ * (byteOneRowAligned_ / sizeof(float));
        tokenOffsetPing_ = tiling_.usedCoreNum * (byteOneRowAligned_ / sizeof(float));
        tokenOffsetPong_ = tokenOffsetPing_ + 1 * (byteOneRowAligned_ / sizeof(float));

        // 更新总token数量，便于确定chunk信息
        totalTokenNum_ = tiling_.indiceRows;

        // col slice info
        colChunkNum_ = Ceil(tiling_.cols, COL_CHUNK_SIZE);
        tailCols_ = tiling_.cols - (colChunkNum_ - 1) * COL_CHUNK_SIZE;

        SyncAll<true>();
    }

    __aicore__ void PreProcess(GM_ADDR sortedIndex, GM_ADDR indice)
    {
        // 更新输入tensor指针位置
        sortedIndexGm_.SetGlobalBuffer((__gm__ idxType*)sortedIndex);
        indiceGm_.SetGlobalBuffer((__gm__ idxType*)indice);

        ////// 计算unique id数量 //////
        // 把sortedIndex搬入到ub
        indiceRowsAligned_ = (indiceRows_ + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;
        sortedIndexUB_ = ubBuffer.GetWithOffset<idxType>(indiceRowsAligned_, 0);
        DataCopyPad(sortedIndexUB_, sortedIndexGm_,
                    {static_cast<uint16_t>(1), static_cast<uint32_t>(indiceRows_ * sizeof(idxType)),
                     /*srcStride*/ 0, /*dstStride*/ 0, 0},
                    {true, 0, static_cast<uint8_t>((indiceRowsAligned_ - indiceRows_)), -1});
        SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

        // 当前chunk的第一个token id
        idxType curId = sortedIndexUB_.GetValue(0);

        // 更新当前chunk第一个和最后一个token id
        curChunkFirstTokenId_ = curId;
        curChunkLastTokenId_ = sortedIndexUB_.GetValue(indiceRows_ - 1);

        int uniqueIdNum = 1;
        int nextId = -1;
        for (int i = 1; i < indiceRows_; ++i) {
            nextId = sortedIndexUB_.GetValue(i);
            if (nextId != curId) {
                ++uniqueIdNum;
                curId = nextId;
            }
        }

        ////// 计算每个unique id起始位置&终止位置 //////
        ubOffset_ = indiceRowsAligned_ * sizeof(idxType);
        auto uniqueIdNumAligned = (uniqueIdNum + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;
        uniqueIdUB_ = ubBuffer.GetWithOffset<idxType>(uniqueIdNumAligned, ubOffset_);

        ubOffset_ += uniqueIdNumAligned * sizeof(idxType);
        auto uniqueIdNumAdd1Aligned = ((uniqueIdNum + 1) + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;
        uniqueIdNumCumSumUB_ = ubBuffer.GetWithOffset<idxType>(uniqueIdNumAdd1Aligned, ubOffset_);

        curId = sortedIndexUB_.GetValue(0);
        int curIdNum = 1; // 当前id的个数
        nextId = -1;
        int idNumCumSum = 0;   // 累计id数量
        int uniqueIdIndex = 0; // 独立id的index， 0,1,2...(uniqueIdNum-1)
        uniqueIdNumCumSumUB_.SetValue(0, static_cast<idxType>(idNumCumSum));

        for (int i = 1; i < indiceRows_; ++i) {
            nextId = sortedIndexUB_.GetValue(i);
            if (nextId != curId) {
                idNumCumSum += curIdNum;
                uniqueIdUB_.SetValue(uniqueIdIndex, static_cast<idxType>(curId));
                uniqueIdNumCumSumUB_.SetValue(uniqueIdIndex + 1, static_cast<idxType>(idNumCumSum));
                curId = nextId;
                curIdNum = 1;
                ++uniqueIdIndex;
            } else {
                ++curIdNum;
            }
        }

        idNumCumSum += curIdNum;
        uniqueIdUB_.SetValue(uniqueIdIndex, static_cast<idxType>(curId));
        uniqueIdNumCumSumUB_.SetValue(uniqueIdIndex + 1, static_cast<idxType>(idNumCumSum));
        uniqueIdNum_ = uniqueIdNum;

        // 判断能否开启token 0优化
        zeroNum_ = uniqueIdNumCumSumUB_.GetValue(1) - uniqueIdNumCumSumUB_.GetValue(0);
        if ((uniqueIdUB_.GetValue(0) == 0) && (zeroNum_ >= tiling_.usedCoreNum) && (tiling_.optZero == 1)) {
            optZero_ = true;
        } else {
            optZero_ = false;
        }

        // 更新下ub offset，用于创建lhs和rhs tensor
        ubOffset_ += uniqueIdNumAdd1Aligned * sizeof(idxType);
        lhsUB_ = ubBuffer.GetWithOffset<inType>(COL_CHUNK_SIZE, ubOffset_);

        ubOffset_ += COL_CHUNK_SIZE * sizeof(inType);
        rhsUB_ = ubBuffer.GetWithOffset<inType>(COL_CHUNK_SIZE, ubOffset_);

        ubOffset_ += COL_CHUNK_SIZE * sizeof(inType);
        lhsUBFp32_ = ubBuffer.GetWithOffset<float>(COL_CHUNK_SIZE, ubOffset_);

        ubOffset_ += COL_CHUNK_SIZE * sizeof(float);
        rhsUBFp32_ = ubBuffer.GetWithOffset<float>(COL_CHUNK_SIZE, ubOffset_);

        SyncAll<true>();
    }

    __aicore__ void ProcessZeroID()
    {
        ////// 对token id=0进行特殊处理 //////
        if (optZero_) {
            // split info
            int zeroRowsPerCoreTiling = Ceil(zeroNum_, tiling_.usedCoreNum);
            int zeroTailRowsPerCoreTiling = zeroRowsPerCoreTiling - 1;
            int zeroTailCoreNum = zeroRowsPerCoreTiling * tiling_.usedCoreNum - zeroNum_;
            int zeroFormerCoreNum = tiling_.usedCoreNum - zeroTailCoreNum;
            validCoreNum_ = zeroTailRowsPerCoreTiling == 0 ? zeroFormerCoreNum : tiling_.usedCoreNum;

            // rows per core
            int zeroRowsPerCore = block_idx_ >= zeroFormerCoreNum ? zeroTailRowsPerCoreTiling : zeroRowsPerCoreTiling;
            auto zeroRowsPerCoreAligned = (zeroRowsPerCore + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;

            auto zeroCuRows = block_idx_ * zeroRowsPerCoreTiling;
            if (block_idx_ > zeroFormerCoreNum) {
                zeroCuRows = zeroFormerCoreNum * zeroRowsPerCoreTiling +
                             (block_idx_ - zeroFormerCoreNum) * zeroTailRowsPerCoreTiling;
            }

            // 搬入index tensor(复用sortedIndex空间)
            DataCopyPad(sortedIndexUB_, indiceGm_[zeroCuRows],
                        {static_cast<uint16_t>(1), static_cast<uint32_t>(zeroRowsPerCore * sizeof(idxType)),
                         /*srcStride*/ 0, /*dstStride*/ 0, 0},
                        {true, 0, static_cast<uint8_t>((zeroRowsPerCoreAligned - zeroRowsPerCore)), -1});

            SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

            // 一行slice成多份，分次搬入 & 计算 & 搬出
            for (int colChunkIdx = 0; colChunkIdx < colChunkNum_; ++colChunkIdx) {
                auto realCols = (colChunkIdx == colChunkNum_ - 1 ? tailCols_ : COL_CHUNK_SIZE);
                auto realColsAligned = (realCols + BLOCK_INPUT_NUM - 1) / BLOCK_INPUT_NUM * BLOCK_INPUT_NUM;
                auto realColsFp32Aligned = (realCols + BLOCK_FLOAT_NUM - 1) / BLOCK_FLOAT_NUM * BLOCK_FLOAT_NUM;
                auto cuCols = colChunkIdx * COL_CHUNK_SIZE;
                do {
                    // 如果对应核没有分配到任务，不做后续内容
                    // optZero_=True保证了所有core都会分到1个zero token，所以这里实际不会起作用
                    if (zeroRowsPerCore <= 0) {
                        break;
                    }
                    // lhs = lhs + rhs
                    // 搬入首行
                    auto lhsRowId = sortedIndexUB_.GetValue(0);
                    DataCopyPad(lhsUB_, gradInGm_[lhsRowId * tiling_.cols + cuCols],
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(inType)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                {true, 0, static_cast<uint8_t>((realColsAligned - realCols)), 0});

                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                    // bf16转float，910B仅支持CAST_NONE
                    Cast(lhsUBFp32_, lhsUB_, RoundMode::CAST_NONE, realColsAligned);

                    if (block_idx_ == 0 && curChunkFirstTokenId_ == lastChunkLastTokenId_) {
                        // 这里复用rhs空间
                        auto offset = ((chunkIdx_ % 2 == 0) ? tokenOffsetPong_ : tokenOffsetPing_);
                        DataCopyPad(rhsUBFp32_, workspaceGm_[offset + cuCols],
                                    {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(float)),
                                     /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                    {true, 0, static_cast<uint8_t>((realColsFp32Aligned - realCols)), 0});

                        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                        PipeBarrier<PIPE_V>();
                        Add(lhsUBFp32_, rhsUBFp32_, lhsUBFp32_, realColsAligned);
                    }

                    // if necessary, load rhs、do lhs = lhs + rhs
                    for (int loopIdx = 1; loopIdx < zeroRowsPerCore; ++loopIdx) {
                        if (loopIdx > 1) {
                            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                        }
                        // load rhs
                        auto rhsRowId = sortedIndexUB_.GetValue(loopIdx);
                        DataCopyPad(rhsUB_, gradInGm_[rhsRowId * tiling_.cols + cuCols],
                                    {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(inType)),
                                     /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                    {true, 0, static_cast<uint8_t>((realColsAligned - realCols)), 0});

                        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                        PipeBarrier<PIPE_V>();
                        Cast(rhsUBFp32_, rhsUB_, RoundMode::CAST_NONE, realColsAligned);

                        PipeBarrier<PIPE_V>();
                        Add(lhsUBFp32_, lhsUBFp32_, rhsUBFp32_, realColsAligned);
                        if (loopIdx < zeroRowsPerCore - 1) {
                            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    // save add result to workspace
                    DataCopyPad(workspaceGm_[workspaceOffset_ + cuCols], lhsUBFp32_,
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(float)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0});
                } while (0);

                // 这里需要全核同步，等待所有核都把结果写入到workspace
                SyncAll<true>();

                ////// 核0 load workspace结果，进行二次reduce sum //////
                if (block_idx_ == 0) {
                    // 复用上面创建的lhs、rhs ub
                    // 读入首行
                    DataCopyPad(lhsUBFp32_, workspaceGm_[cuCols],
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(float)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                {true, 0, static_cast<uint8_t>((realColsFp32Aligned - realCols)), 0});
                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                    // if necessary, load rhs、do lhs = lhs + rhs
                    for (int loopIdx = 1; loopIdx < validCoreNum_; ++loopIdx) {
                        if (loopIdx > 1) {
                            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                        }
                        // load rhs
                        DataCopyPad(rhsUBFp32_, workspaceGm_[loopIdx * (byteOneRowAligned_ / sizeof(float)) + cuCols],
                                    {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(float)),
                                     /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                    {true, 0, static_cast<uint8_t>((realColsFp32Aligned - realCols)), 0});

                        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                        Add(lhsUBFp32_, lhsUBFp32_, rhsUBFp32_, realColsAligned);
                        if (loopIdx < validCoreNum_ - 1) {
                            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(lhsUB_, lhsUBFp32_, RoundMode::CAST_RINT,
                         realColsAligned); // CAST_RINT模式可以和原生embedding grad算子精度对齐
                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    // save lhs to output
                    DataCopyPad(gradOutGm_[cuCols], lhsUB_,
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(inType)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0});
                    // mean while, save lhs_fp32 to workspace for next chunk
                    auto offset = ((chunkIdx_ % 2 == 0) ? tokenOffsetPing_ : tokenOffsetPong_);
                    DataCopyPad(workspaceGm_[offset + cuCols], lhsUBFp32_,
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(float)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0});
                }
                // 确保核内所有流水都完成
                pipe_barrier(PIPE_ALL);
                // 完成了核0的单独reduce，全核同步一下
                SyncAll<true>();
            } // for each col chunk
        } // if hasZero
    }

    __aicore__ void PorcessOtherID()
    {
        auto idNum = optZero_ ? uniqueIdNum_ - 1 : uniqueIdNum_;
        auto idOffset = optZero_ ? 1 : 0;
        auto idPerCoreTiling = Ceil(idNum, tiling_.usedCoreNum);
        auto idTailPerCoreTiling = idPerCoreTiling - 1;
        auto tailCoreNum = idPerCoreTiling * tiling_.usedCoreNum - idNum;
        auto formerCoreNum = tiling_.usedCoreNum - tailCoreNum;
        validCoreNum_ = idTailPerCoreTiling == 0 ? formerCoreNum : tiling_.usedCoreNum;

        // rows per core
        auto idNumPerCore = block_idx_ >= formerCoreNum ? idTailPerCoreTiling : idPerCoreTiling;

        auto idCuNum = block_idx_ * idPerCoreTiling;
        if (block_idx_ > formerCoreNum) {
            idCuNum = formerCoreNum * idPerCoreTiling + (block_idx_ - formerCoreNum) * idTailPerCoreTiling;
        }

        // 一行slice成多份，分次搬入 & 计算 & 搬出
        for (int colChunkIdx = 0; colChunkIdx < colChunkNum_; ++colChunkIdx) {
            auto realCols = (colChunkIdx == colChunkNum_ - 1 ? tailCols_ : COL_CHUNK_SIZE);
            auto realColsAligned = (realCols + BLOCK_INPUT_NUM - 1) / BLOCK_INPUT_NUM * BLOCK_INPUT_NUM;
            auto realColsFp32Aligned = (realCols + BLOCK_FLOAT_NUM - 1) / BLOCK_FLOAT_NUM * BLOCK_FLOAT_NUM;
            auto cuCols = colChunkIdx * COL_CHUNK_SIZE;

            do {
                // 如果对应核没有分配到任务，不做后续内容
                if (idNumPerCore <= 0) {
                    break;
                }

                for (int i = 0; i < idNumPerCore; ++i) {
                    if (i > 0) {
                        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
                    }

                    auto rowIdx = idOffset + idCuNum + i;
                    auto tokenValue = uniqueIdUB_.GetValue(rowIdx);
                    auto tokenStartPos = uniqueIdNumCumSumUB_.GetValue(rowIdx);
                    auto tokenEndPos = uniqueIdNumCumSumUB_.GetValue(rowIdx + 1);
                    auto tokenCount = tokenEndPos - tokenStartPos;
                    auto tokenCountAligned = (tokenCount + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;

                    // 搬入index tensor(复用sortedIndex空间)
                    DataCopyPad(sortedIndexUB_, indiceGm_[tokenStartPos],
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(tokenCount * sizeof(idxType)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                {true, 0, static_cast<uint8_t>((tokenCountAligned - tokenCount)), -1});
                    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
                    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

                    // lhs = lhs + rhs
                    // 搬入首行
                    auto lhsRowId = sortedIndexUB_.GetValue(0);
                    DataCopyPad(lhsUB_, gradInGm_[lhsRowId * tiling_.cols + cuCols],
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(inType)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                {true, 0, static_cast<uint8_t>((realColsAligned - realCols)), 0});

                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                    Cast(lhsUBFp32_, lhsUB_, RoundMode::CAST_NONE, realColsAligned);

                    // 1. 当optZero_为true并且走到这里时，说明当前chunk有token 0和其他值，core
                    // 0在这里只需要处理其他值，不会存在load上一个chunk last token sum的动作
                    // 2. 当optZero_为false并且走到这里时：
                    // 2.1 当前chunk没有token 0， core 0可能需要load上一个chunk结果
                    // 2.2 当前chunk有token 0, core 0还是可能需要load上一个chunk结果
                    if (optZero_ == false && block_idx_ == 0 &&
                        /*core0在处理第0个token时*/ i == 0 && curChunkFirstTokenId_ == lastChunkLastTokenId_) {
                        // 这里复用rhs空间
                        auto offset = ((chunkIdx_ % 2 == 0) ? tokenOffsetPong_ : tokenOffsetPing_);
                        DataCopyPad(rhsUBFp32_, workspaceGm_[offset + cuCols],
                                    {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(float)),
                                     /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                    {true, 0, static_cast<uint8_t>((realColsFp32Aligned - realCols)), 0});
                        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                        PipeBarrier<PIPE_V>();
                        Add(lhsUBFp32_, rhsUBFp32_, lhsUBFp32_, realColsAligned);
                    }

                    // if necessary, load rhs、do lhs = lhs + rhs
                    for (int loopIdx = 1; loopIdx < tokenCount; ++loopIdx) {
                        if (loopIdx > 1) {
                            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                        }
                        // load rhs
                        auto rhsRowId = sortedIndexUB_.GetValue(loopIdx);
                        DataCopyPad(rhsUB_, gradInGm_[rhsRowId * tiling_.cols + cuCols],
                                    {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(inType)),
                                     /*srcStride*/ 0, /*dstStride*/ 0, 0},
                                    {true, 0, static_cast<uint8_t>((realColsAligned - realCols)), 0});

                        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                        PipeBarrier<PIPE_V>();
                        Cast(rhsUBFp32_, rhsUB_, RoundMode::CAST_NONE, realColsAligned);

                        PipeBarrier<PIPE_V>();
                        Add(lhsUBFp32_, lhsUBFp32_, rhsUBFp32_, realColsAligned);
                        if (loopIdx < tokenCount - 1) {
                            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(lhsUB_, lhsUBFp32_, RoundMode::CAST_RINT,
                         realColsAligned); // CAST_RINT模式可以和原生embedding grad算子精度对齐

                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

                    // save add result to output
                    DataCopyPad(gradOutGm_[tokenValue * tiling_.cols + cuCols], lhsUB_,
                                {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(inType)),
                                 /*srcStride*/ 0, /*dstStride*/ 0, 0});

                    // 最后一个有效core在处理最后一个token时，把fp32累加结果写入workspace
                    if ((block_idx_ == validCoreNum_ - 1) && (i == idNumPerCore - 1)) {
                        auto offset = ((chunkIdx_ % 2 == 0) ? tokenOffsetPing_ : tokenOffsetPong_);
                        DataCopyPad(workspaceGm_[offset + cuCols], lhsUBFp32_,
                                    {static_cast<uint16_t>(1), static_cast<uint32_t>(realCols * sizeof(float)),
                                     /*srcStride*/ 0, /*dstStride*/ 0, 0});
                    }

                    if (i < idNumPerCore - 1) {
                        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
                    }
                }
            } while (0);
            // 确保核内所有流水都完成
            pipe_barrier(PIPE_ALL);
            SyncAll<true>();
        } // for each col chunk
    }

    __aicore__ void Process()
    {
        ProcessZeroID();
        PorcessOtherID();
        // 当前row chunk完成计算后，需要更新token id
        lastChunkLastTokenId_ = curChunkLastTokenId_;
    }

    __aicore__ void DoEmbeddingGrad(GM_ADDR sortedIndex, GM_ADDR indice, GM_ADDR gradIn, GM_ADDR gradOut,
                                    GM_ADDR workspace)
    {
        // only vector can go through
        if (g_coreType == AIC) {
            return;
        }

        Init(gradIn, gradOut, workspace);

        auto chunkNum = Ceil(totalTokenNum_, CHUNK_SIZE);
        auto tmpChunkSize = totalTokenNum_ % CHUNK_SIZE;
        auto lastLoopChunkSize = (tmpChunkSize == 0 ? CHUNK_SIZE : tmpChunkSize);

        auto orgSortedIndex = sortedIndex;
        auto orgIndice = indice;

        for (int chunkIdx = 0; chunkIdx < chunkNum; ++chunkIdx) {
            // 更新当前chunk id
            chunkIdx_ = chunkIdx;

            // 更新每个chunk的token数量
            indiceRows_ = (chunkIdx == chunkNum - 1 ? lastLoopChunkSize : CHUNK_SIZE);

            // 把输入tensor指向当前chunk位置
            auto cuChunkSize = chunkIdx * CHUNK_SIZE;
            sortedIndex = orgSortedIndex + cuChunkSize * sizeof(idxType) / sizeof(uint8_t);
            indice = orgIndice + cuChunkSize * sizeof(idxType) / sizeof(uint8_t);

            PreProcess(sortedIndex, indice);

            Process();
        }
    }

private:
    TPipe pipe_;

    const MlpEmbeddingGradTilingData& tiling_;

    // gm tensor
    GlobalTensor<idxType> sortedIndexGm_;
    GlobalTensor<idxType> indiceGm_;
    GlobalTensor<inType> gradInGm_;
    GlobalTensor<inType> gradOutGm_;
    GlobalTensor<float> workspaceGm_;

    // ub tensor
    TBuf<> ubBuffer;
    LocalTensor<inType> lhsUB_;
    LocalTensor<inType> rhsUB_;
    LocalTensor<float> lhsUBFp32_;
    LocalTensor<float> rhsUBFp32_;

    // core id
    uint32_t block_idx_;

    // indice rows
    uint32_t totalTokenNum_;
    uint32_t indiceRows_;
    uint32_t indiceRowsAligned_;

    // zero token info
    bool optZero_;
    int zeroNum_;
    int validCoreNum_;

    // token summary info
    LocalTensor<idxType> sortedIndexUB_;
    LocalTensor<idxType> uniqueIdUB_;
    LocalTensor<idxType> uniqueIdNumCumSumUB_;
    uint32_t uniqueIdNum_;

    // some consts
    const uint32_t BLOCK_BYTES = 32;
    const uint32_t INPUT_BYTES = 2;
    const uint32_t IDX_BYTES = sizeof(idxType);
    const uint32_t BLOCK_INPUT_NUM = BLOCK_BYTES / INPUT_BYTES;
    const uint32_t BLOCK_FLOAT_NUM = BLOCK_BYTES / sizeof(float);
    const uint32_t BLOCK_IDX_NUM = BLOCK_BYTES / IDX_BYTES;
    const uint32_t MAX_UB_USR_SPACE = 184 * 1024; // 184kb max for user
    const uint32_t CHUNK_SIZE = 8192;             // process CHUNK_SIZE tokens per loop
    const uint32_t COL_CHUNK_SIZE = 5120;

    // workspace info
    uint32_t workspaceOffset_;
    uint32_t tokenOffsetPing_;
    uint32_t tokenOffsetPong_;
    uint32_t byteOneRow_;
    uint32_t byteOneRowAligned_;

    // ub info
    uint32_t ubOffset_;

    // chunk头尾id信息
    idxType lastChunkLastTokenId_ = -1;
    idxType curChunkFirstTokenId_ = -1;
    idxType curChunkLastTokenId_ = -1;
    uint32_t chunkIdx_ = 0;

    // some alignments
    uint32_t colsAligned_;
    uint32_t colsFp32Aligned_;

    // cols slice info
    uint32_t colChunkNum_;
    uint32_t tailCols_;
    // uint32_t tailColsAligned_;
    // uint32_t tailColsFp32Aligned_;

    // sync events
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_S>());
    event_t eventIdSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::S_MTE3>());
    event_t eventIdMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_S>());
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE2>());
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
};
} // namespace EmbeddingGrad

#endif // _MLP_EMBEDDING_GRAD_H_
