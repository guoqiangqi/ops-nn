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
 * \file gather_backward_stable.h
 * \brief MlpGatherBackward kernel 实现：topk>1 时按索引聚合上游梯度，topk==1 时直接回填
 */
#ifndef _GATHER_BACKWARD_STABLE_H_
#define _GATHER_BACKWARD_STABLE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace GatherBackward {

template <typename inType, typename idxType>
class GatherBwdStable {
public:
    __aicore__ inline GatherBwdStable(const GatherBackwardTilingData& tiling, TPipe* pipeIn)
        : tiling_(tiling), pipe_(pipeIn)
    {}

    __aicore__ inline ~GatherBwdStable()
    {
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(vToMte2[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(mte2ToV[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);
    }

    __aicore__ inline void DoGatherBwd(GM_ADDR grady, GM_ADDR idx, GM_ADDR gradx, GM_ADDR workspace)
    {
        if (tiling_.topk == 1) {
            ProcessNoReduce(grady, idx, gradx, workspace);
        } else {
            Init(grady, idx, gradx, workspace);
            Process();
        }
    }

    __aicore__ inline void ProcessNoReduce(GM_ADDR grady, GM_ADDR idx, GM_ADDR gradx, GM_ADDR workspace)
    {
        // only vector can go through
        if (g_coreType == AIC) {
            return;
        }

        inputGm_.SetGlobalBuffer((__gm__ inType*)grady);
        outputGm_.SetGlobalBuffer((__gm__ inType*)gradx);
        idxGm_.SetGlobalBuffer((__gm__ idxType*)idx);

        // get block id
        block_idx_ = GetBlockIdx();

        // get rows for this core
        rowsPerCore_ = tiling_.outRowSplit;
        if (block_idx_ >= tiling_.outFormerCoreNum) {
            rowsPerCore_ = tiling_.outTailRowSplit;
        }
        rowsPerCoreAligned_ = (rowsPerCore_ + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;
        // calc cumulative rows
        cuRows_ = block_idx_ * tiling_.outRowSplit;
        if (block_idx_ > tiling_.outFormerCoreNum) {
            cuRows_ = tiling_.outRowSplit * tiling_.outFormerCoreNum +
                      (block_idx_ - tiling_.outFormerCoreNum) * tiling_.outTailRowSplit;
        }

        const uint32_t idxChunkSize = tiling_.idxChunkSize;
        colsAligned_ = (tiling_.cols + BLOCK_INPUT_NUM - 1) / BLOCK_INPUT_NUM * BLOCK_INPUT_NUM;

#ifdef PROCESS_NO_REDUCE_OPT
        // db idx（批间预取）+  db lhs（行间流水）
        pipe_->InitBuffer(idxBuf_, 2 * idxChunkSize * sizeof(idxType));
        LocalTensor<idxType> idxUBBase = idxBuf_.Get<idxType>(2 * idxChunkSize);
        LocalTensor<idxType> idxUB[2] = {idxUBBase[0], idxUBBase[idxChunkSize]};

        pipe_->InitBuffer(lhsBuf_, 2 * colsAligned_ * sizeof(inType));
        LocalTensor<inType> lhsUBBase = lhsBuf_.Get<inType>(2 * colsAligned_);
        LocalTensor<inType> lhsUB[2] = {lhsUBBase[0], lhsUBBase[colsAligned_]};

        // 预取第 0 批 idx
        uint32_t processed = 0;
        uint32_t curIdxBuf = 0;
        {
            uint32_t batchLen0 = (idxChunkSize < rowsPerCore_) ? idxChunkSize : rowsPerCore_;
            uint32_t batchLen0Aligned = (batchLen0 + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;
            DataCopyPad(idxUB[0], idxGm_[cuRows_], {1, batchLen0 * (uint32_t)sizeof(idxType), 0, 0, 0},
                        {true, 0, (uint8_t)(batchLen0Aligned - batchLen0), 0});
            SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        }

        // lhs double buffer 的 MTE3_MTE2
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[1]);

        while (processed < rowsPerCore_) {
            uint32_t batchLen = (idxChunkSize < rowsPerCore_ - processed) ? idxChunkSize : (rowsPerCore_ - processed);
            uint32_t nextProcessed = processed + batchLen;

            // 等当前批 idx 就绪
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

            // 如果还有下一批，预取到另一块 buffer
            if (nextProcessed < rowsPerCore_) {
                uint32_t nextIdxBuf = 1 - curIdxBuf;
                uint32_t nextBatchLen = (idxChunkSize < rowsPerCore_ - nextProcessed) ? idxChunkSize :
                                                                                        (rowsPerCore_ - nextProcessed);
                uint32_t nextBatchLenAligned = (nextBatchLen + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;
                DataCopyPad(idxUB[nextIdxBuf], idxGm_[cuRows_ + nextProcessed],
                            {1, nextBatchLen * (uint32_t)sizeof(idxType), 0, 0, 0},
                            {true, 0, (uint8_t)(nextBatchLenAligned - nextBatchLen), 0});
                SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            }

            // 处理当前批的行，使用db lhs 流水
            for (uint32_t i = 0; i < batchLen; ++i) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[i % 2]);
                uint64_t outRowId = idxUB[curIdxBuf].GetValue(i);
                DataCopyPad(lhsUB[i % 2], inputGm_[(cuRows_ + processed + i) * tiling_.cols],
                            {static_cast<uint16_t>(1), static_cast<uint32_t>(tiling_.cols * sizeof(inType)),
                             /*srcStride*/ 0, /*dstStride*/ 0, 0},
                            {true, 0, static_cast<uint8_t>((colsAligned_ - tiling_.cols)), 0});
                SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                DataCopyPad(outputGm_[outRowId * tiling_.cols], lhsUB[i % 2],
                            {static_cast<uint16_t>(1), static_cast<uint32_t>(tiling_.cols * sizeof(inType)),
                             /*srcStride*/ 0, /*dstStride*/ 0, 0});
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[i % 2]);
            }

            processed = nextProcessed;
            curIdxBuf = 1 - curIdxBuf;
        }

        // 等两个 lhs buffer 的最后写出完成
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[1]);

#else
        // 单 buffer idx + lhs
        pipe_->InitBuffer(idxBuf_, idxChunkSize * sizeof(idxType));
        idxUB_ = idxBuf_.Get<idxType>(idxChunkSize);

        pipe_->InitBuffer(lhsBuf_, 1 * colsAligned_ * sizeof(inType));
        lhsUB_ = lhsBuf_.Get<inType>(colsAligned_);

        // 分批加载 idx，每批最多 idxChunkSize 个
        uint32_t processed = 0;
        while (processed < rowsPerCore_) {
            uint32_t batchLen = (idxChunkSize < rowsPerCore_ - processed) ? idxChunkSize : (rowsPerCore_ - processed);
            uint32_t batchLenAligned = (batchLen + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;

            DataCopyPad(idxUB_, idxGm_[cuRows_ + processed], {1, batchLen * (uint32_t)sizeof(idxType), 0, 0, 0},
                        {true, 0, (uint8_t)(batchLenAligned - batchLen), 0});
            SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

            for (uint32_t i = 0; i < batchLen; ++i) {
                if (i > 0 || processed > 0) {
                    WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);
                }
                uint64_t outRowId = idxUB_.GetValue(i);
                DataCopyPad(lhsUB_, inputGm_[(cuRows_ + processed + i) * tiling_.cols],
                            {static_cast<uint16_t>(1), static_cast<uint32_t>(tiling_.cols * sizeof(inType)),
                             /*srcStride*/ 0, /*dstStride*/ 0, 0},
                            {true, 0, static_cast<uint8_t>((colsAligned_ - tiling_.cols)), 0});
                SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                DataCopyPad(outputGm_[outRowId * tiling_.cols], lhsUB_,
                            {static_cast<uint16_t>(1), static_cast<uint32_t>(tiling_.cols * sizeof(inType)),
                             /*srcStride*/ 0, /*dstStride*/ 0, 0});
                if (i < batchLen - 1 || processed + batchLen < rowsPerCore_) {
                    SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);
                }
            }
            processed += batchLen;
        }
#endif // PROCESS_NO_REDUCE_OPT
    }

    __aicore__ inline void Init(GM_ADDR grady, GM_ADDR idx, GM_ADDR gradx, GM_ADDR workspace)
    {
        // only vector can go through
        if (g_coreType == AIC) {
            return;
        }

        inputGm_.SetGlobalBuffer((__gm__ inType*)grady);
        outputGm_.SetGlobalBuffer((__gm__ inType*)gradx);
        idxGm_.SetGlobalBuffer((__gm__ idxType*)idx);
        // reMapGm_.SetGlobalBuffer((__gm__ idxType*)workspace + tiling_.usedCoreNum * (32 / sizeof(idxType)));
        reMapGm_.SetGlobalBuffer((__gm__ idxType*)workspace);

        // get block id
        block_idx_ = GetBlockIdx();

        // get rows for this core
        rowsPerCore_ = tiling_.outRowSplit * tiling_.topk;
        if (block_idx_ >= tiling_.outFormerCoreNum) {
            rowsPerCore_ = tiling_.outTailRowSplit * tiling_.topk;
        }
        rowsPerCoreAligned_ = (rowsPerCore_ + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;

        // calc cumulative rows
        cuRows_ = block_idx_ * (tiling_.outRowSplit * tiling_.topk);
        if (block_idx_ > tiling_.outFormerCoreNum) {
            cuRows_ = (tiling_.outRowSplit * tiling_.topk) * tiling_.outFormerCoreNum +
                      (block_idx_ - tiling_.outFormerCoreNum) * (tiling_.outTailRowSplit * tiling_.topk);
        }
        outCuRows_ = cuRows_ / tiling_.topk;

        const uint32_t idxChunkSize = tiling_.idxChunkSize;
        pipe_->InitBuffer(idxBuf_, idxChunkSize * sizeof(idxType));
        idxUB_ = idxBuf_.Get<idxType>(idxChunkSize);

        pipe_->InitBuffer(valueBuf_, 32); // 32Byte
        valueUB_ = valueBuf_.Get<idxType>(32 / sizeof(idxType));

        uint32_t processed = 0;
        while (processed < rowsPerCore_) {
            uint32_t batchLen = (idxChunkSize < rowsPerCore_ - processed) ? idxChunkSize : (rowsPerCore_ - processed);
            uint32_t batchLenAligned = (batchLen + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;

            // 加载本批 idx
            DataCopyPad(idxUB_, idxGm_[cuRows_ + processed], {1, batchLen * (uint32_t)sizeof(idxType), 0, 0, 0},
                        {true, 0, (uint8_t)(batchLenAligned - batchLen), 0});
            SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

            // 遍历本批，写 reMap
            for (uint32_t i = 0; i < batchLen; ++i) {
                if (i > 0 || processed > 0) {
                    WaitFlag<HardEvent::MTE3_S>(eventIdMTE3ToS);
                }
                auto idx = idxUB_.GetValue(i);
                valueUB_.SetValue(0, cuRows_ + processed + i);

                SetFlag<HardEvent::S_MTE3>(eventIdSToMTE3);
                WaitFlag<HardEvent::S_MTE3>(eventIdSToMTE3);
                CopyOutIdx(idx);
                if (i < batchLen - 1 || processed + batchLen < rowsPerCore_) {
                    SetFlag<HardEvent::MTE3_S>(eventIdMTE3ToS);
                }
            }
            processed += batchLen;
        }

        // only sync vector
        // SyncAll<true>(syncGlobal_, syncLocal);
        // syncQueue_.FreeTensor(syncLocal);
        SyncAll<true>();

        pipe_->InitBuffer(lhsBufFp32_, CHUNK_SIZE * sizeof(float) * DB);
        pipe_->InitBuffer(rhsBufFp32_, CHUNK_SIZE * sizeof(float) * 2 * DB);
    }

    __aicore__ inline void Process()
    {
        const uint32_t idxChunkSize = tiling_.idxChunkSize;
        const uint32_t outRowsPerBatch = idxChunkSize / tiling_.topk;
        const uint32_t outRowsPerCore = rowsPerCore_ / tiling_.topk;
        const uint32_t totalBatches = (outRowsPerCore + outRowsPerBatch - 1) / outRowsPerBatch;
        auto subLoopCount = tiling_.topk;

        realRows_ = 1;
        lhsUBFp32_ = lhsBufFp32_.Get<float>(CHUNK_SIZE * DB);
        LocalTensor<float> lhsFloat[2] = {lhsUBFp32_[0], lhsUBFp32_[CHUNK_SIZE]};
        LocalTensor<inType> lhs[2] = {lhsFloat[0][CHUNK_SIZE / 2].template ReinterpretCast<inType>(),
                                      lhsFloat[1][CHUNK_SIZE / 2].template ReinterpretCast<inType>()};
        LocalTensor<inType> lhsDst[2] = {lhsFloat[0].template ReinterpretCast<inType>(),
                                         lhsFloat[1].template ReinterpretCast<inType>()};

        rhsUBFp32_ = rhsBufFp32_.Get<float>(CHUNK_SIZE * 2 * DB);
        LocalTensor<float> rhsFloat[2] = {rhsUBFp32_[0], rhsUBFp32_[CHUNK_SIZE * 2]};
        LocalTensor<inType> rhs[2] = {rhsFloat[0][CHUNK_SIZE].template ReinterpretCast<inType>(),
                                      rhsFloat[1][CHUNK_SIZE].template ReinterpretCast<inType>()};

        uint32_t chunkNum = (tiling_.cols + CHUNK_SIZE - 1) / CHUNK_SIZE;

        for (uint32_t batchIdx = 0; batchIdx < totalBatches; ++batchIdx) {
            uint32_t batchOutRowStart = batchIdx * outRowsPerBatch;
            uint32_t batchOutRowCount = (outRowsPerBatch < outRowsPerCore - batchOutRowStart) ?
                                            outRowsPerBatch :
                                            (outRowsPerCore - batchOutRowStart);
            uint32_t batchIdxCount = batchOutRowCount * tiling_.topk;
            uint32_t batchIdxAligned = (batchIdxCount + BLOCK_IDX_NUM - 1) / BLOCK_IDX_NUM * BLOCK_IDX_NUM;

            // 加载本批 reMap idx
            DataCopyPad(idxUB_, reMapGm_[cuRows_ + batchOutRowStart * tiling_.topk],
                        {1, batchIdxCount * (uint32_t)sizeof(idxType), 0, 0, 0},
                        {true, 0, (uint8_t)(batchIdxAligned - batchIdxCount), 0});
            SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

            // col-chunk 外循环
            for (chunkIdx_ = 0; chunkIdx_ < chunkNum; ++chunkIdx_) {
                validChunkLen_ = (chunkIdx_ == chunkNum - 1 ? tiling_.cols - chunkIdx_ * CHUNK_SIZE : CHUNK_SIZE);
                validChunkLenAlign_ = (validChunkLen_ + 15) / 16 * 16;
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[1]);

                // outRow 内循环（遍历本批的 batchOutRowCount 行）
                for (uint32_t loopIdx = 0; loopIdx < batchOutRowCount; ++loopIdx) {
                    WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[loopIdx % 2]);

                    auto input_rows_idx = loopIdx * tiling_.topk;
                    // load lhs first
                    inputRowsOffset_ = idxUB_.GetValue(input_rows_idx);
                    CopyIn(lhs[loopIdx % 2]);

                    SetFlag<HardEvent::MTE2_V>(mte2ToV[0]);
                    WaitFlag<HardEvent::MTE2_V>(mte2ToV[0]);

                    Cast(lhsFloat[loopIdx % 2], lhs[loopIdx % 2], RoundMode::CAST_NONE, validChunkLen_);

                    SetFlag<HardEvent::V_MTE2>(vToMte2[0]);
                    SetFlag<HardEvent::V_MTE2>(vToMte2[1]);
                    // 开db + 合并搬运
                    int subLoopIdx;
                    for (subLoopIdx = 1; subLoopIdx < (int)(subLoopCount + 1) / 2; subLoopIdx += 1) {
                        WaitFlag<HardEvent::V_MTE2>(vToMte2[subLoopIdx % 2]);
                        // load rhs
                        uint64_t rowIdx1 = idxUB_.GetValue(input_rows_idx + 2 * subLoopIdx - 1);
                        uint64_t rowIdx2 = idxUB_.GetValue(input_rows_idx + 2 * subLoopIdx);
                        if (rowIdx1 < rowIdx2) {
                            CopyInDouble(rhs[subLoopIdx % 2], rowIdx1, rowIdx2);
                            SetFlag<HardEvent::MTE2_V>(mte2ToV[subLoopIdx % 2]);
                            WaitFlag<HardEvent::MTE2_V>(mte2ToV[subLoopIdx % 2]);

                            PipeBarrier<PIPE_V>();
                            Cast(rhsFloat[subLoopIdx % 2], rhs[subLoopIdx % 2], RoundMode::CAST_NONE,
                                 2 * validChunkLenAlign_);

                            PipeBarrier<PIPE_V>();
                            Add(lhsFloat[loopIdx % 2], lhsFloat[loopIdx % 2], rhsFloat[subLoopIdx % 2],
                                validChunkLenAlign_);
                            PipeBarrier<PIPE_V>();
                            Add(lhsFloat[loopIdx % 2], lhsFloat[loopIdx % 2],
                                rhsFloat[subLoopIdx % 2][validChunkLenAlign_], validChunkLenAlign_);
                            SetFlag<HardEvent::V_MTE2>(vToMte2[subLoopIdx % 2]);
                        } else {
                            CopyInDouble(rhs[subLoopIdx % 2], rowIdx2, rowIdx1);
                            SetFlag<HardEvent::MTE2_V>(mte2ToV[subLoopIdx % 2]);
                            WaitFlag<HardEvent::MTE2_V>(mte2ToV[subLoopIdx % 2]);

                            PipeBarrier<PIPE_V>();
                            Cast(rhsFloat[subLoopIdx % 2], rhs[subLoopIdx % 2], RoundMode::CAST_NONE,
                                 2 * validChunkLenAlign_);

                            PipeBarrier<PIPE_V>();
                            Add(lhsFloat[loopIdx % 2], lhsFloat[loopIdx % 2],
                                rhsFloat[subLoopIdx % 2][validChunkLenAlign_], validChunkLenAlign_);
                            PipeBarrier<PIPE_V>();
                            Add(lhsFloat[loopIdx % 2], lhsFloat[loopIdx % 2], rhsFloat[subLoopIdx % 2],
                                validChunkLenAlign_);
                            SetFlag<HardEvent::V_MTE2>(vToMte2[subLoopIdx % 2]);
                        }
                    }
                    WaitFlag<HardEvent::V_MTE2>(vToMte2[0]);
                    WaitFlag<HardEvent::V_MTE2>(vToMte2[1]);

                    if (subLoopCount % 2 == 0) { // 有个尾巴
                        inputRowsOffset_ = idxUB_.GetValue(input_rows_idx + subLoopCount - 1);
                        CopyIn(rhs[0]);
                        SetFlag<HardEvent::MTE2_V>(mte2ToV[0]);
                        WaitFlag<HardEvent::MTE2_V>(mte2ToV[0]);

                        PipeBarrier<PIPE_V>();
                        Cast(rhsFloat[0], rhs[0], RoundMode::CAST_NONE, validChunkLenAlign_);

                        PipeBarrier<PIPE_V>();
                        Add(lhsFloat[loopIdx % 2], lhsFloat[loopIdx % 2], rhsFloat[0], validChunkLenAlign_);
                    }

                    PipeBarrier<PIPE_V>();
                    Cast(lhsDst[loopIdx % 2], lhsFloat[loopIdx % 2], RoundMode::CAST_ROUND, validChunkLen_);

                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    // save lhs to gm
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    uint64_t outRowIdx = outCuRows_ + batchOutRowStart + loopIdx;

                    CopyOut(lhsDst[loopIdx % 2], outRowIdx);
                    SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[loopIdx % 2]);
                }
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[1]);

                pipe_barrier(PIPE_ALL);
            }
        }
    }

private:
    __aicore__ inline void CopyInIdx(LocalTensor<idxType>& idxUB, const GlobalTensor<idxType>& idxGm)
    {
        DataCopyExtParams copyParams;
        // 实际的行数
        copyParams.blockCount = 1;
        // 这里的单位是字节，即Byte
        copyParams.blockLen = rowsPerCore_ * sizeof(idxType);
        // 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果源操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes),
        // 如果源操作数的逻辑位置为GM,则单位为Byte
        copyParams.srcStride = 0;
        // 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果目的操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes)，如果目的操作数的逻辑位置为GM，则单位为Byte
        copyParams.dstStride = 0;

        DataCopyPadExtParams<idxType> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.paddingValue = 0;
        // 连续搬运数据块右侧需要补充的数据范围，单位为元素个数。leftPadding+rightPadding的字节数之和不能超过32Bytes。
        padParams.rightPadding = rowsPerCoreAligned_ - rowsPerCore_;
        DataCopyPad(idxUB, idxGm[cuRows_], copyParams, padParams);
    }

    __aicore__ inline void CopyOutIdx(uint32_t output_row_idx)
    {
        DataCopyExtParams copyParams;
        // 实际的行数
        copyParams.blockCount = 1;
        // 这里的单位是字节，即Byte
        copyParams.blockLen = 1 * sizeof(idxType);
        // 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果源操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes),
        // 如果源操作数的逻辑位置为GM,则单位为Byte
        copyParams.srcStride = 0;
        // 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果目的操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes)，如果目的操作数的逻辑位置为GM，则单位为Byte
        copyParams.dstStride = 0;
        DataCopyPad(reMapGm_[output_row_idx], valueUB_, copyParams);
    }

    __aicore__ inline void CopyIn(LocalTensor<inType>& inUB)
    {
        DataCopyExtParams copyParams;
        // 实际的行数
        copyParams.blockCount = realRows_;
        // 这里的单位是字节，即Byte
        copyParams.blockLen = validChunkLen_ * sizeof(inType);
        // 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果源操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes),
        // 如果源操作数的逻辑位置为GM,则单位为Byte
        copyParams.srcStride = 0;
        // 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果目的操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes)，如果目的操作数的逻辑位置为GM，则单位为Byte
        copyParams.dstStride = 0;

        DataCopyPadExtParams<inType> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.paddingValue = 0;
        // 连续搬运数据块右侧需要补充的数据范围，单位为元素个数。leftPadding+rightPadding的字节数之和不能超过32Bytes。
        padParams.rightPadding = 0;
        DataCopyPad(inUB, inputGm_[inputRowsOffset_ * tiling_.cols + chunkIdx_ * CHUNK_SIZE], copyParams, padParams);
    }

    __aicore__ inline void CopyInDouble(LocalTensor<inType>& inUB, uint64_t smallIdx, uint64_t bigIdx)
    {
        uint64_t srcStride = (bigIdx - smallIdx - 1) * tiling_.cols * sizeof(inType) +
                             (tiling_.cols - validChunkLen_) * sizeof(inType); // srcGap, Bytes
        if (srcStride < COPY_STRIDE_MAX) {                                     // 不能超过api限制
            DataCopyExtParams copyParams;
            copyParams.blockCount = 2;
            copyParams.blockLen = validChunkLen_ * sizeof(inType);
            copyParams.srcStride = srcStride;
            copyParams.dstStride = 0;

            DataCopyPadExtParams<inType> padParams;
            padParams.isPad = false;
            padParams.leftPadding = 0;
            padParams.paddingValue = 0;
            padParams.rightPadding = 0;
            DataCopyPad(inUB, inputGm_[smallIdx * tiling_.cols + chunkIdx_ * CHUNK_SIZE], copyParams, padParams);
        } else {
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = validChunkLen_ * sizeof(inType);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;

            DataCopyPadExtParams<inType> padParams;
            padParams.isPad = false;
            padParams.leftPadding = 0;
            padParams.paddingValue = 0;
            padParams.rightPadding = 0;
            DataCopyPad(inUB, inputGm_[smallIdx * tiling_.cols + chunkIdx_ * CHUNK_SIZE], copyParams, padParams);
            DataCopyPad(inUB[validChunkLenAlign_], inputGm_[bigIdx * tiling_.cols + chunkIdx_ * CHUNK_SIZE], copyParams,
                        padParams);
        }
    }

    __aicore__ inline void CopyOut(LocalTensor<inType>& inUB, uint64_t output_row_idx)
    {
        DataCopyExtParams copyParams;
        // 实际的行数
        copyParams.blockCount = 1;
        // 这里的单位是字节，即Byte
        copyParams.blockLen = validChunkLen_ * sizeof(inType);
        // 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果源操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes),
        // 如果源操作数的逻辑位置为GM,则单位为Byte
        copyParams.srcStride = 0;
        // 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果目的操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes)，如果目的操作数的逻辑位置为GM，则单位为Byte
        copyParams.dstStride = 0;
        DataCopyPad(outputGm_[output_row_idx * tiling_.cols + chunkIdx_ * CHUNK_SIZE], inUB, copyParams);
    }

private:
    TPipe* pipe_;
    const GatherBackwardTilingData& tiling_;

    GlobalTensor<inType> inputGm_;
    GlobalTensor<inType> outputGm_;

    GlobalTensor<idxType> idxGm_;
    GlobalTensor<idxType> reMapGm_;
    TBuf<> idxBuf_;
    LocalTensor<idxType> idxUB_;
    TBuf<> valueBuf_;
    LocalTensor<idxType> valueUB_;

    TBuf<> lhsBuf_;
    LocalTensor<inType> lhsUB_;

    TBuf<> lhsBufFp32_;
    TBuf<> rhsBufFp32_;
    LocalTensor<float> lhsUBFp32_;
    LocalTensor<float> rhsUBFp32_;

    uint32_t rowsPerCore_;
    uint32_t rowsPerCoreAligned_;
    uint64_t cuRows_;
    uint64_t outCuRows_;
    uint32_t colsAligned_;
    uint32_t block_idx_;

    // some consts
    const uint32_t BLOCK_BYTES = 32;
    const uint32_t INPUT_BYTES = sizeof(inType);
    const uint32_t IDX_BYTES = sizeof(idxType);
    const uint32_t BLOCK_INPUT_NUM = BLOCK_BYTES / INPUT_BYTES;
    const uint32_t BLOCK_IDX_NUM = BLOCK_BYTES / IDX_BYTES;
    const uint32_t MAX_UB_USR_SPACE = 180 * 1024; // 184kb max for user
    const uint32_t DB = 2;
    const uint32_t CHUNK_SIZE = 6144;
    const uint32_t COPY_STRIDE_MAX = 2147483647;

    // used in loop
    uint32_t realRows_;
    uint64_t inputRowsOffset_;
    uint32_t chunkIdx_;
    uint32_t validChunkLen_;
    uint32_t validChunkLenAlign_;

    // sync events
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_S>());
    event_t eventIdSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::S_MTE3>());
    event_t eventIdMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_S>());
    event_t mte3ToMte2[2] = {static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>()),
                             static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>())};
    event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_MTE3>());
    event_t mte2ToV[2] = {static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>()),
                          static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>())};
    event_t vToMte2[2] = {static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>()),
                          static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE2>())};
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
};
} // namespace GatherBackward

#endif // _GATHER_BACKWARD_STABLE_H_
