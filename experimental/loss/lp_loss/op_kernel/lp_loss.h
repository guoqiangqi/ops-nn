/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef LP_LOSS_H
#define LP_LOSS_H

#include "lp_loss_tiling_data.h"
#include "kernel_operator.h"
#include "lp_loss_tiling_key.h"

namespace MyLpLoss {
using namespace AscendC;

template <typename TYPE_X, typename TYPE_Y, uint64_t BUFFER_NUM, uint32_t IS_REDUCE>
class KernelLpLoss {
public:
    __aicore__ inline KernelLpLoss()
    {}

    __aicore__ inline void Init(
        GM_ADDR predict, GM_ADDR label, GM_ADDR y, GM_ADDR usrWorkspace, const LpLossTilingData* tilingData,
        AscendC::TPipe* pipeIn)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");

        this->pipe = pipeIn;
        this->reduction = tilingData->reduction;
        this->totalNum = tilingData->totalNum;
        this->coreNum = tilingData->coreNum;

        uint64_t coreId = AscendC::GetBlockIdx();
        uint64_t globalBufferIndex = tilingData->bigCoreDataNum * coreId;
        this->tileDataNum = tilingData->tileDataNum;

        // 计算当前核处理的数据范围
        if (coreId < tilingData->tailBlockNum) {
            this->coreDataNum = tilingData->bigCoreDataNum;
            this->tileNum = tilingData->finalBigTileNum;
            this->tailDataNum = tilingData->bigTailDataNum;
        } else {
            this->coreDataNum = tilingData->smallCoreDataNum;
            this->tileNum = tilingData->finalSmallTileNum;
            this->tailDataNum = tilingData->smallTailDataNum;
            globalBufferIndex -=
                (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (coreId - tilingData->tailBlockNum);
        }

        // 边界保护：确保不越界处理
        uint64_t currentCoreStart = globalBufferIndex;
        if (currentCoreStart >= this->totalNum) {
            this->coreDataNum = 0;
        } else if (currentCoreStart + this->coreDataNum > this->totalNum) {
            this->coreDataNum = this->totalNum - currentCoreStart;
        }

        if (this->coreDataNum > 0) {
            this->tileNum = (this->coreDataNum + this->tileDataNum - 1) / this->tileDataNum;
            this->tailDataNum = this->coreDataNum - (this->tileNum - 1) * this->tileDataNum;
        } else {
            this->tileNum = 0;
            this->tailDataNum = 0;
        }

        predictGm.SetGlobalBuffer((__gm__ TYPE_X*)predict + globalBufferIndex, this->coreDataNum);
        labelGm.SetGlobalBuffer((__gm__ TYPE_X*)label + globalBufferIndex, this->coreDataNum);

        if constexpr (IS_REDUCE != 0) {
            // Reduce 分支按 tile 累加到 core 内标量。
            this->globalCoreAccum = 0.0f;

            yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y, 1);
            const uint64_t syncAllBytes = this->coreNum * 32ULL;
            __gm__ uint8_t* usrWorkspaceBytes = (__gm__ uint8_t*)usrWorkspace;
            __gm__ float* reduceWorkspace = (__gm__ float*)(usrWorkspaceBytes + syncAllBytes);
            usrWorkspaceBase.SetGlobalBuffer(reduceWorkspace, this->coreNum * 8);

            pipe->InitBuffer(reduceAccumBuf, sizeof(float) * 8);

            this->totalReduceCount = static_cast<uint32_t>(this->coreNum * 8);
            pipe->InitBuffer(crossCoreReduceBuf, sizeof(float) * this->totalReduceCount * 2);
            pipe->InitBuffer(reductionOutBuf, sizeof(float) * 16);
        } else {
            yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
        }

        // ==========================================
        // 根据分支解耦内存申请逻辑
        // ==========================================
        if constexpr (IS_REDUCE == 0) {
            pipe->InitBuffer(inQueuePredict, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
            pipe->InitBuffer(inQueueLabel, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
            pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));

            if constexpr (!AscendC::IsSameType<TYPE_X, float>::value) {
                pipe->InitBuffer(calcBufA, this->tileDataNum * sizeof(float) * 2);
            }
        } else {
            // Reduce 分支统一使用高阶 ReduceSum，避免手写归约树。
            auto AlignUpElems = [](uint64_t x, uint64_t align) -> uint64_t { return (x + align - 1) / align * align; };
            uint64_t alignElemsX = 32 / sizeof(TYPE_X);
            uint64_t queueAlignSizeX = AlignUpElems(this->tileDataNum, alignElemsX) * sizeof(TYPE_X);

            pipe->InitBuffer(inQueuePredict, BUFFER_NUM, queueAlignSizeX);
            pipe->InitBuffer(inQueueLabel, BUFFER_NUM, queueAlignSizeX);

            if constexpr (!AscendC::IsSameType<TYPE_X, float>::value) {
                uint64_t alignElemsF = 32 / sizeof(float);
                uint64_t fAlignSize = AlignUpElems(this->tileDataNum, alignElemsF) * sizeof(float);
                pipe->InitBuffer(calcBufA, fAlignSize);
                pipe->InitBuffer(calcBufB, fAlignSize);
            } else {
                uint64_t alignElemsF = 32 / sizeof(float);
                uint64_t fAlignSize = AlignUpElems(this->tileDataNum, alignElemsF) * sizeof(float);
                pipe->InitBuffer(calcBufA, fAlignSize);
            }
        }
    }

    __aicore__ inline void SetProcessDataNum(int32_t index, int32_t loopCount)
    {
        if (index == loopCount - 1) {
            this->processDataNum = this->tailDataNum;
        } else {
            this->processDataNum = this->tileDataNum;
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (IS_REDUCE == 0) {
            if (this->coreDataNum == 0) {
                return;
            }
        }

        int32_t loopCount = this->tileNum;
        if (loopCount <= 0)
            return;

        if constexpr (IS_REDUCE == 0) {
            // ==========================================
            // [仅针对 None 分支]：保持顺序循环，让 TPipe 自动管理并发
            // ==========================================
            if (this->coreDataNum > 0) {
                this->processDataNum = this->tileDataNum;
                for (int32_t i = 0; i < loopCount - 1; ++i) {
                    CopyInNone(i);
                    ComputeNone(i);
                    CopyOut(i);
                }

                this->processDataNum = this->tailDataNum;
                if (this->processDataNum > 0) {
                    CopyInNone(loopCount - 1);
                    ComputeNone(loopCount - 1);
                    CopyOut(loopCount - 1);
                }
            }
        } else {
            // ==========================================
            // [仅针对 Reduce 分支]：完全保留原版的错位循环，原封不动
            // ==========================================
            if (this->coreDataNum > 0) {
                SetProcessDataNum(0, loopCount);
                CopyIn(0);

                for (int32_t i = 1; i < loopCount; ++i) {
                    SetProcessDataNum(i, loopCount);
                    CopyIn(i);

                    SetProcessDataNum(i - 1, loopCount);
                    ComputeReduce(i - 1);
                }

                SetProcessDataNum(loopCount - 1, loopCount);
                ComputeReduce(loopCount - 1);
            }
            GlobalReduction();
        }
    }

private:
    __aicore__ inline void AccumulateTileSum(AscendC::LocalTensor<float>& floatRes, uint64_t processLen)
    {
        AscendC::ReduceSum<float>(floatRes, floatRes, floatRes, processLen);
        AscendC::PipeBarrier<PIPE_ALL>();
        this->globalCoreAccum += floatRes.GetValue(0);
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        // [原样保留]
        AscendC::LocalTensor<TYPE_X> predictLocal = inQueuePredict.template AllocTensor<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> labelLocal = inQueueLabel.template AllocTensor<TYPE_X>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->processDataNum * sizeof(TYPE_X)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<TYPE_X> padParams{true, 0, 0, 0};
        AscendC::DataCopyPad(predictLocal, predictGm[progress * this->tileDataNum], copyParams, padParams);
        AscendC::DataCopyPad(labelLocal, labelGm[progress * this->tileDataNum], copyParams, padParams);
        inQueuePredict.EnQue(predictLocal);
        inQueueLabel.EnQue(labelLocal);
    }

    __aicore__ inline void CopyInNone(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_X> predictLocal = inQueuePredict.template AllocTensor<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> labelLocal = inQueueLabel.template AllocTensor<TYPE_X>();

        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->processDataNum * sizeof(TYPE_X)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<TYPE_X> padParams{true, 0, 0, 0};
        AscendC::DataCopyPad(predictLocal, predictGm[progress * this->tileDataNum], copyParams, padParams);
        AscendC::DataCopyPad(labelLocal, labelGm[progress * this->tileDataNum], copyParams, padParams);

        inQueuePredict.EnQue(predictLocal);
        inQueueLabel.EnQue(labelLocal);
    }

    __aicore__ inline void ComputeNone(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_X> predictLocal = inQueuePredict.template DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> labelLocal = inQueueLabel.template DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.template AllocTensor<TYPE_Y>();

        (void)progress;

        if constexpr (!AscendC::IsSameType<TYPE_X, float>::value) {
            AscendC::LocalTensor<float> tmpBuffer = calcBufA.template Get<float>();
            AscendC::LocalTensor<float> val1 = tmpBuffer;
            AscendC::LocalTensor<float> val2 = tmpBuffer[this->tileDataNum];

            AscendC::Cast(val1, predictLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Cast(val2, labelLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);

            AscendC::Sub(val1, val1, val2, this->processDataNum);
            AscendC::Abs(val1, val1, this->processDataNum);

            AscendC::Cast(yLocal, val1, AscendC::RoundMode::CAST_ROUND, this->processDataNum);
        } else {
            AscendC::Sub(yLocal, predictLocal, labelLocal, this->processDataNum);
            AscendC::Abs(yLocal, yLocal, this->processDataNum);
        }

        outQueueY.template EnQue<TYPE_Y>(yLocal);
        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
    }

    __aicore__ inline void ComputeReduce(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_X> predictLocal = inQueuePredict.template DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> labelLocal = inQueueLabel.template DeQue<TYPE_X>();

        AscendC::LocalTensor<float> floatRes;

        (void)progress;

        if constexpr (!AscendC::IsSameType<TYPE_X, float>::value) {
            AscendC::LocalTensor<float> val1 = calcBufA.template Get<float>();
            AscendC::LocalTensor<float> val2 = calcBufB.template Get<float>();

            AscendC::Cast(val1, predictLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Cast(val2, labelLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Sub(val1, val1, val2, this->processDataNum);
            AscendC::Abs(val1, val1, this->processDataNum);
            floatRes = val1;
        } else {
            floatRes = calcBufA.template Get<float>();
            AscendC::Sub(floatRes, predictLocal, labelLocal, this->processDataNum);
            AscendC::Abs(floatRes, floatRes, this->processDataNum);
        }

        AccumulateTileSum(floatRes, this->processDataNum);

        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.template DeQue<TYPE_Y>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->processDataNum * sizeof(TYPE_Y)), 0, 0, 0};
        AscendC::DataCopyPad(yGm[progress * this->tileDataNum], yLocal, copyParams);
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void GlobalReduction()
    {
        AscendC::LocalTensor<float> accum = reduceAccumBuf.template Get<float>();
        accum.SetValue(0, this->globalCoreAccum);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopy(usrWorkspaceBase[AscendC::GetBlockIdx() * 8], accum, 8);
        AscendC::SyncAll();

        if (AscendC::GetBlockIdx() == 0) {
            AscendC::LocalTensor<float> allCoreSums = crossCoreReduceBuf.template Get<float>();
            AscendC::DataCopy(allCoreSums, usrWorkspaceBase, this->totalReduceCount);
            AscendC::PipeBarrier<PIPE_ALL>();

            float finalVal = 0;
            for (uint32_t i = 0; i < this->coreNum; ++i) {
                finalVal += allCoreSums.GetValue(i * 8);
            }

            if (this->reduction == 1) { // reduction mode: Mean
                const int64_t totalNumSigned = static_cast<int64_t>(this->totalNum);
                finalVal = totalNumSigned > 0 ? (finalVal / static_cast<float>(totalNumSigned)) : 0.0f;
            }

            allCoreSums.SetValue(0, finalVal);
            AscendC::PipeBarrier<PIPE_ALL>();

            if constexpr (AscendC::IsSameType<TYPE_Y, float>::value) {
                AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(TYPE_Y)), 0, 0, 0};
                AscendC::DataCopyPad(yGm[0], allCoreSums, copyParams);
            } else {
                AscendC::LocalTensor<TYPE_Y> outVal = reductionOutBuf.template Get<TYPE_Y>();
                AscendC::Cast(outVal, allCoreSums, AscendC::RoundMode::CAST_RINT, 8);
                AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(TYPE_Y)), 0, 0, 0};
                AscendC::DataCopyPad(yGm[0], outVal, copyParams);
            }
        }
    }

private:
    AscendC::TPipe* pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueuePredict, inQueueLabel;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;

    // --- 两个分支共用的 TBuf 隔离机制 ---
    AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufA;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufB;

    // --- Reduce分支专用的Buffer ---
    AscendC::TBuf<AscendC::QuePosition::VECCALC> reduceAccumBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> crossCoreReduceBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> reductionOutBuf;

    AscendC::GlobalTensor<TYPE_X> predictGm, labelGm;
    AscendC::GlobalTensor<TYPE_Y> yGm;
    AscendC::GlobalTensor<float> usrWorkspaceBase;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t totalNum;
    uint64_t coreNum;
    uint32_t totalReduceCount;

    float globalCoreAccum;
    uint64_t reduction;
};
} // namespace MyLpLoss
#endif // LP_LOSS_H
