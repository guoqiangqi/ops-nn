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
 * \file lp_loss.h
 * \brief
 */
#ifndef LP_LOSS_H
#define LP_LOSS_H

#include "lp_loss_tiling_data.h"
#include "kernel_operator.h"
#include "lp_loss_tiling_key.h"

namespace MyLpLoss {
using namespace AscendC;

template <typename TYPE_X, typename TYPE_Y, uint64_t BUFFER_NUM>
class KernelLpLoss {
public:
    __aicore__ inline KernelLpLoss() {}
    
    // Init 改为接收 tilingData 与 pipe 指针，对标 real_div 样例
    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR label, GM_ADDR y,
                                const LpLossTilingData* tilingData, AscendC::TPipe* pipeIn) {

        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");

        this->pipe = pipeIn;
        this->reduction = tilingData->reduction;
        this->totalNum = tilingData->totalNum;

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
            globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) *
                (coreId - tilingData->tailBlockNum);
        }

        // 边界保护：确保不越界处理
        uint64_t currentCoreStart = globalBufferIndex;
        if (currentCoreStart >= this->totalNum) {
            this->coreDataNum = 0;
        } else if (currentCoreStart + this->coreDataNum > this->totalNum) {
            this->coreDataNum = this->totalNum - currentCoreStart;
        }

        // 重新计算 tileNum 和 tailDataNum
        if (this->coreDataNum > 0) {
            this->tileNum = (this->coreDataNum + this->tileDataNum - 1) / this->tileDataNum;
            this->tailDataNum = this->coreDataNum - (this->tileNum - 1) * this->tileDataNum;
        } else {
            this->tileNum = 0;
            this->tailDataNum = 0;
        }

        // 设置 Global Tensor
        predictGm.SetGlobalBuffer((__gm__ TYPE_X*)predict + globalBufferIndex, this->coreDataNum);
        labelGm.SetGlobalBuffer((__gm__ TYPE_X*)label + globalBufferIndex, this->coreDataNum);
        
        // Reduction 模式下，所有核共享输出地址用于累加（需配合原子操作或单核模式）
        // 题目场景假设 Mean/Sum 为单核，或外部已做处理
        if (this->reduction != 0) {
            yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y, 1); 
            // 初始化累加 buffer
            pipe->InitBuffer(reduceAccumBuf, sizeof(float) * 8);
            AscendC::LocalTensor<float> accum = reduceAccumBuf.Get<float>();
            AscendC::Duplicate(accum, float(0), 1);
        } else {
            yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
        }

        // 初始化队列和 Buffer
        pipe->InitBuffer(inQueuePredict, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        pipe->InitBuffer(inQueueLabel, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        
        if (this->reduction == 0) {
            pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
        }
        
        // 计算 Buffer 大小
        if constexpr (!AscendC::IsSameType<TYPE_X, float>::value) {
            if (this->reduction != 0 || !AscendC::IsSameType<TYPE_X, half>::value) {
                pipe->InitBuffer(calcBuf, this->tileDataNum * sizeof(float) * 4);
            }
        } else {
            if (this->reduction != 0) {
                pipe->InitBuffer(calcBuf, this->tileDataNum * sizeof(float) * 3);
            }
        }
    }

    __aicore__ inline void Process() {
        if (this->coreDataNum == 0) return;
        
        int32_t loopCount = this->tileNum;
        
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount - 1; i++) {
            CopyIn(i);
            Compute(i);
            if (this->reduction == 0) CopyOut(i);
        }
        
        this->processDataNum = this->tailDataNum;
        if (this->processDataNum > 0) {
            CopyIn(loopCount - 1);
            Compute(loopCount - 1);
            if (this->reduction == 0) CopyOut(loopCount - 1);
        }

        if (this->reduction != 0) {
            GlobalReduction();
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress) {
        AscendC::LocalTensor<TYPE_X> predictLocal = inQueuePredict.template AllocTensor<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> labelLocal = inQueueLabel.template AllocTensor<TYPE_X>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->processDataNum * sizeof(TYPE_X)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<TYPE_X> padParams{true, 0, 0, 0};
        AscendC::DataCopyPad(predictLocal, predictGm[progress * this->tileDataNum], copyParams, padParams);
        AscendC::DataCopyPad(labelLocal, labelGm[progress * this->tileDataNum], copyParams, padParams);
        inQueuePredict.EnQue(predictLocal);
        inQueueLabel.EnQue(labelLocal);
    }

    __aicore__ inline void Compute(int32_t progress) {
        AscendC::LocalTensor<TYPE_X> predictLocal = inQueuePredict.template DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> labelLocal = inQueueLabel.template DeQue<TYPE_X>();
        
        AscendC::LocalTensor<TYPE_Y> yLocal;
        if (this->reduction == 0) {
            yLocal = outQueueY.template AllocTensor<TYPE_Y>();
        }

        AscendC::LocalTensor<float> tmpBuffer;
        AscendC::LocalTensor<float> floatRes;
        AscendC::LocalTensor<float> sumBuf;
        AscendC::LocalTensor<float> reduceWork;

        if constexpr (!AscendC::IsSameType<TYPE_X, float>::value) {
            if (this->reduction == 0) {
                if constexpr (AscendC::IsSameType<TYPE_X, half>::value) {
                    // F16 none 模式直接在原始类型上计算，减少 cast 和临时 buffer 开销。
                    AscendC::Sub(yLocal, predictLocal, labelLocal, this->processDataNum);
                    AscendC::Abs(yLocal, yLocal, this->processDataNum);
                } else {
                    tmpBuffer = calcBuf.template Get<float>();
                    AscendC::LocalTensor<float> val1 = tmpBuffer;
                    AscendC::LocalTensor<float> val2 = tmpBuffer[this->tileDataNum];
                    floatRes = tmpBuffer[this->tileDataNum * 2];

                    AscendC::Cast(val1, predictLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                    AscendC::Cast(val2, labelLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                    AscendC::Sub(floatRes, val1, val2, this->processDataNum);
                    AscendC::Abs(floatRes, floatRes, this->processDataNum);
                }
            } else {
                tmpBuffer = calcBuf.template Get<float>();
                AscendC::LocalTensor<float> val1 = tmpBuffer;
                AscendC::LocalTensor<float> val2 = tmpBuffer[this->tileDataNum];
                floatRes = tmpBuffer[this->tileDataNum * 2];
                sumBuf = tmpBuffer[this->tileDataNum * 3];
                reduceWork = val1;

                // 初始化计算 Buffer，防止尾块未写区域影响 ReduceSum
                AscendC::Duplicate(floatRes, float(0), this->tileDataNum);

                AscendC::Cast(val1, predictLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Cast(val2, labelLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Sub(floatRes, val1, val2, this->processDataNum);
                AscendC::Abs(floatRes, floatRes, this->processDataNum);
            }
        } else {
            if (this->reduction == 0) {
                AscendC::Sub(yLocal, predictLocal, labelLocal, this->processDataNum);
                AscendC::Abs(yLocal, yLocal, this->processDataNum);
            } else {
                tmpBuffer = calcBuf.template Get<float>();
                floatRes = tmpBuffer;
                sumBuf = tmpBuffer[this->tileDataNum];
                reduceWork = tmpBuffer[this->tileDataNum * 2];

                // 初始化计算 Buffer，防止尾块未写区域影响 ReduceSum
                AscendC::Duplicate(floatRes, float(0), this->tileDataNum);

                AscendC::Sub(floatRes, predictLocal, labelLocal, this->processDataNum);
                AscendC::Abs(floatRes, floatRes, this->processDataNum);
            }
        }

        if (this->reduction != 0) {
            AscendC::LocalTensor<float> accum = reduceAccumBuf.template Get<float>();
            // ReduceSum 通常要求长度按 8 对齐，使用对齐后的 reduceCount，并利用前面的 Duplicate(0) 补零
            uint32_t reduceCount = static_cast<uint32_t>(this->processDataNum);
            reduceCount = ((reduceCount + 7U) / 8U) * 8U;
            if (reduceCount > this->tileDataNum) {
                reduceCount = static_cast<uint32_t>(this->tileDataNum);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum(sumBuf, floatRes, reduceWork, reduceCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accum, accum, sumBuf, 1);
        } else {
            if constexpr (!AscendC::IsSameType<TYPE_X, float>::value) {
                if (this->reduction != 0 || !AscendC::IsSameType<TYPE_X, half>::value) {
                    if constexpr (AscendC::IsSameType<TYPE_X, half>::value) {
                        AscendC::Cast(yLocal, floatRes, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                    } else {
                        AscendC::Cast(yLocal, floatRes, AscendC::RoundMode::CAST_ROUND, this->processDataNum);
                    }
                }
            } else {
                // float 且 reduction==0 直接使用 yLocal 结果
                if (this->reduction != 0) {
                    AscendC::DataCopy(yLocal, floatRes, this->processDataNum);
                }
            }
            outQueueY.template EnQue<TYPE_Y>(yLocal);
        }

        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.template DeQue<TYPE_Y>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->processDataNum * sizeof(TYPE_Y)), 0, 0, 0};
        AscendC::DataCopyPad(yGm[progress * this->tileDataNum], yLocal, copyParams);
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void GlobalReduction() {
        AscendC::LocalTensor<float> accum = reduceAccumBuf.template Get<float>();
        
        if (this->reduction == 1) { // 1: mean
            const int64_t totalNumSigned = static_cast<int64_t>(this->totalNum);
            float scale = totalNumSigned > 0 ? (1.0f / static_cast<float>(totalNumSigned)) : 0.0f;
            AscendC::Muls(accum, accum, scale, 1);
        }

        AscendC::LocalTensor<TYPE_Y> outVal;
        if constexpr (AscendC::IsSameType<TYPE_Y, float>::value) {
            outVal = accum;
        } else {
            outVal = calcBuf.template Get<TYPE_Y>(); 
            if constexpr (AscendC::IsSameType<TYPE_X, half>::value) {
                AscendC::Cast(outVal, accum, AscendC::RoundMode::CAST_NONE, 1);
            } else {
                AscendC::Cast(outVal, accum, AscendC::RoundMode::CAST_ROUND, 1);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(TYPE_Y)), 0, 0, 0};
        AscendC::DataCopyPad(yGm[0], outVal, copyParams);
    }

private:
    AscendC::TPipe* pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueuePredict, inQueueLabel;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> reduceAccumBuf; 
    AscendC::GlobalTensor<TYPE_X> predictGm, labelGm;
    AscendC::GlobalTensor<TYPE_Y> yGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t totalNum;
    
    // [修改] 成员变量类型改为 uint64_t，与 TilingData 保持一致
    uint64_t reduction; 
};
} // namespace MyLpLoss
#endif // LP_LOSS_H