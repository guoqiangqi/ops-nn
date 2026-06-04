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
 * \file index_fill_front_n.h
 * \brief front axis and Q >= 64 or N >=64. core will split N.
 */
#ifndef INDEX_FILL_FRONT_N_H
#define INDEX_FILL_FRONT_N_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "index_fill_base.h"
#include <type_traits>

namespace IndexFillNS {
using namespace AscendC;
constexpr uint32_t OFFSET_UB_LENGTH = 8192;

template <typename T, typename U>
class IndexFillFrontN : public IndexFillBase<T, U> {
public:
  __aicore__ inline void Process() {
    this->ExecIndicesTask();
    this->ReadValue();
    FrontAxisN();
  }

  __aicore__ inline void FrontAxisN() {
    uint64_t PCoreNum = this->coreNum / this->P;
    PCoreNum = PCoreNum == 0 ? 1 : PCoreNum;
    
    uint64_t frontCoreNums = 0;
    uint64_t tailCoreNums = 0;
    uint64_t frontCoreNNums = 0;
    uint64_t tailCoreNNums = 0;
    this->coreSplit(PCoreNum, this->N, frontCoreNums, tailCoreNums, frontCoreNNums, tailCoreNNums);
    InitGather(frontCoreNNums);
    
    for (uint64_t p = 0; p < this->P; p++) {
        ProcessOneP(frontCoreNums, tailCoreNums, frontCoreNNums, tailCoreNNums, p);
    }
  }

  __aicore__ inline void ProcessOneP(uint64_t frontCoreNums, uint64_t tailCoreNums, uint64_t frontCoreNNums,
                                     uint64_t tailCoreNNums, uint64_t pId) {
    uint64_t coreNStart = 0;
    uint64_t coreNNums = 0;
    if (GetBlockIdx() - this->corePtr < frontCoreNums) {
        coreNStart = (GetBlockIdx() - this->corePtr) * frontCoreNNums;
        coreNNums = frontCoreNNums;
    } else if(tailCoreNums > 0){
        coreNStart = frontCoreNums * frontCoreNNums + (GetBlockIdx() - this->corePtr - frontCoreNums) * tailCoreNNums;
        coreNNums = tailCoreNNums;
    }

    uint32_t qCount = this->Q;
    if constexpr (sizeof(T) == 8) {
        qCount = this->Q * 2;
    }

    bool willWork = this->WillWorkForTask(frontCoreNums + tailCoreNums);
    if (willWork) {
        uint64_t NBlocks = coreNNums / this->ubNBlockLength;
        uint64_t leftN = coreNNums - NBlocks * this->ubNBlockLength;
        for (uint64_t i = 0; i <= NBlocks; i++) {
            if (i == NBlocks && leftN == 0) {
                break;
            }
            uint64_t NNums = i == NBlocks ? leftN : this->ubNBlockLength;
            
            // 对齐所有 Vector 指令的处理长度，彻底解决 VEC supports illegal configurations 报错
            uint32_t alignedQCount = this->AlignedToTarget(NNums * qCount, COMPARE_ALIGNED);
            uint32_t alignedOrigCount = this->AlignedToTarget(NNums * this->Q, COMPARE_ALIGNED);

            // 搬入标记Tensor
            uint64_t ubStartInt8 = OFFSET_UB_LENGTH * sizeof(uint32_t);
            this->wsLocal = this->allUbLocal[ubStartInt8].template ReinterpretCast<half>();
            uint64_t gmStartHalf = (coreNStart + i * this->ubNBlockLength);
            this->CopyInWsGm(gmStartHalf, this->wsLocal, NNums); // MTE2 可以自适应非对其尾部
            this->PIPE_MTE2_S();
            
            // 复制标记Tensor (使用 Vector 对齐长度)
            this->wsLocalQ = this->allUbLocal[this->wsLocalQStart].template ReinterpretCast<half>();
            Gather(this->wsLocalQ, this->wsLocal, this->offsetLocal.template ReinterpretCast<uint32_t>(), 0, alignedQCount);
            this->PIPE_V_S();
            
            // 标记Tensor转select-mask
            this->compareMaskLocal = this->allUbLocal[this->compareMaskStart];
            CompareScalar(this->compareMaskLocal, this->wsLocalQ, static_cast<half>(0), CMPMODE::EQ, alignedQCount);
            this->PIPE_V_S();
            
            // 搬入xLocal
            uint64_t gmStartInt8 = (pId * this->N * this->Q + (coreNStart + i * this->ubNBlockLength) * this->Q) * sizeof(T);
            this->CopyIn(this->xGm, gmStartInt8, this->xLocalStart, NNums * this->Q * sizeof(T));
            this->PIPE_MTE2_S();
            this->xLocal = this->allUbLocal[this->xLocalStart].template ReinterpretCast<T>();
            
            // 数据位宽分支处理
            if constexpr (sizeof(T) == 1) {
                auto xLocalHalf = this->allUbLocal[this->xLocalHalfStart].template ReinterpretCast<half>();
                Cast(xLocalHalf, this->xLocal, RoundMode::CAST_NONE, alignedOrigCount);
                this->PIPE_V_S();
                Select(xLocalHalf, this->compareMaskLocal, xLocalHalf, static_cast<half>(this->value), SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedOrigCount);
                this->PIPE_V_S();
                Cast(this->xLocal, xLocalHalf, RoundMode::CAST_NONE, alignedOrigCount);
                this->PIPE_V_S();
            } else if constexpr (sizeof(T) == 8) {
                // 8B Reinterpret，执行 Tensor-Tensor 模式
                auto xLocalFloat = this->xLocal.template ReinterpretCast<float>();
                auto valueFloat = this->valueTensorLocal.template ReinterpretCast<float>();
                Select(xLocalFloat, this->compareMaskLocal, xLocalFloat, valueFloat, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedQCount);
                this->PIPE_V_S();
            } else {
                Select(this->xLocal, this->compareMaskLocal, this->xLocal, this->value, SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedOrigCount);
                this->PIPE_V_S();
            }

            // 搬出xLocal (仅搬出真实的数据字节数，自动抛弃末尾 padding 部分的脏数据)
            this->CopyOut(this->yGm, gmStartInt8, this->xLocalStart, NNums * this->Q * sizeof(T));
            this->PIPE_MTE3_S();
        }
    }
  }

   __aicore__ inline void InitGather(uint64_t coreNNums) {
    uint32_t qCount = this->Q;
    if constexpr (sizeof(T) == 8) {
        qCount = this->Q * 2;
    }

    this->offsetLocal = this->allUbLocal.template ReinterpretCast<int32_t>();
    int32_t dupTimes = coreNNums >= INT32_ALIGNED_NUM ? INT32_ALIGNED_NUM : coreNNums;
    
    // 对齐 Duplicate 的 Vector 计算量
    uint32_t dupCalCount = this->AlignedToTarget(qCount, COMPARE_ALIGNED);
    for(int32_t i = 0; i < dupTimes; i++) {
        Duplicate(this->offsetLocal, static_cast<int32_t>(i * sizeof(half)), dupCalCount);
        this->PIPE_V_S();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(qCount * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(this->gatherGm[i * qCount], this->offsetLocal, copyParams);
        this->PIPE_MTE3_S();
    }

    this->ubNBlockLength = OFFSET_UB_LENGTH / qCount;
    this->ubNBlockLength = this->ubNBlockLength >= coreNNums ? coreNNums : this->ubNBlockLength;
    
    this->wsLocalQStart = OFFSET_UB_LENGTH * sizeof(uint32_t) + this->AlignedToTarget(this->ubNBlockLength * sizeof(half), INT8_ALIGNED_NUM);
    this->compareMaskStart = this->wsLocalQStart + this->AlignedToTarget(this->ubNBlockLength * qCount * sizeof(half), COMPARE_ALIGNED);
    this->xLocalStart = this->compareMaskStart + this->AlignedToTarget(this->ubNBlockLength * qCount, COMPARE_ALIGNED);
    this->xLocalStart = (this->xLocalStart == this->compareMaskStart ? this->compareMaskStart + COMPARE_ALIGNED : this->xLocalStart);

    if constexpr (sizeof(T) == 1) {
        this->xLocalHalfStart = this->xLocalStart + this->AlignedToTarget(this->ubNBlockLength * this->Q * sizeof(T), COMPARE_ALIGNED);
    } else if constexpr (sizeof(T) == 8) {
        // 8B 预分配并广播 valueTensor
        this->valueTensorStart = this->xLocalStart + this->AlignedToTarget(this->ubNBlockLength * this->Q * sizeof(T), COMPARE_ALIGNED);
        this->valueTensorLocal = this->allUbLocal[this->valueTensorStart].template ReinterpretCast<T>();
        
        // 标量引擎(Scalar)打底 32 个元素，确保满足 DataCopy 最低 32 字节对齐要求
        uint32_t alignedTotalElements = this->AlignedToTarget(this->ubNBlockLength * this->Q, COMPARE_ALIGNED);
        for (uint32_t i = 0; i < INT8_ALIGNED_NUM; i++) {
            this->valueTensorLocal.SetValue(i, this->value);
        }
        this->PIPE_V_S();
        
        // VEC 引擎倍增复制 (1传2, 2传4...)，规避 unaligned UB-UB DataCopy 问题
        auto valFloat = this->valueTensorLocal.template ReinterpretCast<float>();
        uint32_t totalFloats = alignedTotalElements * 2; 
        uint32_t baseFloats = INT8_ALIGNED_NUM * 2; // 起点: 64 floats (256 Bytes)
        
        for (uint32_t i = baseFloats; i < totalFloats; i *= 2) {
            uint32_t copyLen = (i * 2 > totalFloats) ? (totalFloats - i) : i;
            DataCopy(valFloat[i], valFloat[0], copyLen);
            PipeBarrier<PIPE_V>();
        }
        this->PIPE_V_S();
    }

    uint64_t mteTimes = this->ubNBlockLength / INT32_ALIGNED_NUM;
    uint64_t left = this->ubNBlockLength - mteTimes * INT32_ALIGNED_NUM;
    for (uint64_t i = 0; i <= mteTimes; i++) {
        if (i == mteTimes && left == 0) {
            break;
        }
        uint64_t mteLength = (i == mteTimes ? left * qCount : INT32_ALIGNED_NUM * qCount);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteLength * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padParams{true, 0, 0, 0};
        DataCopyPad(this->offsetLocal[i * INT32_ALIGNED_NUM * qCount], this->gatherGm, copyParams, padParams);
        this->PIPE_MTE2_S();
        
        // 对齐 Adds 的 Vector 计算量
        uint32_t addsCalCount = this->AlignedToTarget(mteLength, COMPARE_ALIGNED);
        Adds(this->offsetLocal[i * INT32_ALIGNED_NUM * qCount], this->offsetLocal[i * INT32_ALIGNED_NUM * qCount],
            static_cast<int32_t>(i * INT32_ALIGNED_NUM * sizeof(half)), addsCalCount);
        this->PIPE_V_S();
    }
    this->PIPE_MTE2_S();
   }

protected:
   LocalTensor<int32_t> offsetLocal;
   LocalTensor<half> wsLocalQ;
   LocalTensor<uint8_t> compareMaskLocal;
   LocalTensor<T> valueTensorLocal; 
   
   uint64_t ubNBlockLength = 0; 
   uint64_t wsLocalQStart = 0;
   uint64_t compareMaskStart = 0;
   uint64_t xLocalStart = 0;
   uint64_t xLocalHalfStart = 0;
   uint64_t valueTensorStart = 0;
};

template <typename T, typename U>
__aicore__ void index_fill_front_n(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace,
                                   GM_ADDR tiling, const IndexFillTilingData* tilingData, TPipe* tPipe) {
    if (sizeof(T) == sizeof(half)) {
        IndexFillFrontN<half, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    } else if (sizeof(T) == sizeof(float)) {
        IndexFillFrontN<float, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    } else if (sizeof(T) == sizeof(int8_t)) {
        IndexFillFrontN<int8_t, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    } else if (sizeof(T) == sizeof(int64_t)) {
        IndexFillFrontN<int64_t, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    }
}
}
#endif