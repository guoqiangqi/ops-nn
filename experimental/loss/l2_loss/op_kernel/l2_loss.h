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
 * \file l2_loss.h
 * \brief
 */
#ifndef _L2_LOSS_H
#define _L2_LOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l2_loss_tiling_data.h"
#include "l2_loss_tiling_key.h"

namespace NsL2Loss {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t DATA_CACHE_CLEAN_NEED = 64;
constexpr int32_t SLOT_STRIDE = DATA_CACHE_CLEAN_NEED / sizeof(float);
constexpr float   INV_SQRT2   = 0.70710678118654752f; // 1/√2 这是规定做法，不要考虑改这个
template <typename T>
class L2Loss {
public:
    __aicore__ inline L2Loss(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z,GM_ADDR workspace,const L2LossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void L2LossAxesAll();

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> zGm;
    AscendC::GlobalTensor<float> workGm;

    // tileDataNum * sizeof(float) bytes
    // 仅 T != float 时真正用到：作为 Cast 目标（将输入从 T 升精度为 float）
    // T == float 时该 buffer 未被实际读写——Cast 跳过，ReduceSum 的 sharedTmpBuffer
    // 在 910B（方式二）上不会被写入，传任意大小均可；但因 TBuf 是类成员无法条件化声明，
    // 此处仍保留，T == float 时为 UB 占用的冗余空间
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpFloat;

    // SLOT_STRIDE * sizeof(float) = 16 * 4 = 64 bytes（一条 Cache Line）
    // 用于原子写回前的暂存：将 ReduceSum 结果写入此 buf，再经 SetAtomicAdd 搬至 workGm
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuffer;

    // SLOT_STRIDE * sizeof(float) = 16 * 4 = 64 bytes（32B 对齐，满足 ReduceSum dst 要求）
    // ReduceSum 的输出目标，存放当前核对 accum 向量的标量归约结果
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileSumBuf;



    uint32_t blockIdx;
    uint32_t blockNum;
    uint32_t globalOffset;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t validCoreDataNum;
};

template <typename T>
__aicore__ inline void L2Loss<T>::Init(GM_ADDR x, GM_ADDR z,GM_ADDR workspace, const L2LossTilingData* tilingData)
{
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        this->blockIdx = AscendC::GetBlockIdx();
        this->blockNum = AscendC::GetBlockNum();
        uint32_t globalBufferIndex = tilingData->bigCoreDataNum * this->blockIdx;
        this->tileDataNum = tilingData->tileDataNum;
        
        if(this->blockIdx < tilingData->tailBlockNum){
            this->coreDataNum = tilingData->bigCoreDataNum;
            this->tileNum = tilingData->finalBigTileNum;
            this->tailDataNum = tilingData->bigTailDataNum;
        }else{
            this->coreDataNum = tilingData->smallCoreDataNum;
            this->tileNum = tilingData->finalSmallTileNum;
            this->tailDataNum = tilingData->smallTailDataNum;
            globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (this->blockIdx - tilingData->tailBlockNum);
        }

        // 计算当前核的真实有效数据量，避免尾部补齐出来的脏数据被算入 reduce_sum
        this->validCoreDataNum = tilingData->inputNum > globalBufferIndex ? 
                                 (tilingData->inputNum - globalBufferIndex) : 0;
        if (this->validCoreDataNum > this->coreDataNum) {
            this->validCoreDataNum = this->coreDataNum;
        }

        // tiling 层已保证 coreDataNum/tailDataNum 是 BLOCK_SIZE/inputBytes 的整数倍，
        // 直接用即可，无需在 kernel 内重算或裁剪。
        // （做法加 sqrt 算子一致）
        xGm.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
        // 输出为标量
        zGm.SetGlobalBuffer((__gm__ T*)z, 1);
        // workspace 仅需一个 slot 用于原子累加
        uint32_t workGmSize = 1 * SLOT_STRIDE;
        workGm.SetGlobalBuffer((__gm__ float*)workspace, workGmSize);
        // 必须清零 workspace，否则 AtomicAdd 会叠加到上次或 malloc 留下的随机值 → inf
        // 不需要 SyncAll：InitGlobalMemory 写 DDR，AtomicAdd 也是 DDR 原子操作，
        // 不经过各核 L1/L2 读缓存；百万量级输入时 Core 0 的写远早于任何核到达 AtomicAdd
        if (AscendC::GetBlockIdx() == 0) {
            AscendC::InitGlobalMemory(workGm, workGmSize, (float)0.0f);
        }
        AscendC::SyncAll();
        pipe.InitBuffer(inQueueInput, BUFFER_NUM, this->tileDataNum * sizeof(T));
        // float 输入直接原地操作（ReinterpretCast），无需 Cast 中转 buffer
        // half/bf16 需要将输入 Cast 升精度到 float，才需要 tmpFloat
        if constexpr (!std::is_same_v<T, float>) {
            pipe.InitBuffer(tmpFloat, tileDataNum * sizeof(float));
        }
        pipe.InitBuffer(tmpBuffer, workGmSize * sizeof(float));
        pipe.InitBuffer(tileSumBuf, SLOT_STRIDE * sizeof(float)); // ReduceSum 输出，32B 对齐

        this->globalOffset = globalBufferIndex;
    }

template <typename T>
__aicore__ inline void L2Loss<T>::CopyIn(int32_t progress)
{
    uint32_t curTileLen = (progress == (int32_t)(tileNum - 1)) ? tailDataNum : tileDataNum;
    AscendC::LocalTensor<T> xLocal = inQueueInput.AllocTensor<T>();
    AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], curTileLen);
    inQueueInput.EnQue(xLocal);
}
template <typename T>
__aicore__ inline void L2Loss<T>::Process()
{
   
    L2LossAxesAll();
    
}


template <typename T>
__aicore__ inline void L2Loss<T>::L2LossAxesAll(){
    const uint32_t loopCount = this->tileNum;
    const uint32_t tileLen   = this->tileDataNum;
    const uint32_t lastTileLen = this->tailDataNum;

    // localSum/kahan_c 作为寄存器变量，不占 UB
    float localSum = 0.0f;
    float kahan_c  = 0.0f;  // Kahan 补偿项

    // --- ping-pong 双缓冲：循环前预取第 0 个 tile ---
    CopyIn(0);
    uint32_t elementsProcessed = 0;

    for(uint32_t t = 0; t < loopCount; ++t){
        // 提前发起下一个 tile 的 DMA，与当前 tile 的 VEC 计算并行
        if (t + 1 < loopCount) {
            CopyIn(t + 1);
        }

        uint32_t curTileLen = (t == loopCount - 1) ? lastTileLen : tileLen;

        // DeQue 等待当前 tile DMA 完成（此时下一个 tile 的 DMA 已在后台进行）
        AscendC::LocalTensor<T> tileLocal = inQueueInput.DeQue<T>();

        // float 直接 ReinterpretCast，不占 DataCopy；half/bf16 Cast 升精度到 float
        AscendC::LocalTensor<float> tileFloat;
        if constexpr (std::is_same_v<T, float>) {
            tileFloat = tileLocal.template ReinterpretCast<float>();
        } else {
            tileFloat = tmpFloat.Get<float>();
            AscendC::Cast(tileFloat, tileLocal, AscendC::RoundMode::CAST_NONE, curTileLen);
        }

        // padding 清零（只在最后核的最后 tile 且 inputNum 非块对齐时触发）
        uint32_t remainElements = (this->validCoreDataNum > elementsProcessed)
                                  ? (this->validCoreDataNum - elementsProcessed) : 0;
        uint32_t validLenInCurrentTile = (remainElements > curTileLen) ? curTileLen : remainElements;
        if (validLenInCurrentTile < curTileLen) {
            for (uint32_t i = validLenInCurrentTile; i < curTileLen; ++i) {
                tileFloat.SetValue(i, 0.0f);
            }
        }

        // 计算 (x/√2)² = 0.5 * x²
        AscendC::Muls(tileFloat, tileFloat, INV_SQRT2, curTileLen);
        AscendC::Mul(tileFloat, tileFloat, tileFloat, curTileLen);

        // per-tile ReduceSum：IO bound 算子中 VEC 被 DMA 掉盖，这里不是瓶颈
        AscendC::LocalTensor<float> tileSumTensor = tileSumBuf.Get<float>();
        AscendC::LocalTensor<float> reduceWork;
        if constexpr (std::is_same_v<T, float>) {
            reduceWork = tmpBuffer.Get<float>();  // float 无 tmpFloat，借用 tmpBuffer（64B 足够）
        } else {
            reduceWork = tmpFloat.Get<float>();
        }
        AscendC::ReduceSum(tileSumTensor, tileFloat, reduceWork, curTileLen);

        // Kahan 补偿求和：抑制大数吃小数精度损失
        float kahan_y = tileSumTensor.GetValue(0) - kahan_c;
        float kahan_t = localSum + kahan_y;
        kahan_c       = (kahan_t - localSum) - kahan_y;
        localSum      = kahan_t;

        elementsProcessed += curTileLen;
        inQueueInput.FreeTensor(tileLocal);
    }

    // 将本核 partial sum 原子加到 workspace
    AscendC::LocalTensor<float> tmpBuf = tmpBuffer.Get<float>();
    AscendC::Duplicate(tmpBuf, 0.0f, SLOT_STRIDE);
    tmpBuf.SetValue(0, localSum);

    AscendC::SetAtomicAdd<float>();
    AscendC::DataCopy(workGm, tmpBuf, SLOT_STRIDE);
    AscendC::SetAtomicNone();
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(workGm[0]);
    AscendC::SyncAll();

    if(this->blockIdx == 0){
        float globalSum = workGm.GetValue(0);
        if constexpr (std::is_same_v<T, float>) {
            zGm.SetValue(0, globalSum);
        } else {
            // float→half/bfloat16 下行 Cast，统一用 CAST_ROUND（饱和取整）
            // 用 tmpFloat 做 srcBuf（不再有 tmpBase）
            AscendC::LocalTensor<float> srcBuf = tmpFloat.Get<float>();
            srcBuf.SetValue(0, globalSum);
            AscendC::LocalTensor<T> dstBuf = tileSumBuf.Get<T>();
            AscendC::Cast(dstBuf, srcBuf, AscendC::RoundMode::CAST_ROUND, 16);
            zGm.SetValue(0, dstBuf.GetValue(0));
        }
    }
}
} // namespace NsL2Loss
#endif // L2Loss_H