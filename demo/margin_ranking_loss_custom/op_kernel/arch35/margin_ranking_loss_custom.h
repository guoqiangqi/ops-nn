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
 * \file margin_ranking_loss_custom.h
 * \brief
 */
#ifndef __MARGIN_RANKING_LOSS_CUSTOM_H__
#define __MARGIN_RANKING_LOSS_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "margin_ranking_loss_custom_tiling_data.h"
#include "margin_ranking_loss_custom_tiling_key.h"

namespace NsMarginRankingLossCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class MarginRankingLossCustom {
public:
    __aicore__ inline MarginRankingLossCustom(){};

    __aicore__ inline void Init(GM_ADDR input1, GM_ADDR input2, GM_ADDR target, GM_ADDR output, GM_ADDR workspace, MarginRankingLossCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t idx);
    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void Compute(uint32_t computeLen);
    __aicore__ inline void CopyOut();
    __aicore__ inline void CopyIn2();
    __aicore__ inline void Compute2();
    __aicore__ inline void CopyOut2();
    __aicore__ inline void VFComputeLoss(const LocalTensor<float>& input1Local, const LocalTensor<float>& input2Local, const LocalTensor<float>& targetLocal, const LocalTensor<float>& lossLocal, uint32_t count);
    __aicore__ inline void VFComputeSum(const LocalTensor<float>& lossLocal, const LocalTensor<float>& sumLocal, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue2;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> workspaceInQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> workspaceOutQueue;
    TBuf<QuePosition::VECCALC> lossBuf;
    TBuf<QuePosition::VECCALC> sharedBuf;
    
    GlobalTensor<float> input1Gm;
    GlobalTensor<float> input2Gm;
    GlobalTensor<float> targetGm;
    GlobalTensor<float> outputGm;
    GlobalTensor<float> workspaceGm;
    
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t totalElems;
    float margin;
    uint32_t reductionMode;
    uint32_t blockDim;
    uint32_t coreStart;
    uint32_t programId;
    float localSum;
};

__aicore__ inline void MarginRankingLossCustom::Init(GM_ADDR input1, GM_ADDR input2, GM_ADDR target, GM_ADDR output, GM_ADDR workspace, MarginRankingLossCustomTilingData* tilingData)
{
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;
    this->tailSize = tilingData->tailSize;
    this->totalElems = tilingData->totalElems;
    this->margin = tilingData->margin;
    this->reductionMode = tilingData->reductionMode;
    this->blockDim = tilingData->blockDim;
    this->programId = GetBlockIdx();
    this->localSum = 0.0f;

    this->coreStart = programId * elementsPerCore;

    input1Gm.SetGlobalBuffer((__gm__ float*)input1 + coreStart, elementsPerCore);
    input2Gm.SetGlobalBuffer((__gm__ float*)input2 + coreStart, elementsPerCore);
    targetGm.SetGlobalBuffer((__gm__ float*)target + coreStart, elementsPerCore);
    outputGm.SetGlobalBuffer((__gm__ float*)output, 1);
    workspaceGm.SetGlobalBuffer((__gm__ float*)workspace, blockDim);

    pipe.InitBuffer(inQueue1, BUFFER_NUM, tileSize * sizeof(float));
    pipe.InitBuffer(inQueue2, BUFFER_NUM, tileSize * sizeof(float));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, tileSize * sizeof(float));
    pipe.InitBuffer(outQueue, BUFFER_NUM, tileSize * sizeof(float));
    pipe.InitBuffer(workspaceInQueue, 1, blockDim * sizeof(float));
    pipe.InitBuffer(workspaceOutQueue, 1, tileSize * sizeof(float));
    pipe.InitBuffer(lossBuf, tileSize * sizeof(float));
    pipe.InitBuffer(sharedBuf, sizeof(float));
}

__aicore__ inline void MarginRankingLossCustom::Process()
{
    // Initialize shared buffer to zero
    LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    sharedLocal.SetValue(0, 0.0f);
    
    // Phase 1: Each core processes its tiles and accumulates partial sum
    for (uint32_t i = 0; i < innerLoops; ++i) {
        CopyIn(i);
        Compute(tileSize);
    }
    
    if (tailSize > 0) {
        CopyInTail(innerLoops * tileSize, tailSize);
        Compute(tailSize);
    }
    
    // Write partial sum to workspace
    CopyOut();
    
    // Synchronize all cores
    SyncAll();
    
    // Phase 2: Core 0 aggregates all partial results
    if (programId == 0) {
        CopyIn2();
        Compute2();
        CopyOut2();
    }
}

__aicore__ inline void MarginRankingLossCustom::CopyIn(uint32_t idx)
{
    LocalTensor<float> input1Local = inQueue1.AllocTensor<float>();
    LocalTensor<float> input2Local = inQueue2.AllocTensor<float>();
    LocalTensor<float> targetLocal = inQueueTarget.AllocTensor<float>();
    
    uint32_t offset = idx * tileSize;
    
    // Data size is 32-byte aligned (tileSize * sizeof(float) = 2048 * 4 = 8192 bytes)
    DataCopy(input1Local, input1Gm[offset], tileSize);
    DataCopy(input2Local, input2Gm[offset], tileSize);
    DataCopy(targetLocal, targetGm[offset], tileSize);
    
    inQueue1.EnQue(input1Local);
    inQueue2.EnQue(input2Local);
    inQueueTarget.EnQue(targetLocal);
}

__aicore__ inline void MarginRankingLossCustom::CopyInTail(uint32_t offset, uint32_t copyLen)
{
    LocalTensor<float> input1Local = inQueue1.AllocTensor<float>();
    LocalTensor<float> input2Local = inQueue2.AllocTensor<float>();
    LocalTensor<float> targetLocal = inQueueTarget.AllocTensor<float>();
    
    // Use DataCopyPad for non-aligned data
    DataCopyPad(input1Local, input1Gm[offset], {1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0});
    DataCopyPad(input2Local, input2Gm[offset], {1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0});
    DataCopyPad(targetLocal, targetGm[offset], {1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0});
    
    inQueue1.EnQue(input1Local);
    inQueue2.EnQue(input2Local);
    inQueueTarget.EnQue(targetLocal);
}

__aicore__ inline void MarginRankingLossCustom::Compute(uint32_t computeLen)
{
    LocalTensor<float> input1Local = inQueue1.DeQue<float>();
    LocalTensor<float> input2Local = inQueue2.DeQue<float>();
    LocalTensor<float> targetLocal = inQueueTarget.DeQue<float>();
    LocalTensor<float> lossLocal = lossBuf.Get<float>();
    LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    
    // Compute loss: max(0, -target * (input1 - input2) + margin)
    VFComputeLoss(input1Local, input2Local, targetLocal, lossLocal, computeLen);
    
    // Accumulate sum
    VFComputeSum(lossLocal, sharedLocal, computeLen);
    
    inQueue1.FreeTensor(input1Local);
    inQueue2.FreeTensor(input2Local);
    inQueueTarget.FreeTensor(targetLocal);
}

__aicore__ inline void MarginRankingLossCustom::CopyOut()
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    
    // Write partial sum to workspace for this core using workspaceOutQueue
    LocalTensor<float> workspaceLocal = workspaceOutQueue.AllocTensor<float>();
    workspaceLocal.SetValue(0, sharedLocal.GetValue(0));
    
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(float));
    DataCopyPad(workspaceGm[programId], workspaceLocal, copyParams);
    
    workspaceOutQueue.FreeTensor(workspaceLocal);
    
    // Reset shared buffer for next accumulation
    sharedLocal.SetValue(0, 0.0f);
}

__aicore__ inline void MarginRankingLossCustom::CopyIn2()
{
    LocalTensor<float> workspaceLocal = workspaceInQueue.AllocTensor<float>();
    DataCopy(workspaceLocal, workspaceGm[0], blockDim);
    workspaceInQueue.EnQue(workspaceLocal);
}

__aicore__ inline void MarginRankingLossCustom::Compute2()
{
    LocalTensor<float> workspaceLocal = workspaceInQueue.DeQue<float>();
    LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();
    
    // Reduce sum across all cores
    AscendC::ReduceSum(sharedLocal, workspaceLocal, sharedLocal, blockDim);
    float totalSum = sharedLocal.GetValue(0);
    
    // Apply reduction mode
    float finalLoss = totalSum;
    if (reductionMode == 0) {  // mean
        finalLoss = totalSum / static_cast<float>(totalElems);
    }
    
    outputLocal.SetValue(0, finalLoss);
    
    workspaceInQueue.FreeTensor(workspaceLocal);
    outQueue.EnQue(outputLocal);
}

__aicore__ inline void MarginRankingLossCustom::CopyOut2()
{
    LocalTensor<float> outputLocal = outQueue.DeQue<float>();
    
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(float));
    DataCopyPad(outputGm[0], outputLocal, copyParams);
    
    outQueue.FreeTensor(outputLocal);
}

__aicore__ inline void MarginRankingLossCustom::VFComputeLoss(const LocalTensor<float>& input1Local, const LocalTensor<float>& input2Local, const LocalTensor<float>& targetLocal, const LocalTensor<float>& lossLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }
    
    constexpr uint32_t VEC_LEN = 256 / sizeof(float);  // 64 floats
    uint16_t loopTimes = (count + VEC_LEN - 1) / VEC_LEN;
    
    __local_mem__ float* input1Ptr = (__local_mem__ float*)input1Local.GetPhyAddr();
    __local_mem__ float* input2Ptr = (__local_mem__ float*)input2Local.GetPhyAddr();
    __local_mem__ float* targetPtr = (__local_mem__ float*)targetLocal.GetPhyAddr();
    __local_mem__ float* lossPtr = (__local_mem__ float*)lossLocal.GetPhyAddr();
    
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregInput1;
        AscendC::MicroAPI::RegTensor<float> vregInput2;
        AscendC::MicroAPI::RegTensor<float> vregTarget;
        AscendC::MicroAPI::RegTensor<float> vregDiff;
        AscendC::MicroAPI::RegTensor<float> vregNegTargetDiff;
        AscendC::MicroAPI::RegTensor<float> vregMargin;
        AscendC::MicroAPI::RegTensor<float> vregLoss;
        AscendC::MicroAPI::RegTensor<float> vregZero;
        AscendC::MicroAPI::MaskReg pMask;
        
        AscendC::MicroAPI::Duplicate(vregZero, 0.0f);
        AscendC::MicroAPI::Duplicate(vregMargin, margin);
        
        uint32_t sreg = count;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            
            AscendC::MicroAPI::DataCopy(vregInput1, input1Ptr + i * VEC_LEN);
            AscendC::MicroAPI::DataCopy(vregInput2, input2Ptr + i * VEC_LEN);
            AscendC::MicroAPI::DataCopy(vregTarget, targetPtr + i * VEC_LEN);
            
            // diff = input1 - input2
            AscendC::MicroAPI::Sub<float>(vregDiff, vregInput1, vregInput2, pMask);
            // neg_target_diff = -target * diff
            AscendC::MicroAPI::Mul<float>(vregNegTargetDiff, vregTarget, vregDiff, pMask);
            AscendC::MicroAPI::Neg<float>(vregNegTargetDiff, vregNegTargetDiff, pMask);
            // loss_with_margin = neg_target_diff + margin
            AscendC::MicroAPI::Add<float>(vregLoss, vregNegTargetDiff, vregMargin, pMask);
            // loss = max(0, loss_with_margin)
            AscendC::MicroAPI::Max<float>(vregLoss, vregLoss, vregZero, pMask);
            
            AscendC::MicroAPI::DataCopy(lossPtr + i * VEC_LEN, vregLoss, pMask);
        }
    }
}

__aicore__ inline void MarginRankingLossCustom::VFComputeSum(const LocalTensor<float>& lossLocal, const LocalTensor<float>& sumLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }
    
    constexpr uint32_t VEC_LEN = 256 / sizeof(float);  // 64 floats
    uint16_t loopTimes = (count + VEC_LEN - 1) / VEC_LEN;
    
    __local_mem__ float* lossPtr = (__local_mem__ float*)lossLocal.GetPhyAddr();
    __local_mem__ float* sumPtr = (__local_mem__ float*)sumLocal.GetPhyAddr();
    
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregLoss;
        AscendC::MicroAPI::RegTensor<float> vregSum;
        AscendC::MicroAPI::MaskReg pMask;
        
        AscendC::MicroAPI::Duplicate(vregSum, 0.0f);
        
        uint32_t sreg = count;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            
            AscendC::MicroAPI::DataCopy(vregLoss, lossPtr + i * VEC_LEN);
            AscendC::MicroAPI::Add<float>(vregSum, vregSum, vregLoss, pMask);
        }
        
        AscendC::MicroAPI::MaskReg pFull = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::ReduceSum(vregSum, vregSum, pFull);
        
        // Load current sum and add to it
        AscendC::MicroAPI::RegTensor<float> vregCurrentSum;
        AscendC::MicroAPI::DataCopy(vregCurrentSum, sumPtr);
        AscendC::MicroAPI::Add<float>(vregSum, vregSum, vregCurrentSum, pFull);
        AscendC::MicroAPI::DataCopy(sumPtr, vregSum, pFull);
    }
}

} // namespace NsMarginRankingLossCustom
#endif // __MARGIN_RANKING_LOSS_CUSTOM_H__
