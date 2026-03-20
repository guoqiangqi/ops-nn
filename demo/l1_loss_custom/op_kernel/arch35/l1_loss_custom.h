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
 * \file l1_loss_custom.h
 * \brief
 */
#ifndef __L1_LOSS_CUSTOM_H__
#define __L1_LOSS_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l1_loss_custom_tiling_data.h"
#include "l1_loss_custom_tiling_key.h"

namespace NsL1LossCustom {

using namespace AscendC;

constexpr uint32_t VL_FP32 = 256 / sizeof(float);
constexpr uint32_t BUFFER_NUM = 2;

class L1LossCustom {
public:
    __aicore__ inline L1LossCustom() {}
    
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR output_ptr, GM_ADDR workspace_ptr, const L1LossCustomTilingData* tiling_data)
    {
        elementsPerCore = tiling_data->elementsPerCore;
        tileSize = tiling_data->tileSize;
        innerLoops = tiling_data->innerLoops;
        tailSize = tiling_data->tailSize;
        totalElements = tiling_data->totalElements;
        vecLen = tiling_data->vecLen;
        pid = GetBlockIdx();
        
        uint32_t start = elementsPerCore * pid;
        
        inputGm.SetGlobalBuffer((__gm__ float*)input_ptr + start, elementsPerCore);
        targetGm.SetGlobalBuffer((__gm__ float*)target_ptr + start, elementsPerCore);
        outputGm.SetGlobalBuffer((__gm__ float*)output_ptr, 1);
        workspaceGm.SetGlobalBuffer((__gm__ float*)workspace_ptr, 16);
        
        pipe.InitBuffer(inQueueX, 1, tileSize * sizeof(float));
        pipe.InitBuffer(inQueueY, 1, tileSize * sizeof(float));
        pipe.InitBuffer(outQueue, 1, tileSize * sizeof(float));
        pipe.InitBuffer(workspaceInQueue, 1, 16 * sizeof(float));
        pipe.InitBuffer(diffBuf, tileSize * sizeof(float));
        pipe.InitBuffer(absDiffBuf, tileSize * sizeof(float));
        pipe.InitBuffer(sharedBuf, tileSize * sizeof(float));
    }
    
    __aicore__ inline void Process()
    {
        LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
        sharedLocal.SetValue(0, 0.0f);
        
        for (uint32_t i = 0; i < innerLoops; i++) {
            CopyIn(i, tileSize);
            Compute(tileSize);
        }
        
        if (tailSize > 0) {
            CopyInTail(innerLoops * tileSize, tailSize);
            Compute(tailSize);
        }
        
        CopyOut();
        
        // Use SyncAll with proper barrier to ensure all cores finish phase 1
        SyncAll();
        
        if (pid == 0) {
            CopyIn2();
            Compute2();
            CopyOut2();
        }
    }

private:
    __aicore__ inline void VFComputeL1Loss(
        const LocalTensor<float>& inputLocal, const LocalTensor<float>& targetLocal,
        const LocalTensor<float>& absDiffLocal, uint32_t count)
    {
        if (count <= 0) {
            return;
        }

        uint16_t loopTimes = (count * sizeof(float) + 255) / 256;

        __local_mem__ float* src1 = (__local_mem__ float*)inputLocal.GetPhyAddr();
        __local_mem__ float* src2 = (__local_mem__ float*)targetLocal.GetPhyAddr();
        __local_mem__ float* dst = (__local_mem__ float*)absDiffLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> inputReg;
            AscendC::MicroAPI::RegTensor<float> targetReg;
            AscendC::MicroAPI::RegTensor<float> diffReg;
            AscendC::MicroAPI::RegTensor<float> absReg;
            AscendC::MicroAPI::MaskReg pMask;

            for (uint16_t i = 0; i < loopTimes; i++) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                AscendC::MicroAPI::DataCopy(inputReg, (__local_mem__ float*)src1 + i * VL_FP32);
                AscendC::MicroAPI::DataCopy(targetReg, (__local_mem__ float*)src2 + i * VL_FP32);
                AscendC::MicroAPI::Sub<float>(diffReg, inputReg, targetReg, pMask);
                AscendC::MicroAPI::Abs<float>(absReg, diffReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + i * VL_FP32, absReg, pMask);
            }
        }
    }

    __aicore__ inline void VFComputeReduce(
        const LocalTensor<float>& absDiffLocal, const LocalTensor<float>& sharedLocal, uint32_t count)
    {
        if (count <= 0) {
            return;
        }

        uint16_t loopTimes = (count * sizeof(float) + 255) / 256;

        __local_mem__ float* src = (__local_mem__ float*)absDiffLocal.GetPhyAddr();
        __local_mem__ float* shared = (__local_mem__ float*)sharedLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> absReg;
            AscendC::MicroAPI::RegTensor<float> sumReg;
            AscendC::MicroAPI::MaskReg pMask;

            AscendC::MicroAPI::Duplicate(sumReg, static_cast<float>(0));

            for (uint16_t i = 0; i < loopTimes; i++) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                AscendC::MicroAPI::DataCopy(absReg, (__local_mem__ float*)src + i * VL_FP32);
                AscendC::MicroAPI::Add(sumReg, sumReg, absReg, pMask);
            }

            AscendC::MicroAPI::MaskReg maskAll =
                AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::ReduceSum(sumReg, sumReg, maskAll);
            AscendC::MicroAPI::DataCopy(absReg, (__local_mem__ float*)shared);
            AscendC::MicroAPI::Add(sumReg, sumReg, absReg, maskAll);
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)shared, sumReg, maskAll);
        }
    }

    __aicore__ inline void CopyIn(uint32_t idx, uint32_t copyLen)
    {
        LocalTensor<float> inputLocal = inQueueX.AllocTensor<float>();
        LocalTensor<float> targetLocal = inQueueY.AllocTensor<float>();
        DataCopy(inputLocal, inputGm[idx * tileSize], copyLen);
        DataCopy(targetLocal, targetGm[idx * tileSize], copyLen);
        inQueueX.EnQue(inputLocal);
        inQueueY.EnQue(targetLocal);
    }

    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen)
    {
        LocalTensor<float> inputLocal = inQueueX.AllocTensor<float>();
        LocalTensor<float> targetLocal = inQueueY.AllocTensor<float>();
        DataCopyPad(
            inputLocal, inputGm[offset], DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
            DataCopyPadParams{false, 0, 0, 0});
        DataCopyPad(
            targetLocal, targetGm[offset], DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
            DataCopyPadParams{false, 0, 0, 0});
        inQueueX.EnQue(inputLocal);
        inQueueY.EnQue(targetLocal);
    }

    __aicore__ inline void Compute(uint32_t computeLen)
    {
        LocalTensor<float> inputLocal = inQueueX.DeQue<float>();
        LocalTensor<float> targetLocal = inQueueY.DeQue<float>();
        LocalTensor<float> absDiffLocal = absDiffBuf.Get<float>();
        LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
        VFComputeL1Loss(inputLocal, targetLocal, absDiffLocal, computeLen);
        VFComputeReduce(absDiffLocal, sharedLocal, computeLen);
        inQueueX.FreeTensor(inputLocal);
        inQueueY.FreeTensor(targetLocal);
    }

    __aicore__ inline void CopyIn2()
    {
        LocalTensor<float> workspaceLocal = workspaceInQueue.AllocTensor<float>();
        DataCopy(workspaceLocal, workspaceGm[0], 16);
        workspaceInQueue.EnQue(workspaceLocal);
    }

    __aicore__ inline void Compute2()
    {
        LocalTensor<float> workspaceLocal = workspaceInQueue.DeQue<float>();
        LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
        LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();

        ReduceSum(sharedLocal, workspaceLocal, sharedLocal, 16);
        float sumAbs = sharedLocal.GetValue(0);

        float l1Loss = sumAbs / static_cast<float>(totalElements);

        outputLocal.SetValue(0, l1Loss);

        workspaceInQueue.FreeTensor(workspaceLocal);
        outQueue.EnQue(outputLocal);
    }

    __aicore__ inline void CopyOut2()
    {
        LocalTensor<float> outputLocal = outQueue.DeQue<float>();

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(sizeof(float));
        DataCopyPad(outputGm[0], outputLocal, copyParams);

        outQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyOut()
    {
        PipeBarrier<PIPE_ALL>();
        LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
        
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(sizeof(float));
        DataCopyPad(workspaceGm[pid], sharedLocal, copyParams);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> workspaceInQueue;
    TBuf<QuePosition::VECCALC> diffBuf;
    TBuf<QuePosition::VECCALC> absDiffBuf;
    TBuf<QuePosition::VECCALC> sharedBuf;
    
    GlobalTensor<float> inputGm;
    GlobalTensor<float> targetGm;
    GlobalTensor<float> outputGm;
    GlobalTensor<float> workspaceGm;
    
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t totalElements;
    uint32_t vecLen;
    uint32_t pid;
};

} // namespace NsL1LossCustom
#endif // __L1_LOSS_CUSTOM_H__
