/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#ifndef __APPLY_ADAM_W_FP32_H__
#define __APPLY_ADAM_W_FP32_H__

#include "kernel_operator.h"

using namespace AscendC;

namespace MyApplyAdamW {

    constexpr int32_t SINGLE_BUFFER = 1;
    constexpr int32_t DOUBLE_BUFFER = 2;

    class ApplyAdamWFp32Kernel {
    public:
        __aicore__ inline ApplyAdamWFp32Kernel() {};

        __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad, GM_ADDR max_grad_norm, 
                                     GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                                     GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay, GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
                                     uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
                                     uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, 
                                     uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t buffersign, uint64_t amsgrad, uint64_t maximize);
                                     
        __aicore__ inline void Process();

    private:
        __aicore__ inline void CopyIn(int32_t progress, int32_t currentNum);
        __aicore__ inline void Compute(int32_t currentNum);
        __aicore__ inline void CopyOut(int32_t progress, int32_t currentNum);

    private:
        TPipe pipe;
        
        // Input/Output queues store float
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueVar;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueM;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueV;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueGrad;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueMaxGradNorm;
        
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueVar;
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueM;
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueV;

        // FP32 计算中只需要两个临时 buffer 即可满足所有的中间结果流转
        TBuf<QuePosition::VECCALC> calcBufTmp1;
        TBuf<QuePosition::VECCALC> calcBufTmp2;

        // Global Tensors (float)
        GlobalTensor<float> varGm, mGm, vGm, gradGm, maxGradNormGm;
        GlobalTensor<float> varOutGm, mOutGm, vOutGm;

        int64_t bufferNum_ = 2;
        int32_t tileNum_ = 0;
        int32_t tileDataNum_ = 0;
        int32_t tailDataNum_ = 0;
        uint64_t AMSGRAD_ = 0;
        uint64_t MAXIMIZE_ = 0;

        // Scalar variables 
        float scalar_beta1_power_ = 0;
        float scalar_beta2_power_ = 0;
        float scalar_lr_ = 0;
        float scalar_weight_decay_ = 0;
        float scalar_beta1_ = 0;
        float scalar_beta2_ = 0;
        float scalar_epsilon_ = 0;
    };

    __aicore__ inline void ApplyAdamWFp32Kernel::Init(
        GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad, GM_ADDR max_grad_norm, 
        GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
        GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay, GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
        uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, 
        uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t buffersign, uint64_t amsgrad, uint64_t maximize) {
        
        uint32_t coreId = GetBlockIdx();
        this->tileDataNum_ = tileDataNum; 
        this->AMSGRAD_ = amsgrad;
        this->MAXIMIZE_ = maximize;
        this->bufferNum_ = (buffersign == 1) ? DOUBLE_BUFFER : SINGLE_BUFFER;
        
        uint64_t coreDataNum = 0;
        uint64_t globalBufferIndex = 0;

        // 大小核分流逻辑
        if (coreId < tailBlockNum) {
            coreDataNum = bigCoreDataNum;
            this->tileNum_ = finalBigTileNum;
            this->tailDataNum_ = bigTailDataNum;
            globalBufferIndex = coreId * bigCoreDataNum;
        } else {
            coreDataNum = smallCoreDataNum;
            this->tileNum_ = finalSmallTileNum;
            this->tailDataNum_ = smallTailDataNum;
            globalBufferIndex = coreId * bigCoreDataNum - (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
        }

        // Initialize Global Tensors
        varGm.SetGlobalBuffer((__gm__ float*)var + globalBufferIndex, coreDataNum);
        mGm.SetGlobalBuffer((__gm__ float*)m + globalBufferIndex, coreDataNum);
        vGm.SetGlobalBuffer((__gm__ float*)v + globalBufferIndex, coreDataNum);
        gradGm.SetGlobalBuffer((__gm__ float*)grad + globalBufferIndex, coreDataNum);
        if (this->AMSGRAD_) {
            maxGradNormGm.SetGlobalBuffer((__gm__ float*)max_grad_norm + globalBufferIndex, coreDataNum);
        }

        varOutGm.SetGlobalBuffer((__gm__ float*)var_out + globalBufferIndex, coreDataNum);
        mOutGm.SetGlobalBuffer((__gm__ float*)m_out + globalBufferIndex, coreDataNum);
        vOutGm.SetGlobalBuffer((__gm__ float*)v_out + globalBufferIndex, coreDataNum);

        // =========================================================================
        // 只在 Init 中获取标量数值，不进行业务计算
        // =========================================================================
        GlobalTensor<float> beta1PowerGM, beta2PowerGM, lrGM, weightDecayGM, beta1GM, beta2GM, epsilonGM;
        beta1PowerGM.SetGlobalBuffer((__gm__ float*)beta1_power, 1);
        beta2PowerGM.SetGlobalBuffer((__gm__ float*)beta2_power, 1);
        lrGM.SetGlobalBuffer((__gm__ float*)lr, 1);
        weightDecayGM.SetGlobalBuffer((__gm__ float*)weight_decay, 1);
        beta1GM.SetGlobalBuffer((__gm__ float*)beta1, 1);
        beta2GM.SetGlobalBuffer((__gm__ float*)beta2, 1);
        epsilonGM.SetGlobalBuffer((__gm__ float*)epsilon, 1);

        // fp32 下可以直接获取无需额外类型转换（为了统一规范也可用 GetValue）
        this->scalar_beta1_power_ = beta1PowerGM.GetValue(0);
        this->scalar_beta2_power_ = beta2PowerGM.GetValue(0);
        this->scalar_lr_          = lrGM.GetValue(0);
        this->scalar_weight_decay_ = weightDecayGM.GetValue(0);
        this->scalar_beta1_       = beta1GM.GetValue(0);
        this->scalar_beta2_       = beta2GM.GetValue(0);
        this->scalar_epsilon_     = epsilonGM.GetValue(0);

        // fp32-sized queues
        pipe.InitBuffer(inQueueVar, this->bufferNum_, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(inQueueM, this->bufferNum_, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(inQueueV, this->bufferNum_, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(inQueueGrad, this->bufferNum_, this->tileDataNum_ * sizeof(float));
        if (this->AMSGRAD_) {
            pipe.InitBuffer(inQueueMaxGradNorm, this->bufferNum_, this->tileDataNum_ * sizeof(float));
        }

        pipe.InitBuffer(outQueueVar, this->bufferNum_, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(outQueueM, this->bufferNum_, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(outQueueV, this->bufferNum_, this->tileDataNum_ * sizeof(float));

        // FP32 分支仅需要 2 个 calc buffer
        pipe.InitBuffer(calcBufTmp1, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufTmp2, this->tileDataNum_ * sizeof(float));
    }

    __aicore__ inline void ApplyAdamWFp32Kernel::CopyIn(int32_t progress, int32_t currentNum) {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        // 注意：此处采用 uint32_t 以防单次处理数据量过大时 16 位整数溢出
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(float));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<float> varLocal = inQueueVar.AllocTensor<float>();
        DataCopyPad(varLocal, varGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueVar.EnQue(varLocal);

        LocalTensor<float> mLocal = inQueueM.AllocTensor<float>();
        DataCopyPad(mLocal, mGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueM.EnQue(mLocal);

        LocalTensor<float> vLocal = inQueueV.AllocTensor<float>();
        DataCopyPad(vLocal, vGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueV.EnQue(vLocal);

        LocalTensor<float> gradLocal = inQueueGrad.AllocTensor<float>();
        DataCopyPad(gradLocal, gradGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueGrad.EnQue(gradLocal);

        if (this->AMSGRAD_) {
            LocalTensor<float> maxGradNormLocal = inQueueMaxGradNorm.AllocTensor<float>();
            DataCopyPad(maxGradNormLocal, maxGradNormGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
            inQueueMaxGradNorm.EnQue(maxGradNormLocal);
        }
    }

    __aicore__ inline void ApplyAdamWFp32Kernel::Compute(int32_t currentNum) {
        LocalTensor<float> varLocal = inQueueVar.DeQue<float>();
        LocalTensor<float> mLocal = inQueueM.DeQue<float>();
        LocalTensor<float> vLocal = inQueueV.DeQue<float>();
        LocalTensor<float> gradLocal = inQueueGrad.DeQue<float>();
        LocalTensor<float> maxGradNormLocal;

        LocalTensor<float> varOutLocal = outQueueVar.AllocTensor<float>();
        LocalTensor<float> mOutLocal = outQueueM.AllocTensor<float>();
        LocalTensor<float> vOutLocal = outQueueV.AllocTensor<float>();

        LocalTensor<float> tmp1 = calcBufTmp1.Get<float>();
        LocalTensor<float> tmp2 = calcBufTmp2.Get<float>();

        // FP32分支中，不需要Cast，直接基于获取到的内存资源进行高性能原位复用计算

        // =========================================================================
        // Block 1: _gt_compute
        // TBE Logic: gt = -grad if maximize else grad
        // =========================================================================
        if (this->MAXIMIZE_) {
            AscendC::Muls(gradLocal, gradLocal, -1.0f, currentNum);
        }

        // =========================================================================
        // Block 2: _output_m_compute
        // TBE Logic: m_out = m * beta1 - (beta1 + (-1)) * gt
        // =========================================================================
        float beta1_plus_neg_one = this->scalar_beta1_ - 1.0f;
        AscendC::Muls(mOutLocal, mLocal, this->scalar_beta1_, currentNum); // m * beta1 (存入mOut)
        AscendC::Muls(tmp1, gradLocal, beta1_plus_neg_one, currentNum); // (beta1 + (-1)) * gt
        AscendC::Sub(mOutLocal, mOutLocal, tmp1, currentNum); // m_out计算完成

        // =========================================================================
        // Block 3: _output_v_compute
        // TBE Logic: v_out = v * beta2 - (beta2 + (-1)) * gt * gt
        // =========================================================================
        float beta2_plus_neg_one = this->scalar_beta2_ - 1.0f;
        AscendC::Muls(vOutLocal, vLocal, this->scalar_beta2_, currentNum); // v * beta2 (存入vOut)
        AscendC::Mul(tmp1, gradLocal, gradLocal, currentNum); // gt * gt
        AscendC::Muls(tmp1, tmp1, beta2_plus_neg_one, currentNum); // (beta2 + (-1)) * gt * gt
        AscendC::Sub(vOutLocal, vOutLocal, tmp1, currentNum); // v_out计算完成

        // =========================================================================
        // Block 4: _var_t_compute
        // TBE Logic: var_t = var * (1 + (-lr * weight_decay))
        // =========================================================================
        float lr_neg = this->scalar_lr_ * -1.0f;
        float lr_weight_decay_neg = lr_neg * this->scalar_weight_decay_;
        float var_t_right = lr_weight_decay_neg + 1.0f;
        // var_t结果借用最终输出队列的 varOutLocal 存储，后续计算追加结果即可
        AscendC::Muls(varOutLocal, varLocal, var_t_right, currentNum); 

        // =========================================================================
        // Block 5: Denom and var_out compute
        // =========================================================================
        float data_beta1_power_out = this->scalar_beta1_power_ * this->scalar_beta1_;
        float data_beta2_power_out = this->scalar_beta2_power_ * this->scalar_beta2_;
        float beta2_power_out_sub_1 = data_beta2_power_out - 1.0f;
        float beta1_power_out_sub_1 = data_beta1_power_out - 1.0f;

        if (this->AMSGRAD_) {
            maxGradNormLocal = inQueueMaxGradNorm.DeQue<float>();
            AscendC::Max(tmp1, maxGradNormLocal, vOutLocal, currentNum); // tmp1 = max(max_grad, v_out)
            inQueueMaxGradNorm.FreeTensor(maxGradNormLocal);
            AscendC::Muls(tmp1, tmp1, -1.0f, currentNum); // v_t_left = -1 * tmp1
        } else {
            AscendC::Muls(tmp1, vOutLocal, -1.0f, currentNum); // v_t_left = -1 * v_out
        }

        // v_t = v_t_left / (beta2_power_out_sub_1_broad)
        float inv_beta2_power_out_sub_1 = 1.0f / beta2_power_out_sub_1;
        AscendC::Muls(tmp1, tmp1, inv_beta2_power_out_sub_1, currentNum); // tmp1 现在为 v_t
        
        // sqrt_v_t = sqrt(v_t)
        AscendC::Sqrt(tmp1, tmp1, currentNum); 

        // denom = sqrt_v_t + epsilon_broad
        AscendC::Adds(tmp1, tmp1, this->scalar_epsilon_, currentNum); // tmp1 现在为 denom
    
        // step_size
        float step_size = this->scalar_lr_ / beta1_power_out_sub_1;

        // m_out_div_demo = m_out / denom
        AscendC::Div(tmp2, mOutLocal, tmp1, currentNum);

        // m_out_div_demo_mul_step_size
        AscendC::Muls(tmp2, tmp2, step_size, currentNum); 

        // var_out = var_t + (上一步结果)
        // 此时 varOutLocal 内存的是 Block 4 中计算好的 var_t，直接原地累加即可
        AscendC::Add(varOutLocal, varOutLocal, tmp2, currentNum); 

        // =========================================================================
        // Enqueue outputs and Free inputs
        // =========================================================================
        outQueueVar.EnQue(varOutLocal);
        outQueueM.EnQue(mOutLocal);
        outQueueV.EnQue(vOutLocal);

        inQueueVar.FreeTensor(varLocal);
        inQueueM.FreeTensor(mLocal);
        inQueueV.FreeTensor(vLocal);
        inQueueGrad.FreeTensor(gradLocal);
    }

    __aicore__ inline void ApplyAdamWFp32Kernel::CopyOut(int32_t progress, int32_t currentNum) {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(float));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<float> varOutLocal = outQueueVar.DeQue<float>();
        DataCopyPad(varOutGm[progress * this->tileDataNum_], varOutLocal, copyParams);
        outQueueVar.FreeTensor(varOutLocal);

        LocalTensor<float> mOutLocal = outQueueM.DeQue<float>();
        DataCopyPad(mOutGm[progress * this->tileDataNum_], mOutLocal, copyParams);
        outQueueM.FreeTensor(mOutLocal);

        LocalTensor<float> vOutLocal = outQueueV.DeQue<float>(); // 修复了之前的 DeDeQue 问题
        DataCopyPad(vOutGm[progress * this->tileDataNum_], vOutLocal, copyParams);
        outQueueV.FreeTensor(vOutLocal);
    }

    __aicore__ inline void ApplyAdamWFp32Kernel::Process() {
        if (this->tileNum_ <= 0) {
            return;
        }
        int32_t loopCount = this->tileNum_;
        for (int32_t i = 0; i < loopCount; i++) {
            int32_t currentNum = (i == (loopCount - 1)) ? this->tailDataNum_ : this->tileDataNum_;
            CopyIn(i, currentNum);
            Compute(currentNum);
            CopyOut(i, currentNum);
        }
    }

} // namespace MyApplyAdamW

#endif