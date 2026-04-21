/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#ifndef __APPLY_ADAM_W_FP16_H__
#define __APPLY_ADAM_W_FP16_H__

#include "kernel_operator.h"

using namespace AscendC;

namespace MyApplyAdamW {

    constexpr int32_t SINGLE_BUFFER = 1;
    constexpr int32_t DOUBLE_BUFFER = 2;

    class ApplyAdamWFp16Kernel {
    public:
        __aicore__ inline ApplyAdamWFp16Kernel() {};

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
        
        // Input/Output queues store float16 (half)
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueVar;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueM;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueV;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueGrad;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueMaxGradNorm;
        
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueVar;
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueM;
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueV;

        // FP16 计算中需要两个 half 缓冲用于一般计算流转
        TBuf<QuePosition::VECCALC> calcBufTmp1;
        TBuf<QuePosition::VECCALC> calcBufTmp2;
        // 专门为 Sqrt 操作分配的 Float 缓冲（遵循文档：half -> float -> half）
        TBuf<QuePosition::VECCALC> calcBufSqrtFloat;

        // Global Tensors (half)
        GlobalTensor<half> varGm, mGm, vGm, gradGm, maxGradNormGm;
        GlobalTensor<half> varOutGm, mOutGm, vOutGm;

        int64_t bufferNum_ = 2;
        int32_t tileNum_ = 0;
        int32_t tileDataNum_ = 0;
        int32_t tailDataNum_ = 0;
        uint64_t AMSGRAD_ = 0;
        uint64_t MAXIMIZE_ = 0;

        // Scalar variables (存储为 float 保证最高精度，避免传参截断，统一到 Compute 下沉计算)
        float scalar_beta1_power_ = 0;
        float scalar_beta2_power_ = 0;
        float scalar_lr_ = 0;
        float scalar_weight_decay_ = 0;
        float scalar_beta1_ = 0;
        float scalar_beta2_ = 0;
        float scalar_epsilon_ = 0;
    };

    __aicore__ inline void ApplyAdamWFp16Kernel::Init(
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
        varGm.SetGlobalBuffer((__gm__ half*)var + globalBufferIndex, coreDataNum);
        mGm.SetGlobalBuffer((__gm__ half*)m + globalBufferIndex, coreDataNum);
        vGm.SetGlobalBuffer((__gm__ half*)v + globalBufferIndex, coreDataNum);
        gradGm.SetGlobalBuffer((__gm__ half*)grad + globalBufferIndex, coreDataNum);
        if (this->AMSGRAD_) {
            maxGradNormGm.SetGlobalBuffer((__gm__ half*)max_grad_norm + globalBufferIndex, coreDataNum);
        }

        varOutGm.SetGlobalBuffer((__gm__ half*)var_out + globalBufferIndex, coreDataNum);
        mOutGm.SetGlobalBuffer((__gm__ half*)m_out + globalBufferIndex, coreDataNum);
        vOutGm.SetGlobalBuffer((__gm__ half*)v_out + globalBufferIndex, coreDataNum);

        // =========================================================================
        // 严格遵循：Init 中仅获取标量数值，不进行预计算加减法
        // =========================================================================
        GlobalTensor<half> beta1PowerGM, beta2PowerGM, lrGM, weightDecayGM, beta1GM, beta2GM, epsilonGM;
        beta1PowerGM.SetGlobalBuffer((__gm__ half*)beta1_power, 1);
        beta2PowerGM.SetGlobalBuffer((__gm__ half*)beta2_power, 1);
        lrGM.SetGlobalBuffer((__gm__ half*)lr, 1);
        weightDecayGM.SetGlobalBuffer((__gm__ half*)weight_decay, 1);
        beta1GM.SetGlobalBuffer((__gm__ half*)beta1, 1);
        beta2GM.SetGlobalBuffer((__gm__ half*)beta2, 1);
        epsilonGM.SetGlobalBuffer((__gm__ half*)epsilon, 1);

        // 获取标量并存入 float（因为标量单元原生支持从 half 强转为 float）
        this->scalar_beta1_power_ = static_cast<float>(beta1PowerGM.GetValue(0));
        this->scalar_beta2_power_ = static_cast<float>(beta2PowerGM.GetValue(0));
        this->scalar_lr_          = static_cast<float>(lrGM.GetValue(0));
        this->scalar_weight_decay_ = static_cast<float>(weightDecayGM.GetValue(0));
        this->scalar_beta1_       = static_cast<float>(beta1GM.GetValue(0));
        this->scalar_beta2_       = static_cast<float>(beta2GM.GetValue(0));
        this->scalar_epsilon_     = static_cast<float>(epsilonGM.GetValue(0));

        // half-sized queues
        pipe.InitBuffer(inQueueVar, this->bufferNum_, this->tileDataNum_ * sizeof(half));
        pipe.InitBuffer(inQueueM, this->bufferNum_, this->tileDataNum_ * sizeof(half));
        pipe.InitBuffer(inQueueV, this->bufferNum_, this->tileDataNum_ * sizeof(half));
        pipe.InitBuffer(inQueueGrad, this->bufferNum_, this->tileDataNum_ * sizeof(half));
        if (this->AMSGRAD_) {
            pipe.InitBuffer(inQueueMaxGradNorm, this->bufferNum_, this->tileDataNum_ * sizeof(half));
        }

        pipe.InitBuffer(outQueueVar, this->bufferNum_, this->tileDataNum_ * sizeof(half));
        pipe.InitBuffer(outQueueM, this->bufferNum_, this->tileDataNum_ * sizeof(half));
        pipe.InitBuffer(outQueueV, this->bufferNum_, this->tileDataNum_ * sizeof(half));

        // 计算缓冲
        pipe.InitBuffer(calcBufTmp1, this->tileDataNum_ * sizeof(half));
        pipe.InitBuffer(calcBufTmp2, this->tileDataNum_ * sizeof(half));
        // Sqrt 用 Float32 计算缓冲
        pipe.InitBuffer(calcBufSqrtFloat, this->tileDataNum_ * sizeof(float));
    }

    __aicore__ inline void ApplyAdamWFp16Kernel::CopyIn(int32_t progress, int32_t currentNum) {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(half));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<half> varLocal = inQueueVar.AllocTensor<half>();
        DataCopyPad(varLocal, varGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueVar.EnQue(varLocal);

        LocalTensor<half> mLocal = inQueueM.AllocTensor<half>();
        DataCopyPad(mLocal, mGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueM.EnQue(mLocal);

        LocalTensor<half> vLocal = inQueueV.AllocTensor<half>();
        DataCopyPad(vLocal, vGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueV.EnQue(vLocal);

        LocalTensor<half> gradLocal = inQueueGrad.AllocTensor<half>();
        DataCopyPad(gradLocal, gradGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueGrad.EnQue(gradLocal);

        if (this->AMSGRAD_) {
            LocalTensor<half> maxGradNormLocal = inQueueMaxGradNorm.AllocTensor<half>();
            DataCopyPad(maxGradNormLocal, maxGradNormGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
            inQueueMaxGradNorm.EnQue(maxGradNormLocal);
        }
    }

    __aicore__ inline void ApplyAdamWFp16Kernel::Compute(int32_t currentNum) {
        LocalTensor<half> varLocal = inQueueVar.DeQue<half>();
        LocalTensor<half> mLocal = inQueueM.DeQue<half>();
        LocalTensor<half> vLocal = inQueueV.DeQue<half>();
        LocalTensor<half> gradLocal = inQueueGrad.DeQue<half>();
        LocalTensor<half> maxGradNormLocal;

        LocalTensor<half> varOutLocal = outQueueVar.AllocTensor<half>();
        LocalTensor<half> mOutLocal = outQueueM.AllocTensor<half>();
        LocalTensor<half> vOutLocal = outQueueV.AllocTensor<half>();

        LocalTensor<half> tmp1 = calcBufTmp1.Get<half>();
        LocalTensor<half> tmp2 = calcBufTmp2.Get<half>();
        LocalTensor<float> fSqrtFloat = calcBufSqrtFloat.Get<float>();

        // =========================================================================
        // 在 Compute 内完成 TBE 的标量算数计算，并转换为 half 送给向量算子
        // =========================================================================
        half h_neg_one = static_cast<half>(-1.0f);
        half h_beta1 = static_cast<half>(this->scalar_beta1_);
        half h_beta1_minus_1 = static_cast<half>(this->scalar_beta1_ - 1.0f);
        half h_beta2 = static_cast<half>(this->scalar_beta2_);
        half h_beta2_minus_1 = static_cast<half>(this->scalar_beta2_ - 1.0f);
        
        float lr_weight_decay_neg = (-1.0f * this->scalar_lr_) * this->scalar_weight_decay_;
        half h_var_t_right = static_cast<half>(1.0f + lr_weight_decay_neg);

        float data_beta1_power_out = this->scalar_beta1_power_ * this->scalar_beta1_;
        float data_beta2_power_out = this->scalar_beta2_power_ * this->scalar_beta2_;
        float beta1_power_out_sub_1 = data_beta1_power_out - 1.0f;
        float beta2_power_out_sub_1 = data_beta2_power_out - 1.0f;
        
        half h_inv_beta2_power_out_sub_1 = static_cast<half>(1.0f / beta2_power_out_sub_1);
        half h_epsilon = static_cast<half>(this->scalar_epsilon_);
        half h_step_size = static_cast<half>(this->scalar_lr_ / beta1_power_out_sub_1);

        // =========================================================================
        // Block 1: _gt_compute
        // TBE Logic: gt = -grad if maximize else grad
        // =========================================================================
        if (this->MAXIMIZE_) {
            AscendC::Muls(gradLocal, gradLocal, h_neg_one, currentNum);
        }

        // =========================================================================
        // Block 2: _output_m_compute
        // TBE Logic: m_out = m * beta1 - (beta1 + (-1)) * gt
        // =========================================================================
        AscendC::Muls(mOutLocal, mLocal, h_beta1, currentNum); // m * beta1
        AscendC::Muls(tmp1, gradLocal, h_beta1_minus_1, currentNum); // (beta1 + (-1)) * gt
        AscendC::Sub(mOutLocal, mOutLocal, tmp1, currentNum); // m_out计算完成

        // =========================================================================
        // Block 3: _output_v_compute
        // TBE Logic: v_out = v * beta2 - (beta2 + (-1)) * gt * gt
        // =========================================================================
        AscendC::Muls(vOutLocal, vLocal, h_beta2, currentNum); // v * beta2
        AscendC::Mul(tmp1, gradLocal, gradLocal, currentNum); // gt * gt
        AscendC::Muls(tmp1, tmp1, h_beta2_minus_1, currentNum); // (beta2 + (-1)) * gt * gt
        AscendC::Sub(vOutLocal, vOutLocal, tmp1, currentNum); // v_out计算完成

        // =========================================================================
        // Block 4: _var_t_compute
        // TBE Logic: var_t = var * (1 + (-lr * weight_decay))
        // =========================================================================
        AscendC::Muls(varOutLocal, varLocal, h_var_t_right, currentNum); // var_t结果借用varOutLocal存储

        // =========================================================================
        // Block 5: Denom and var_out compute
        // =========================================================================
        if (this->AMSGRAD_) {
            maxGradNormLocal = inQueueMaxGradNorm.DeQue<half>();
            AscendC::Max(tmp1, maxGradNormLocal, vOutLocal, currentNum); // tmp1 = max(max_grad, v_out)
            inQueueMaxGradNorm.FreeTensor(maxGradNormLocal);
            AscendC::Muls(tmp1, tmp1, h_neg_one, currentNum); // v_t_left = -1 * tmp1
        } else {
            AscendC::Muls(tmp1, vOutLocal, h_neg_one, currentNum); // v_t_left = -1 * v_out
        }

        // v_t = v_t_left / (beta2_power_out_sub_1_broad)
        AscendC::Muls(tmp1, tmp1, h_inv_beta2_power_out_sub_1, currentNum); // tmp1 为 v_t
        
        // -------------------------------------------------------------------------
        // 【关键实现】仅Sqrt时: half -> float -> half 
        // -------------------------------------------------------------------------
        AscendC::Cast(fSqrtFloat, tmp1, RoundMode::CAST_NONE, currentNum); // 无损强转到 float
        AscendC::Sqrt(fSqrtFloat, fSqrtFloat, currentNum); // 高精度 Sqrt 计算
        AscendC::Cast(tmp1, fSqrtFloat, RoundMode::CAST_ROUND, currentNum); // 带舍入地转回 half
        // -------------------------------------------------------------------------

        // denom = sqrt_v_t + epsilon_broad
        AscendC::Adds(tmp1, tmp1, h_epsilon, currentNum); // tmp1 现为 denom
    
        // m_out_div_demo = m_out / denom
        AscendC::Div(tmp2, mOutLocal, tmp1, currentNum);

        // m_out_div_demo_mul_step_size = m_out_div_demo * step_size
        AscendC::Muls(tmp2, tmp2, h_step_size, currentNum); 

        // var_out = var_t + m_out_div_demo_mul_step_size
        // varOutLocal 内存的是已算好的 var_t，直接原地累加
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

    __aicore__ inline void ApplyAdamWFp16Kernel::CopyOut(int32_t progress, int32_t currentNum) {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(half));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<half> varOutLocal = outQueueVar.DeQue<half>();
        DataCopyPad(varOutGm[progress * this->tileDataNum_], varOutLocal, copyParams);
        outQueueVar.FreeTensor(varOutLocal);

        LocalTensor<half> mOutLocal = outQueueM.DeQue<half>();
        DataCopyPad(mOutGm[progress * this->tileDataNum_], mOutLocal, copyParams);
        outQueueM.FreeTensor(mOutLocal);

        LocalTensor<half> vOutLocal = outQueueV.DeQue<half>(); 
        DataCopyPad(vOutGm[progress * this->tileDataNum_], vOutLocal, copyParams);
        outQueueV.FreeTensor(vOutLocal);
    }

    __aicore__ inline void ApplyAdamWFp16Kernel::Process() {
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