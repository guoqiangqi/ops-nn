/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#ifndef __APPLY_ADAM_W_BF16_H__
#define __APPLY_ADAM_W_BF16_H__

#include "kernel_operator.h"

using namespace AscendC;

namespace MyApplyAdamW {

    constexpr int32_t SINGLE_BUFFER = 1;
    constexpr int32_t DOUBLE_BUFFER = 2;

    class ApplyAdamWBf16Kernel {
    public:
        __aicore__ inline ApplyAdamWBf16Kernel() {};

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
        
        // Input/Output queues store bf16
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueVar;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueM;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueV;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueGrad;
        TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueMaxGradNorm;
        
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueVar;
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueM;
        TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueV;

        // Float temp buffers for computation (API doesn't support bf16 for Muls/Adds)
        TBuf<QuePosition::VECCALC> calcBufVarFloat;
        TBuf<QuePosition::VECCALC> calcBufMFloat;
        TBuf<QuePosition::VECCALC> calcBufVFloat;
        TBuf<QuePosition::VECCALC> calcBufGradFloat;
        TBuf<QuePosition::VECCALC> calcBufMaxGradNormFloat;
        TBuf<QuePosition::VECCALC> calcBufVarOutFloat;
        TBuf<QuePosition::VECCALC> calcBufMOutFloat;
        TBuf<QuePosition::VECCALC> calcBufVOutFloat;
        TBuf<QuePosition::VECCALC> calcBufTmp1Float;
        TBuf<QuePosition::VECCALC> calcBufTmp2Float;

        // Global Tensors (bfloat16_t)
        GlobalTensor<bfloat16_t> varGm, mGm, vGm, gradGm, maxGradNormGm;
        GlobalTensor<bfloat16_t> varOutGm, mOutGm, vOutGm;

        int64_t bufferNum_ = 2;
        int32_t tileNum_ = 0;
        int32_t tileDataNum_ = 0;
        int32_t tailDataNum_ = 0;
        uint64_t AMSGRAD_ = 0;
        uint64_t MAXIMIZE_ = 0;

        // Scalar variables (仅作数值存储，不进行提前计算)
        float scalar_beta1_power_ = 0;
        float scalar_beta2_power_ = 0;
        float scalar_lr_ = 0;
        float scalar_weight_decay_ = 0;
        float scalar_beta1_ = 0;
        float scalar_beta2_ = 0;
        float scalar_epsilon_ = 0;
    };

    __aicore__ inline void ApplyAdamWBf16Kernel::Init(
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
        varGm.SetGlobalBuffer((__gm__ bfloat16_t*)var + globalBufferIndex, coreDataNum);
        mGm.SetGlobalBuffer((__gm__ bfloat16_t*)m + globalBufferIndex, coreDataNum);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v + globalBufferIndex, coreDataNum);
        gradGm.SetGlobalBuffer((__gm__ bfloat16_t*)grad + globalBufferIndex, coreDataNum);
        if (this->AMSGRAD_) {
            maxGradNormGm.SetGlobalBuffer((__gm__ bfloat16_t*)max_grad_norm + globalBufferIndex, coreDataNum);
        }

        varOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)var_out + globalBufferIndex, coreDataNum);
        mOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)m_out + globalBufferIndex, coreDataNum);
        vOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_out + globalBufferIndex, coreDataNum);

        // =========================================================================
        // 严格参考 apply_one_with_decay，只在 Init 中获取标量数值，不进行业务计算
        // =========================================================================
        GlobalTensor<bfloat16_t> beta1PowerGM, beta2PowerGM, lrGM, weightDecayGM, beta1GM, beta2GM, epsilonGM;
        beta1PowerGM.SetGlobalBuffer((__gm__ bfloat16_t*)beta1_power, 1);
        beta2PowerGM.SetGlobalBuffer((__gm__ bfloat16_t*)beta2_power, 1);
        lrGM.SetGlobalBuffer((__gm__ bfloat16_t*)lr, 1);
        weightDecayGM.SetGlobalBuffer((__gm__ bfloat16_t*)weight_decay, 1);
        beta1GM.SetGlobalBuffer((__gm__ bfloat16_t*)beta1, 1);
        beta2GM.SetGlobalBuffer((__gm__ bfloat16_t*)beta2, 1);
        epsilonGM.SetGlobalBuffer((__gm__ bfloat16_t*)epsilon, 1);

        // Convert bf16 scalar values to float for computation
        this->scalar_beta1_power_ = AscendC::ToFloat(beta1PowerGM.GetValue(0));
        this->scalar_beta2_power_ = AscendC::ToFloat(beta2PowerGM.GetValue(0));
        this->scalar_lr_          = AscendC::ToFloat(lrGM.GetValue(0));
        this->scalar_weight_decay_ = AscendC::ToFloat(weightDecayGM.GetValue(0));
        this->scalar_beta1_       = AscendC::ToFloat(beta1GM.GetValue(0));
        this->scalar_beta2_       = AscendC::ToFloat(beta2GM.GetValue(0));
        this->scalar_epsilon_     = AscendC::ToFloat(epsilonGM.GetValue(0));

        // bf16-sized queues
        pipe.InitBuffer(inQueueVar, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueM, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueV, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueGrad, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));
        if (this->AMSGRAD_) {
            pipe.InitBuffer(inQueueMaxGradNorm, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));
        }

        pipe.InitBuffer(outQueueVar, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueM, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueV, this->bufferNum_, this->tileDataNum_ * sizeof(bfloat16_t));

        // Float temp buffers for computation
        pipe.InitBuffer(calcBufVarFloat, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufMFloat, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufVFloat, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufGradFloat, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufVarOutFloat, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufMOutFloat, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufVOutFloat, this->tileDataNum_ * sizeof(float));
        if (this->AMSGRAD_) {
            pipe.InitBuffer(calcBufMaxGradNormFloat, this->tileDataNum_ * sizeof(float));
        }
        pipe.InitBuffer(calcBufTmp1Float, this->tileDataNum_ * sizeof(float));
        pipe.InitBuffer(calcBufTmp2Float, this->tileDataNum_ * sizeof(float));
    }

    __aicore__ inline void ApplyAdamWBf16Kernel::CopyIn(int32_t progress, int32_t currentNum) {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(bfloat16_t));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<bfloat16_t> varLocal = inQueueVar.AllocTensor<bfloat16_t>();
        DataCopyPad(varLocal, varGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueVar.EnQue(varLocal);

        LocalTensor<bfloat16_t> mLocal = inQueueM.AllocTensor<bfloat16_t>();
        DataCopyPad(mLocal, mGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueM.EnQue(mLocal);

        LocalTensor<bfloat16_t> vLocal = inQueueV.AllocTensor<bfloat16_t>();
        DataCopyPad(vLocal, vGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueV.EnQue(vLocal);

        LocalTensor<bfloat16_t> gradLocal = inQueueGrad.AllocTensor<bfloat16_t>();
        DataCopyPad(gradLocal, gradGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
        inQueueGrad.EnQue(gradLocal);

        if (this->AMSGRAD_) {
            LocalTensor<bfloat16_t> maxGradNormLocal = inQueueMaxGradNorm.AllocTensor<bfloat16_t>();
            DataCopyPad(maxGradNormLocal, maxGradNormGm[progress * this->tileDataNum_], copyParams, {false, 0, 0, 0});
            inQueueMaxGradNorm.EnQue(maxGradNormLocal);
        }
    }

    __aicore__ inline void ApplyAdamWBf16Kernel::Compute(int32_t currentNum) {
        LocalTensor<bfloat16_t> varLocal = inQueueVar.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> mLocal = inQueueM.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> vLocal = inQueueV.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> gradLocal = inQueueGrad.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> maxGradNormLocal;

        LocalTensor<bfloat16_t> varOutLocal = outQueueVar.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> mOutLocal = outQueueM.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> vOutLocal = outQueueV.AllocTensor<bfloat16_t>();

        LocalTensor<float> fVar = calcBufVarFloat.Get<float>();
        LocalTensor<float> fM = calcBufMFloat.Get<float>();
        LocalTensor<float> fV = calcBufVFloat.Get<float>();
        LocalTensor<float> fGrad = calcBufGradFloat.Get<float>();
        LocalTensor<float> fVarOut = calcBufVarOutFloat.Get<float>();
        LocalTensor<float> fMOut = calcBufMOutFloat.Get<float>();
        LocalTensor<float> fVOut = calcBufVOutFloat.Get<float>();
        LocalTensor<float> fTmp1 = calcBufTmp1Float.Get<float>();
        LocalTensor<float> fTmp2 = calcBufTmp2Float.Get<float>();

        // Cast inputs to float (API doesn't support bf16 for Muls/Adds)
        AscendC::Cast(fVar, varLocal, RoundMode::CAST_NONE, currentNum);
        AscendC::Cast(fM, mLocal, RoundMode::CAST_NONE, currentNum);
        AscendC::Cast(fV, vLocal, RoundMode::CAST_NONE, currentNum);
        AscendC::Cast(fGrad, gradLocal, RoundMode::CAST_NONE, currentNum);

        // =========================================================================
        // Block 1: _gt_compute
        // TBE Logic: gt = -grad if maximize else grad
        // =========================================================================
        if (this->MAXIMIZE_) {
            AscendC::Muls(fGrad, fGrad, -1.0f, currentNum);
        }

        // =========================================================================
        // Block 2: _output_m_compute
        // TBE Logic: m_out = m * beta1 - (beta1 + (-1)) * gt
        // =========================================================================
        float beta1_plus_neg_one = this->scalar_beta1_ - 1.0f;
        AscendC::Muls(fMOut, fM, this->scalar_beta1_, currentNum); // m * beta1
        AscendC::Muls(fTmp1, fGrad, beta1_plus_neg_one, currentNum); // (beta1 + (-1)) * gt
        AscendC::Sub(fMOut, fMOut, fTmp1, currentNum); // m_out完成计算

        // =========================================================================
        // Block 3: _output_v_compute
        // TBE Logic: v_out = v * beta2 - (beta2 + (-1)) * gt * gt
        // =========================================================================
        float beta2_plus_neg_one = this->scalar_beta2_ - 1.0f;
        AscendC::Muls(fVOut, fV, this->scalar_beta2_, currentNum); // v * beta2
        AscendC::Mul(fTmp1, fGrad, fGrad, currentNum); // gt * gt
        AscendC::Muls(fTmp1, fTmp1, beta2_plus_neg_one, currentNum); // (beta2 + (-1)) * gt * gt
        AscendC::Sub(fVOut, fVOut, fTmp1, currentNum); // v_out完成计算

        // =========================================================================
        // Block 4: _var_t_compute
        // TBE Logic: var_t = var * (1 + (-lr * weight_decay))
        // =========================================================================
        float lr_neg = this->scalar_lr_ * -1.0f;
        float lr_weight_decay_neg = lr_neg * this->scalar_weight_decay_;
        float var_t_right = lr_weight_decay_neg + 1.0f;
        AscendC::Muls(fVarOut, fVar, var_t_right, currentNum); // var_t结果借用 fVarOut 存储

        // =========================================================================
        // Block 5: Denom and var_out compute (Main logic)
        // =========================================================================
        // TBE: data_beta1_power_out = tbe.vmul(beta1_power, beta1)
        // TBE: data_beta2_power_out = tbe.vmul(beta2_power, beta2)
        // TBE: beta2_power_out_sub_1 = tbe.vadds(data_beta2_power_out, s_neg_one)
        // TBE: beta1_power_out_sub_1 = tbe.vadds(data_beta1_power_out, s_neg_one)
        float data_beta1_power_out = this->scalar_beta1_power_ * this->scalar_beta1_;
        float data_beta2_power_out = this->scalar_beta2_power_ * this->scalar_beta2_;
        float beta2_power_out_sub_1 = data_beta2_power_out - 1.0f;
        float beta1_power_out_sub_1 = data_beta1_power_out - 1.0f;

        // TBE: amsgrad 分支获取 v_t_left
        if (this->AMSGRAD_) {
            maxGradNormLocal = inQueueMaxGradNorm.DeQue<bfloat16_t>();
            LocalTensor<float> fMaxGradNorm = calcBufMaxGradNormFloat.Get<float>();
            AscendC::Cast(fMaxGradNorm, maxGradNormLocal, RoundMode::CAST_NONE, currentNum);
            
            // data_max_grad_norm_out = max(max_grad_norm, v_out)
            AscendC::Max(fTmp1, fMaxGradNorm, fVOut, currentNum);
            inQueueMaxGradNorm.FreeTensor(maxGradNormLocal);
            
            // v_t_left = -1 * data_max_grad_norm_out
            AscendC::Muls(fTmp1, fTmp1, -1.0f, currentNum);
        } else {
            // v_t_left = -1 * v_out
            AscendC::Muls(fTmp1, fVOut, -1.0f, currentNum);
        }

        // TBE: v_t = tbe.vdiv(v_t_left, beta2_power_out_sub_1_broad)
        // Note: 除以标量等于乘以其倒数，提升性能
        float inv_beta2_power_out_sub_1 = 1.0f / beta2_power_out_sub_1;
        AscendC::Muls(fTmp1, fTmp1, inv_beta2_power_out_sub_1, currentNum); // fTmp1为v_t
        
        // TBE: sqrt_v_t = tbe.vsqrt(v_t)
        AscendC::Sqrt(fTmp1, fTmp1, currentNum); 

        // TBE: denom = tbe.vadd(sqrt_v_t, epsilon_broad)
        AscendC::Adds(fTmp1, fTmp1, this->scalar_epsilon_, currentNum); // fTmp1为denom
    
        // TBE: step_size = tbe.vdiv(lr, beta1_power_out_sub_1)
        float step_size = this->scalar_lr_ / beta1_power_out_sub_1;

        // TBE: m_out_div_demo = tbe.vdiv(data_m_out, denom)
        AscendC::Div(fTmp2, fMOut, fTmp1, currentNum);

        // TBE: m_out_div_demo_mul_step_size = tbe.vmul(step_size_broad, m_out_div_demo)
        AscendC::Muls(fTmp2, fTmp2, step_size, currentNum); 

        // TBE: data_var_out = tbe.vadd(var_t, m_out_div_demo_mul_step_size)
        // 注意此时 fVarOut 里存储的是此前的 var_t，直接相加即可得到最终的 var_out
        AscendC::Add(fVarOut, fVarOut, fTmp2, currentNum); 

        // =========================================================================
        // Cast outputs back to bf16
        // =========================================================================
        AscendC::Cast(varOutLocal, fVarOut, RoundMode::CAST_ROUND, currentNum);
        AscendC::Cast(mOutLocal, fMOut, RoundMode::CAST_ROUND, currentNum);
        AscendC::Cast(vOutLocal, fVOut, RoundMode::CAST_ROUND, currentNum);

        outQueueVar.EnQue(varOutLocal);
        outQueueM.EnQue(mOutLocal);
        outQueueV.EnQue(vOutLocal);

        inQueueVar.FreeTensor(varLocal);
        inQueueM.FreeTensor(mLocal);
        inQueueV.FreeTensor(vLocal);
        inQueueGrad.FreeTensor(gradLocal);
    }

    __aicore__ inline void ApplyAdamWBf16Kernel::CopyOut(int32_t progress, int32_t currentNum) {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(bfloat16_t));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<bfloat16_t> varOutLocal = outQueueVar.DeQue<bfloat16_t>();
        DataCopyPad(varOutGm[progress * this->tileDataNum_], varOutLocal, copyParams);
        outQueueVar.FreeTensor(varOutLocal);

        LocalTensor<bfloat16_t> mOutLocal = outQueueM.DeQue<bfloat16_t>();
        DataCopyPad(mOutGm[progress * this->tileDataNum_], mOutLocal, copyParams);
        outQueueM.FreeTensor(mOutLocal);

        LocalTensor<bfloat16_t> vOutLocal = outQueueV.DeQue<bfloat16_t>();
        DataCopyPad(vOutGm[progress * this->tileDataNum_], vOutLocal, copyParams);
        outQueueV.FreeTensor(vOutLocal);
    }

    __aicore__ inline void ApplyAdamWBf16Kernel::Process() {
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