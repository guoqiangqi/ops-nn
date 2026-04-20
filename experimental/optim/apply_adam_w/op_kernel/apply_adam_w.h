/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 #ifndef __APPLY_ADAM_W_H__
 #define __APPLY_ADAM_W_H__
 
 #include "kernel_operator.h"
 #include "kernel_tiling/kernel_tiling.h"
 #include "apply_adam_w_tiling_data.h"
 #include "apply_adam_w_tiling_key.h"
 
 using namespace AscendC;
 
 namespace MyApplyAdamW {
 
     constexpr int32_t SINGLE_BUFFER = 1;
     constexpr int32_t DOUBLE_BUFFER = 2;
 
     template <typename T>
     class KernelApplyAdamW {
     public:
         __aicore__ inline KernelApplyAdamW() {}
         
         // Init 中传入 GM_ADDR 及 相关的标量属性
         __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad, GM_ADDR max_grad_norm, 
                                      GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                                      GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay, GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
                                      uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
                                      uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, 
                                      uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t buffersign, uint64_t amsgrad, uint64_t maximize);
                                      
         __aicore__ inline void Process();
 
     private:
         __aicore__ inline void CopyIn(int32_t progress);
         __aicore__ inline void CopyOut(int32_t progress);
         __aicore__ inline void Compute(int32_t progress);
 
         // 提取统一的核心计算模板，避免 bfloat16 和常规类型的代码冗余
         template <typename ComputeT>
         __aicore__ inline void ComputeCore(
             AscendC::LocalTensor<ComputeT>& varOut, AscendC::LocalTensor<ComputeT>& mOut, AscendC::LocalTensor<ComputeT>& vOut,
             AscendC::LocalTensor<ComputeT>& varIn, AscendC::LocalTensor<ComputeT>& mIn, AscendC::LocalTensor<ComputeT>& vIn, 
             AscendC::LocalTensor<ComputeT>& gradIn, 
             AscendC::LocalTensor<ComputeT>& calcBuf1Tensor, AscendC::LocalTensor<ComputeT>& calcBuf2Tensor);
             
         template <typename ComputeT>
         __aicore__ inline void ComputeDenom(
             AscendC::LocalTensor<ComputeT>& vOut, AscendC::LocalTensor<ComputeT>& maxGradNormIn, 
             AscendC::LocalTensor<ComputeT>& calcBuf1Tensor);
             
     private:
         AscendC::TPipe pipe;
         
         // In Queues
         AscendC::TQue<AscendC::QuePosition::VECIN, DOUBLE_BUFFER> inQueueVar;
         AscendC::TQue<AscendC::QuePosition::VECIN, DOUBLE_BUFFER> inQueueM;
         AscendC::TQue<AscendC::QuePosition::VECIN, DOUBLE_BUFFER> inQueueV;
         AscendC::TQue<AscendC::QuePosition::VECIN, DOUBLE_BUFFER> inQueueGrad;
         AscendC::TQue<AscendC::QuePosition::VECIN, DOUBLE_BUFFER> inQueueMaxGradNorm;
         
         // Out Queues
         AscendC::TQue<AscendC::QuePosition::VECOUT, DOUBLE_BUFFER> outQueueVar;
         AscendC::TQue<AscendC::QuePosition::VECOUT, DOUBLE_BUFFER> outQueueM;
         AscendC::TQue<AscendC::QuePosition::VECOUT, DOUBLE_BUFFER> outQueueV;
 
         // Calc Buffers (用于常规类型的计算缓冲)
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf1;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf2;
 
         // BFloat16/Half 专用的 Float32 计算与转换缓冲
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufVarFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufMFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufVFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufGradFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufMaxGradNormFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufVarOutFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufMOutFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufVOutFloat;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf1Float;
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf2Float;
 
         // Global Tensors
         AscendC::GlobalTensor<T> varGm;
         AscendC::GlobalTensor<T> mGm;
         AscendC::GlobalTensor<T> vGm;
         AscendC::GlobalTensor<T> gradGm;
         AscendC::GlobalTensor<T> maxGradNormGm;
         
         AscendC::GlobalTensor<T> varOutGm;
         AscendC::GlobalTensor<T> mOutGm;
         AscendC::GlobalTensor<T> vOutGm;
 
         // Scalar pre-computed values
         float beta1, beta2, epsilon;
         float beta1_minus_1, beta2_minus_1;
         float var_t_factor;
         float v_t_divisor;
         float step_size;
 
         uint64_t coreDataNum;
         uint64_t globalBufferIndex;
         uint64_t tileNum;
         uint64_t tileDataNum;
         uint64_t tailDataNum;
         uint64_t processDataNum;
         uint64_t AMSGRAD;
         uint64_t MAXIMIZE;
     };
 
     template <typename T>
     __aicore__ inline void KernelApplyAdamW<T>::Init(
         GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad, GM_ADDR max_grad_norm, 
         GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
         GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay, GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
         uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
         uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, 
         uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t buffersign, uint64_t amsgrad, uint64_t maximize) {
         
         ASSERT(GetBlockNum() != 0 && "block dim cant be zero");
         uint32_t CoreId = GetBlockIdx();
         this->tileDataNum = tileDataNum; 
         this->AMSGRAD = amsgrad;
         this->MAXIMIZE = maximize;
         uint64_t BUFFER_NUM = (buffersign == 1) ? DOUBLE_BUFFER : SINGLE_BUFFER;
         
         if (CoreId < tailBlockNum) {
             this->coreDataNum = bigCoreDataNum;
             this->tileNum = finalBigTileNum;
             this->tailDataNum = bigTailDataNum;
             this->globalBufferIndex = CoreId * bigCoreDataNum;
         } else {
             this->coreDataNum = smallCoreDataNum;
             this->tileNum = finalSmallTileNum;
             this->tailDataNum = smallTailDataNum;
             this->globalBufferIndex = CoreId * bigCoreDataNum - (bigCoreDataNum - smallCoreDataNum) * (CoreId - tailBlockNum);
         }
 
         // Initialize Global Tensors
         varGm.SetGlobalBuffer((__gm__ T*)var + this->globalBufferIndex, this->coreDataNum);
         mGm.SetGlobalBuffer((__gm__ T*)m + this->globalBufferIndex, this->coreDataNum);
         vGm.SetGlobalBuffer((__gm__ T*)v + this->globalBufferIndex, this->coreDataNum);
         gradGm.SetGlobalBuffer((__gm__ T*)grad + this->globalBufferIndex, this->coreDataNum);
         if (AMSGRAD) {
             maxGradNormGm.SetGlobalBuffer((__gm__ T*)max_grad_norm + this->globalBufferIndex, this->coreDataNum);
         }
 
         varOutGm.SetGlobalBuffer((__gm__ T*)var_out + this->globalBufferIndex, this->coreDataNum);
         mOutGm.SetGlobalBuffer((__gm__ T*)m_out + this->globalBufferIndex, this->coreDataNum);
         vOutGm.SetGlobalBuffer((__gm__ T*)v_out + this->globalBufferIndex, this->coreDataNum);
 
 
         AscendC::GlobalTensor<T> beta1PowerGm, beta2PowerGm, lrGm, weightDecayGm, beta1Gm, beta2Gm, epsilonGm;
         beta1PowerGm.SetGlobalBuffer((__gm__ T*)beta1_power, 1);
         beta2PowerGm.SetGlobalBuffer((__gm__ T*)beta2_power, 1);
         lrGm.SetGlobalBuffer((__gm__ T*)lr, 1);
         weightDecayGm.SetGlobalBuffer((__gm__ T*)weight_decay, 1);
         beta1Gm.SetGlobalBuffer((__gm__ T*)beta1, 1);
         beta2Gm.SetGlobalBuffer((__gm__ T*)beta2, 1);
         epsilonGm.SetGlobalBuffer((__gm__ T*)epsilon, 1);
 
         float gm_beta1_power, gm_beta2_power, gm_lr, gm_weight_decay, gm_beta1, gm_beta2, gm_epsilon;
 
         if constexpr (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
             // bfloat16 和 half 使用专用内联函数转换为 float，避免后端 Cast 指令报错
             gm_beta1_power  = AscendC::ToFloat(beta1PowerGm.GetValue(0));
             gm_beta2_power  = AscendC::ToFloat(beta2PowerGm.GetValue(0));
             gm_lr           = AscendC::ToFloat(lrGm.GetValue(0));
             gm_weight_decay = AscendC::ToFloat(weightDecayGm.GetValue(0));
             gm_beta1        = AscendC::ToFloat(beta1Gm.GetValue(0));
             gm_beta2        = AscendC::ToFloat(beta2Gm.GetValue(0));
             gm_epsilon      = AscendC::ToFloat(epsilonGm.GetValue(0));
         } else {
             // fp32 可以直接强转
             gm_beta1_power  = static_cast<float>(beta1PowerGm.GetValue(0));
             gm_beta2_power  = static_cast<float>(beta2PowerGm.GetValue(0));
             gm_lr           = static_cast<float>(lrGm.GetValue(0));
             gm_weight_decay = static_cast<float>(weightDecayGm.GetValue(0));
             gm_beta1        = static_cast<float>(beta1Gm.GetValue(0));
             gm_beta2        = static_cast<float>(beta2Gm.GetValue(0));
             gm_epsilon      = static_cast<float>(epsilonGm.GetValue(0));
         }
 
         this->beta1 = gm_beta1;
         this->beta2 = gm_beta2; 
         this->epsilon = gm_epsilon;
         this->beta1_minus_1 = gm_beta1 - static_cast<float>(1.0);
         this->beta2_minus_1 = gm_beta2 - static_cast<float>(1.0);
         this->var_t_factor = static_cast<float>(1.0) - (gm_lr * gm_weight_decay);
 
         float beta1_power_out = gm_beta1_power * gm_beta1;
         float beta2_power_out = gm_beta2_power * gm_beta2;
         float beta1_power_out_sub_1 = beta1_power_out - static_cast<float>(1.0);
         float beta2_power_out_sub_1 = beta2_power_out - static_cast<float>(1.0);
 
         this->step_size = gm_lr / beta1_power_out_sub_1;
         this->v_t_divisor = static_cast<float>(1.0) / beta2_power_out_sub_1;
 
         // Initialize Pipes & IO Buffers
         pipe.InitBuffer(inQueueVar, BUFFER_NUM, this->tileDataNum * sizeof(T));
         pipe.InitBuffer(inQueueM, BUFFER_NUM, this->tileDataNum * sizeof(T));
         pipe.InitBuffer(inQueueV, BUFFER_NUM, this->tileDataNum * sizeof(T));
         pipe.InitBuffer(inQueueGrad, BUFFER_NUM, this->tileDataNum * sizeof(T));
         if (AMSGRAD) {
             pipe.InitBuffer(inQueueMaxGradNorm, BUFFER_NUM, this->tileDataNum * sizeof(T));
         }
 
         pipe.InitBuffer(outQueueVar, BUFFER_NUM, this->tileDataNum * sizeof(T));
         pipe.InitBuffer(outQueueM, BUFFER_NUM, this->tileDataNum * sizeof(T));
         pipe.InitBuffer(outQueueV, BUFFER_NUM, this->tileDataNum * sizeof(T));
 
         // BFloat16/Half 需要单独申请 Float32 的计算缓冲
         if constexpr (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
             pipe.InitBuffer(calcBufVarFloat, this->tileDataNum * sizeof(float));
             pipe.InitBuffer(calcBufMFloat, this->tileDataNum * sizeof(float));
             pipe.InitBuffer(calcBufVFloat, this->tileDataNum * sizeof(float));
             pipe.InitBuffer(calcBufGradFloat, this->tileDataNum * sizeof(float));
             pipe.InitBuffer(calcBufVarOutFloat, this->tileDataNum * sizeof(float));
             pipe.InitBuffer(calcBufMOutFloat, this->tileDataNum * sizeof(float));
             pipe.InitBuffer(calcBufVOutFloat, this->tileDataNum * sizeof(float));
             if (AMSGRAD) {
                 pipe.InitBuffer(calcBufMaxGradNormFloat, this->tileDataNum * sizeof(float));
             }
             pipe.InitBuffer(calcBuf1Float, this->tileDataNum * sizeof(float));
             pipe.InitBuffer(calcBuf2Float, this->tileDataNum * sizeof(float));
         } else {
             pipe.InitBuffer(calcBuf1, this->tileDataNum * sizeof(T));
             pipe.InitBuffer(calcBuf2, this->tileDataNum * sizeof(T));
         }
     }
 
     template <typename T>
     __aicore__ inline void KernelApplyAdamW<T>::Process() {
         int32_t loopCount = this->tileNum;
         if (loopCount == 0) return;
 
         this->processDataNum = this->tileDataNum;
         for(int32_t i = 0; i < loopCount - 1; i++) {
             CopyIn(i);
             Compute(i);
             CopyOut(i);
         }
         this->processDataNum = this->tailDataNum;
         CopyIn(loopCount - 1);
         Compute(loopCount - 1);
         CopyOut(loopCount - 1);
     }
 
     template <typename T>
     __aicore__ inline void KernelApplyAdamW<T>::CopyIn(int32_t progress) {
         AscendC::LocalTensor<T> varLocal = inQueueVar.AllocTensor<T>();
         AscendC::LocalTensor<T> mLocal = inQueueM.AllocTensor<T>();
         AscendC::LocalTensor<T> vLocal = inQueueV.AllocTensor<T>();
         AscendC::LocalTensor<T> gradLocal = inQueueGrad.AllocTensor<T>();
 
         AscendC::DataCopy(varLocal, varGm[progress * this->tileDataNum], this->processDataNum);
         AscendC::DataCopy(mLocal, mGm[progress * this->tileDataNum], this->processDataNum);
         AscendC::DataCopy(vLocal, vGm[progress * this->tileDataNum], this->processDataNum);
         AscendC::DataCopy(gradLocal, gradGm[progress * this->tileDataNum], this->processDataNum);
 
         inQueueVar.EnQue(varLocal);
         inQueueM.EnQue(mLocal);
         inQueueV.EnQue(vLocal);
         inQueueGrad.EnQue(gradLocal);
 
         if (AMSGRAD) {
             AscendC::LocalTensor<T> maxGradNormLocal = inQueueMaxGradNorm.AllocTensor<T>();
             AscendC::DataCopy(maxGradNormLocal, maxGradNormGm[progress * this->tileDataNum], this->processDataNum);
             inQueueMaxGradNorm.EnQue(maxGradNormLocal);
         }
     }
 
     template <typename T>
     template <typename ComputeT>
     __aicore__ inline void KernelApplyAdamW<T>::ComputeCore(
         AscendC::LocalTensor<ComputeT>& varOut, AscendC::LocalTensor<ComputeT>& mOut, AscendC::LocalTensor<ComputeT>& vOut,
         AscendC::LocalTensor<ComputeT>& varIn, AscendC::LocalTensor<ComputeT>& mIn, AscendC::LocalTensor<ComputeT>& vIn, 
         AscendC::LocalTensor<ComputeT>& gradIn, 
         AscendC::LocalTensor<ComputeT>& calcBuf1Tensor, AscendC::LocalTensor<ComputeT>& calcBuf2Tensor) {
 
         // _gt_compute 
         if (MAXIMIZE) {
             AscendC::Muls(gradIn, gradIn, static_cast<ComputeT>(-1.0f), this->processDataNum);
         }
 
         //_output_m_compute 
         AscendC::Muls(mOut, mIn, static_cast<ComputeT>(this->beta1), this->processDataNum);
         AscendC::Muls(calcBuf1Tensor, gradIn, static_cast<ComputeT>(this->beta1_minus_1), this->processDataNum);
         AscendC::Sub(mOut, mOut, calcBuf1Tensor, this->processDataNum);
 
         //_output_v_compute
         AscendC::Muls(vOut, vIn, static_cast<ComputeT>(this->beta2), this->processDataNum);
         AscendC::Mul(calcBuf2Tensor, gradIn, gradIn, this->processDataNum);
         AscendC::Muls(calcBuf2Tensor, calcBuf2Tensor, static_cast<ComputeT>(this->beta2_minus_1), this->processDataNum);
         AscendC::Sub(vOut, vOut, calcBuf2Tensor, this->processDataNum);
 
         //_var_t_compute
         AscendC::Muls(varOut, varIn, static_cast<ComputeT>(this->var_t_factor), this->processDataNum);
     }
     
     template <typename T>
     template <typename ComputeT> 
     __aicore__ inline void KernelApplyAdamW<T>::ComputeDenom(
         AscendC::LocalTensor<ComputeT>& vOut, AscendC::LocalTensor<ComputeT>& maxGradNormIn, 
         AscendC::LocalTensor<ComputeT>& calcBuf1Tensor)
     {
         if (AMSGRAD) {
             AscendC::Max(calcBuf1Tensor, maxGradNormIn, vOut, this->processDataNum);
             AscendC::Muls(calcBuf1Tensor, calcBuf1Tensor, static_cast<ComputeT>(-1.0f), this->processDataNum);
         } else {
             AscendC::Muls(calcBuf1Tensor, vOut, static_cast<ComputeT>(-1.0f), this->processDataNum);
         }
     }
 
     template <typename T>
     __aicore__ inline void KernelApplyAdamW<T>::Compute(int32_t progress) {
         // Dequeue Inputs
         AscendC::LocalTensor<T> varLocal = inQueueVar.DeQue<T>();
         AscendC::LocalTensor<T> mLocal = inQueueM.DeQue<T>();
         AscendC::LocalTensor<T> vLocal = inQueueV.DeQue<T>();
         AscendC::LocalTensor<T> gradLocal = inQueueGrad.DeQue<T>();
         
         // 提前声明以便于统一作用域并释放
         AscendC::LocalTensor<T> maxGradNormLocal;
 
         // Allocate Outputs
         AscendC::LocalTensor<T> varOutLocal = outQueueVar.AllocTensor<T>();
         AscendC::LocalTensor<T> mOutLocal = outQueueM.AllocTensor<T>();
         AscendC::LocalTensor<T> vOutLocal = outQueueV.AllocTensor<T>();
 
         // 判断是否为 BFloat16/Half 结构 (需要使用 Float 缓冲)
         if constexpr (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
 
             AscendC::LocalTensor<float> varFloat = calcBufVarFloat.Get<float>();
             AscendC::LocalTensor<float> mFloat = calcBufMFloat.Get<float>();
             AscendC::LocalTensor<float> vFloat = calcBufVFloat.Get<float>();
             AscendC::LocalTensor<float> gradFloat = calcBufGradFloat.Get<float>();
             AscendC::LocalTensor<float> varOutFloat = calcBufVarOutFloat.Get<float>();
             AscendC::LocalTensor<float> mOutFloat = calcBufMOutFloat.Get<float>();
             AscendC::LocalTensor<float> vOutFloat = calcBufVOutFloat.Get<float>();
             AscendC::LocalTensor<float> calcBuf1Tensor = calcBuf1Float.Get<float>();
             AscendC::LocalTensor<float> calcBuf2Tensor = calcBuf2Float.Get<float>();
 
             AscendC::Cast(varFloat, varLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
             AscendC::Cast(mFloat, mLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
             AscendC::Cast(vFloat, vLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
             AscendC::Cast(gradFloat, gradLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
 
             ComputeCore<float>(varOutFloat, mOutFloat, vOutFloat, varFloat, mFloat, vFloat, gradFloat, calcBuf1Tensor, calcBuf2Tensor);
 
             if (AMSGRAD) {
                 maxGradNormLocal = inQueueMaxGradNorm.DeQue<T>();
                 AscendC::LocalTensor<float> maxGradNormFloat = calcBufMaxGradNormFloat.Get<float>();
                 AscendC::Cast(maxGradNormFloat, maxGradNormLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                 ComputeDenom(vOutFloat, maxGradNormFloat, calcBuf1Tensor);
             } else {
                 ComputeDenom(vOutFloat, vOutFloat, calcBuf1Tensor); // 在非 amsgrad 模式下，第二个参数作为 Dummy 传入
             }
 
             AscendC::Muls(calcBuf1Tensor, calcBuf1Tensor, static_cast<float>(this->v_t_divisor), this->processDataNum);
             AscendC::Sqrt(calcBuf1Tensor, calcBuf1Tensor, this->processDataNum);
             AscendC::Adds(calcBuf1Tensor, calcBuf1Tensor, static_cast<float>(this->epsilon), this->processDataNum); // calcBuf1Tensor 为 denom
     
             AscendC::Div(calcBuf2Tensor, mOutFloat, calcBuf1Tensor, this->processDataNum); // m_out / denom
             AscendC::Muls(calcBuf2Tensor, calcBuf2Tensor, static_cast<float>(this->step_size), this->processDataNum);
             AscendC::Add(varOutFloat, varOutFloat, calcBuf2Tensor, this->processDataNum); // var_out = var_t + update
             
             if (AMSGRAD) {
                 inQueueMaxGradNorm.FreeTensor(maxGradNormLocal);
             }
 
             AscendC::Cast(varOutLocal, varOutFloat, AscendC::RoundMode::CAST_NONE, this->processDataNum);
             AscendC::Cast(mOutLocal, mOutFloat, AscendC::RoundMode::CAST_NONE, this->processDataNum);
             AscendC::Cast(vOutLocal, vOutFloat, AscendC::RoundMode::CAST_NONE, this->processDataNum);
 
         } else {
             AscendC::LocalTensor<T> calcBuf1Tensor = calcBuf1.Get<T>();
             AscendC::LocalTensor<T> calcBuf2Tensor = calcBuf2.Get<T>();
             
             ComputeCore<T>(varOutLocal, mOutLocal, vOutLocal, varLocal, mLocal, vLocal, gradLocal, calcBuf1Tensor, calcBuf2Tensor);
             
             if (AMSGRAD) {
                 maxGradNormLocal = inQueueMaxGradNorm.DeQue<T>();
                 ComputeDenom(vOutLocal, maxGradNormLocal, calcBuf1Tensor);
             } else {
                 ComputeDenom(vOutLocal, vOutLocal, calcBuf1Tensor); 
             }
             
             AscendC::Muls(calcBuf1Tensor, calcBuf1Tensor, static_cast<T>(this->v_t_divisor), this->processDataNum);
             AscendC::Sqrt(calcBuf1Tensor, calcBuf1Tensor, this->processDataNum);
             AscendC::Adds(calcBuf1Tensor, calcBuf1Tensor, static_cast<T>(this->epsilon), this->processDataNum); // calcBuf1Tensor 为 denom
     
             //var_out 
             AscendC::Div(calcBuf2Tensor, mOutLocal, calcBuf1Tensor, this->processDataNum); // m_out / denom
             AscendC::Muls(calcBuf2Tensor, calcBuf2Tensor, static_cast<T>(this->step_size), this->processDataNum);
             AscendC::Add(varOutLocal, varOutLocal, calcBuf2Tensor, this->processDataNum); // var_out = var_t + update
             
             if (AMSGRAD) {
                 inQueueMaxGradNorm.FreeTensor(maxGradNormLocal);
             }
         }
 
         // Enqueue Outputs & Free Inputs
         outQueueVar.EnQue(varOutLocal);
         outQueueM.EnQue(mOutLocal);
         outQueueV.EnQue(vOutLocal);
 
         inQueueVar.FreeTensor(varLocal);
         inQueueM.FreeTensor(mLocal);
         inQueueV.FreeTensor(vLocal);
         inQueueGrad.FreeTensor(gradLocal);
     }
 
     template <typename T>
     __aicore__ inline void KernelApplyAdamW<T>::CopyOut(int32_t progress) {
         AscendC::LocalTensor<T> varOutLocal = outQueueVar.DeQue<T>();
         AscendC::LocalTensor<T> mOutLocal = outQueueM.DeQue<T>();
         AscendC::LocalTensor<T> vOutLocal = outQueueV.DeQue<T>();
 
         AscendC::DataCopy(varOutGm[progress * this->tileDataNum], varOutLocal, this->processDataNum);
         AscendC::DataCopy(mOutGm[progress * this->tileDataNum], mOutLocal, this->processDataNum);
         AscendC::DataCopy(vOutGm[progress * this->tileDataNum], vOutLocal, this->processDataNum);
 
         outQueueVar.FreeTensor(varOutLocal);
         outQueueM.FreeTensor(mOutLocal);
         outQueueV.FreeTensor(vOutLocal);
     }
 
 } // namespace MyApplyAdamW
 
 #endif