/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef APPLY_ADAM_W_H
#define APPLY_ADAM_W_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_adam_w_tiling_data.h"
#include "apply_adam_w_tiling_key.h"

namespace NsApplyAdamW {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ApplyAdamW {
public:
    __aicore__ inline ApplyAdamW() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v,
                                GM_ADDR beta1Power, GM_ADDR beta2Power, GM_ADDR lr,
                                GM_ADDR weightDecay, GM_ADDR beta1, GM_ADDR beta2,
                                GM_ADDR eps, GM_ADDR grad, GM_ADDR maxGradNorm,
                                GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                                const ApplyAdamWTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

    __aicore__ inline float ReadScalar(GlobalTensor<T>& gm) {
        T val = gm.GetValue(0);
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return AscendC::ToFloat(val);
        } else {
            return static_cast<float>(val);
        }
    }

private:
    TPipe pipe;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueVar, inQueueM, inQueueV, inQueueGrad, inQueueMaxGradNorm;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueVar, outQueueM, outQueueV;
    TBuf<QuePosition::VECCALC> tmpBuf0, tmpBuf1, tmpBuf2, tmpBuf3, tmpBuf4, tmpBuf5;

    GlobalTensor<T> gmVar, gmM, gmV, gmGrad, gmVarOut, gmMOut, gmVOut, gmMaxGradNorm;
    GlobalTensor<T> gmBeta1Power, gmBeta2Power, gmLr, gmWeightDecay, gmBeta1, gmBeta2, gmEps;

    bool hasMaxGradNorm;
    uint32_t tileDataNum, tailDataNum, processDataNum, alignedProcessDataNum, tileNum, coreDataNum;

    // 预计算常量
    float beta1Val, beta2Val, epsVal;
    float beta1_sub_1, beta2_sub_1, decay_factor, step_size, inv_b2p_sub_1;
    int32_t amsgradFlag, maximizeFlag;
};

template <typename T>
__aicore__ inline void ApplyAdamW<T>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v,
    GM_ADDR beta1Power, GM_ADDR beta2Power, GM_ADDR lr,
    GM_ADDR weightDecay, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR grad, GM_ADDR maxGradNorm,
    GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
    const ApplyAdamWTilingData* tilingData)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    this->tileDataNum = tilingData->tileDataNum;
    this->amsgradFlag = tilingData->amsgrad;
    this->maximizeFlag = tilingData->maximize;
    this->hasMaxGradNorm = (maxGradNorm != nullptr) && (tilingData->amsgrad != 0);

    uint32_t globalOffset = tilingData->bigCoreDataNum * blockIdx;
    if (blockIdx < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalOffset -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (blockIdx - tilingData->tailBlockNum);
    }

    uint32_t alignReq = 32 / sizeof(T);
    uint32_t alignedCore = ((this->coreDataNum + alignReq - 1) / alignReq) * alignReq;

    gmVar.SetGlobalBuffer((__gm__ T*)var + globalOffset, alignedCore);
    gmM.SetGlobalBuffer((__gm__ T*)m + globalOffset, alignedCore);
    gmV.SetGlobalBuffer((__gm__ T*)v + globalOffset, alignedCore);
    gmGrad.SetGlobalBuffer((__gm__ T*)grad + globalOffset, alignedCore);
    gmVarOut.SetGlobalBuffer((__gm__ T*)var_out + globalOffset, alignedCore);
    gmMOut.SetGlobalBuffer((__gm__ T*)m_out + globalOffset, alignedCore);
    gmVOut.SetGlobalBuffer((__gm__ T*)v_out + globalOffset, alignedCore);
    if (this->hasMaxGradNorm) gmMaxGradNorm.SetGlobalBuffer((__gm__ T*)maxGradNorm + globalOffset, alignedCore);

    gmBeta1Power.SetGlobalBuffer((__gm__ T*)beta1Power, 32 / sizeof(T));
    gmBeta2Power.SetGlobalBuffer((__gm__ T*)beta2Power, 32 / sizeof(T));
    gmLr.SetGlobalBuffer((__gm__ T*)lr,                 32 / sizeof(T));
    gmWeightDecay.SetGlobalBuffer((__gm__ T*)weightDecay, 32 / sizeof(T));
    gmBeta1.SetGlobalBuffer((__gm__ T*)beta1,           32 / sizeof(T));
    gmBeta2.SetGlobalBuffer((__gm__ T*)beta2,           32 / sizeof(T));
    gmEps.SetGlobalBuffer((__gm__ T*)eps,               32 / sizeof(T));

    float b1pTmp = ReadScalar(gmBeta1Power);
    float b2pTmp = ReadScalar(gmBeta2Power);
    float lrTmp  = ReadScalar(gmLr);
    float wdTmp  = ReadScalar(gmWeightDecay);
    this->beta1Val = ReadScalar(gmBeta1);
    this->beta2Val = ReadScalar(gmBeta2);
    this->epsVal   = ReadScalar(gmEps);

    this->beta1_sub_1 = this->beta1Val - 1.0f;
    this->beta2_sub_1 = this->beta2Val - 1.0f;
    this->decay_factor = 1.0f - lrTmp * wdTmp;
    
    float b1p_out_sub_1 = (b1pTmp * this->beta1Val) - 1.0f;
    float b2p_out_sub_1 = (b2pTmp * this->beta2Val) - 1.0f;
    this->step_size = (b1p_out_sub_1 != 0.0f) ? (lrTmp / b1p_out_sub_1) : 0.0f;
    this->inv_b2p_sub_1 = (b2p_out_sub_1 != 0.0f) ? (1.0f / b2p_out_sub_1) : 0.0f;

    uint32_t alignTile = ((this->tileDataNum + alignReq - 1) / alignReq) * alignReq;
    pipe.InitBuffer(inQueueVar, BUFFER_NUM, alignTile * sizeof(T));
    pipe.InitBuffer(inQueueM, BUFFER_NUM, alignTile * sizeof(T));
    pipe.InitBuffer(inQueueV, BUFFER_NUM, alignTile * sizeof(T));
    pipe.InitBuffer(inQueueGrad, BUFFER_NUM, alignTile * sizeof(T));
    if (this->hasMaxGradNorm) pipe.InitBuffer(inQueueMaxGradNorm, BUFFER_NUM, alignTile * sizeof(T));
    
    pipe.InitBuffer(outQueueVar, BUFFER_NUM, alignTile * sizeof(T));
    pipe.InitBuffer(outQueueM,   BUFFER_NUM, alignTile * sizeof(T));
    pipe.InitBuffer(outQueueV,   BUFFER_NUM, alignTile * sizeof(T));

    if constexpr (AscendC::Std::is_same<T, float>::value) {
        pipe.InitBuffer(tmpBuf0, alignTile * sizeof(T));
        pipe.InitBuffer(tmpBuf1, alignTile * sizeof(T));
    } else {
        pipe.InitBuffer(tmpBuf0, alignTile * sizeof(float));
        pipe.InitBuffer(tmpBuf1, alignTile * sizeof(float));
        pipe.InitBuffer(tmpBuf2, alignTile * sizeof(float));
        pipe.InitBuffer(tmpBuf3, alignTile * sizeof(float));
        pipe.InitBuffer(tmpBuf4, alignTile * sizeof(float));
        pipe.InitBuffer(tmpBuf5, alignTile * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void ApplyAdamW<T>::CopyIn(int32_t progress)
{
    uint32_t offset = progress * this->tileDataNum;
    
    LocalTensor<T> varL = inQueueVar.AllocTensor<T>();
    LocalTensor<T> mL = inQueueM.AllocTensor<T>();
    LocalTensor<T> vL = inQueueV.AllocTensor<T>();
    LocalTensor<T> gradL = inQueueGrad.AllocTensor<T>();

    DataCopy(varL,  gmVar[offset],  this->processDataNum);
    DataCopy(mL,    gmM[offset],    this->processDataNum);
    DataCopy(vL,    gmV[offset],    this->processDataNum);
    DataCopy(gradL, gmGrad[offset], this->processDataNum);

    if (this->hasMaxGradNorm) {
        LocalTensor<T> maxL = inQueueMaxGradNorm.AllocTensor<T>();
        DataCopy(maxL, gmMaxGradNorm[offset], this->processDataNum);
        inQueueMaxGradNorm.EnQue(maxL);
    }

    inQueueVar.EnQue(varL);
    inQueueM.EnQue(mL);
    inQueueV.EnQue(vL);
    inQueueGrad.EnQue(gradL);
}

template <typename T>
__aicore__ inline void ApplyAdamW<T>::Compute(int32_t progress)
{
    LocalTensor<T> varL = inQueueVar.DeQue<T>(), mL = inQueueM.DeQue<T>(), vL = inQueueV.DeQue<T>(), gradL = inQueueGrad.DeQue<T>();
    LocalTensor<T> maxL; if (this->hasMaxGradNorm) maxL = inQueueMaxGradNorm.DeQue<T>();

    LocalTensor<T> varOutL = outQueueVar.AllocTensor<T>(), mOutL = outQueueM.AllocTensor<T>(), vOutL = outQueueV.AllocTensor<T>();
    uint32_t calCount = this->alignedProcessDataNum;

    // FP16/BF16: cast to FP32 for compute, then cast back
    // BF16 -> CAST_RINT, FP16 -> CAST_ROUND
    if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value || AscendC::Std::is_same<T, half>::value) {
        LocalTensor<float> vF = tmpBuf0.Get<float>();
        LocalTensor<float> mF = tmpBuf1.Get<float>();
        LocalTensor<float> varF = tmpBuf2.Get<float>();
        LocalTensor<float> gF = tmpBuf3.Get<float>();
        LocalTensor<float> t1 = tmpBuf4.Get<float>();
        LocalTensor<float> t2 = tmpBuf5.Get<float>();

        // Cast inputs to float32
        Cast(varF, varL, RoundMode::CAST_NONE, calCount);
        Cast(mF, mL, RoundMode::CAST_NONE, calCount);
        Cast(vF, vL, RoundMode::CAST_NONE, calCount);
        Cast(gF, gradL, RoundMode::CAST_NONE, calCount);

        // Step 1: gt = grad * maximizeFactor
        if (this->maximizeFlag) Muls(gF, gF, -1.0f, calCount);

        // Step 2: m_out = m * beta1 - (beta1-1) * gt
        //         = m * beta1 + (1-beta1) * gt
        Muls(t1, mF, this->beta1Val, calCount);            // t1 = m * beta1
        Muls(t2, gF, (1.0f - this->beta1Val), calCount);   // t2 = gt * (1-beta1)
        Add(mF, t1, t2, calCount);                         // m = t1 + t2

        // Step 3: v_out = v * beta2 - (beta2-1) * gt^2
        //         = v * beta2 + (1-beta2) * gt^2
        Mul(t1, gF, gF, calCount);                         // t1 = gt^2
        Muls(t2, vF, this->beta2Val, calCount);            // t2 = v * beta2
        Muls(t1, t1, (1.0f - this->beta2Val), calCount);   // t1 = gt^2 * (1-beta2)
        Add(vF, t2, t1, calCount);                         // v = t2 + t1

        // Step 4: var_t = var * (1 - lr * wd)
        Muls(varF, varF, this->decay_factor, calCount);    // var_t = var * (1-lr*wd)

        // Step 9: amsgrad
        if (this->amsgradFlag && this->hasMaxGradNorm) {
            Cast(t1, maxL, RoundMode::CAST_NONE, calCount);
            Max(t2, t1, vF, calCount);                     // max_grad_norm_out = max(max_grad_norm, v)
            Muls(t2, t2, -1.0f, calCount);                 // v_t_left = -max
        } else {
            Muls(t2, vF, -1.0f, calCount);                 // v_t_left = -v
        }

        // Step 10-12: denom = sqrt(v_t_left / (beta2_power_out-1)) + epsilon
        Muls(t2, t2, this->inv_b2p_sub_1, calCount);       // t2 = v_t_left / (b2p_out-1)
        Sqrt(t1, t2, calCount);                            // sqrt_v_t
        Adds(t1, t1, this->epsVal, calCount);              // denom = sqrt + eps

        // Step 14-15: m_out / denom, then * step_size
        Div(t2, mF, t1, calCount);                         // m_out / denom
        Muls(t2, t2, this->step_size, calCount);           // step_size * (m/denom)

        // Step 16: var_out = var_t + step_size * m_out / denom
        Add(varF, varF, t2, calCount);

        // Cast back: BF16->CAST_RINT, FP16->CAST_ROUND
        constexpr RoundMode rm = AscendC::Std::is_same<T, bfloat16_t>::value ? RoundMode::CAST_RINT : RoundMode::CAST_ROUND;
        Cast(varOutL, varF, rm, calCount);
        Cast(mOutL, mF, rm, calCount);
        Cast(vOutL, vF, rm, calCount);
    }
    // FP32: in-place compute
    else {
        LocalTensor<T> t1 = tmpBuf0.Get<T>();
        LocalTensor<T> t2 = tmpBuf1.Get<T>();

        // Step 1: gt = grad * maximizeFactor
        if (this->maximizeFlag) Muls(gradL, gradL, static_cast<T>(-1.0f), calCount);

        // Step 2: m_out = m * beta1 + (1-beta1) * grad
        Muls(t1, mL, static_cast<T>(this->beta1Val), calCount);
        Muls(t2, gradL, static_cast<T>(1.0f - this->beta1Val), calCount);
        Add(mL, t1, t2, calCount);

        // Step 3: v_out = v * beta2 + (1-beta2) * grad^2
        Mul(t1, gradL, gradL, calCount);
        Muls(t2, vL, static_cast<T>(this->beta2Val), calCount);
        Muls(t1, t1, static_cast<T>(1.0f - this->beta2Val), calCount);
        Add(vL, t2, t1, calCount);

        // Step 4: var_t = var * (1 - lr * wd)
        Muls(varL, varL, static_cast<T>(this->decay_factor), calCount);

        // Step 9: amsgrad
        if (this->amsgradFlag && this->hasMaxGradNorm) {
            Max(t2, maxL, vL, calCount);
            Muls(t2, t2, static_cast<T>(-1.0f), calCount);
        } else {
            Muls(t2, vL, static_cast<T>(-1.0f), calCount);
        }

        // Step 10-12: denom = sqrt(-v/(b2p_out-1)) + epsilon
        Muls(t2, t2, static_cast<T>(this->inv_b2p_sub_1), calCount);
        Sqrt(t1, t2, calCount);
        Adds(t1, t1, static_cast<T>(this->epsVal), calCount);

        // Step 14-15: m_out / denom, then * step_size
        Div(t2, mL, t1, calCount);
        Muls(t2, t2, static_cast<T>(this->step_size), calCount);

        // Step 16: var_out = var_t + update
        Add(varL, varL, t2, calCount);

        // Output
        DataCopy(varOutL, varL, calCount);
        DataCopy(mOutL, mL, calCount);
        DataCopy(vOutL, vL, calCount);
    }

    outQueueVar.EnQue(varOutL); outQueueM.EnQue(mOutL); outQueueV.EnQue(vOutL);
    if (this->hasMaxGradNorm) inQueueMaxGradNorm.FreeTensor(maxL);

    inQueueVar.FreeTensor(varL); inQueueM.FreeTensor(mL); inQueueV.FreeTensor(vL); inQueueGrad.FreeTensor(gradL);
}

template <typename T>
__aicore__ inline void ApplyAdamW<T>::CopyOut(int32_t progress)
{
    uint32_t offset = progress * this->tileDataNum;

    LocalTensor<T> varOutL = outQueueVar.DeQue<T>();
    LocalTensor<T> mOutL   = outQueueM.DeQue<T>();
    LocalTensor<T> vOutL   = outQueueV.DeQue<T>();

    DataCopy(gmVarOut[offset], varOutL, this->processDataNum);
    DataCopy(gmMOut[offset],   mOutL,   this->processDataNum);
    DataCopy(gmVOut[offset],   vOutL,   this->processDataNum);

    outQueueVar.FreeTensor(varOutL);
    outQueueM.FreeTensor(mOutL);
    outQueueV.FreeTensor(vOutL);
}

template <typename T>
__aicore__ inline void ApplyAdamW<T>::Process()
{
    if (this->coreDataNum == 0) return;
    uint32_t alignReq = 32 / sizeof(T);
    for (int32_t i = 0; i < this->tileNum; i++) {
        this->processDataNum = (i == this->tileNum - 1) ? this->tailDataNum : this->tileDataNum;
        this->alignedProcessDataNum = ((this->processDataNum + alignReq - 1) / alignReq) * alignReq;
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsApplyAdamW
#endif