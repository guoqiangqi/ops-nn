/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file apply_rms_prop.h
 * \brief ApplyRmsProp 算子 Kernel 类定义（AscendC 标准编程）
 *
 * 数学公式（逐元素，对应 TensorFlow ApplyRMSProp 非 centered 版本）：
 *   ms_new  = ms + (1 - rho) * (grad*grad - ms)        // rho1m = (1 - rho) Host 预算
 *   mom_new = momentum * mom + lr * grad * rsqrt(epsilon + ms_new)
 *   var_new = var - mom_new
 *
 * 实现要点：
 *   1. 多核切分：每核处理 blockLength 个元素，尾核 lastBlockLength
 *   2. UB 切分：每核内分 tileNum 个 tile，最后一 tile 可能更短
 *   3. fp32：直算
 *   4. fp16/bf16：DataCopy → Cast 到 fp32 → 计算 → Cast 回 T → DataCopy 出
 *   5. inplace：var_out 与 var 同 GM 地址（由 L2 API ViewCopy 保证）
 *   6. rsqrt 用 Sqrt + Reciprocal 组合实现
 */

#ifndef APPLY_RMS_PROP_H
#define APPLY_RMS_PROP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_rms_prop_tiling_data.h"
#include "apply_rms_prop_tiling_key.h"

namespace NsApplyRmsProp {

using AscendC::TPipe;
using AscendC::TQue;
using AscendC::QuePosition;
using AscendC::TBuf;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::DataCopy;
using AscendC::DataCopyPad;
using AscendC::DataCopyParams;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPadExtParams;

constexpr int32_t BUFFER_NUM = 1;  // 单缓冲；后续可扩展双缓冲

// =============================================================================
// fp32 直算分支
// =============================================================================
template <typename T>
class ApplyRmsPropFp32 {
public:
    __aicore__ inline ApplyRmsPropFp32() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR ms, GM_ADDR mom, GM_ADDR grad,
                                GM_ADDR varOut, GM_ADDR msOut, GM_ADDR momOut,
                                const ApplyRmsPropTilingData* td)
    {
        blockIdx_  = AscendC::GetBlockIdx();
        usedCores_ = td->usedCoreNum;

        if (blockIdx_ >= usedCores_) {
            isValid_ = false;
            return;
        }
        isValid_ = true;

        // ---------- 当前核数据范围 ----------
        bool isLastCore = (blockIdx_ == usedCores_ - 1);
        coreLength_     = isLastCore ? td->lastBlockLength : td->blockLength;
        tileNum_        = isLastCore ? td->lastBlockTileNum : td->tileNum;
        lastTileLength_ = isLastCore ? td->lastBlockLastTileLength : td->lastTileLength;
        tileLength_     = td->tileLength;

        // ---------- scalar ----------
        lr_    = td->lr;
        rho1m_ = td->rho1m;
        mom_   = td->mom;
        eps_   = td->eps;

        int64_t gmOffset = static_cast<int64_t>(blockIdx_) * td->blockLength;
        varGm_.SetGlobalBuffer((__gm__ T*)var  + gmOffset, coreLength_);
        msGm_.SetGlobalBuffer((__gm__ T*)ms   + gmOffset, coreLength_);
        momGm_.SetGlobalBuffer((__gm__ T*)mom  + gmOffset, coreLength_);
        gradGm_.SetGlobalBuffer((__gm__ T*)grad + gmOffset, coreLength_);
        varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + gmOffset, coreLength_);
        msOutGm_.SetGlobalBuffer((__gm__ T*)msOut  + gmOffset, coreLength_);
        momOutGm_.SetGlobalBuffer((__gm__ T*)momOut + gmOffset, coreLength_);

        // ---------- buffer ----------
        // 4 输入 queue + 3 输出 queue + 4 temp buf（g2/diff/epsMs/sq）
        pipe_.InitBuffer(qVar_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMs_,   BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMom_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGrad_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qVarOut_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMsOut_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMomOut_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpG2_,   tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpDiff_, tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpEps_,  tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpSq_,   tileLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (!isValid_) return;
        for (int64_t i = 0; i < tileNum_; ++i) {
            int64_t curLen = (i == tileNum_ - 1) ? lastTileLength_ : tileLength_;
            CopyIn(i, curLen);
            Compute(curLen);
            CopyOut(i, curLen);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varL  = qVar_.template AllocTensor<T>();
        LocalTensor<T> msL   = qMs_.template AllocTensor<T>();
        LocalTensor<T> momL  = qMom_.template AllocTensor<T>();
        LocalTensor<T> gradL = qGrad_.template AllocTensor<T>();

        DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        int64_t off = progress * tileLength_;
        DataCopyPad(varL,  varGm_[off],  params, padParams);
        DataCopyPad(msL,   msGm_[off],   params, padParams);
        DataCopyPad(momL,  momGm_[off],  params, padParams);
        DataCopyPad(gradL, gradGm_[off], params, padParams);

        qVar_.EnQue(varL);
        qMs_.EnQue(msL);
        qMom_.EnQue(momL);
        qGrad_.EnQue(gradL);
    }

    __aicore__ inline void Compute(int64_t curLen)
    {
        LocalTensor<T> varL  = qVar_.template DeQue<T>();
        LocalTensor<T> msL   = qMs_.template DeQue<T>();
        LocalTensor<T> momL  = qMom_.template DeQue<T>();
        LocalTensor<T> gradL = qGrad_.template DeQue<T>();

        LocalTensor<T> g2   = tmpG2_.Get<T>();
        LocalTensor<T> diff = tmpDiff_.Get<T>();
        LocalTensor<T> eps  = tmpEps_.Get<T>();
        LocalTensor<T> sq   = tmpSq_.Get<T>();

        LocalTensor<T> msNewL  = qMsOut_.template AllocTensor<T>();
        LocalTensor<T> momNewL = qMomOut_.template AllocTensor<T>();
        LocalTensor<T> varNewL = qVarOut_.template AllocTensor<T>();

        int32_t n = static_cast<int32_t>(curLen);

        // ms_new = ms + rho1m * (grad*grad - ms)
        AscendC::Mul(g2,    gradL, gradL, n);
        AscendC::Sub(diff,  g2,    msL,   n);
        AscendC::Muls(diff, diff,  rho1m_, n);
        AscendC::Add(msNewL, msL,  diff,  n);

        // mom_new = mom * momentum + lr * grad * rsqrt(eps + ms_new)
        AscendC::Adds(eps,  msNewL, eps_, n);
        AscendC::Sqrt(sq,   eps,         n);
        AscendC::Reciprocal(eps, sq,     n);  // eps 复用为 rsqrt
        AscendC::Mul(diff,  eps,    gradL, n);  // diff 复用：grad*rsqrt
        AscendC::Muls(diff, diff,   lr_,   n);  // *lr
        AscendC::Muls(momNewL, momL, mom_, n);
        AscendC::Add(momNewL, momNewL, diff, n);

        // var_new = var - mom_new
        AscendC::Sub(varNewL, varL, momNewL, n);

        qVarOut_.template EnQue<T>(varNewL);
        qMsOut_.template EnQue<T>(msNewL);
        qMomOut_.template EnQue<T>(momNewL);

        qVar_.FreeTensor(varL);
        qMs_.FreeTensor(msL);
        qMom_.FreeTensor(momL);
        qGrad_.FreeTensor(gradL);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varNewL = qVarOut_.template DeQue<T>();
        LocalTensor<T> msNewL  = qMsOut_.template DeQue<T>();
        LocalTensor<T> momNewL = qMomOut_.template DeQue<T>();

        DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        int64_t off = progress * tileLength_;
        DataCopyPad(varOutGm_[off], varNewL, params);
        DataCopyPad(msOutGm_[off],  msNewL,  params);
        DataCopyPad(momOutGm_[off], momNewL, params);

        qVarOut_.FreeTensor(varNewL);
        qMsOut_.FreeTensor(msNewL);
        qMomOut_.FreeTensor(momNewL);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qVar_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qMs_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qMom_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGrad_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qVarOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qMsOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qMomOut_;
    TBuf<AscendC::TPosition::VECCALC> tmpG2_;
    TBuf<AscendC::TPosition::VECCALC> tmpDiff_;
    TBuf<AscendC::TPosition::VECCALC> tmpEps_;
    TBuf<AscendC::TPosition::VECCALC> tmpSq_;

    GlobalTensor<T> varGm_, msGm_, momGm_, gradGm_;
    GlobalTensor<T> varOutGm_, msOutGm_, momOutGm_;

    int32_t blockIdx_  = 0;
    int32_t usedCores_ = 0;
    bool    isValid_   = false;
    int64_t coreLength_      = 0;
    int64_t tileLength_      = 0;
    int64_t tileNum_         = 0;
    int64_t lastTileLength_  = 0;

    float lr_    = 0.0f;
    float rho1m_ = 0.0f;
    float mom_   = 0.0f;
    float eps_   = 0.0f;
};

// =============================================================================
// fp16 / bf16 分支：DataCopy → Cast 到 fp32 → 计算 → Cast 回 T → DataCopy 出
// =============================================================================
template <typename T>
class ApplyRmsPropCast {
public:
    __aicore__ inline ApplyRmsPropCast() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR ms, GM_ADDR mom, GM_ADDR grad,
                                GM_ADDR varOut, GM_ADDR msOut, GM_ADDR momOut,
                                const ApplyRmsPropTilingData* td)
    {
        blockIdx_  = AscendC::GetBlockIdx();
        usedCores_ = td->usedCoreNum;

        if (blockIdx_ >= usedCores_) {
            isValid_ = false;
            return;
        }
        isValid_ = true;

        bool isLastCore = (blockIdx_ == usedCores_ - 1);
        coreLength_     = isLastCore ? td->lastBlockLength : td->blockLength;
        tileNum_        = isLastCore ? td->lastBlockTileNum : td->tileNum;
        lastTileLength_ = isLastCore ? td->lastBlockLastTileLength : td->lastTileLength;
        tileLength_     = td->tileLength;

        lr_    = td->lr;
        rho1m_ = td->rho1m;
        mom_   = td->mom;
        eps_   = td->eps;

        int64_t gmOffset = static_cast<int64_t>(blockIdx_) * td->blockLength;
        varGm_.SetGlobalBuffer((__gm__ T*)var  + gmOffset, coreLength_);
        msGm_.SetGlobalBuffer((__gm__ T*)ms   + gmOffset, coreLength_);
        momGm_.SetGlobalBuffer((__gm__ T*)mom  + gmOffset, coreLength_);
        gradGm_.SetGlobalBuffer((__gm__ T*)grad + gmOffset, coreLength_);
        varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + gmOffset, coreLength_);
        msOutGm_.SetGlobalBuffer((__gm__ T*)msOut  + gmOffset, coreLength_);
        momOutGm_.SetGlobalBuffer((__gm__ T*)momOut + gmOffset, coreLength_);

        // 输入/输出 queue：T 类型；fp32 中间 buf：4 个输入 + 3 个输出 + 临时
        pipe_.InitBuffer(qVar_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMs_,   BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMom_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGrad_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qVarOut_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMsOut_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qMomOut_, BUFFER_NUM, tileLength_ * sizeof(T));

        pipe_.InitBuffer(fpVar_,  tileLength_ * sizeof(float));
        pipe_.InitBuffer(fpMs_,   tileLength_ * sizeof(float));
        pipe_.InitBuffer(fpMom_,  tileLength_ * sizeof(float));
        pipe_.InitBuffer(fpGrad_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(fpMsNew_,  tileLength_ * sizeof(float));
        pipe_.InitBuffer(fpMomNew_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(fpVarNew_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(fpTmp_,    tileLength_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (!isValid_) return;
        for (int64_t i = 0; i < tileNum_; ++i) {
            int64_t curLen = (i == tileNum_ - 1) ? lastTileLength_ : tileLength_;
            CopyIn(i, curLen);
            Compute(curLen);
            CopyOut(i, curLen);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varL  = qVar_.template AllocTensor<T>();
        LocalTensor<T> msL   = qMs_.template AllocTensor<T>();
        LocalTensor<T> momL  = qMom_.template AllocTensor<T>();
        LocalTensor<T> gradL = qGrad_.template AllocTensor<T>();

        DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        int64_t off = progress * tileLength_;
        DataCopyPad(varL,  varGm_[off],  params, padParams);
        DataCopyPad(msL,   msGm_[off],   params, padParams);
        DataCopyPad(momL,  momGm_[off],  params, padParams);
        DataCopyPad(gradL, gradGm_[off], params, padParams);

        qVar_.EnQue(varL);
        qMs_.EnQue(msL);
        qMom_.EnQue(momL);
        qGrad_.EnQue(gradL);
    }

    __aicore__ inline void Compute(int64_t curLen)
    {
        LocalTensor<T> varL  = qVar_.template DeQue<T>();
        LocalTensor<T> msL   = qMs_.template DeQue<T>();
        LocalTensor<T> momL  = qMom_.template DeQue<T>();
        LocalTensor<T> gradL = qGrad_.template DeQue<T>();

        LocalTensor<float> varF  = fpVar_.Get<float>();
        LocalTensor<float> msF   = fpMs_.Get<float>();
        LocalTensor<float> momF  = fpMom_.Get<float>();
        LocalTensor<float> gradF = fpGrad_.Get<float>();
        LocalTensor<float> msNewF  = fpMsNew_.Get<float>();
        LocalTensor<float> momNewF = fpMomNew_.Get<float>();
        LocalTensor<float> varNewF = fpVarNew_.Get<float>();
        LocalTensor<float> tmpF    = fpTmp_.Get<float>();

        int32_t n = static_cast<int32_t>(curLen);

        // T -> fp32（half->float / bf16->float 用 NONE 模式）
        AscendC::Cast(varF,  varL,  AscendC::RoundMode::CAST_NONE, n);
        AscendC::Cast(msF,   msL,   AscendC::RoundMode::CAST_NONE, n);
        AscendC::Cast(momF,  momL,  AscendC::RoundMode::CAST_NONE, n);
        AscendC::Cast(gradF, gradL, AscendC::RoundMode::CAST_NONE, n);

        qVar_.FreeTensor(varL);
        qMs_.FreeTensor(msL);
        qMom_.FreeTensor(momL);
        qGrad_.FreeTensor(gradL);

        // ms_new = ms + rho1m * (grad*grad - ms)
        AscendC::Mul(tmpF,    gradF, gradF, n);     // tmpF = grad*grad
        AscendC::Sub(tmpF,    tmpF,  msF,   n);     // tmpF = grad*grad - ms
        AscendC::Muls(tmpF,   tmpF,  rho1m_, n);    // tmpF *= rho1m
        AscendC::Add(msNewF,  msF,   tmpF,  n);     // msNew = ms + tmpF

        // mom_new = mom*momentum + lr*grad*rsqrt(eps+msNew)
        AscendC::Adds(tmpF,   msNewF, eps_, n);     // tmpF = eps + msNew
        AscendC::Sqrt(tmpF,   tmpF,   n);           // tmpF = sqrt
        AscendC::Reciprocal(tmpF, tmpF, n);         // tmpF = rsqrt
        AscendC::Mul(tmpF,    tmpF,   gradF, n);    // tmpF = grad*rsqrt
        AscendC::Muls(tmpF,   tmpF,   lr_, n);      // tmpF = lr*grad*rsqrt
        AscendC::Muls(momNewF, momF,  mom_, n);     // momNew = mom*momentum
        AscendC::Add(momNewF, momNewF, tmpF, n);    // momNew += tmpF

        // var_new = var - mom_new
        AscendC::Sub(varNewF, varF, momNewF, n);

        // fp32 -> T 输出（half/bf16 用 RINT 模式）
        LocalTensor<T> msNewL  = qMsOut_.template AllocTensor<T>();
        LocalTensor<T> momNewL = qMomOut_.template AllocTensor<T>();
        LocalTensor<T> varNewL = qVarOut_.template AllocTensor<T>();
        AscendC::Cast(msNewL,  msNewF,  AscendC::RoundMode::CAST_RINT, n);
        AscendC::Cast(momNewL, momNewF, AscendC::RoundMode::CAST_RINT, n);
        AscendC::Cast(varNewL, varNewF, AscendC::RoundMode::CAST_RINT, n);

        qMsOut_.template EnQue<T>(msNewL);
        qMomOut_.template EnQue<T>(momNewL);
        qVarOut_.template EnQue<T>(varNewL);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varNewL = qVarOut_.template DeQue<T>();
        LocalTensor<T> msNewL  = qMsOut_.template DeQue<T>();
        LocalTensor<T> momNewL = qMomOut_.template DeQue<T>();

        DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        int64_t off = progress * tileLength_;
        DataCopyPad(varOutGm_[off], varNewL, params);
        DataCopyPad(msOutGm_[off],  msNewL,  params);
        DataCopyPad(momOutGm_[off], momNewL, params);

        qVarOut_.FreeTensor(varNewL);
        qMsOut_.FreeTensor(msNewL);
        qMomOut_.FreeTensor(momNewL);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qVar_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qMs_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qMom_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGrad_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qVarOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qMsOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qMomOut_;
    TBuf<AscendC::TPosition::VECCALC> fpVar_;
    TBuf<AscendC::TPosition::VECCALC> fpMs_;
    TBuf<AscendC::TPosition::VECCALC> fpMom_;
    TBuf<AscendC::TPosition::VECCALC> fpGrad_;
    TBuf<AscendC::TPosition::VECCALC> fpMsNew_;
    TBuf<AscendC::TPosition::VECCALC> fpMomNew_;
    TBuf<AscendC::TPosition::VECCALC> fpVarNew_;
    TBuf<AscendC::TPosition::VECCALC> fpTmp_;

    GlobalTensor<T> varGm_, msGm_, momGm_, gradGm_;
    GlobalTensor<T> varOutGm_, msOutGm_, momOutGm_;

    int32_t blockIdx_  = 0;
    int32_t usedCores_ = 0;
    bool    isValid_   = false;
    int64_t coreLength_      = 0;
    int64_t tileLength_      = 0;
    int64_t tileNum_         = 0;
    int64_t lastTileLength_  = 0;

    float lr_    = 0.0f;
    float rho1m_ = 0.0f;
    float mom_   = 0.0f;
    float eps_   = 0.0f;
};

}  // namespace NsApplyRmsProp

#endif  // APPLY_RMS_PROP_H
