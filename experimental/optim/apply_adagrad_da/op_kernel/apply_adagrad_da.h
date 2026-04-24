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
 * \file apply_adagrad_da.h
 * \brief ApplyAdagradDA Kernel（迭代三锁定：全功能覆盖）
 *
 * 迭代三锁定说明：
 *   - 覆盖维度：dtype {fp32,fp16,bf16} × L1 {==0,>0} × aligned {0,1}
 *   - 边界加固：
 *     (1) 空核保护：Init 中 blockIdx_ >= usedCores_ 时 isValid_=false，Process 早退
 *     (2) N<tileLength：Tiling 保证 tileLength<=CeilAlign(blockLength,elemPerBlock)，
 *                        curLen 依据 tileNum/lastTileLength 动态选择
 *     (3) 非对齐尾部：aligned=0 时 CopyIn/CopyOut 一律走 DataCopyPad（含 rsv 字段填 0）
 *     (4) 尾核 0 元素：Tiling 通过 CeilDiv(totalLength, blockLength) 保证 usedCoreNum
 *                        始终不会使 lastBlockLength<=0，并兜底 `<=0 then blockLength`
 *   - 本文件在迭代三锁定，如需变更请先走设计变更审批流程。
 *
 * 公式（per-element）：
 *   ga'   = ga  + grad
 *   gsa'  = gsa + grad * grad
 *   denom = sqrt(gsa') + l2 * t * lr
 *
 *   L1 == 0 分支：
 *     var'  = -lr * ga' / denom
 *
 *   L1 >  0 分支（软阈值，采用恒等式替代 Compare+Select，已穿刺验证）：
 *     pos  = max( ga' - l1*t, 0)
 *     neg  = max(-ga' - l1*t, 0)
 *     var' = lr * (pos - neg) / denom
 *     （等价于 lr * sign(ga') * max(|ga'| - l1*t, 0) / denom）
 *
 * dtype：fp32 直算；fp16/bf16 Cast→fp32 计算→Cast 回 T。
 * 对齐：aligned=1 走 DataCopy；aligned=0 走 DataCopyPad。
 */

#ifndef APPLY_ADAGRAD_DA_H
#define APPLY_ADAGRAD_DA_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_adagrad_da_struct.h"

namespace NsApplyAdagradDA {

using AscendC::TPipe;
using AscendC::TQue;
using AscendC::QuePosition;
using AscendC::TBuf;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::DataCopy;
using AscendC::DataCopyPad;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPadExtParams;
using AscendC::RoundMode;

constexpr int32_t BUFFER_NUM = 1;  // 沿用迭代一骨架（稳态优先）

// =============================================================================
// fp32 直算分支（含 L1==0 / L1>0 运行时分支）
// =============================================================================
template <typename T>
class ApplyAdagradDAFp32 {
public:
    __aicore__ inline ApplyAdagradDAFp32() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR ga, GM_ADDR gsa, GM_ADDR grad,
                                GM_ADDR varOut, GM_ADDR gaOut, GM_ADDR gsaOut,
                                const ApplyAdagradDaTilingData* td)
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

        lr_       = td->lr;
        l2t_      = td->l2t;
        l1t_      = td->l1t;
        negLr_    = -td->lr;
        l1Branch_ = td->l1Branch;
        aligned_  = td->aligned;

        int64_t gmOffset = static_cast<int64_t>(blockIdx_) * td->blockLength;
        varGm_.SetGlobalBuffer((__gm__ T*)var  + gmOffset, coreLength_);
        gaGm_.SetGlobalBuffer((__gm__ T*)ga    + gmOffset, coreLength_);
        gsaGm_.SetGlobalBuffer((__gm__ T*)gsa  + gmOffset, coreLength_);
        gradGm_.SetGlobalBuffer((__gm__ T*)grad + gmOffset, coreLength_);
        varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + gmOffset, coreLength_);
        gaOutGm_.SetGlobalBuffer((__gm__ T*)gaOut   + gmOffset, coreLength_);
        gsaOutGm_.SetGlobalBuffer((__gm__ T*)gsaOut + gmOffset, coreLength_);

        pipe_.InitBuffer(qVar_,    BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGa_,     BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGsa_,    BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGrad_,   BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qVarOut_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGaOut_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGsaOut_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpA_,    tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpB_,    tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpC_,    tileLength_ * sizeof(T));
        pipe_.InitBuffer(tmpD_,    tileLength_ * sizeof(T));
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
        LocalTensor<T> gaL   = qGa_.template AllocTensor<T>();
        LocalTensor<T> gsaL  = qGsa_.template AllocTensor<T>();
        LocalTensor<T> gradL = qGrad_.template AllocTensor<T>();

        int64_t off = progress * tileLength_;
        if (aligned_ == 1) {
            DataCopy(varL,  varGm_[off],  curLen);
            DataCopy(gaL,   gaGm_[off],   curLen);
            DataCopy(gsaL,  gsaGm_[off],  curLen);
            DataCopy(gradL, gradGm_[off], curLen);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(varL,  varGm_[off],  params, padParams);
            DataCopyPad(gaL,   gaGm_[off],   params, padParams);
            DataCopyPad(gsaL,  gsaGm_[off],  params, padParams);
            DataCopyPad(gradL, gradGm_[off], params, padParams);
        }

        qVar_.EnQue(varL);
        qGa_.EnQue(gaL);
        qGsa_.EnQue(gsaL);
        qGrad_.EnQue(gradL);
    }

    __aicore__ inline void Compute(int64_t curLen)
    {
        LocalTensor<T> varL  = qVar_.template DeQue<T>();
        LocalTensor<T> gaL   = qGa_.template DeQue<T>();
        LocalTensor<T> gsaL  = qGsa_.template DeQue<T>();
        LocalTensor<T> gradL = qGrad_.template DeQue<T>();

        LocalTensor<T> tmpA = tmpA_.Get<T>();
        LocalTensor<T> tmpB = tmpB_.Get<T>();
        LocalTensor<T> tmpC = tmpC_.Get<T>();
        LocalTensor<T> tmpD = tmpD_.Get<T>();

        LocalTensor<T> gaNewL  = qGaOut_.template AllocTensor<T>();
        LocalTensor<T> gsaNewL = qGsaOut_.template AllocTensor<T>();
        LocalTensor<T> varNewL = qVarOut_.template AllocTensor<T>();

        int32_t n = static_cast<int32_t>(curLen);

        // ga' = ga + grad
        AscendC::Add(gaNewL, gaL, gradL, n);
        // gsa' = gsa + grad * grad
        AscendC::Mul(tmpA,    gradL, gradL, n);
        AscendC::Add(gsaNewL, gsaL,  tmpA,  n);
        // denom = sqrt(gsa') + l2*t*lr  (tmpB)
        AscendC::Sqrt(tmpB,   gsaNewL, n);
        AscendC::Adds(tmpB,   tmpB,    l2t_ * lr_, n);

        if (l1Branch_ == 0) {
            // var' = -lr * ga' / denom
            AscendC::Muls(tmpC,   gaNewL,  negLr_, n);
            AscendC::Div(varNewL, tmpC,    tmpB,  n);
        } else {
            // 软阈值恒等式：pos = max(ga' - l1t, 0); neg = max(-ga' - l1t, 0)
            //   var' = lr * (pos - neg) / denom
            AscendC::Adds(tmpC, gaNewL, -l1t_, n);          // tmpC = ga' - l1t
            AscendC::Maxs(tmpC, tmpC,   0.0f,  n);          // pos
            AscendC::Muls(tmpD, gaNewL, -1.0f, n);          // tmpD = -ga'
            AscendC::Adds(tmpD, tmpD,   -l1t_, n);          // tmpD = -ga' - l1t
            AscendC::Maxs(tmpD, tmpD,   0.0f,  n);          // neg
            AscendC::Sub(varNewL, tmpC, tmpD,  n);          // pos - neg
            AscendC::Muls(varNewL, varNewL, lr_, n);        // * lr
            AscendC::Div(varNewL, varNewL, tmpB, n);        // / denom
        }

        qVarOut_.template EnQue<T>(varNewL);
        qGaOut_.template EnQue<T>(gaNewL);
        qGsaOut_.template EnQue<T>(gsaNewL);

        qVar_.FreeTensor(varL);
        qGa_.FreeTensor(gaL);
        qGsa_.FreeTensor(gsaL);
        qGrad_.FreeTensor(gradL);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varNewL = qVarOut_.template DeQue<T>();
        LocalTensor<T> gaNewL  = qGaOut_.template DeQue<T>();
        LocalTensor<T> gsaNewL = qGsaOut_.template DeQue<T>();

        int64_t off = progress * tileLength_;
        if (aligned_ == 1) {
            DataCopy(varOutGm_[off], varNewL, curLen);
            DataCopy(gaOutGm_[off],  gaNewL,  curLen);
            DataCopy(gsaOutGm_[off], gsaNewL, curLen);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
            DataCopyPad(varOutGm_[off], varNewL, params);
            DataCopyPad(gaOutGm_[off],  gaNewL,  params);
            DataCopyPad(gsaOutGm_[off], gsaNewL, params);
        }

        qVarOut_.FreeTensor(varNewL);
        qGaOut_.FreeTensor(gaNewL);
        qGsaOut_.FreeTensor(gsaNewL);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qVar_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGa_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGsa_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGrad_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qVarOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qGaOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qGsaOut_;
    TBuf<AscendC::TPosition::VECCALC> tmpA_;
    TBuf<AscendC::TPosition::VECCALC> tmpB_;
    TBuf<AscendC::TPosition::VECCALC> tmpC_;
    TBuf<AscendC::TPosition::VECCALC> tmpD_;

    GlobalTensor<T> varGm_, gaGm_, gsaGm_, gradGm_;
    GlobalTensor<T> varOutGm_, gaOutGm_, gsaOutGm_;

    int32_t blockIdx_  = 0;
    int32_t usedCores_ = 0;
    bool    isValid_   = false;
    int64_t coreLength_      = 0;
    int64_t tileLength_      = 0;
    int64_t tileNum_         = 0;
    int64_t lastTileLength_  = 0;

    float lr_     = 0.0f;
    float l2t_    = 0.0f;
    float l1t_    = 0.0f;
    float negLr_  = 0.0f;
    int32_t l1Branch_ = 0;
    int32_t aligned_  = 1;
};

// =============================================================================
// 半精度分支（fp16 / bf16）：IO 为 T，中间在 fp32 计算，复用穿刺验证链路
// =============================================================================
template <typename T>
class ApplyAdagradDACast {
public:
    __aicore__ inline ApplyAdagradDACast() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR ga, GM_ADDR gsa, GM_ADDR grad,
                                GM_ADDR varOut, GM_ADDR gaOut, GM_ADDR gsaOut,
                                const ApplyAdagradDaTilingData* td)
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

        lr_       = td->lr;
        l2t_      = td->l2t;
        l1t_      = td->l1t;
        l1Branch_ = td->l1Branch;
        aligned_  = td->aligned;

        int64_t gmOffset = static_cast<int64_t>(blockIdx_) * td->blockLength;
        varGm_.SetGlobalBuffer((__gm__ T*)var  + gmOffset, coreLength_);
        gaGm_.SetGlobalBuffer((__gm__ T*)ga    + gmOffset, coreLength_);
        gsaGm_.SetGlobalBuffer((__gm__ T*)gsa  + gmOffset, coreLength_);
        gradGm_.SetGlobalBuffer((__gm__ T*)grad + gmOffset, coreLength_);
        varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + gmOffset, coreLength_);
        gaOutGm_.SetGlobalBuffer((__gm__ T*)gaOut   + gmOffset, coreLength_);
        gsaOutGm_.SetGlobalBuffer((__gm__ T*)gsaOut + gmOffset, coreLength_);

        // 半精度 IO
        pipe_.InitBuffer(qGa_,     BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGsa_,    BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGrad_,   BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qVarOut_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGaOut_,  BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qGsaOut_, BUFFER_NUM, tileLength_ * sizeof(T));
        // fp32 中间 buffer
        pipe_.InitBuffer(bufGa32_,    tileLength_ * sizeof(float));
        pipe_.InitBuffer(bufGsa32_,   tileLength_ * sizeof(float));
        pipe_.InitBuffer(bufGrad32_,  tileLength_ * sizeof(float));
        pipe_.InitBuffer(bufDenom32_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(bufVar32_,   tileLength_ * sizeof(float));
        pipe_.InitBuffer(bufTmp32_,   tileLength_ * sizeof(float));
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
        LocalTensor<T> gaL   = qGa_.template AllocTensor<T>();
        LocalTensor<T> gsaL  = qGsa_.template AllocTensor<T>();
        LocalTensor<T> gradL = qGrad_.template AllocTensor<T>();

        int64_t off = progress * tileLength_;
        if (aligned_ == 1) {
            DataCopy(gaL,   gaGm_[off],   curLen);
            DataCopy(gsaL,  gsaGm_[off],  curLen);
            DataCopy(gradL, gradGm_[off], curLen);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(gaL,   gaGm_[off],   params, padParams);
            DataCopyPad(gsaL,  gsaGm_[off],  params, padParams);
            DataCopyPad(gradL, gradGm_[off], params, padParams);
        }

        qGa_.EnQue(gaL);
        qGsa_.EnQue(gsaL);
        qGrad_.EnQue(gradL);
    }

    __aicore__ inline void Compute(int64_t curLen)
    {
        LocalTensor<T> gaIn   = qGa_.template DeQue<T>();
        LocalTensor<T> gsaIn  = qGsa_.template DeQue<T>();
        LocalTensor<T> gradIn = qGrad_.template DeQue<T>();

        LocalTensor<float> ga32    = bufGa32_.Get<float>();
        LocalTensor<float> gsa32   = bufGsa32_.Get<float>();
        LocalTensor<float> grad32  = bufGrad32_.Get<float>();
        LocalTensor<float> denom32 = bufDenom32_.Get<float>();
        LocalTensor<float> var32   = bufVar32_.Get<float>();
        LocalTensor<float> tmp32   = bufTmp32_.Get<float>();

        int32_t n = static_cast<int32_t>(curLen);

        // Cast half/bf16 -> fp32
        AscendC::Cast(ga32,   gaIn,   RoundMode::CAST_NONE, n);
        AscendC::Cast(gsa32,  gsaIn,  RoundMode::CAST_NONE, n);
        AscendC::Cast(grad32, gradIn, RoundMode::CAST_NONE, n);

        qGa_.FreeTensor(gaIn);
        qGsa_.FreeTensor(gsaIn);
        qGrad_.FreeTensor(gradIn);

        // ga' = ga + grad  (in-place on ga32)
        AscendC::Add(ga32, ga32, grad32, n);
        // grad^2
        AscendC::Mul(grad32, grad32, grad32, n);
        // gsa' = gsa + grad^2  (in-place on gsa32)
        AscendC::Add(gsa32, gsa32, grad32, n);
        // denom = sqrt(gsa') + l2*t*lr
        AscendC::Sqrt(denom32, gsa32, n);
        AscendC::Adds(denom32, denom32, l2t_ * lr_, n);

        if (l1Branch_ == 0) {
            // var = -lr * ga' / denom
            AscendC::Div(var32, ga32, denom32, n);
            AscendC::Muls(var32, var32, -lr_, n);
        } else {
            // 软阈值恒等式
            AscendC::Adds(tmp32, ga32, -l1t_, n);           // tmp = ga' - l1t
            AscendC::Maxs(tmp32, tmp32, 0.0f, n);           // pos
            AscendC::Muls(var32, ga32, -1.0f, n);           // var = -ga'
            AscendC::Adds(var32, var32, -l1t_, n);          // var = -ga' - l1t
            AscendC::Maxs(var32, var32, 0.0f, n);           // neg
            AscendC::Sub(var32, tmp32, var32, n);           // pos - neg
            AscendC::Muls(var32, var32, lr_, n);            // * lr
            AscendC::Div(var32, var32, denom32, n);         // / denom
        }

        // Cast fp32 -> T
        LocalTensor<T> varOutL = qVarOut_.template AllocTensor<T>();
        LocalTensor<T> gaOutL  = qGaOut_.template AllocTensor<T>();
        LocalTensor<T> gsaOutL = qGsaOut_.template AllocTensor<T>();

        AscendC::Cast(varOutL, var32, RoundMode::CAST_RINT, n);
        AscendC::Cast(gaOutL,  ga32,  RoundMode::CAST_RINT, n);
        AscendC::Cast(gsaOutL, gsa32, RoundMode::CAST_RINT, n);

        qVarOut_.template EnQue<T>(varOutL);
        qGaOut_.template EnQue<T>(gaOutL);
        qGsaOut_.template EnQue<T>(gsaOutL);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varOutL = qVarOut_.template DeQue<T>();
        LocalTensor<T> gaOutL  = qGaOut_.template DeQue<T>();
        LocalTensor<T> gsaOutL = qGsaOut_.template DeQue<T>();

        int64_t off = progress * tileLength_;
        if (aligned_ == 1) {
            DataCopy(varOutGm_[off], varOutL, curLen);
            DataCopy(gaOutGm_[off],  gaOutL,  curLen);
            DataCopy(gsaOutGm_[off], gsaOutL, curLen);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
            DataCopyPad(varOutGm_[off], varOutL, params);
            DataCopyPad(gaOutGm_[off],  gaOutL,  params);
            DataCopyPad(gsaOutGm_[off], gsaOutL, params);
        }

        qVarOut_.FreeTensor(varOutL);
        qGaOut_.FreeTensor(gaOutL);
        qGsaOut_.FreeTensor(gsaOutL);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGa_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGsa_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qGrad_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qVarOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qGaOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qGsaOut_;
    TBuf<AscendC::TPosition::VECCALC> bufGa32_;
    TBuf<AscendC::TPosition::VECCALC> bufGsa32_;
    TBuf<AscendC::TPosition::VECCALC> bufGrad32_;
    TBuf<AscendC::TPosition::VECCALC> bufDenom32_;
    TBuf<AscendC::TPosition::VECCALC> bufVar32_;
    TBuf<AscendC::TPosition::VECCALC> bufTmp32_;

    GlobalTensor<T> varGm_, gaGm_, gsaGm_, gradGm_;
    GlobalTensor<T> varOutGm_, gaOutGm_, gsaOutGm_;

    int32_t blockIdx_  = 0;
    int32_t usedCores_ = 0;
    bool    isValid_   = false;
    int64_t coreLength_      = 0;
    int64_t tileLength_      = 0;
    int64_t tileNum_         = 0;
    int64_t lastTileLength_  = 0;

    float lr_     = 0.0f;
    float l2t_    = 0.0f;
    float l1t_    = 0.0f;
    int32_t l1Branch_ = 0;
    int32_t aligned_  = 1;
};

}  // namespace NsApplyAdagradDA

#endif  // APPLY_ADAGRAD_DA_H
