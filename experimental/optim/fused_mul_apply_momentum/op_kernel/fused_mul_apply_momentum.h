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
 * \file fused_mul_apply_momentum.h
 * \brief FusedMulApplyMomentum kernel classes
 *
 * Math (per element):
 *   g'    = x1 * x2_scalar
 *   accum = momentum_scalar * accum + g'
 *   var   = use_nesterov ? var - lr * (momentum_scalar * accum + g')
 *                        : var - lr * accum
 *
 * Two compile-time branches selected by tiling key D_T_VAR:
 *   - FusedMulApplyMomentumFp32 (T = float)
 *   - FusedMulApplyMomentumCast (T = half / bfloat16_t, fp32 accumulate)
 */

#ifndef FUSED_MUL_APPLY_MOMENTUM_H
#define FUSED_MUL_APPLY_MOMENTUM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fused_mul_apply_momentum_tiling_data.h"
#include "fused_mul_apply_momentum_tiling_key.h"

namespace NsFusedMulApplyMomentum {

using AscendC::TPipe;
using AscendC::TQue;
using AscendC::QuePosition;
using AscendC::TBuf;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::DataCopyPad;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPadExtParams;

constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t SCALAR_BLOCK_BYTES = 32;       // 32B aligned UB block for one bf16/fp16 scalar
constexpr uint32_t SCALAR_F32_BLOCK_BYTES = 64;   // Cast writes 16 floats (64 B)

// =============================================================================
// Base — common members, init, copy in/out, processing loop
// =============================================================================
template <typename T>
class FusedMulApplyMomentumBase {
public:
    __aicore__ inline FusedMulApplyMomentumBase() {}

protected:
    __aicore__ inline void InitCommon(GM_ADDR var, GM_ADDR accum, GM_ADDR lr,
                                      GM_ADDR x1, GM_ADDR momentum, GM_ADDR x2,
                                      GM_ADDR varOut, GM_ADDR accumOut,
                                      const FusedMulApplyMomentumTilingData* td)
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
        useNesterov_    = (td->useNesterov != 0);

        int64_t gmOffset = static_cast<int64_t>(blockIdx_) * td->blockLength;
        varGm_.SetGlobalBuffer((__gm__ T*)var       + gmOffset, coreLength_);
        accumGm_.SetGlobalBuffer((__gm__ T*)accum   + gmOffset, coreLength_);
        x1Gm_.SetGlobalBuffer((__gm__ T*)x1         + gmOffset, coreLength_);
        varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + gmOffset, coreLength_);
        accumOutGm_.SetGlobalBuffer((__gm__ T*)accumOut + gmOffset, coreLength_);

        // Scalar tensors of shape (1,) — every core sees the full single element
        lrGm_.SetGlobalBuffer((__gm__ T*)lr,             1);
        momentumGm_.SetGlobalBuffer((__gm__ T*)momentum, 1);
        x2Gm_.SetGlobalBuffer((__gm__ T*)x2,             1);

        InitIoBuffers();
        InitScalars();
    }

    __aicore__ inline void InitIoBuffers()
    {
        pipe_.InitBuffer(qVar_,      BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qAccum_,    BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qX1_,       BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qVarOut_,   BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(qAccumOut_, BUFFER_NUM, tileLength_ * sizeof(T));
    }

    __aicore__ inline void InitScalars()
    {
        if constexpr (std::is_same_v<T, float>) {
            lrVal_       = lrGm_.GetValue(0);
            momentumVal_ = momentumGm_.GetValue(0);
            x2Val_       = x2Gm_.GetValue(0);
        } else {
            // half / bfloat16_t: scalar GetValue can't be cast to float in aicore,
            // so route the single element through UB and Cast.
            pipe_.InitBuffer(scalarDtypeBuf_, SCALAR_BLOCK_BYTES);
            pipe_.InitBuffer(scalarF32Buf_,   SCALAR_F32_BLOCK_BYTES);
            lrVal_       = ReadScalarFp32(lrGm_);
            momentumVal_ = ReadScalarFp32(momentumGm_);
            x2Val_       = ReadScalarFp32(x2Gm_);
        }
    }

    __aicore__ inline float ReadScalarFp32(GlobalTensor<T>& g)
    {
        LocalTensor<T> sLocal       = scalarDtypeBuf_.template Get<T>();
        LocalTensor<float> sFloat32 = scalarF32Buf_.template Get<float>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(sLocal, g, params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(sFloat32, sLocal, AscendC::RoundMode::CAST_NONE, 1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        return sFloat32.GetValue(0);
    }

    template <typename Derived>
    __aicore__ inline void ProcessImpl(Derived* self)
    {
        if (!isValid_) return;
        for (int64_t i = 0; i < tileNum_; ++i) {
            int64_t curLen = (i == tileNum_ - 1) ? lastTileLength_ : tileLength_;
            CopyIn(i, curLen);
            self->Compute(curLen);
            CopyOut(i, curLen);
        }
    }

    __aicore__ inline void CopyIn(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varL   = qVar_.template AllocTensor<T>();
        LocalTensor<T> accumL = qAccum_.template AllocTensor<T>();
        LocalTensor<T> x1L    = qX1_.template AllocTensor<T>();

        DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        int64_t off = progress * tileLength_;
        DataCopyPad(varL,   varGm_[off],   params, padParams);
        DataCopyPad(accumL, accumGm_[off], params, padParams);
        DataCopyPad(x1L,    x1Gm_[off],    params, padParams);

        qVar_.EnQue(varL);
        qAccum_.EnQue(accumL);
        qX1_.EnQue(x1L);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curLen)
    {
        LocalTensor<T> varNewL   = qVarOut_.template DeQue<T>();
        LocalTensor<T> accumNewL = qAccumOut_.template DeQue<T>();

        DataCopyExtParams params{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        int64_t off = progress * tileLength_;
        DataCopyPad(varOutGm_[off],   varNewL,   params);
        DataCopyPad(accumOutGm_[off], accumNewL, params);

        qVarOut_.FreeTensor(varNewL);
        qAccumOut_.FreeTensor(accumNewL);
    }

protected:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qVar_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qAccum_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> qX1_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qVarOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qAccumOut_;

    GlobalTensor<T> varGm_, accumGm_, x1Gm_;
    GlobalTensor<T> varOutGm_, accumOutGm_;
    GlobalTensor<T> lrGm_, momentumGm_, x2Gm_;

    TBuf<AscendC::TPosition::VECCALC> scalarDtypeBuf_;
    TBuf<AscendC::TPosition::VECCALC> scalarF32Buf_;

    int32_t blockIdx_  = 0;
    int32_t usedCores_ = 0;
    bool    isValid_   = false;
    int64_t coreLength_     = 0;
    int64_t tileLength_     = 0;
    int64_t tileNum_        = 0;
    int64_t lastTileLength_ = 0;

    bool  useNesterov_ = false;
    float lrVal_       = 0.0f;
    float momentumVal_ = 0.0f;
    float x2Val_       = 0.0f;
};

// =============================================================================
// fp32 direct path
// =============================================================================
template <typename T>
class FusedMulApplyMomentumFp32 : public FusedMulApplyMomentumBase<T> {
    using Base = FusedMulApplyMomentumBase<T>;
public:
    __aicore__ inline FusedMulApplyMomentumFp32() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR accum, GM_ADDR lr,
                                GM_ADDR x1, GM_ADDR momentum, GM_ADDR x2,
                                GM_ADDR varOut, GM_ADDR accumOut,
                                const FusedMulApplyMomentumTilingData* td)
    {
        Base::InitCommon(var, accum, lr, x1, momentum, x2, varOut, accumOut, td);
        if (!Base::isValid_) return;
        Base::pipe_.InitBuffer(tmpG_,        Base::tileLength_ * sizeof(T));
        Base::pipe_.InitBuffer(tmpNesterov_, Base::tileLength_ * sizeof(T));
    }

    __aicore__ inline void Process() { Base::template ProcessImpl(this); }

    __aicore__ inline void Compute(int64_t curLen)
    {
        LocalTensor<T> varL   = Base::qVar_.template DeQue<T>();
        LocalTensor<T> accumL = Base::qAccum_.template DeQue<T>();
        LocalTensor<T> x1L    = Base::qX1_.template DeQue<T>();

        LocalTensor<T> g        = tmpG_.template Get<T>();
        LocalTensor<T> nesterov = tmpNesterov_.template Get<T>();

        LocalTensor<T> varNewL   = Base::qVarOut_.template AllocTensor<T>();
        LocalTensor<T> accumNewL = Base::qAccumOut_.template AllocTensor<T>();

        int32_t n = static_cast<int32_t>(curLen);

        AscendC::Muls(g,         x1L,    Base::x2Val_,       n);
        AscendC::Muls(accumNewL, accumL, Base::momentumVal_, n);
        AscendC::Add(accumNewL,  accumNewL, g, n);

        if (Base::useNesterov_) {
            AscendC::Muls(nesterov, accumNewL, Base::momentumVal_, n);
            AscendC::Add(nesterov,  nesterov,  g,                  n);
            AscendC::Muls(nesterov, nesterov,  Base::lrVal_,       n);
            AscendC::Sub(varNewL,   varL,      nesterov,           n);
        } else {
            AscendC::Muls(g,        accumNewL, Base::lrVal_, n);
            AscendC::Sub(varNewL,   varL,      g,            n);
        }

        Base::qVarOut_.template EnQue<T>(varNewL);
        Base::qAccumOut_.template EnQue<T>(accumNewL);

        Base::qVar_.FreeTensor(varL);
        Base::qAccum_.FreeTensor(accumL);
        Base::qX1_.FreeTensor(x1L);
    }

private:
    TBuf<AscendC::TPosition::VECCALC> tmpG_;
    TBuf<AscendC::TPosition::VECCALC> tmpNesterov_;
};

// =============================================================================
// fp16 / bf16 path: cast to fp32, compute, cast back
// =============================================================================
template <typename T>
class FusedMulApplyMomentumCast : public FusedMulApplyMomentumBase<T> {
    using Base = FusedMulApplyMomentumBase<T>;
public:
    __aicore__ inline FusedMulApplyMomentumCast() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR accum, GM_ADDR lr,
                                GM_ADDR x1, GM_ADDR momentum, GM_ADDR x2,
                                GM_ADDR varOut, GM_ADDR accumOut,
                                const FusedMulApplyMomentumTilingData* td)
    {
        Base::InitCommon(var, accum, lr, x1, momentum, x2, varOut, accumOut, td);
        if (!Base::isValid_) return;
        Base::pipe_.InitBuffer(fpVar_,      Base::tileLength_ * sizeof(float));
        Base::pipe_.InitBuffer(fpAccum_,    Base::tileLength_ * sizeof(float));
        Base::pipe_.InitBuffer(fpX1_,       Base::tileLength_ * sizeof(float));
        Base::pipe_.InitBuffer(fpAccumNew_, Base::tileLength_ * sizeof(float));
        Base::pipe_.InitBuffer(fpVarNew_,   Base::tileLength_ * sizeof(float));
        Base::pipe_.InitBuffer(fpTmp_,      Base::tileLength_ * sizeof(float));
    }

    __aicore__ inline void Process() { Base::template ProcessImpl(this); }

    __aicore__ inline void Compute(int64_t curLen)
    {
        LocalTensor<T> varL   = Base::qVar_.template DeQue<T>();
        LocalTensor<T> accumL = Base::qAccum_.template DeQue<T>();
        LocalTensor<T> x1L    = Base::qX1_.template DeQue<T>();

        LocalTensor<float> varF      = fpVar_.template Get<float>();
        LocalTensor<float> accumF    = fpAccum_.template Get<float>();
        LocalTensor<float> x1F       = fpX1_.template Get<float>();
        LocalTensor<float> accumNewF = fpAccumNew_.template Get<float>();
        LocalTensor<float> varNewF   = fpVarNew_.template Get<float>();
        LocalTensor<float> tmpF      = fpTmp_.template Get<float>();

        int32_t n = static_cast<int32_t>(curLen);

        AscendC::Cast(varF,   varL,   AscendC::RoundMode::CAST_NONE, n);
        AscendC::Cast(accumF, accumL, AscendC::RoundMode::CAST_NONE, n);
        AscendC::Cast(x1F,    x1L,    AscendC::RoundMode::CAST_NONE, n);

        Base::qVar_.FreeTensor(varL);
        Base::qAccum_.FreeTensor(accumL);
        Base::qX1_.FreeTensor(x1L);

        // tmpF holds g = x1 * x2_scalar
        AscendC::Muls(tmpF,      x1F,    Base::x2Val_,       n);
        AscendC::Muls(accumNewF, accumF, Base::momentumVal_, n);
        AscendC::Add(accumNewF,  accumNewF, tmpF, n);

        if (Base::useNesterov_) {
            // Need to keep g (in tmpF), so reuse varNewF as the inner accumulator.
            AscendC::Muls(varNewF, accumNewF, Base::momentumVal_, n);
            AscendC::Add(varNewF,  varNewF,   tmpF,               n);
            AscendC::Muls(varNewF, varNewF,   Base::lrVal_,       n);
            AscendC::Sub(varNewF,  varF,      varNewF,            n);
        } else {
            AscendC::Muls(tmpF,    accumNewF, Base::lrVal_, n);
            AscendC::Sub(varNewF,  varF,      tmpF,         n);
        }

        LocalTensor<T> varNewL   = Base::qVarOut_.template AllocTensor<T>();
        LocalTensor<T> accumNewL = Base::qAccumOut_.template AllocTensor<T>();
        AscendC::Cast(varNewL,   varNewF,   AscendC::RoundMode::CAST_RINT, n);
        AscendC::Cast(accumNewL, accumNewF, AscendC::RoundMode::CAST_RINT, n);

        Base::qVarOut_.template EnQue<T>(varNewL);
        Base::qAccumOut_.template EnQue<T>(accumNewL);
    }

private:
    TBuf<AscendC::TPosition::VECCALC> fpVar_;
    TBuf<AscendC::TPosition::VECCALC> fpAccum_;
    TBuf<AscendC::TPosition::VECCALC> fpX1_;
    TBuf<AscendC::TPosition::VECCALC> fpAccumNew_;
    TBuf<AscendC::TPosition::VECCALC> fpVarNew_;
    TBuf<AscendC::TPosition::VECCALC> fpTmp_;
};

}  // namespace NsFusedMulApplyMomentum

#endif  // FUSED_MUL_APPLY_MOMENTUM_H
