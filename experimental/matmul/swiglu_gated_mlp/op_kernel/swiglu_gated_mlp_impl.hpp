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
 * \file swiglu_gated_mlp_impl.hpp
 * \brief SwigluGatedMlp kernel: y = SiLU(gate) * up, [gate|up] = x @ weight (+bias)
 *
 * weight 打包为 [K, 2N], gate 取列段 [0, N), up 取列段 [N, 2N)。mmGate/mmUp 共享激活
 * A=x, 经 SetOrgShape 以 B 的 orgN=2N、C 的 orgN=N 在同一缓冲上分别寻址两路子块。
 * 按输出块 [baseM, baseN] 遍历, 每块两路各 Iterate 一次, L0C 结果搬入 UB 就地做
 * SwiGLU 后写出 y, 中间 [M, 2N] 不落 GM。
 */
#ifndef SWIGLU_GATED_MLP_IMPL_HPP
#define SWIGLU_GATED_MLP_IMPL_HPP

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace NsSwigluGatedMlp {
using namespace AscendC;
using namespace matmul;

template <typename xType, typename cType /*fp32 累加*/>
class SwigluGatedMlpKernel {
public:
    using AType    = MatmulType<TPosition::GM, CubeFormat::ND, xType, false>;
    using BType    = MatmulType<TPosition::GM, CubeFormat::ND, xType, false>;
    using CTypeMm  = MatmulType<TPosition::GM, CubeFormat::ND, cType>;
    using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, cType>;

    // 两路 matmul: gate 与 up, 共享 A=x
    Matmul<AType, BType, CTypeMm, BiasType> mmGate;
    Matmul<AType, BType, CTypeMm, BiasType> mmUp;
    TPipe pipe;

    __aicore__ inline SwigluGatedMlpKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y,
                                const optiling::SwigluGatedMlpTilingData* tilingData)
    {
        m_             = tilingData->m;
        k_             = tilingData->k;
        n_             = tilingData->n;
        twoN_          = tilingData->twoN;
        baseM_         = tilingData->baseM;
        baseN_         = tilingData->baseN;
        nBlockCnt_     = tilingData->nBlockCnt;
        totalBlockCnt_ = tilingData->totalBlockCnt;
        hasBias_       = (tilingData->hasBias == 1U);
        transposeW_    = (tilingData->transposeWeight == 1U);
        usedCoreNum_   = tilingData->usedCoreNum;

        xGm_.SetGlobalBuffer((__gm__ xType*)x, m_ * k_);
        wGm_.SetGlobalBuffer((__gm__ xType*)weight, k_ * twoN_);
        if (hasBias_) {
            biasGm_.SetGlobalBuffer((__gm__ cType*)bias, twoN_);
        }
        yGm_.SetGlobalBuffer((__gm__ xType*)y, m_ * n_);

        // epilogue UB: gate / up / sig (fp32) + y (xType), 均按 baseM*baseN 申请
        const uint32_t blockElem = static_cast<uint32_t>(baseM_ * baseN_);
        pipe.InitBuffer(gateBuf_, blockElem * sizeof(cType));
        pipe.InitBuffer(upBuf_,   blockElem * sizeof(cType));
        pipe.InitBuffer(sigBuf_,  blockElem * sizeof(cType));
        pipe.InitBuffer(outQueueY_, 1, blockElem * sizeof(xType));
    }

    __aicore__ inline void Process()
    {
        const int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= (int64_t)usedCoreNum_) {
            return;
        }
        // 块在 cube 核间轮转分配
        for (int64_t b = blockIdx; b < (int64_t)totalBlockCnt_; b += (int64_t)usedCoreNum_) {
            int64_t mIdx = b / (int64_t)nBlockCnt_;
            int64_t nIdx = b % (int64_t)nBlockCnt_;
            int64_t mOff = mIdx * (int64_t)baseM_;
            int64_t nOff = nIdx * (int64_t)baseN_;
            int64_t curM = ((int64_t)m_ - mOff) < (int64_t)baseM_ ? ((int64_t)m_ - mOff) : (int64_t)baseM_;
            int64_t curN = ((int64_t)n_ - nOff) < (int64_t)baseN_ ? ((int64_t)n_ - nOff) : (int64_t)baseN_;
            ComputeBlock(mOff, nOff, curM, curN);
        }
    }

private:
    // 计算一个输出块 y[mOff:mOff+curM, nOff:nOff+curN]
    __aicore__ inline void ComputeBlock(int64_t mOff, int64_t nOff, int64_t curM, int64_t curN)
    {
        LocalTensor<cType> gateUb = gateBuf_.Get<cType>();
        LocalTensor<cType> upUb   = upBuf_.Get<cType>();
        LocalTensor<cType> sigUb  = sigBuf_.Get<cType>();

        const int64_t aOff = mOff * (int64_t)k_;                 // x 行偏移
        // 打包 weight 的列偏移: gate=[nOff], up=[N+nOff]; B 的 orgN=2N 由 SetOrgShape 给出
        const int64_t gateBOff = transposeW_ ? (nOff * (int64_t)k_)
                                             : nOff;
        const int64_t upBOff   = transposeW_ ? (((int64_t)n_ + nOff) * (int64_t)k_)
                                             : ((int64_t)n_ + nOff);
        const int64_t gateBiasOff = nOff;
        const int64_t upBiasOff   = (int64_t)n_ + nOff;

        // ---- gate = x @ weight[:, nOff:nOff+curN] ----
        // SetOrgShape(orgM, orgN_of_B(=2N), orgKa, orgKb, orgN_of_C(=N))
        mmGate.SetOrgShape(m_, twoN_, k_, k_, n_);
        mmGate.SetSingleShape(curM, curN, k_);
        mmGate.SetTensorA(xGm_[aOff], false);
        mmGate.SetTensorB(wGm_[gateBOff], transposeW_);
        if (hasBias_) {
            mmGate.SetBias(biasGm_[gateBiasOff]);
        }
        mmGate.Iterate();
        mmGate.GetTensorC(gateUb, false);

        // ---- up = x @ weight[:, N+nOff:N+nOff+curN] ----
        mmUp.SetOrgShape(m_, twoN_, k_, k_, n_);
        mmUp.SetSingleShape(curM, curN, k_);
        mmUp.SetTensorA(xGm_[aOff], false);
        mmUp.SetTensorB(wGm_[upBOff], transposeW_);
        if (hasBias_) {
            mmUp.SetBias(biasGm_[upBiasOff]);
        }
        mmUp.Iterate();
        mmUp.GetTensorC(upUb, false);

        // ---- SwiGLU: y = (gate * sigmoid(gate)) * up ----
        const int32_t len = static_cast<int32_t>(curM * curN);
        Sigmoid(sigUb, gateUb, len);
        PipeBarrier<PIPE_V>();
        Mul(gateUb, gateUb, sigUb, len);   // SiLU(gate) = gate * sigmoid(gate)
        PipeBarrier<PIPE_V>();
        Mul(gateUb, gateUb, upUb, len);    // * up
        PipeBarrier<PIPE_V>();

        LocalTensor<xType> yUb = outQueueY_.AllocTensor<xType>();
        if constexpr (std::is_same<xType, cType>::value) {
            DataCopy(yUb, gateUb, len);
        } else {
            Cast(yUb, gateUb, RoundMode::CAST_RINT, len);
        }
        outQueueY_.EnQue<xType>(yUb);

        CopyOut(mOff, nOff, curM, curN);
    }

    // 把 [curM, curN] 的 yUb 写回 y[mOff:, nOff:], 目的行间隔为 N
    __aicore__ inline void CopyOut(int64_t mOff, int64_t nOff, int64_t curM, int64_t curN)
    {
        LocalTensor<xType> yUb = outQueueY_.DeQue<xType>();
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(curM);
        params.blockLen   = static_cast<uint32_t>(curN * sizeof(xType));
        params.srcStride  = 0;
        params.dstStride  = static_cast<uint32_t>((static_cast<int64_t>(n_) - curN) * sizeof(xType));
        int64_t yOff = mOff * (int64_t)n_ + nOff;
        DataCopyPad(yGm_[yOff], yUb, params);
        outQueueY_.FreeTensor(yUb);
    }

private:
    TBuf<TPosition::VECCALC> gateBuf_;
    TBuf<TPosition::VECCALC> upBuf_;
    TBuf<TPosition::VECCALC> sigBuf_;
    TQue<QuePosition::VECOUT, 1> outQueueY_;

    GlobalTensor<xType> xGm_;
    GlobalTensor<xType> wGm_;
    GlobalTensor<cType> biasGm_;
    GlobalTensor<xType> yGm_;

    uint64_t m_ = 0, k_ = 0, n_ = 0, twoN_ = 0, baseM_ = 0, baseN_ = 0;
    uint64_t nBlockCnt_ = 0, totalBlockCnt_ = 0;
    uint32_t usedCoreNum_ = 0;
    bool hasBias_ = false;
    bool transposeW_ = false;
};

}  // namespace NsSwigluGatedMlp
#endif  // SWIGLU_GATED_MLP_IMPL_HPP
