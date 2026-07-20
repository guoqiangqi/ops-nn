/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_adam_with_amsgrad_kernel.h
 * \brief ApplyAdamWithAmsgrad 算子 Kernel 类（arch35 / DAV_3510，RegBase 路线）
 *
 * RegBase 分层（对齐 cannbot ascendc-regbase-best-practice）：
 *   - Kernel outer shell：TPipe / GlobalTensor / TQue / LocalTensor，管理 Init/Process。
 *   - UB 层：CopyIn(DataCopyPad) → Compute → CopyOut(DataCopyPad)。
 *   - VF 层：ApplyAdamWithAmsgradVF —— __simd_vf__ 寄存器计算 body，由 UB 层 asc_vf_call 调用；
 *            内部用 AscendC::Reg::RegTensor / MaskReg / LoadAlign / StoreAlign 完成寄存器级数学。
 *   参考同族 RegBase 实现 optim/adam_apply_one_assign（__simd_vf__ + asc_vf_call）。
 *
 * GE IR 契约（对齐 canndev REG_OP(ApplyAdamWithAmsgrad)）：
 *   输入 (11): var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad
 *   输出 (1) : var（var_out 由框架 alias 到 var 输入 GM）
 * inplace 语义：GE IR 只声明单输出 var，但 amsgrad 算法需同时更新 m/v/vhat。
 *   本 kernel 把新的 m/v/vhat 写回其输入 GM 地址（mGm_/vGm_/vhatGm_），与
 *   var_out（alias 到 var_gm）一并完成状态原地更新。
 *
 * fp32-only：CopyIn → VF(fp32 寄存器计算) → CopyOut（无 dtype 升/降精度）。
 *   lr_t   = lr * sqrt(1 - beta2_power) / (1 - beta1_power)   ← host 预计算标量
 *   m_t    = m + (1 - beta1)(grad - m)
 *   v_t    = v + (1 - beta2)(grad^2 - v)
 *   vhat_t = max(vhat, v_t)
 *   var_t  = var - lr_t * m_t / (sqrt(vhat_t) + epsilon)      ← epsilon 顺序锁定 sqrt(vhat)+eps
 */
#ifndef APPLY_ADAM_WITH_AMSGRAD_KERNEL_H
#define APPLY_ADAM_WITH_AMSGRAD_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_adam_with_amsgrad_tiling_data.h"
#include "apply_adam_with_amsgrad_tiling_key.h"

namespace NsApplyAdamWithAmsgrad {

using namespace AscendC;

// VF body 前置声明（UB 层 Compute 通过 asc_vf_call 调用）
template <typename T>
__simd_vf__ inline void ApplyAdamWithAmsgradVF(__ubuf__ T* varOutAddr, __ubuf__ T* mOutAddr, __ubuf__ T* vOutAddr,
                                               __ubuf__ T* vhatOutAddr, __ubuf__ T* varAddr, __ubuf__ T* mAddr,
                                               __ubuf__ T* vAddr, __ubuf__ T* vhatAddr, __ubuf__ T* gradAddr,
                                               float oneMinusBeta1, float oneMinusBeta2, float epsilon, float lrT,
                                               uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

template <typename T>
class ApplyAdamWithAmsgrad {
    static constexpr int32_t BUFFER_NUM = 1; // single_buffer
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(T);

public:
    __aicore__ inline ApplyAdamWithAmsgrad() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR vhat, GM_ADDR grad, GM_ADDR varOut,
                                const ApplyAdamWithAmsgradTilingData* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueVar_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueM_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueV_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueVhat_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueGrad_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueVar_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueM_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueV_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueVhat_;

    GlobalTensor<T> varGm_;
    GlobalTensor<T> mGm_;
    GlobalTensor<T> vGm_;
    GlobalTensor<T> vhatGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> varOutGm_;
    // m/v/vhat 无独立输出端口：新值写回其输入 GM（mGm_/vGm_/vhatGm_，inplace）

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float oneMinusBeta1_ = 0.0f;
    float oneMinusBeta2_ = 0.0f;
    float epsilon_ = 0.0f;
    float lrT_ = 0.0f; // 预计算 lr_t 标量
};

template <typename T>
__aicore__ inline void ApplyAdamWithAmsgrad<T>::Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR vhat, GM_ADDR grad,
                                                     GM_ADDR varOut, const ApplyAdamWithAmsgradTilingData* td)
{
    int64_t remainder = td->totalNum - td->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainder > td->blockFactor) ? td->blockFactor : remainder;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = td->ubFactor;

    oneMinusBeta1_ = 1.0f - td->beta1;
    oneMinusBeta2_ = 1.0f - td->beta2;
    epsilon_ = td->epsilon;
    // lr_t = lr * sqrt(1 - beta2_power) / (1 - beta1_power)
    float denom = 1.0f - td->beta1Power;
    if (denom == 0.0f) {
        denom = 1.0f;
    }
    lrT_ = td->lr * sqrt(1.0f - td->beta2Power) / denom;

    int64_t offset = td->blockFactor * AscendC::GetBlockIdx();
    varGm_.SetGlobalBuffer((__gm__ T*)var + offset, blockLength_);
    mGm_.SetGlobalBuffer((__gm__ T*)m + offset, blockLength_);
    vGm_.SetGlobalBuffer((__gm__ T*)v + offset, blockLength_);
    vhatGm_.SetGlobalBuffer((__gm__ T*)vhat + offset, blockLength_);
    gradGm_.SetGlobalBuffer((__gm__ T*)grad + offset, blockLength_);
    varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + offset, blockLength_);

    pipe_.InitBuffer(inQueVar_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(inQueM_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(inQueV_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(inQueVhat_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(inQueGrad_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(outQueVar_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(outQueM_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(outQueV_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(outQueVhat_, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void ApplyAdamWithAmsgrad<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> varLocal = inQueVar_.template AllocTensor<T>();
    LocalTensor<T> mLocal = inQueM_.template AllocTensor<T>();
    LocalTensor<T> vLocal = inQueV_.template AllocTensor<T>();
    LocalTensor<T> vhatLocal = inQueVhat_.template AllocTensor<T>();
    LocalTensor<T> gradLocal = inQueGrad_.template AllocTensor<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(varLocal, varGm_[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(mLocal, mGm_[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(vLocal, vGm_[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(vhatLocal, vhatGm_[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(gradLocal, gradGm_[progress * ubLength_], copyParams, {false, 0, 0, 0});

    inQueVar_.EnQue(varLocal);
    inQueM_.EnQue(mLocal);
    inQueV_.EnQue(vLocal);
    inQueVhat_.EnQue(vhatLocal);
    inQueGrad_.EnQue(gradLocal);
}

// UB 层：取 UB address + count，通过 asc_vf_call 进入 VF 寄存器计算 body
template <typename T>
__aicore__ inline void ApplyAdamWithAmsgrad<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> varIn = inQueVar_.template DeQue<T>();
    LocalTensor<T> mIn = inQueM_.template DeQue<T>();
    LocalTensor<T> vIn = inQueV_.template DeQue<T>();
    LocalTensor<T> vhatIn = inQueVhat_.template DeQue<T>();
    LocalTensor<T> gradIn = inQueGrad_.template DeQue<T>();

    LocalTensor<T> varOut = outQueVar_.template AllocTensor<T>();
    LocalTensor<T> mOut = outQueM_.template AllocTensor<T>();
    LocalTensor<T> vOut = outQueV_.template AllocTensor<T>();
    LocalTensor<T> vhatOut = outQueVhat_.template AllocTensor<T>();

    uint32_t count = static_cast<uint32_t>(currentNum);
    uint16_t repeatTimes = static_cast<uint16_t>((count + VL - 1) / VL);
    asc_vf_call<ApplyAdamWithAmsgradVF<T>>(
        (__ubuf__ T*)varOut.GetPhyAddr(), (__ubuf__ T*)mOut.GetPhyAddr(), (__ubuf__ T*)vOut.GetPhyAddr(),
        (__ubuf__ T*)vhatOut.GetPhyAddr(), (__ubuf__ T*)varIn.GetPhyAddr(), (__ubuf__ T*)mIn.GetPhyAddr(),
        (__ubuf__ T*)vIn.GetPhyAddr(), (__ubuf__ T*)vhatIn.GetPhyAddr(), (__ubuf__ T*)gradIn.GetPhyAddr(),
        oneMinusBeta1_, oneMinusBeta2_, epsilon_, lrT_, count, VL, repeatTimes);

    outQueVar_.template EnQue<T>(varOut);
    outQueM_.template EnQue<T>(mOut);
    outQueV_.template EnQue<T>(vOut);
    outQueVhat_.template EnQue<T>(vhatOut);

    inQueVar_.FreeTensor(varIn);
    inQueM_.FreeTensor(mIn);
    inQueV_.FreeTensor(vIn);
    inQueVhat_.FreeTensor(vhatIn);
    inQueGrad_.FreeTensor(gradIn);
}

template <typename T>
__aicore__ inline void ApplyAdamWithAmsgrad<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> varOut = outQueVar_.template DeQue<T>();
    LocalTensor<T> mOut = outQueM_.template DeQue<T>();
    LocalTensor<T> vOut = outQueV_.template DeQue<T>();
    LocalTensor<T> vhatOut = outQueVhat_.template DeQue<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    // var: 形参输出 var_out（框架 alias 到 var 输入 GM）
    DataCopyPad(varOutGm_[progress * ubLength_], varOut, copyParams);
    // m/v/vhat: 无独立输出端口，新值写回其输入 GM（algorithmic inplace）
    DataCopyPad(mGm_[progress * ubLength_], mOut, copyParams);
    DataCopyPad(vGm_[progress * ubLength_], vOut, copyParams);
    DataCopyPad(vhatGm_[progress * ubLength_], vhatOut, copyParams);

    outQueVar_.FreeTensor(varOut);
    outQueM_.FreeTensor(mOut);
    outQueV_.FreeTensor(vOut);
    outQueVhat_.FreeTensor(vhatOut);
}

template <typename T>
__aicore__ inline void ApplyAdamWithAmsgrad<T>::Process()
{
    if (blockLength_ == 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

// VF 层：fp32 寄存器计算 body。逐 repeat load 5 入寄存器 → amsgrad 5 步 → store 4 出（mask 尾处理）。
template <typename T>
__simd_vf__ inline void ApplyAdamWithAmsgradVF(__ubuf__ T* varOutAddr, __ubuf__ T* mOutAddr, __ubuf__ T* vOutAddr,
                                               __ubuf__ T* vhatOutAddr, __ubuf__ T* varAddr, __ubuf__ T* mAddr,
                                               __ubuf__ T* vAddr, __ubuf__ T* vhatAddr, __ubuf__ T* gradAddr,
                                               float oneMinusBeta1, float oneMinusBeta2, float epsilon, float lrT,
                                               uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    using namespace AscendC::Reg;
    RegTensor<T> regVar, regM, regV, regVhat, regGrad, regTmp, regTmp2;
    MaskReg mask;
    AddrReg aReg;
    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = CreateAddrReg<T>(i, oneRepeatSize);
        mask = UpdateMask<T>(remain);

        LoadAlign(regVar, varAddr, aReg);
        LoadAlign(regM, mAddr, aReg);
        LoadAlign(regV, vAddr, aReg);
        LoadAlign(regVhat, vhatAddr, aReg);
        LoadAlign(regGrad, gradAddr, aReg);

        // m_t = m + (1 - beta1)(grad - m)
        Sub(regTmp, regGrad, regM, mask);
        Muls(regTmp, regTmp, oneMinusBeta1, mask);
        Add(regM, regM, regTmp, mask); // regM 现为 m_t

        // v_t = v + (1 - beta2)(grad^2 - v)
        Mul(regTmp, regGrad, regGrad, mask);
        Sub(regTmp, regTmp, regV, mask);
        Muls(regTmp, regTmp, oneMinusBeta2, mask);
        Add(regV, regV, regTmp, mask); // regV 现为 v_t

        // vhat_t = max(vhat, v_t)
        Max(regVhat, regVhat, regV, mask); // regVhat 现为 vhat_t

        // var_t = var - lr_t * m_t / (sqrt(vhat_t) + epsilon)
        // 先乘 lr_t 再除：lr_t≈1e-3 先缩小 m_t 量级，避免中间除法溢出
        Sqrt(regTmp, regVhat, mask);
        Adds(regTmp, regTmp, epsilon, mask);
        Muls(regTmp2, regM, lrT, mask);
        Div(regTmp2, regTmp2, regTmp, mask);
        Sub(regVar, regVar, regTmp2, mask); // regVar 现为 var_out

        StoreAlign(varOutAddr, regVar, aReg, mask);
        StoreAlign(mOutAddr, regM, aReg, mask);
        StoreAlign(vOutAddr, regV, aReg, mask);
        StoreAlign(vhatOutAddr, regVhat, aReg, mask);
    }
}

} // namespace NsApplyAdamWithAmsgrad

#endif // APPLY_ADAM_WITH_AMSGRAD_KERNEL_H
