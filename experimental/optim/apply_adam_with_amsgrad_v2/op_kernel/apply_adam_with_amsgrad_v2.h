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
 * \file apply_adam_with_amsgrad_v2.h
 * \brief ApplyAdamWithAmsgradV2 kernel class definition (arch35 / Ascend950)
 *
 * Formula (no bias correction inside kernel; upper graph is responsible):
 *   m_new   = beta1 * m + (1 - beta1) * grad
 *   v_new   = beta2 * v + (1 - beta2) * grad^2
 *   vhat_new = max(vhat, v_new)
 *   var_new = var - lr * m_new / (sqrt(vhat_new) + epsilon)
 *
 * All scalars (beta1, beta2, epsilon, lr, oneMinusBeta1, oneMinusBeta2) come
 * from TilingData (set from Attr by Tiling).  beta1Power and beta2Power are
 * available in TilingData for spec compliance but are not consumed by the
 * compute (the formula above does not include bias correction).
 *
 * Template parameters:
 *   - T:       Data type (float only - schema is fp32)
 *   - K_ALIGN: 32B alignment flag (0=unaligned, 1=aligned). Currently used
 *              for TilingKey dispatch only; DataCopyPad covers both paths.
 */

#ifndef APPLY_ADAM_WITH_AMSGRAD_V2_H
#define APPLY_ADAM_WITH_AMSGRAD_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_adam_with_amsgrad_v2_tiling_data.h"
#include "apply_adam_with_amsgrad_v2_tiling_key.h"

namespace NsApplyAdamWithAmsgradV2 {

using namespace AscendC;

template <typename T, int K_ALIGN>
class ApplyAdamWithAmsgradV2 {
    static constexpr int32_t BUFFER_NUM = 2;  // double buffer

public:
    __aicore__ inline ApplyAdamWithAmsgradV2() = default;

    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR vhat, GM_ADDR grad,
        GM_ADDR varOut, GM_ADDR mOut, GM_ADDR vOut, GM_ADDR vhatOut,
        const ApplyAdamWithAmsgradV2TilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadScalars(const ApplyAdamWithAmsgradV2TilingData* tilingData);
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;

    // Input queues (var, m, v, vhat, grad)
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueVar;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueM;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueV;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueVhat;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueGrad;

    // Output queues (varOut, mOut, vOut, vhatOut)
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueVar;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueM;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueV;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueVhat;

    // Intermediate compute buffers (fp32)
    TBuf<TPosition::VECCALC> tmpABuf;
    TBuf<TPosition::VECCALC> tmpBBuf;

    // Global Tensors
    GlobalTensor<T> varGm;
    GlobalTensor<T> mGm;
    GlobalTensor<T> vGm;
    GlobalTensor<T> vhatGm;
    GlobalTensor<T> gradGm;
    GlobalTensor<T> varOutGm;
    GlobalTensor<T> mOutGm;
    GlobalTensor<T> vOutGm;
    GlobalTensor<T> vhatOutGm;

    // Scalar parameters (from TilingData)
    float beta1_ = 0.0f;
    float beta2_ = 0.0f;
    float epsilon_ = 0.0f;
    float lr_ = 0.0f;
    float oneMinusBeta1_ = 0.0f;
    float oneMinusBeta2_ = 0.0f;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T, int K_ALIGN>
__aicore__ inline void ApplyAdamWithAmsgradV2<T, K_ALIGN>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR vhat, GM_ADDR grad,
    GM_ADDR varOut, GM_ADDR mOut, GM_ADDR vOut, GM_ADDR vhatOut,
    const ApplyAdamWithAmsgradV2TilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    int64_t offset = tilingData->blockFactor * blockIdx;

    varGm.SetGlobalBuffer((__gm__ T*)var + offset, blockLength_);
    mGm.SetGlobalBuffer((__gm__ T*)m + offset, blockLength_);
    vGm.SetGlobalBuffer((__gm__ T*)v + offset, blockLength_);
    vhatGm.SetGlobalBuffer((__gm__ T*)vhat + offset, blockLength_);
    gradGm.SetGlobalBuffer((__gm__ T*)grad + offset, blockLength_);
    varOutGm.SetGlobalBuffer((__gm__ T*)varOut + offset, blockLength_);
    mOutGm.SetGlobalBuffer((__gm__ T*)mOut + offset, blockLength_);
    vOutGm.SetGlobalBuffer((__gm__ T*)vOut + offset, blockLength_);
    vhatOutGm.SetGlobalBuffer((__gm__ T*)vhatOut + offset, blockLength_);

    pipe.InitBuffer(inQueVar, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueM, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueV, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueVhat, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueGrad, BUFFER_NUM, ubLength_ * sizeof(T));

    pipe.InitBuffer(outQueVar, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outQueM, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outQueV, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outQueVhat, BUFFER_NUM, ubLength_ * sizeof(T));

    pipe.InitBuffer(tmpABuf, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBBuf, ubLength_ * sizeof(float));

    LoadScalars(tilingData);
}

template <typename T, int K_ALIGN>
__aicore__ inline void ApplyAdamWithAmsgradV2<T, K_ALIGN>::LoadScalars(
    const ApplyAdamWithAmsgradV2TilingData* tilingData)
{
    beta1_ = tilingData->beta1;
    beta2_ = tilingData->beta2;
    epsilon_ = tilingData->epsilon;
    lr_ = tilingData->lr;
    oneMinusBeta1_ = tilingData->oneMinusBeta1;
    oneMinusBeta2_ = tilingData->oneMinusBeta2;

    // Epsilon floor guard: prevent 0/0 -> NaN/Inf at the Kernel level.
    constexpr float EPS_FLOOR = 1.1754944e-38f;  // FLT_MIN
    if (epsilon_ >= 0.0f && epsilon_ < EPS_FLOOR) {
        epsilon_ = EPS_FLOOR;
    }
}

template <typename T, int K_ALIGN>
__aicore__ inline void ApplyAdamWithAmsgradV2<T, K_ALIGN>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> varLocal = inQueVar.template AllocTensor<T>();
    LocalTensor<T> mLocal = inQueM.template AllocTensor<T>();
    LocalTensor<T> vLocal = inQueV.template AllocTensor<T>();
    LocalTensor<T> vhatLocal = inQueVhat.template AllocTensor<T>();
    LocalTensor<T> gradLocal = inQueGrad.template AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    int64_t gmOffset = progress * ubLength_;
    DataCopyPad(varLocal, varGm[gmOffset], copyParams, padParams);
    DataCopyPad(mLocal, mGm[gmOffset], copyParams, padParams);
    DataCopyPad(vLocal, vGm[gmOffset], copyParams, padParams);
    DataCopyPad(vhatLocal, vhatGm[gmOffset], copyParams, padParams);
    DataCopyPad(gradLocal, gradGm[gmOffset], copyParams, padParams);

    inQueVar.EnQue(varLocal);
    inQueM.EnQue(mLocal);
    inQueV.EnQue(vLocal);
    inQueVhat.EnQue(vhatLocal);
    inQueGrad.EnQue(gradLocal);
}

template <typename T, int K_ALIGN>
__aicore__ inline void ApplyAdamWithAmsgradV2<T, K_ALIGN>::Compute(int64_t currentNum)
{
    LocalTensor<T> varIn = inQueVar.template DeQue<T>();
    LocalTensor<T> mIn = inQueM.template DeQue<T>();
    LocalTensor<T> vIn = inQueV.template DeQue<T>();
    LocalTensor<T> vhatIn = inQueVhat.template DeQue<T>();
    LocalTensor<T> gradIn = inQueGrad.template DeQue<T>();

    LocalTensor<T> varOutLocal = outQueVar.template AllocTensor<T>();
    LocalTensor<T> mOutLocal = outQueM.template AllocTensor<T>();
    LocalTensor<T> vOutLocal = outQueV.template AllocTensor<T>();
    LocalTensor<T> vhatOutLocal = outQueVhat.template AllocTensor<T>();

    int32_t len = static_cast<int32_t>(currentNum);

    LocalTensor<float> tmpA = tmpABuf.Get<float>();
    LocalTensor<float> tmpB = tmpBBuf.Get<float>();

    // FP32 only — schema is DT_FLOAT
    LocalTensor<float> varF = varIn.template ReinterpretCast<float>();
    LocalTensor<float> mF = mIn.template ReinterpretCast<float>();
    LocalTensor<float> vF = vIn.template ReinterpretCast<float>();
    LocalTensor<float> vhatF = vhatIn.template ReinterpretCast<float>();
    LocalTensor<float> gradF = gradIn.template ReinterpretCast<float>();
    LocalTensor<float> varOutF = varOutLocal.template ReinterpretCast<float>();
    LocalTensor<float> mOutF = mOutLocal.template ReinterpretCast<float>();
    LocalTensor<float> vOutF = vOutLocal.template ReinterpretCast<float>();
    LocalTensor<float> vhatOutF = vhatOutLocal.template ReinterpretCast<float>();

    // Step 1: m_new = beta1 * m + (1 - beta1) * grad
    Muls(tmpA, mF, beta1_, len);
    Muls(tmpB, gradF, oneMinusBeta1_, len);
    Add(mOutF, tmpA, tmpB, len);

    // Step 2: v_new = beta2 * v + (1 - beta2) * grad^2
    Muls(tmpA, vF, beta2_, len);
    Mul(tmpB, gradF, gradF, len);
    Muls(tmpB, tmpB, oneMinusBeta2_, len);
    Add(vOutF, tmpA, tmpB, len);

    // Step 3: vhat_new = max(vhat, v_new)
    Max(vhatOutF, vhatF, vOutF, len);

    // Step 4: var_new = var - lr * m_new / (sqrt(vhat_new) + epsilon)
    Sqrt(tmpA, vhatOutF, len);
    Adds(tmpA, tmpA, epsilon_, len);
    Div(tmpB, mOutF, tmpA, len);
    Muls(tmpB, tmpB, lr_, len);
    Sub(varOutF, varF, tmpB, len);

    outQueVar.template EnQue<T>(varOutLocal);
    outQueM.template EnQue<T>(mOutLocal);
    outQueV.template EnQue<T>(vOutLocal);
    outQueVhat.template EnQue<T>(vhatOutLocal);

    inQueVar.FreeTensor(varIn);
    inQueM.FreeTensor(mIn);
    inQueV.FreeTensor(vIn);
    inQueVhat.FreeTensor(vhatIn);
    inQueGrad.FreeTensor(gradIn);
}

template <typename T, int K_ALIGN>
__aicore__ inline void ApplyAdamWithAmsgradV2<T, K_ALIGN>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> varOutLocal = outQueVar.template DeQue<T>();
    LocalTensor<T> mOutLocal = outQueM.template DeQue<T>();
    LocalTensor<T> vOutLocal = outQueV.template DeQue<T>();
    LocalTensor<T> vhatOutLocal = outQueVhat.template DeQue<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    int64_t gmOffset = progress * ubLength_;
    DataCopyPad(varOutGm[gmOffset], varOutLocal, copyParams);
    DataCopyPad(mOutGm[gmOffset], mOutLocal, copyParams);
    DataCopyPad(vOutGm[gmOffset], vOutLocal, copyParams);
    DataCopyPad(vhatOutGm[gmOffset], vhatOutLocal, copyParams);

    outQueVar.FreeTensor(varOutLocal);
    outQueM.FreeTensor(mOutLocal);
    outQueV.FreeTensor(vOutLocal);
    outQueVhat.FreeTensor(vhatOutLocal);
}

template <typename T, int K_ALIGN>
__aicore__ inline void ApplyAdamWithAmsgradV2<T, K_ALIGN>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = (i == loopCount - 1) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsApplyAdamWithAmsgradV2

#endif // APPLY_ADAM_WITH_AMSGRAD_V2_H
