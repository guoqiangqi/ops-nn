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
 * \file apply_add_sign.h
 * \brief ApplyAddSign kernel class definition (arch35)
 *
 * Mathematical formula:
 *   m_new = beta * m + (1 - beta) * grad
 *   update = (alpha + sign_decay * sign(grad) * sign(m_new)) * grad
 *   var = var - lr * update
 *
 * Template parameters:
 *   - T: Data type (float / half)
 *   - BUFFER_MODE: Buffer mode (0=single buffer, 1=double buffer)
 *
 * var and m are inplace operations -- output writes back to same GM address.
 * Scalar parameters (lr, sign_decay, alpha, beta) are read from TilingData
 * (populated by the Tiling function on host side).
 */
#ifndef APPLY_ADD_SIGN_H
#define APPLY_ADD_SIGN_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_add_sign_tiling_data.h"
#include "apply_add_sign_tiling_key.h"

namespace NsApplyAddSign {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class ApplyAddSign {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline ApplyAddSign() {};

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m,
                                GM_ADDR lr, GM_ADDR signDecay, GM_ADDR alpha, GM_ADDR beta,
                                GM_ADDR grad,
                                const ApplyAddSignTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;

    // Input queues (var, m, grad)
    TQue<QuePosition::VECIN, BUFFER_NUM> varInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> mInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradInQueue;

    // Output queues (var_out, m_out) -- written back to same GM address (inplace)
    TQue<QuePosition::VECOUT, BUFFER_NUM> varOutQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> mOutQueue;

    // Temporary computation buffers (not pipelined, single buffer)
    TBuf<QuePosition::VECCALC> tmp1Buf;
    TBuf<QuePosition::VECCALC> tmp2Buf;
    TBuf<QuePosition::VECCALC> signGBuf;
    TBuf<QuePosition::VECCALC> signTmpBuf;

    // GM tensors
    GlobalTensor<T> varGM;
    GlobalTensor<T> mGM;
    GlobalTensor<T> gradGM;

    // Tiling parameters
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;

    // Scalar parameters
    T lrVal_;
    T signDecayVal_;
    T alphaVal_;
    T betaVal_;
    T oneMinusBetaVal_;

    // Sign tmpBuffer size
    uint32_t signTmpBufSize_ = 0;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void ApplyAddSign<T, BUFFER_MODE>::Init(
    GM_ADDR var, GM_ADDR m,
    GM_ADDR lr, GM_ADDR signDecay, GM_ADDR alpha, GM_ADDR beta,
    GM_ADDR grad,
    const ApplyAddSignTilingData* tilingData)
{
    // Calculate this core's data range
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    signTmpBufSize_ = tilingData->signTmpBufSize;

    // Set GM addresses with per-core offset
    int64_t offset = tilingData->blockFactor * AscendC::GetBlockIdx();
    varGM.SetGlobalBuffer((__gm__ T*)var + offset, blockLength_);
    mGM.SetGlobalBuffer((__gm__ T*)m + offset, blockLength_);
    gradGM.SetGlobalBuffer((__gm__ T*)grad + offset, blockLength_);

    // Read scalar parameters from TilingData (populated by the Tiling function on host).
    // The Tiling function reads from input tensors via TilingInputsDataDependency,
    // and InputsDataDependency ensures the cache is invalidated when scalar values change.
    lrVal_ = static_cast<T>(tilingData->lrValue);
    signDecayVal_ = static_cast<T>(tilingData->signDecayValue);
    alphaVal_ = static_cast<T>(tilingData->alphaValue);
    betaVal_ = static_cast<T>(tilingData->betaValue);
    // Compute (1 - beta) in float to avoid half-precision arithmetic in aicore
    oneMinusBetaVal_ = static_cast<T>(1.0f - tilingData->betaValue);

    // Initialize queues (pipelined buffers)
    pipe.InitBuffer(varInQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(mInQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(gradInQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(varOutQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(mOutQueue, BUFFER_NUM, ubLength_ * sizeof(T));

    // Initialize temporary buffers (non-pipelined)
    pipe.InitBuffer(tmp1Buf, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmp2Buf, ubLength_ * sizeof(T));
    pipe.InitBuffer(signGBuf, ubLength_ * sizeof(T));
    pipe.InitBuffer(signTmpBuf, signTmpBufSize_);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void ApplyAddSign<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> varLocal = varInQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> mLocal = mInQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> gradLocal = gradInQueue.template AllocTensor<T>();

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::DataCopyPad(varLocal, varGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(mLocal, mGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(gradLocal, gradGM[progress * ubLength_], copyParams, {false, 0, 0, 0});

    varInQueue.EnQue(varLocal);
    mInQueue.EnQue(mLocal);
    gradInQueue.EnQue(gradLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void ApplyAddSign<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    // DeQue input tensors (wait for CopyIn to complete)
    AscendC::LocalTensor<T> varLocal = varInQueue.template DeQue<T>();
    AscendC::LocalTensor<T> mLocal = mInQueue.template DeQue<T>();
    AscendC::LocalTensor<T> gradLocal = gradInQueue.template DeQue<T>();

    // Alloc output tensors
    AscendC::LocalTensor<T> varOut = varOutQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> mOut = mOutQueue.template AllocTensor<T>();

    // Get temporary buffers
    AscendC::LocalTensor<T> tmp1 = tmp1Buf.Get<T>();
    AscendC::LocalTensor<T> tmp2 = tmp2Buf.Get<T>();
    AscendC::LocalTensor<T> signG = signGBuf.Get<T>();
    // signM reuses tmp2 (tmp2 is no longer needed after step 1)
    AscendC::LocalTensor<uint8_t> signTmp = signTmpBuf.Get<uint8_t>();

    // Step 1: m_new = beta * m + (1 - beta) * grad
    AscendC::Muls(tmp1, mLocal, betaVal_, currentNum);            // tmp1 = beta * m
    AscendC::Muls(tmp2, gradLocal, oneMinusBetaVal_, currentNum); // tmp2 = (1 - beta) * grad
    AscendC::Add(mOut, tmp1, tmp2, currentNum);                   // mOut = m_new

    // Step 2: sign_g = Sign(grad)
    AscendC::Sign(signG, gradLocal, signTmp, currentNum);

    // Step 3: sign_m = Sign(m_new) -- reuse tmp2 as signM
    AscendC::LocalTensor<T> signM = tmp2;  // safe: tmp2 no longer needed
    AscendC::Sign(signM, mOut, signTmp, currentNum);

    // Step 4: update = (alpha + sign_decay * sign_g * sign_m) * grad
    AscendC::Mul(tmp1, signG, signM, currentNum);                 // tmp1 = sign_g * sign_m
    AscendC::Muls(tmp1, tmp1, signDecayVal_, currentNum);         // tmp1 = sign_decay * sign_g * sign_m
    AscendC::Adds(tmp1, tmp1, alphaVal_, currentNum);             // tmp1 = alpha + sign_decay * sign_g * sign_m
    AscendC::Mul(tmp1, tmp1, gradLocal, currentNum);              // tmp1 = update

    // Step 5: var = var - lr * update
    AscendC::Muls(tmp1, tmp1, lrVal_, currentNum);                // tmp1 = lr * update
    AscendC::Sub(varOut, varLocal, tmp1, currentNum);             // varOut = var - lr * update

    // EnQue outputs
    varOutQueue.template EnQue<T>(varOut);
    mOutQueue.template EnQue<T>(mOut);

    // Free input tensors
    varInQueue.FreeTensor(varLocal);
    mInQueue.FreeTensor(mLocal);
    gradInQueue.FreeTensor(gradLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void ApplyAddSign<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> varOut = varOutQueue.template DeQue<T>();
    AscendC::LocalTensor<T> mOut = mOutQueue.template DeQue<T>();

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    // Inplace write-back to same GM addresses
    AscendC::DataCopyPad(varGM[progress * ubLength_], varOut, copyParams);
    AscendC::DataCopyPad(mGM[progress * ubLength_], mOut, copyParams);

    varOutQueue.FreeTensor(varOut);
    mOutQueue.FreeTensor(mOut);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void ApplyAddSign<T, BUFFER_MODE>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsApplyAddSign

#endif // APPLY_ADD_SIGN_H
