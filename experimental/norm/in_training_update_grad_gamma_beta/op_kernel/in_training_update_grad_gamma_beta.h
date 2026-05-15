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
 * technically reviewed for functional accuracy and security.
 */

#ifndef __IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H__
#define __IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "in_training_update_grad_gamma_beta_tiling_data.h"
#include "in_training_update_grad_gamma_beta_tiling_key.h"

namespace NsINTrainingUpdateGradGammaBeta {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_BYTES = 32U;
constexpr uint32_t ELEMS_PER_BLOCK = BLOCK_BYTES / sizeof(float);

template <typename T>
class KernelINTrainingUpdateGradGammaBeta {
public:
    __aicore__ inline KernelINTrainingUpdateGradGammaBeta() = default;
    __aicore__ inline void Init(GM_ADDR resGamma, GM_ADDR resBeta, GM_ADDR pdGamma, GM_ADDR pdBeta,
        const INTrainingUpdateGradGammaBetaTilingData* tilingData, TPipe* pipePtr);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t nOffset, uint32_t curN);
    __aicore__ inline void Compute(uint32_t curN, LocalTensor<T>& accGamma, LocalTensor<T>& accBeta);
    __aicore__ inline void CopyOut(LocalTensor<T>& accGamma, LocalTensor<T>& accBeta);

private:
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> inGammaQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inBetaQue_;
    TQue<QuePosition::VECOUT, 1> outGammaQue_;
    TQue<QuePosition::VECOUT, 1> outBetaQue_;
    TBuf<TPosition::VECCALC> accGammaBuf_;
    TBuf<TPosition::VECCALC> accBetaBuf_;
    GlobalTensor<T> gammaInGm_;
    GlobalTensor<T> betaInGm_;
    GlobalTensor<T> gammaOutGm_;
    GlobalTensor<T> betaOutGm_;

    uint32_t n_ = 0;
    uint32_t c_ = 0;
    uint32_t blockNum_ = 0;
    uint32_t cPerCore_ = 0;
    uint32_t cTailCore_ = 0;
    uint32_t nTile_ = 0;
    uint32_t nTileNum_ = 0;
    uint32_t nTailLen_ = 0;
    uint32_t cStart_ = 0;
    uint32_t cActual_ = 0;
    uint32_t cAligned_ = 0;
};

template <typename T>
__aicore__ inline void KernelINTrainingUpdateGradGammaBeta<T>::Init(GM_ADDR resGamma, GM_ADDR resBeta,
    GM_ADDR pdGamma, GM_ADDR pdBeta, const INTrainingUpdateGradGammaBetaTilingData* tilingData, TPipe* pipePtr)
{
    pipe_ = pipePtr;
    n_ = tilingData->n;
    c_ = tilingData->c;
    blockNum_ = tilingData->blockNum;
    cPerCore_ = tilingData->cPerCore;
    cTailCore_ = tilingData->cTailCore;
    nTile_ = tilingData->nTile;
    nTileNum_ = tilingData->nTileNum;
    nTailLen_ = tilingData->nTailLen;

    const uint32_t blockId = GetBlockIdx();
    cStart_ = blockId * cPerCore_;
    cActual_ = (blockId == blockNum_ - 1U) ? cTailCore_ : cPerCore_;
    cAligned_ = (cActual_ + ELEMS_PER_BLOCK - 1U) / ELEMS_PER_BLOCK * ELEMS_PER_BLOCK;

    gammaInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(resGamma) + cStart_, n_ * c_ - cStart_);
    betaInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(resBeta) + cStart_, n_ * c_ - cStart_);
    gammaOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pdGamma) + cStart_, cActual_);
    betaOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pdBeta) + cStart_, cActual_);

    pipe_->InitBuffer(inGammaQue_, BUFFER_NUM, nTile_ * cAligned_ * sizeof(T));
    pipe_->InitBuffer(inBetaQue_, BUFFER_NUM, nTile_ * cAligned_ * sizeof(T));
    pipe_->InitBuffer(outGammaQue_, 1, cAligned_ * sizeof(T));
    pipe_->InitBuffer(outBetaQue_, 1, cAligned_ * sizeof(T));
    pipe_->InitBuffer(accGammaBuf_, cAligned_ * sizeof(T));
    pipe_->InitBuffer(accBetaBuf_, cAligned_ * sizeof(T));
}

template <typename T>
__aicore__ inline void KernelINTrainingUpdateGradGammaBeta<T>::Process()
{
    if (cActual_ == 0U) {
        return;
    }

    LocalTensor<T> accGamma = accGammaBuf_.Get<T>();
    LocalTensor<T> accBeta = accBetaBuf_.Get<T>();

    Duplicate<T>(accGamma, static_cast<T>(0.0f), cAligned_);
    Duplicate<T>(accBeta, static_cast<T>(0.0f), cAligned_);
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0; i < nTileNum_; ++i) {
        const uint32_t curN = (i == nTileNum_ - 1U) ? nTailLen_ : nTile_;
        CopyIn(i * nTile_, curN);
        Compute(curN, accGamma, accBeta);
    }

    CopyOut(accGamma, accBeta);
}

template <typename T>
__aicore__ inline void KernelINTrainingUpdateGradGammaBeta<T>::CopyIn(uint32_t nOffset, uint32_t curN)
{
    LocalTensor<T> gammaLocal = inGammaQue_.AllocTensor<T>();
    LocalTensor<T> betaLocal = inBetaQue_.AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(cActual_ * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(cAligned_ - cActual_), 0};

    for (uint32_t n = 0; n < curN; ++n) {
        const uint32_t gmOffset = (nOffset + n) * c_;
        const uint32_t localOffset = n * cAligned_;
        DataCopyPad(gammaLocal[localOffset], gammaInGm_[gmOffset], copyParams, padParams);
        DataCopyPad(betaLocal[localOffset], betaInGm_[gmOffset], copyParams, padParams);
    }

    inGammaQue_.EnQue(gammaLocal);
    inBetaQue_.EnQue(betaLocal);
}

template <typename T>
__aicore__ inline void KernelINTrainingUpdateGradGammaBeta<T>::Compute(uint32_t curN, LocalTensor<T>& accGamma,
    LocalTensor<T>& accBeta)
{
    LocalTensor<T> gammaLocal = inGammaQue_.DeQue<T>();
    LocalTensor<T> betaLocal = inBetaQue_.DeQue<T>();

    for (uint32_t n = 0; n < curN; ++n) {
        Add(accGamma, accGamma, gammaLocal[n * cAligned_], cAligned_);
        Add(accBeta, accBeta, betaLocal[n * cAligned_], cAligned_);
    }
    PipeBarrier<PIPE_V>();

    inGammaQue_.FreeTensor(gammaLocal);
    inBetaQue_.FreeTensor(betaLocal);
}

template <typename T>
__aicore__ inline void KernelINTrainingUpdateGradGammaBeta<T>::CopyOut(LocalTensor<T>& accGamma,
    LocalTensor<T>& accBeta)
{
    LocalTensor<T> gammaOut = outGammaQue_.AllocTensor<T>();
    LocalTensor<T> betaOut = outBetaQue_.AllocTensor<T>();

    DataCopy(gammaOut, accGamma, cAligned_);
    DataCopy(betaOut, accBeta, cAligned_);
    outGammaQue_.EnQue(gammaOut);
    outBetaQue_.EnQue(betaOut);

    LocalTensor<T> gammaOutDeq = outGammaQue_.DeQue<T>();
    LocalTensor<T> betaOutDeq = outBetaQue_.DeQue<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(cActual_ * sizeof(T)), 0, 0, 0};

    DataCopyPad(gammaOutGm_[0], gammaOutDeq, copyParams);
    DataCopyPad(betaOutGm_[0], betaOutDeq, copyParams);

    outGammaQue_.FreeTensor(gammaOutDeq);
    outBetaQue_.FreeTensor(betaOutDeq);
}
}  // namespace NsINTrainingUpdateGradGammaBeta
#endif
