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
 * \file in_training_update_grad_gamma_beta.h
 * \brief Ascend950 kernel for the two axis-zero reductions.
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H_
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H_

#include "kernel_operator.h"
#include "in_training_update_grad_gamma_beta_common.h"
#include "in_training_update_grad_gamma_beta_tiling_data.h"

namespace INTrainingUpdateGradGammaBeta {
using namespace AscendC;

class KernelINTrainingUpdateGradGammaBeta {
public:
    __aicore__ inline KernelINTrainingUpdateGradGammaBeta() = default;

    __aicore__ inline void Init(GM_ADDR resGamma, GM_ADDR resBeta, GM_ADDR pdGamma, GM_ADDR pdBeta,
                                const INTrainingUpdateGradGammaBetaTilingData* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        reduceCount_ = tilingData->reduceCount;
        outputElements_ = tilingData->outputElements;
        baseBlocksPerCore_ = tilingData->baseBlocksPerCore;
        tileElements_ = tilingData->tileElements;
        reduceRowsPerTile_ = tilingData->reduceRowsPerTile;
        extraBlockCoreCount_ = tilingData->extraBlockCoreCount;
        blockElements_ = tilingData->blockElements;
        usedCoreNum_ = tilingData->usedCoreNum;

        blockIndex_ = static_cast<uint32_t>(GetBlockIdx());
        const uint64_t precedingExtraBlocks = blockIndex_ < extraBlockCoreCount_ ? blockIndex_ : extraBlockCoreCount_;
        const uint64_t startBlock = static_cast<uint64_t>(blockIndex_) * baseBlocksPerCore_ + precedingExtraBlocks;
        const uint64_t ownedBlocks = baseBlocksPerCore_ + static_cast<uint64_t>(blockIndex_ < extraBlockCoreCount_);
        coreOffset_ = startBlock * blockElements_;
        coreElements_ = 0;
        if (blockIndex_ < usedCoreNum_ && coreOffset_ < outputElements_) {
            const uint64_t remaining = outputElements_ - coreOffset_;
            const uint64_t ownedElements = ownedBlocks * blockElements_;
            coreElements_ = remaining < ownedElements ? remaining : ownedElements;
        }

        const uint64_t inputElements = reduceCount_ * outputElements_;
        resGammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(resGamma), inputElements);
        resBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(resBeta), inputElements);
        pdGammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pdGamma), outputElements_);
        pdBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pdBeta), outputElements_);

        const uint32_t accumulatorElements = (tileElements_ + VL_FP32 - 1U) / VL_FP32 * VL_FP32;
        const uint32_t accumulatorBytes = accumulatorElements * static_cast<uint32_t>(sizeof(float));
        const uint32_t tileBytes = tileElements_ * static_cast<uint32_t>(sizeof(float));
        // LoadAlign always fetches a complete VReg. The queue keeps one physical tail-vector allowance so the
        // final row can be loaded safely without inflating every row's 32-byte-aligned DMA pitch.
        const uint32_t inputTailSlackBytes = (VL_FP32 - blockElements_) * static_cast<uint32_t>(sizeof(float));
        const uint32_t inputTileBytes = reduceRowsPerTile_ * tileBytes + inputTailSlackBytes;
        pipe_->InitBuffer(inputQueue_, 1, inputTileBytes);
        pipe_->InitBuffer(gammaAccumulatorBuffer_, accumulatorBytes);
        pipe_->InitBuffer(betaAccumulatorBuffer_, accumulatorBytes);
        pipe_->InitBuffer(gammaCompensationBuffer_, accumulatorBytes);
        pipe_->InitBuffer(betaCompensationBuffer_, accumulatorBytes);
    }

    __aicore__ inline void Process()
    {
        if (coreElements_ == 0) {
            return;
        }
        const event_t vectorToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        const event_t mte3ToVector = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        for (uint64_t progress = 0; progress < coreElements_; progress += tileElements_) {
            const uint64_t remaining = coreElements_ - progress;
            const uint32_t currentElements = static_cast<uint32_t>(remaining < tileElements_ ? remaining :
                                                                                               tileElements_);
            ReduceTile(coreOffset_ + progress, currentElements, vectorToMte3, mte3ToVector);
        }
    }

private:
    __aicore__ inline void ReduceTile(uint64_t outputOffset, uint32_t currentElements, event_t vectorToMte3,
                                      event_t mte3ToVector)
    {
        LocalTensor<float> gammaAccumulator = gammaAccumulatorBuffer_.Get<float>();
        LocalTensor<float> betaAccumulator = betaAccumulatorBuffer_.Get<float>();
        LocalTensor<float> gammaCompensation = gammaCompensationBuffer_.Get<float>();
        LocalTensor<float> betaCompensation = betaCompensationBuffer_.Get<float>();

        asc_vf_call<&ZeroFloatBuffers>(reinterpret_cast<__ubuf__ float*>(gammaAccumulator.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(betaAccumulator.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(gammaCompensation.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(betaCompensation.GetPhyAddr()),
                                       currentElements);

        // [compat] A batched 2-D DMA changes only transport granularity; VF still visits rows in strict axis-0 order.
        for (uint64_t reduceStart = 0; reduceStart < reduceCount_; reduceStart += reduceRowsPerTile_) {
            const uint64_t remainingRows = reduceCount_ - reduceStart;
            const uint16_t currentRows = static_cast<uint16_t>(remainingRows < reduceRowsPerTile_ ? remainingRows :
                                                                                                    reduceRowsPerTile_);
            const uint64_t inputOffset = reduceStart * outputElements_ + outputOffset;
            LoadAndAccumulateRows(resGammaGm_, inputOffset, currentElements, currentRows, gammaAccumulator,
                                  gammaCompensation);
            LoadAndAccumulateRows(resBetaGm_, inputOffset, currentElements, currentRows, betaAccumulator,
                                  betaCompensation);
        }

        asc_vf_call<&FinalizeFloatBuffers>(reinterpret_cast<__ubuf__ float*>(gammaAccumulator.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ float*>(betaAccumulator.GetPhyAddr()),
                                           reinterpret_cast<const __ubuf__ float*>(gammaCompensation.GetPhyAddr()),
                                           reinterpret_cast<const __ubuf__ float*>(betaCompensation.GetPhyAddr()),
                                           currentElements);

        SetFlag<HardEvent::V_MTE3>(vectorToMte3);
        WaitFlag<HardEvent::V_MTE3>(vectorToMte3);
        const DataCopyExtParams copyParams{1, currentElements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(pdGammaGm_[outputOffset], gammaAccumulator, copyParams);
        DataCopyPad(pdBetaGm_[outputOffset], betaAccumulator, copyParams);
        SetFlag<HardEvent::MTE3_V>(mte3ToVector);
        WaitFlag<HardEvent::MTE3_V>(mte3ToVector);
    }

    __aicore__ inline void LoadAndAccumulateRows(const GlobalTensor<float>& inputGm, uint64_t inputOffset,
                                                 uint32_t currentElements, uint16_t currentRows,
                                                 const LocalTensor<float>& accumulator,
                                                 const LocalTensor<float>& compensation)
    {
        LocalTensor<float> input = inputQueue_.AllocTensor<float>();
        const uint32_t rowPitchElements = (currentElements + blockElements_ - 1U) / blockElements_ * blockElements_;
        // A single-block copy does not consume srcStride. Keep it zero in that case so shapes whose GM row pitch
        // exceeds the encoded stride range remain valid after Host tiling deliberately falls back to one row.
        const int64_t sourceStrideBytes = currentRows > 1U ? static_cast<int64_t>((outputElements_ - currentElements) *
                                                                                  sizeof(float)) :
                                                             0;
        const DataCopyExtParams copyParams{currentRows, currentElements * static_cast<uint32_t>(sizeof(float)),
                                           sourceStrideBytes, 0, 0};
        const uint8_t rightPadding = static_cast<uint8_t>(rowPitchElements - currentElements);
        const DataCopyPadExtParams<float> padParams{true, 0, rightPadding, 0.0f};
        DataCopyPad(input, inputGm[inputOffset], copyParams, padParams);
        inputQueue_.EnQue(input);
        input = inputQueue_.DeQue<float>();
        asc_vf_call<&AccumulateFloatRows>(reinterpret_cast<const __ubuf__ float*>(input.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ float*>(compensation.GetPhyAddr()), currentElements,
                                          rowPitchElements, currentRows);
        inputQueue_.FreeTensor(input);
    }

private:
    TPipe* pipe_{nullptr};
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TBuf<TPosition::VECCALC> gammaAccumulatorBuffer_;
    TBuf<TPosition::VECCALC> betaAccumulatorBuffer_;
    TBuf<TPosition::VECCALC> gammaCompensationBuffer_;
    TBuf<TPosition::VECCALC> betaCompensationBuffer_;

    GlobalTensor<float> resGammaGm_;
    GlobalTensor<float> resBetaGm_;
    GlobalTensor<float> pdGammaGm_;
    GlobalTensor<float> pdBetaGm_;

    uint64_t reduceCount_{0};
    uint64_t outputElements_{0};
    uint64_t baseBlocksPerCore_{0};
    uint64_t coreOffset_{0};
    uint64_t coreElements_{0};
    uint32_t tileElements_{0};
    uint32_t reduceRowsPerTile_{0};
    uint32_t extraBlockCoreCount_{0};
    uint32_t blockElements_{0};
    uint32_t usedCoreNum_{0};
    uint32_t blockIndex_{0};
};
} // namespace INTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H_
