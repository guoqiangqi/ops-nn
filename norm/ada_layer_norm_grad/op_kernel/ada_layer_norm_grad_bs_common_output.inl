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
 * \file ada_layer_norm_grad_bs_common_output.inl
 * \brief
 */

#ifndef ADA_LAYER_NORM_GRAD_MERGE_BS_COMMON_OUTPUT_INL
#define ADA_LAYER_NORM_GRAD_MERGE_BS_COMMON_OUTPUT_INL

namespace AdaLayerNormGrad {

template <typename T, typename U, bool isDeterministic>
__aicore__ inline void AdaLayerNormGradMergeBSCommon<T, U, isDeterministic>::CopyOutPhase0(
    const int64_t outerIdx, const int64_t curRowsNum, const AdaLayerNormGradTilingDataMergeBSCommon* tilingData)
{
    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);

    buffer6_ = queue6_.DeQue<float>();
    DataCopyParams intriParams;
    if (likely(tilingData->colAlignV == tilingData->col)) {
        intriParams.blockCount = 1;
        intriParams.blockLen = curRowsNum * tilingData->col * sizeof(T);
    } else {
        intriParams.blockCount = curRowsNum;
        intriParams.blockLen = tilingData->col * sizeof(T);
    }
    intriParams.srcStride = 0;
    intriParams.dstStride = 0;

    DataCopyPad(
        pdXOutTensorGM_[tilingData->ubFormer * tilingData->col * outerIdx], buffer6_.ReinterpretCast<T>(), intriParams);
    queue6_.FreeTensor(buffer6_);
}

template <typename T, typename U, bool isDeterministic>
__aicore__ inline void AdaLayerNormGradMergeBSCommon<T, U, isDeterministic>::CopyOutPhase1(
    const int64_t startRow, const AdaLayerNormGradTilingDataMergeBSCommon* tilingData)
{
    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);

    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = ScaleReRowNum_ * tilingData->colAlignV * sizeof(float);
    intriParams.srcStride = 0;
    intriParams.dstStride = 0;
    SetAtomicAdd<float>();

    int64_t cpOutOffset = startRow / tilingData->seq * tilingData->colAlignV;

    queue7_.EnQue(buffer7_);
    buffer7_ = queue7_.DeQue<float>();
    DataCopyPad(dScaleWorkspaceGM[cpOutOffset], buffer7_, intriParams);
    queue7_.FreeTensor(buffer7_);

    queue8_.EnQue(buffer8_);
    buffer8_ = queue8_.DeQue<float>();
    DataCopyPad(dShiftWorkspaceGM[cpOutOffset], buffer8_, intriParams);
    queue8_.FreeTensor(buffer8_);

    SetAtomicNone();
}

template <typename T, typename U, bool isDeterministic>
__aicore__ inline void AdaLayerNormGradMergeBSCommon<T, U, isDeterministic>::CopyOutPhase1Deterministic(
    const AdaLayerNormGradTilingDataMergeBSCommon* tilingData)
{
    pipe.Reset();
    SyncAll();
    AdaLayerNormGradDeterminsticCompute<T> op;
    int64_t curWorkspaceRowsNum = 2 * tilingData->batch + 2;
    for (int64_t i = 0; i < tilingData->batch; ++i) {
        int64_t offset = 2 * i * tilingData->colAlignV;
        GlobalTensor<float> tmpWorkspace = workspaceGMOri[offset];
        GlobalTensor<T> tmpTensor1_ = 2 * i / tilingData->batch == 0 ? pdScaleOutTensorGM[2 * i * tilingData->col] :
                                                           pdShiftOutTensorGM[(2 * i - tilingData->batch) * tilingData->col];
        GlobalTensor<T> tmpTensor2_ = (2 * i + 1) / tilingData->batch == 0 ?
                                          pdScaleOutTensorGM[(2 * i + 1) * tilingData->col] :
                                          pdShiftOutTensorGM[(2 * i + 1 - tilingData->batch) * tilingData->col];

        op.initBuffer(pipe, tmpTensor1_, tmpTensor2_, tmpWorkspace, curWorkspaceRowsNum);
        op.FinalProcessDeterministic(tilingData->colAlignV, tilingData->blockNum, tilingData->col);
    }
}

template <typename T, typename U, bool isDeterministic>
__aicore__ inline void AdaLayerNormGradMergeBSCommon<T, U, isDeterministic>::CopyOutPhase2(
    const AdaLayerNormGradTilingDataMergeBSCommon* tilingData)
{
    if constexpr (!IsSameType<U, float>::value) {
        PipeBarrier<PIPE_V>();
        CastToB16(buffer9_, buffer11_, 1, tilingData);
        PipeBarrier<PIPE_V>();
        CastToB16(buffer10_, buffer11_, 1, tilingData);
    }

    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);

    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = tilingData->col * sizeof(U);
    intriParams.srcStride = 0;
    intriParams.dstStride = 0;
    SetAtomicAdd<float>();

    queue9_.EnQue(buffer9_);
    buffer9_ = queue9_.DeQue<float>();
    DataCopyPad(pdGammaOutTensorGM, buffer9_.ReinterpretCast<U>(), intriParams);
    queue9_.FreeTensor(buffer9_);

    queue10_.EnQue(buffer10_);
    buffer10_ = queue10_.DeQue<float>();
    DataCopyPad(pdBetaOutTensorGM, buffer10_.ReinterpretCast<U>(), intriParams);
    queue10_.FreeTensor(buffer10_);

    SetAtomicNone();
}

template <typename T, typename U, bool isDeterministic>
__aicore__ inline void AdaLayerNormGradMergeBSCommon<T, U, isDeterministic>::CopyOutPhase2Deterministic(
    const AdaLayerNormGradTilingDataMergeBSCommon* tilingData)
{
    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);

    if (GetBlockIdx() < tilingData->blockNum) {
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = tilingData->colAlignV * sizeof(float);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        queue9_.EnQue(buffer9_);
        buffer9_ = queue9_.DeQue<float>();
        DataCopyPad(workspaceGM, buffer9_, intriParams);
        queue9_.FreeTensor(buffer9_);

        queue10_.EnQue(buffer10_);
        buffer10_ = queue10_.DeQue<float>();
        DataCopyPad(workspaceGM[tilingData->colAlignV], buffer10_, intriParams);
        queue10_.FreeTensor(buffer10_);
    }

    PipeBarrier<PIPE_ALL>();
    pipe.Reset();
    SyncAll();

    AdaLayerNormGradDeterminsticCompute<U> op;
    int64_t curWorkspaceRowsNum = 2 * tilingData->blockFormer / tilingData->seq + COMMON_CONSTANT_TWO;
    op.initBuffer(pipe, pdGammaOutTensorGM, pdBetaOutTensorGM, workspaceGMOri, curWorkspaceRowsNum);
    op.FinalProcessDeterministic(tilingData->colAlignV, tilingData->blockNum, tilingData->col);
}

} // namespace AdaLayerNormGrad

#endif