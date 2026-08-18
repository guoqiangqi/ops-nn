/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_transpose_regbase_impl.h
 * \brief Transpose RegBase backward kernel for LayerNormGrad (arch35/ascend950)
 *        Optimized: gamma loaded once, double-buffer, intermediate result reuse, tail unrolled
 *        TilingDataT is a template parameter so the same dx kernel can be assembled
 *        with either BigM gammabeta (TilingKey=800) or Recompute gammabeta (TilingKey=900).
 *        Uses var+epsilon to compute rstd internally (LayerNormGrad interface).
 */

#ifndef LAYER_NORM_GRAD_TRANSPOSE_REGBASE_IMPL_
#define LAYER_NORM_GRAD_TRANSPOSE_REGBASE_IMPL_
#include "layer_norm_grad_api.h"
#include "layer_norm_grad_base.h"

namespace LayerNormGrad {
using namespace AscendC;

template <typename T, typename U, typename TilingDataT>
class LayerNormGradTransposeRegBaseBackward : public LayerNormGradBase {
public:
    __aicore__ inline LayerNormGradTransposeRegBaseBackward() : LayerNormGradBase(){};
    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR var, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX,
                                GM_ADDR workspace, const TilingDataT* tilingData,
                                TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadGamma();
    __aicore__ inline void Prologue(const int64_t mi, const int64_t mfactor);
    __aicore__ inline void Compute(const int64_t mfactor);
    __aicore__ inline void Epilogue(const int64_t mi, const int64_t mfactor);
    __aicore__ inline void FusedDygXnormXmainTranspose(const LocalTensor<float>& dygTensor,
                                                        const LocalTensor<float>& xNormTensor,
                                                        const LocalTensor<float>& xMainTensor,
                                                        const LocalTensor<T>& dyTensor,
                                                        const LocalTensor<T>& xTensor,
                                                        const LocalTensor<float>& gammaTensor,
                                                        const LocalTensor<float>& meanTensor,
                                                        const LocalTensor<float>& varTensor,
                                                        const int64_t rowSize, const int64_t colSize,
                                                        const int64_t strideDtypeT,
                                                        const int64_t stride, const float epsilon);
    __aicore__ inline void DoPostTranspose(LocalTensor<T>& dstTensor, LocalTensor<T>& srcTensor,
                                           const int64_t mfactor);

private:
    const TilingDataT* __restrict td_;

    constexpr static int64_t TRANSPOSE_C0_SIZE = 16;
    constexpr static int64_t B32_ALIGN = 8;
    constexpr static int64_t B16_ALIGN = 16;
    constexpr static int64_t ONE_BUFFER = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;

    int64_t N = 0;
    int64_t NAlign = 0;
    int64_t MfactorBlockAligned = 0;
    int64_t currentMLoop = 0;
    int64_t currentMTail = 0;

    GlobalTensor<T> dyInTensorGM;
    GlobalTensor<T> xInTensorGM;
    GlobalTensor<float> varInTensorGM;
    GlobalTensor<float> meanInTensorGM;
    GlobalTensor<U> gammaInTensorGM;
    GlobalTensor<T> pdXOutTensorGM;

    LocalTensor<float> gammaMain_;
    LocalTensor<float> xNorm_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueDy;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueX;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueMean;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueVar;
    TQue<QuePosition::VECIN, ONE_BUFFER> inQueueGamma;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueDx;
    TBuf<> sumBuffer;
    TBuf<> xNormBuffer;
};

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR var, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX, GM_ADDR workspace,
    const TilingDataT* tilingData, TPipe* pipeIn)
{
    td_ = tilingData;
    N = td_->col;
    NAlign = td_->transposeNfactorBlockAligned;
    MfactorBlockAligned = td_->transposeMfactorBlockAligned;

    int64_t blockFormer = td_->transposeBlockFormer;
    int64_t blockTail = td_->transposeBlockTail;
    int64_t mLoopMain = td_->transposeMLoopMain;
    int64_t mLoopTail = td_->transposeMLoopTail;
    int64_t mTailMain = td_->transposeMTailMain;
    int64_t mTailTail = td_->transposeMTailTail;
    int64_t blockDim = td_->transposeBlockDim;

    int64_t currentBlockFactor;
    int64_t blockIdx = GetBlockIdx();
    if (blockIdx < (blockDim - 1)) {
        currentBlockFactor = blockFormer;
        currentMLoop = mLoopMain;
        currentMTail = mTailMain;
    } else {
        currentBlockFactor = blockTail;
        currentMLoop = mLoopTail;
        currentMTail = mTailTail;
    }

    if (blockIdx >= blockDim) {
        return;
    }

    int64_t gmOffset = blockIdx * blockFormer * N;
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy + gmOffset, currentBlockFactor * N);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x + gmOffset, currentBlockFactor * N);
    pdXOutTensorGM.SetGlobalBuffer((__gm__ T*)pdX + gmOffset, currentBlockFactor * N);

    int64_t paramOffset = blockIdx * blockFormer;
    varInTensorGM.SetGlobalBuffer((__gm__ float*)var + paramOffset, currentBlockFactor);
    meanInTensorGM.SetGlobalBuffer((__gm__ float*)mean + paramOffset, currentBlockFactor);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, N);

    pipe_ = pipeIn;

    int64_t dyBufSize = NAlign * MfactorBlockAligned * sizeof(float);
    int64_t paramBufSize = MfactorBlockAligned * sizeof(float);
    pipe_->InitBuffer(inQueueDy, DOUBLE_BUFFER, dyBufSize);
    pipe_->InitBuffer(inQueueX, DOUBLE_BUFFER, dyBufSize);
    pipe_->InitBuffer(inQueueMean, DOUBLE_BUFFER, paramBufSize);
    pipe_->InitBuffer(inQueueVar, DOUBLE_BUFFER, paramBufSize);
    pipe_->InitBuffer(outQueueDx, DOUBLE_BUFFER, dyBufSize);
    pipe_->InitBuffer(inQueueGamma, ONE_BUFFER, NAlign * sizeof(float));
    pipe_->InitBuffer(sumBuffer, DOUBLE_BUFFER * paramBufSize);
    pipe_->InitBuffer(xNormBuffer, dyBufSize);
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::LoadGamma()
{
    gammaMain_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gammaMain_.ReinterpretCast<U>(), gammaInTensorGM, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> gammaCastTemp = gammaMain_.ReinterpretCast<U>();
        CopyIn(gammaCastTemp, gammaInTensorGM, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
        CastToFp32From<U>(gammaMain_, gammaCastTemp, N);
        inQueueGamma.EnQue(gammaMain_);
    }
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::Process()
{
    if (GetBlockIdx() >= td_->transposeBlockDim) {
        return;
    }

    xNorm_ = xNormBuffer.Get<float>();

    LoadGamma();

    int64_t totalTiles = currentMLoop + (currentMTail > 0 ? 1 : 0);
    if (totalTiles == 0) {
        inQueueGamma.FreeTensor(gammaMain_);
        return;
    }

    Prologue(0, currentMLoop > 0 ? MfactorBlockAligned : currentMTail);

    int64_t mi = 0;
    for (mi = 0; mi < totalTiles - 1; ++mi) {
        int64_t nextMfactor = (mi + 1 < currentMLoop) ? MfactorBlockAligned : currentMTail;
        int64_t curMfactor = (mi < currentMLoop) ? MfactorBlockAligned : currentMTail;
        Prologue(mi + 1, nextMfactor);
        Compute(curMfactor);
        Epilogue(mi, curMfactor);
    }

    int64_t lastMfactor = (mi < currentMLoop) ? MfactorBlockAligned : currentMTail;
    Compute(lastMfactor);
    Epilogue(mi, lastMfactor);

    inQueueGamma.FreeTensor(gammaMain_);
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::Prologue(const int64_t mi,
                                                                                 const int64_t mfactor)
{
    int64_t offset = mi * MfactorBlockAligned;

    LocalTensor<float> mean = inQueueMean.template AllocTensor<float>();
    CopyIn(mean, meanInTensorGM[offset], mfactor);
    inQueueMean.EnQue(mean);

    LocalTensor<float> var = inQueueVar.template AllocTensor<float>();
    CopyIn(var, varInTensorGM[offset], mfactor);
    inQueueVar.EnQue(var);

    int64_t gmOffset = offset * N;

    LocalTensor<float> dyMain = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(dyMain.ReinterpretCast<T>(), dyInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
    } else {
        LocalTensor<T> dyCastTemp = dyMain.template ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(dyCastTemp, dyInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
    }
    inQueueDy.EnQue(dyMain);

    LocalTensor<float> xMain = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(xMain.ReinterpretCast<T>(), xInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
    } else {
        LocalTensor<T> xCastTemp = xMain.template ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(xCastTemp, xInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
    }
    inQueueX.EnQue(xMain);
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::Compute(const int64_t mfactor)
{
    LocalTensor<float> dyMain = inQueueDy.template DeQue<float>();
    LocalTensor<float> xMain = inQueueX.template DeQue<float>();
    LocalTensor<float> mean = inQueueMean.template DeQue<float>();
    LocalTensor<float> var = inQueueVar.template DeQue<float>();

    if constexpr (IsSameType<T, float>::value) {
        FusedDygXnormXmainTranspose(dyMain, xNorm_, xMain, dyMain, xMain, gammaMain_, mean, var,
                                N, mfactor, MfactorBlockAligned, MfactorBlockAligned, td_->epsilon);
    } else {
        FusedDygXnormXmainTranspose(dyMain, xNorm_, xMain, dyMain.template ReinterpretCast<T>()[MfactorBlockAligned], xMain.template ReinterpretCast<T>()[MfactorBlockAligned], gammaMain_, mean, var,
                                N, mfactor, MfactorBlockAligned * 2, MfactorBlockAligned, td_->epsilon);
    }

    inQueueMean.FreeTensor(mean);

    LocalTensor<T> dxOut = outQueueDx.template AllocTensor<T>();

    LocalTensor<float> sumBufferTensor = sumBuffer.Get<float>();
    LocalTensor<float> sum1 = sumBufferTensor;
    LocalTensor<float> sum2 = sumBufferTensor[MfactorBlockAligned];

    uint32_t srcShape[2] = {static_cast<uint32_t>(N), static_cast<uint32_t>(MfactorBlockAligned)};
    bool srcInnerPad = (mfactor == MfactorBlockAligned);

    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, false>(sum2, xMain,
        dxOut.template ReinterpretCast<uint8_t>(), srcShape, srcInnerPad);

    inQueueX.FreeTensor(xMain);

    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, false>(sum1, dyMain,
        dxOut.template ReinterpretCast<uint8_t>(), srcShape, srcInnerPad);

    ComputeDxCommonTransposeReuse<T>(xNorm_.template ReinterpretCast<T>(), dyMain, xNorm_, sum1, sum2, var,
                                     N, mfactor, MfactorBlockAligned, N, td_->epsilon);

    inQueueDy.FreeTensor(dyMain);
    inQueueVar.FreeTensor(var);

    LocalTensor<T> dxTmpBuffer = xNorm_.template ReinterpretCast<T>();
    DoPostTranspose(dxOut, dxTmpBuffer, mfactor);

    outQueueDx.EnQue(dxOut);
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::FusedDygXnormXmainTranspose(
    const LocalTensor<float>& dygTensor, const LocalTensor<float>& xNormTensor,
    const LocalTensor<float>& xMainTensor, const LocalTensor<T>& dyTensor,
    const LocalTensor<T>& xTensor, const LocalTensor<float>& gammaTensor,
    const LocalTensor<float>& meanTensor, const LocalTensor<float>& varTensor,
    const int64_t rowSize, const int64_t colSize, const int64_t strideDtypeT, const int64_t stride,
    const float epsilon)
{
    if (rowSize <= 0 || colSize <= 0) {
        return;
    }
    uint16_t outerLoopTimes = static_cast<uint16_t>(rowSize);
    uint16_t innerLoopTimes = static_cast<uint16_t>(
        CeilDiv(static_cast<int64_t>(colSize * sizeof(float)), static_cast<int64_t>(GetVRegSize())));
    uint32_t outerLoopStride = static_cast<uint32_t>(stride);
    uint32_t outerLoopStrideDtypeT = static_cast<uint32_t>(strideDtypeT);
    uint32_t innerLoopStride = VL_FP32;
    if (innerLoopTimes == 1) {
        __VEC_SCOPE__
        {
            __local_mem__ float* dyg = (__local_mem__ float*)dygTensor.GetPhyAddr();
            __local_mem__ float* xNorm = (__local_mem__ float*)xNormTensor.GetPhyAddr();
            __local_mem__ float* xMain = (__local_mem__ float*)xMainTensor.GetPhyAddr();
            __local_mem__ T* dy = (__local_mem__ T*)dyTensor.GetPhyAddr();
            __local_mem__ T* x = (__local_mem__ T*)xTensor.GetPhyAddr();
            __local_mem__ float* gamma = (__local_mem__ float*)gammaTensor.GetPhyAddr();
            __local_mem__ float* mean = (__local_mem__ float*)meanTensor.GetPhyAddr();
            __local_mem__ float* var = (__local_mem__ float*)varTensor.GetPhyAddr();
            uint32_t count = static_cast<uint32_t>(colSize);
            AscendC::MicroAPI::MaskReg pMask = AscendC::MicroAPI::UpdateMask<float>(count);
            AscendC::MicroAPI::RegTensor<float> dyReg, xReg, gammaReg;
            AscendC::MicroAPI::RegTensor<float> dygReg, xNormReg, xMainReg;
            AscendC::MicroAPI::RegTensor<float> meanReg, varReg, rstdReg, tmpReg;
            DataCopy(meanReg, mean);
            DataCopy(varReg, var);
            AscendC::MicroAPI::MaskReg
                pregRstdAll1 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
            NormCommon::ComputeRstdNewtonRaphsonReg(varReg, rstdReg, pregRstdAll1, epsilon);
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(gammaReg, gamma + i);
                LoadTensorForDtypeT<T>(dy, dyReg, pMask, i * outerLoopStrideDtypeT);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dygReg, dyReg, gammaReg, pMask);
                DataCopy(dyg + i * outerLoopStride, dygReg, pMask);
                LoadTensorForDtypeT<T>(x, xReg, pMask, i * outerLoopStrideDtypeT);
                Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xNormReg, tmpReg, rstdReg, pMask);
                DataCopy(xNorm + i * outerLoopStride, xNormReg, pMask);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xMainReg, xNormReg, dygReg, pMask);
                DataCopy(xMain + i * outerLoopStride, xMainReg, pMask);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            __local_mem__ float* dyg = (__local_mem__ float*)dygTensor.GetPhyAddr();
            __local_mem__ float* xNorm = (__local_mem__ float*)xNormTensor.GetPhyAddr();
            __local_mem__ float* xMain = (__local_mem__ float*)xMainTensor.GetPhyAddr();
            __local_mem__ T* dy = (__local_mem__ T*)dyTensor.GetPhyAddr();
            __local_mem__ T* x = (__local_mem__ T*)xTensor.GetPhyAddr();
            __local_mem__ float* gamma = (__local_mem__ float*)gammaTensor.GetPhyAddr();
            __local_mem__ float* mean = (__local_mem__ float*)meanTensor.GetPhyAddr();
            __local_mem__ float* var = (__local_mem__ float*)varTensor.GetPhyAddr();
            AscendC::MicroAPI::RegTensor<float> dyReg, xReg, gammaReg;
            AscendC::MicroAPI::RegTensor<float> dygReg, xNormReg, xMainReg;
            AscendC::MicroAPI::RegTensor<float> meanReg, varReg, rstdReg, tmpReg;
            AscendC::MicroAPI::MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(gammaReg, gamma + i);
                uint32_t count = static_cast<uint32_t>(colSize);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                    DataCopy(meanReg, mean + j * innerLoopStride);
                    DataCopy(varReg, var + j * innerLoopStride);
                    AscendC::MicroAPI::MaskReg
                        pregRstdAll2 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
                    NormCommon::ComputeRstdNewtonRaphsonReg(varReg, rstdReg, pregRstdAll2, epsilon);
                    LoadTensorForDtypeT<T>(dy, dyReg, pMask, i * outerLoopStrideDtypeT + j * innerLoopStride);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dygReg, dyReg, gammaReg, pMask);
                    DataCopy(dyg + i * outerLoopStride + j * innerLoopStride, dygReg, pMask);
                    LoadTensorForDtypeT<T>(x, xReg, pMask, i * outerLoopStrideDtypeT + j * innerLoopStride);
                    Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xNormReg, tmpReg, rstdReg, pMask);
                    DataCopy(xNorm + i * outerLoopStride + j * innerLoopStride, xNormReg, pMask);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xMainReg, xNormReg, dygReg, pMask);
                    DataCopy(xMain + i * outerLoopStride + j * innerLoopStride, xMainReg, pMask);
                }
            }
        }
    }
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::DoPostTranspose(
    LocalTensor<T>& dstTensor, LocalTensor<T>& srcTensor, const int64_t mfactor)
{
    constexpr static int64_t DATA_BLOCK_COUNT = 16;
    int64_t rTileBase;
    if constexpr (IsSameType<T, float>::value) {
        rTileBase = B32_ALIGN;
    } else {
        rTileBase = B16_ALIGN;
    }

    int64_t rRepeartTimes = Arith::CeilDiv(NAlign, rTileBase);
    int64_t aRepeartTimes = Arith::CeilDiv(MfactorBlockAligned, static_cast<int64_t>(TRANSPOSE_C0_SIZE));

    for (int64_t i = 0; i < rRepeartTimes; i++) {
        TransDataTo5HDParams params;
        params.repeatTimes = aRepeartTimes;
        params.srcRepStride = (aRepeartTimes == 1) ? 0 : 1;
        if constexpr (IsSameType<T, float>::value) {
            params.srcRepStride = (aRepeartTimes == 1) ? 0 : 2;
            params.dstRepStride = (aRepeartTimes == 1) ? 0 : (DATA_BLOCK_COUNT * rRepeartTimes);
            LocalTensor<T> srcLocalList[DATA_BLOCK_COUNT];
            LocalTensor<T> dstLocalList[DATA_BLOCK_COUNT];
            int64_t halfBlock = rTileBase;
            for (int64_t j = 0; j < halfBlock; j++) {
                int64_t srcOffset = rTileBase * MfactorBlockAligned * i + MfactorBlockAligned * j;
                srcLocalList[j] = srcTensor[srcOffset];
                srcLocalList[j + halfBlock] = srcTensor[srcOffset + halfBlock];
            }
            for (int64_t j = 0; j < halfBlock; j++) {
                int64_t dstOffset = rTileBase * i + halfBlock * rRepeartTimes * j;
                dstLocalList[j * 2] = dstTensor[dstOffset];
                dstLocalList[j * 2 + 1] = dstTensor[dstOffset + halfBlock * halfBlock * rRepeartTimes];
            }
            AscendC::TransDataTo5HD(dstLocalList, srcLocalList, params);
        } else {
            params.dstRepStride = (aRepeartTimes == 1) ? 0 : (rTileBase * rRepeartTimes);
            LocalTensor<T> srcLocalList[DATA_BLOCK_COUNT];
            LocalTensor<T> dstLocalList[DATA_BLOCK_COUNT];
            for (int64_t j = 0; j < DATA_BLOCK_COUNT; j++) {
                int64_t srcOffset = rTileBase * MfactorBlockAligned * i + MfactorBlockAligned * j;
                srcLocalList[j] = srcTensor[srcOffset];
            }
            for (int64_t j = 0; j < DATA_BLOCK_COUNT; j++) {
                int64_t dstOffset = rTileBase * i + NAlign * j;
                dstLocalList[j] = dstTensor[dstOffset];
            }
            AscendC::TransDataTo5HD<T>(dstLocalList, srcLocalList, params);
        }
    }
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradTransposeRegBaseBackward<T, U, TilingDataT>::Epilogue(const int64_t mi,
                                                                                 const int64_t mfactor)
{
    int64_t gmOffset = mi * MfactorBlockAligned * N;
    LocalTensor<T> dxOut = outQueueDx.template DeQue<T>();
    CopyOut(pdXOutTensorGM[gmOffset], dxOut, mfactor, N, N, NAlign);
    outQueueDx.FreeTensor(dxOut);
}

} // namespace LayerNormGrad
#endif // LAYER_NORM_GRAD_TRANSPOSE_REGBASE_IMPL_
