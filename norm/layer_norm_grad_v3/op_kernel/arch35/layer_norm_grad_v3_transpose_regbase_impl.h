/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_v3_transpose_regbase_impl.h
 * \brief Transpose RegBase backward kernel for LayerNormGradV3 (arch35/ascend950)
 *        Optimized: gamma loaded once, double-buffer, intermediate result reuse, tail unrolled
 *        TilingDataT is a template parameter so the same dx kernel can be assembled
 *        with either BigM gammabeta (TilingKey=800) or Recompute gammabeta (TilingKey=900).
 */

#ifndef LAYER_NORM_GRAD_V3_TRANSPOSE_REGBASE_IMPL_
#define LAYER_NORM_GRAD_V3_TRANSPOSE_REGBASE_IMPL_
#include "layer_norm_grad_v3_api.h"
#include "layer_norm_grad_v3_base.h"

namespace LayerNormGradV3 {
using namespace AscendC;

template <typename T, typename U, typename TilingDataT>
class LayerNormGradV3TransposeRegBaseBackward : public LayerNormGradV3Base {
public:
    __aicore__ inline LayerNormGradV3TransposeRegBaseBackward() : LayerNormGradV3Base(){};
    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX,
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
                                                        const LocalTensor<float>& dyTensor,
                                                        const LocalTensor<float>& xTensor,
                                                        const LocalTensor<float>& gammaTensor,
                                                        const LocalTensor<float>& meanTensor,
                                                        const LocalTensor<float>& rstdTensor,
                                                        const int64_t rowSize, const int64_t colSize,
                                                        const int64_t stride);
    template <typename T_TRANS>
    __aicore__ inline void DoPostTranspose(LocalTensor<T_TRANS>& dstTensor, LocalTensor<T_TRANS>& srcTensor,
                                           const int64_t mfactor);

private:
    const TilingDataT* __restrict td_;

    constexpr static int64_t TRANSPOSE_C0_SIZE = 16;
    constexpr static int64_t B32_ALIGN = 8;
    constexpr static int64_t B16_ALIGN = 16;

    int64_t M = 0;
    int64_t N = 0;
    int64_t NAlign = 0;
    int64_t MfactorBlockAligned = 0;
    int64_t blockFormer = 0;
    int64_t blockTail = 0;
    int64_t mLoopMain = 0;
    int64_t mLoopTail = 0;
    int64_t mTailMain = 0;
    int64_t mTailTail = 0;
    int64_t blockDim = 0;
    int64_t currentBlockFactor = 0;
    int64_t currentMLoop = 0;
    int64_t currentMTail = 0;

    GlobalTensor<T> dyInTensorGM;
    GlobalTensor<T> xInTensorGM;
    GlobalTensor<float> rstdInTensorGM;
    GlobalTensor<float> meanInTensorGM;
    GlobalTensor<U> gammaInTensorGM;
    GlobalTensor<T> pdXOutTensorGM;

    LocalTensor<float> gammaMain_;
    LocalTensor<float> xNorm_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, 2> inQueueDy;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECIN, 4> inQueueParam;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECOUT, 1> outQueueDx;
    TBuf<> sumBuffer;
    TBuf<> xNormBuffer;
    TBuf<> gammaCastBuf;
};

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX, GM_ADDR workspace,
    const TilingDataT* tilingData, TPipe* pipeIn)
{
    td_ = tilingData;
    M = td_->row;
    N = td_->col;
    NAlign = td_->transposeNfactorBlockAligned;
    MfactorBlockAligned = td_->transposeMfactorBlockAligned;
    blockFormer = td_->transposeBlockFormer;
    blockTail = td_->transposeBlockTail;
    mLoopMain = td_->transposeMLoopMain;
    mLoopTail = td_->transposeMLoopTail;
    mTailMain = td_->transposeMTailMain;
    mTailTail = td_->transposeMTailTail;
    blockDim = td_->transposeBlockDim;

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
    rstdInTensorGM.SetGlobalBuffer((__gm__ float*)rstd + paramOffset, currentBlockFactor);
    meanInTensorGM.SetGlobalBuffer((__gm__ float*)mean + paramOffset, currentBlockFactor);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, N);

    pipe_ = pipeIn;

    int64_t dyBufSize = NAlign * MfactorBlockAligned * sizeof(float);
    int64_t paramBufSize = MfactorBlockAligned * sizeof(float);
    pipe_->InitBuffer(inQueueDy, 2, dyBufSize);
    pipe_->InitBuffer(inQueueX, 2, dyBufSize);
    pipe_->InitBuffer(outQueueDx, 1, dyBufSize);
    pipe_->InitBuffer(inQueueGamma, 1, NAlign * sizeof(float));
    pipe_->InitBuffer(inQueueParam, 4, paramBufSize);
    pipe_->InitBuffer(sumBuffer, 2 * paramBufSize);
    pipe_->InitBuffer(xNormBuffer, dyBufSize);
    if constexpr (!IsSameType<U, float>::value) {
        pipe_->InitBuffer(gammaCastBuf, NAlign * sizeof(U));
    }
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::LoadGamma()
{
    gammaMain_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gammaMain_.ReinterpretCast<U>(), gammaInTensorGM, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> gammaCastLocal = gammaCastBuf.Get<U>();
        CopyIn(gammaCastLocal, gammaInTensorGM, N);
        CastToFp32From<U>(gammaMain_, gammaCastLocal, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
    }
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::Process()
{
    if (GetBlockIdx() >= blockDim) {
        return;
    }

    xNorm_ = xNormBuffer.Get<float>();

    LoadGamma();

    int64_t mi = 0;
    for (mi = 0; mi < currentMLoop; ++mi) {
        Prologue(mi, MfactorBlockAligned);
        Compute(MfactorBlockAligned);
        Epilogue(mi, MfactorBlockAligned);
    }
    if (currentMTail > 0) {
        Prologue(mi, currentMTail);
        Compute(currentMTail);
        Epilogue(mi, currentMTail);
    }

    inQueueGamma.FreeTensor(gammaMain_);
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::Prologue(const int64_t mi,
                                                                                 const int64_t mfactor)
{
    int64_t offset = mi * MfactorBlockAligned;

    LocalTensor<float> mean = inQueueParam.template AllocTensor<float>();
    CopyIn(mean, meanInTensorGM[offset], mfactor);
    inQueueParam.EnQue(mean);

    LocalTensor<float> rstd = inQueueParam.template AllocTensor<float>();
    CopyIn(rstd, rstdInTensorGM[offset], mfactor);
    inQueueParam.EnQue(rstd);

    int64_t gmOffset = offset * N;

    LocalTensor<float> dyMain = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(dyMain.ReinterpretCast<T>(), dyInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
        inQueueDy.EnQue(dyMain);
    } else {
        LocalTensor<T> dyCastTemp = dyMain.template ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(dyCastTemp, dyInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
        inQueueDy.EnQue(dyMain);
        dyMain = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyMain, dyCastTemp, N, mfactor, MfactorBlockAligned);
        inQueueDy.EnQue(dyMain);
    }

    LocalTensor<float> xMain = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(xMain.ReinterpretCast<T>(), xInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
        inQueueX.EnQue(xMain);
    } else {
        LocalTensor<T> xCastTemp = xMain.template ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(xCastTemp, xInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
        inQueueX.EnQue(xMain);
        xMain = inQueueX.template DeQue<float>();
        CastToFp32From<T>(xMain, xCastTemp, N, mfactor, MfactorBlockAligned);
        inQueueX.EnQue(xMain);
    }
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::Compute(const int64_t mfactor)
{
    LocalTensor<float> dyMain = inQueueDy.template DeQue<float>();
    LocalTensor<float> xMain = inQueueX.template DeQue<float>();
    LocalTensor<float> mean = inQueueParam.template DeQue<float>();
    LocalTensor<float> rstd = inQueueParam.template DeQue<float>();

    FusedDygXnormXmainTranspose(dyMain, xNorm_, xMain, dyMain, xMain, gammaMain_, mean, rstd,
                                N, mfactor, MfactorBlockAligned);

    inQueueParam.FreeTensor(mean);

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

    ComputeDxCommonTransposeReuse<T>(xNorm_.template ReinterpretCast<T>(), dyMain, xNorm_, sum1, sum2, rstd,
                                     N, mfactor, MfactorBlockAligned, N);

    inQueueDy.FreeTensor(dyMain);
    inQueueParam.FreeTensor(rstd);

    LocalTensor<T> dxTmpBuffer = xNorm_.template ReinterpretCast<T>();
    DoPostTranspose<T>(dxOut, dxTmpBuffer, mfactor);

    outQueueDx.EnQue(dxOut);
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::FusedDygXnormXmainTranspose(
    const LocalTensor<float>& dygTensor, const LocalTensor<float>& xNormTensor,
    const LocalTensor<float>& xMainTensor, const LocalTensor<float>& dyTensor,
    const LocalTensor<float>& xTensor, const LocalTensor<float>& gammaTensor,
    const LocalTensor<float>& meanTensor, const LocalTensor<float>& rstdTensor,
    const int64_t rowSize, const int64_t colSize, const int64_t stride)
{
    if (rowSize <= 0 || colSize <= 0) {
        return;
    }
    uint16_t outerLoopTimes = static_cast<uint16_t>(rowSize);
    uint16_t innerLoopTimes = static_cast<uint16_t>(
        CeilDiv(static_cast<int64_t>(colSize * sizeof(float)), static_cast<int64_t>(GetVRegSize())));
    uint32_t outerLoopStride = static_cast<uint32_t>(stride);
    uint32_t innerLoopStride = VL_FP32;
    if (innerLoopTimes == 1) {
        __VEC_SCOPE__
        {
            __local_mem__ float* dyg = (__local_mem__ float*)dygTensor.GetPhyAddr();
            __local_mem__ float* xNorm = (__local_mem__ float*)xNormTensor.GetPhyAddr();
            __local_mem__ float* xMain = (__local_mem__ float*)xMainTensor.GetPhyAddr();
            __local_mem__ float* dy = (__local_mem__ float*)dyTensor.GetPhyAddr();
            __local_mem__ float* x = (__local_mem__ float*)xTensor.GetPhyAddr();
            __local_mem__ float* gamma = (__local_mem__ float*)gammaTensor.GetPhyAddr();
            __local_mem__ float* mean = (__local_mem__ float*)meanTensor.GetPhyAddr();
            __local_mem__ float* rstd = (__local_mem__ float*)rstdTensor.GetPhyAddr();
            uint32_t count = static_cast<uint32_t>(colSize);
            AscendC::MicroAPI::MaskReg pMask = AscendC::MicroAPI::UpdateMask<float>(count);
            AscendC::MicroAPI::RegTensor<float> dyReg, xReg, gammaReg;
            AscendC::MicroAPI::RegTensor<float> dygReg, xNormReg, xMainReg;
            AscendC::MicroAPI::RegTensor<float> meanReg, rstdReg, tmpReg;
            DataCopy(meanReg, mean);
            DataCopy(rstdReg, rstd);
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(gammaReg, gamma + i);
                DataCopy(dyReg, dy + i * outerLoopStride);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dygReg, dyReg, gammaReg, pMask);
                DataCopy(dyg + i * outerLoopStride, dygReg, pMask);
                DataCopy(xReg, x + i * outerLoopStride);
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
            __local_mem__ float* dy = (__local_mem__ float*)dyTensor.GetPhyAddr();
            __local_mem__ float* x = (__local_mem__ float*)xTensor.GetPhyAddr();
            __local_mem__ float* gamma = (__local_mem__ float*)gammaTensor.GetPhyAddr();
            __local_mem__ float* mean = (__local_mem__ float*)meanTensor.GetPhyAddr();
            __local_mem__ float* rstd = (__local_mem__ float*)rstdTensor.GetPhyAddr();
            AscendC::MicroAPI::RegTensor<float> dyReg, xReg, gammaReg;
            AscendC::MicroAPI::RegTensor<float> dygReg, xNormReg, xMainReg;
            AscendC::MicroAPI::RegTensor<float> meanReg, rstdReg, tmpReg;
            AscendC::MicroAPI::MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(gammaReg, gamma + i);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    uint32_t count = static_cast<uint32_t>(colSize - j * innerLoopStride);
                    pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                    DataCopy(meanReg, mean + j * innerLoopStride);
                    DataCopy(rstdReg, rstd + j * innerLoopStride);
                    DataCopy(dyReg, dy + i * outerLoopStride + j * innerLoopStride);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dygReg, dyReg, gammaReg, pMask);
                    DataCopy(dyg + i * outerLoopStride + j * innerLoopStride, dygReg, pMask);
                    DataCopy(xReg, x + i * outerLoopStride + j * innerLoopStride);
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
template <typename T_TRANS>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::DoPostTranspose(
    LocalTensor<T_TRANS>& dstTensor, LocalTensor<T_TRANS>& srcTensor, const int64_t mfactor)
{
    constexpr static int64_t DATA_BLOCK_COUNT = 16;
    int64_t rTileBase;
    if constexpr (IsSameType<T_TRANS, float>::value) {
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
        if constexpr (IsSameType<T_TRANS, float>::value) {
            params.srcRepStride = (aRepeartTimes == 1) ? 0 : 2;
            params.dstRepStride = (aRepeartTimes == 1) ? 0 : (DATA_BLOCK_COUNT * rRepeartTimes);
            LocalTensor<T_TRANS> srcLocalList[DATA_BLOCK_COUNT];
            LocalTensor<T_TRANS> dstLocalList[DATA_BLOCK_COUNT];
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
            LocalTensor<T_TRANS> srcLocalList[DATA_BLOCK_COUNT];
            LocalTensor<T_TRANS> dstLocalList[DATA_BLOCK_COUNT];
            for (int64_t j = 0; j < DATA_BLOCK_COUNT; j++) {
                int64_t srcOffset = rTileBase * MfactorBlockAligned * i + MfactorBlockAligned * j;
                srcLocalList[j] = srcTensor[srcOffset];
            }
            for (int64_t j = 0; j < DATA_BLOCK_COUNT; j++) {
                int64_t dstOffset = rTileBase * i + NAlign * j;
                dstLocalList[j] = dstTensor[dstOffset];
            }
            AscendC::TransDataTo5HD<T_TRANS>(dstLocalList, srcLocalList, params);
        }
    }
}

template <typename T, typename U, typename TilingDataT>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U, TilingDataT>::Epilogue(const int64_t mi,
                                                                                 const int64_t mfactor)
{
    int64_t gmOffset = mi * MfactorBlockAligned * N;
    LocalTensor<T> dxOut = outQueueDx.template DeQue<T>();
    CopyOut(pdXOutTensorGM[gmOffset], dxOut, mfactor, N, N, NAlign);
    outQueueDx.FreeTensor(dxOut);
}

} // namespace LayerNormGradV3
#endif // LAYER_NORM_GRAD_V3_TRANSPOSE_REGBASE_IMPL_
