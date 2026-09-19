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
 * \file swiglu_mx_quant_perf.h
 * \brief
 */

#ifndef SWIGLU_MX_QUANT_PERF_H
#define SWIGLU_MX_QUANT_PERF_H

#include "kernel_operator.h"
#include "swiglu_group_quant_base.h"
#include "swiglu_mxfp4_quant_perf.h"

namespace SwigluGroupQuant {
using namespace AscendC;
template <typename T0, typename T1, typename T2, bool outputOrigin, typename TW = float, bool isMxQuantV2 = false,
          typename TilingDataType = SwigluGroupQuantTilingData>
class SwigluMxQuantPerf {
public:
    __aicore__ inline SwigluMxQuantPerf() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
                                GM_ADDR yOrigin, GM_ADDR workspace, const TilingDataType* tilingDataPtr,
                                TPipe* pipePtr)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;

        xGm.SetGlobalBuffer((__gm__ T0*)x);
        yGm.SetGlobalBuffer((__gm__ T1*)y);
        scaleGm.SetGlobalBuffer((__gm__ T2*)scale);

        pipe->InitBufPool(tBufPool, tilingData->ubSize);
        ProcessGroupIndexTiling(groupIndex, tilingData, tBufPool, groupIndexQue, groupIndexSumBuf, groupIndexGm,
                                groupSumLocal, hasGroupIndex_, usedCoreNums, rowOfFormerBlock, rowOfTailBlock,
                                rowLoopOfFormerBlock, rowLoopOfTailBlock, tailRowFactorOfFormerBlock,
                                tailRowFactorOfTailBlock);

        if constexpr (isMxQuantV2) {
            alpha_ = tilingData->alpha;
            bias_ = tilingData->bias;
        }
        if (weight != nullptr) {
            hasWeight_ = true;
            weightGm.SetGlobalBuffer((__gm__ TW*)weight);
            tBufPool.InitBuffer(weightQue, DOUBLE_BUFFER_NUM, RoundUp<TW>(tilingData->rowFactor) * sizeof(TW));
        }
        if constexpr (outputOrigin) {
            yOriginGm.SetGlobalBuffer((__gm__ T0*)yOrigin);
            tBufPool.InitBuffer(yOriginQue, DOUBLE_BUFFER_NUM,
                                tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        }

        tBufPool.InitBuffer(x0Que, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        tBufPool.InitBuffer(x1Que, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        tBufPool.InitBuffer(yQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T1>(tilingData->dFactor) * sizeof(T1));
        // scale 在ub内连续写，拷出时采用Compact模式进行搬出
        int64_t scaleColNum = CeilDiv(tilingData->dFactor, PER_MX_FP16);
        if constexpr (isMxQuantV2) {
            // The shared dual-axis scale path first stages one FP32 amax per
            // MX block, then contracts the same storage to E8M0 bytes.
            tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM,
                                RoundUp<float>(tilingData->rowFactor * scaleColNum) * sizeof(float));
        } else {
            tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM,
                                RoundUp<T2>(tilingData->rowFactor * scaleColNum) * sizeof(T2));
        }

        tBufPool.InitBuffer(yFp32Buf, tilingData->rowFactor * RoundUp<float>(tilingData->dFactor) * sizeof(float));
        tBufPool.InitBuffer(invScaleBuf, tilingData->rowFactor *
                                             RoundUp<float>(CeilDiv(tilingData->dFactor, BLOCK_SIZE / sizeof(float))) *
                                             sizeof(float));

        yFp32Local = yFp32Buf.template Get<float>();
        invScaleLocal = invScaleBuf.template Get<float>();

        hasClampLimit_ = (tilingData->hasClampLimit == 1);
        hasRoundScale_ = (tilingData->roundScale == 1);
        clampLimit_ = tilingData->clampLimit;
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }

    __aicore__ inline void Process()
    {
        if (tilingData->bs == 0 || tilingData->splitD == 0) {
            // Empty input (zero token count or zero last dim of x): nothing to compute.
            return;
        }
        if (GetBlockIdx() >= usedCoreNums) {
            return;
        }
        int64_t curBlockIdx = GetBlockIdx();
        int64_t rowOuterLoop = (curBlockIdx == usedCoreNums - 1) ? rowLoopOfTailBlock : rowLoopOfFormerBlock;
        int64_t tailRowFactor = (curBlockIdx == usedCoreNums - 1) ? tailRowFactorOfTailBlock :
                                                                    tailRowFactorOfFormerBlock;
        int64_t x0GmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->d;
        int64_t x1GmBaseOffset = x0GmBaseOffset + tilingData->splitD;
        int64_t yGmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->splitD;
        const int64_t scaleRowBytes = isMxQuantV2 ? CeilDiv(tilingData->scaleCol, 2) * 2 :
                                                    tilingData->scaleCol;
        int64_t scaleGmBaseOffset = curBlockIdx * rowOfFormerBlock * scaleRowBytes;
        int64_t weightGmBaseOffset = curBlockIdx * rowOfFormerBlock;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : tilingData->rowFactor;
            // copy in weight
            if (hasWeight_) {
                weightLocal = weightQue.template AllocTensor<TW>();
                CopyIn(weightGm[weightGmBaseOffset + rowOuterIdx * tilingData->rowFactor], weightLocal, 1,
                       curRowFactor);
                weightQue.template EnQue(weightLocal);
                weightLocal = weightQue.template DeQue<TW>();
            }

            for (int64_t dLoopIdx = 0; dLoopIdx < tilingData->dLoop; dLoopIdx++) {
                int64_t curDFactor = (dLoopIdx == tilingData->dLoop - 1) ? tilingData->tailDFactor :
                                                                           tilingData->dFactor;
                int64_t scaleDFactor = CeilDiv(curDFactor, PER_MX_FP16);
                int64_t xBaseOffset = rowOuterIdx * tilingData->rowFactor * tilingData->d +
                                      dLoopIdx * tilingData->dFactor;
                x0Local = x0Que.template AllocTensor<T0>();
                if constexpr (isMxQuantV2) {
                    CopyInPaddedRows(xGm[x0GmBaseOffset + xBaseOffset], x0Local, curRowFactor, curDFactor,
                                     tilingData->dFactor, tilingData->d);
                } else {
                    CopyIn(xGm[x0GmBaseOffset + xBaseOffset], x0Local, curRowFactor, curDFactor,
                           tilingData->d - curDFactor);
                }
                x0Que.template EnQue(x0Local);
                x0Local = x0Que.template DeQue<T0>();

                x1Local = x1Que.template AllocTensor<T0>();
                if constexpr (isMxQuantV2) {
                    CopyInPaddedRows(xGm[x1GmBaseOffset + xBaseOffset], x1Local, curRowFactor, curDFactor,
                                     tilingData->dFactor, tilingData->d);
                } else {
                    CopyIn(xGm[x1GmBaseOffset + xBaseOffset], x1Local, curRowFactor, curDFactor,
                           tilingData->d - curDFactor);
                }
                x1Que.template EnQue(x1Local);
                x1Local = x1Que.template DeQue<T0>();

                if constexpr (outputOrigin) {
                    yOriginLocal = yOriginQue.template AllocTensor<T0>();
                }

                yLocal = yQue.template AllocTensor<T1>();
                scaleLocal = scaleQue.template AllocTensor<T2>();
                if (hasClampLimit_) {
                    if (hasWeight_) {
                        RunSwigluVf<true, true>(yOriginLocal, yLocal, scaleLocal, curRowFactor, curDFactor);
                    } else {
                        RunSwigluVf<true, false>(yOriginLocal, yLocal, scaleLocal, curRowFactor, curDFactor);
                    }
                } else {
                    if (hasWeight_) {
                        RunSwigluVf<false, true>(yOriginLocal, yLocal, scaleLocal, curRowFactor, curDFactor);
                    } else {
                        RunSwigluVf<false, false>(yOriginLocal, yLocal, scaleLocal, curRowFactor, curDFactor);
                    }
                }

                if constexpr (isMxQuantV2) {
                    VFProcessSwigluMxFp8QuantV2<T1>(yLocal, yFp32Local, invScaleLocal, curRowFactor,
                                                    tilingData->dFactor, curDFactor);
                } else {
                    VFProcessSwigluMxFp8Quant<T1>(yLocal, yFp32Local, invScaleLocal, curRowFactor, curDFactor);
                }

                x0Que.template FreeTensor(x0Local);
                x1Que.template FreeTensor(x1Local);

                yQue.template EnQue(yLocal);
                yLocal = yQue.template DeQue<T1>();
                if constexpr (isMxQuantV2) {
                    CopyOutPaddedRows(
                        yLocal,
                        yGm[yGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                            dLoopIdx * tilingData->dFactor],
                        curRowFactor, curDFactor, tilingData->dFactor, tilingData->splitD);
                } else {
                    CopyOut(yLocal,
                            yGm[yGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                                dLoopIdx * tilingData->dFactor],
                            curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                }
                yQue.template FreeTensor(yLocal);

                scaleQue.template EnQue(scaleLocal);
                scaleLocal = scaleQue.template DeQue<T2>();
                if constexpr (isMxQuantV2) {
                    // E8M0 is exposed as [..., ceil(H / 64), 2].  When H / 32 is odd, the last byte of every
                    // row is padding.  The shared axis-1 VF already emits that byte for the tail tile; copy it
                    // together with the valid scales and stride by the physical (even-byte) row width.
                    const bool isLastDLoop = dLoopIdx == tilingData->dLoop - 1;
                    const int64_t copyScaleCols = scaleDFactor +
                        (isLastDLoop && (tilingData->scaleCol & 1) != 0 ? 1 : 0);
                    CopyOut<T2, AscendC::PaddingMode::Compact>(
                        scaleLocal,
                        scaleGm[scaleGmBaseOffset + rowOuterIdx * tilingData->rowFactor * scaleRowBytes +
                                dLoopIdx * CeilDiv(tilingData->dFactor, PER_MX_FP16)],
                        curRowFactor, copyScaleCols, scaleRowBytes - copyScaleCols);
                } else {
                    CopyOut<T2, AscendC::PaddingMode::Compact>(
                        scaleLocal,
                        scaleGm[scaleGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->scaleCol +
                                dLoopIdx * CeilDiv(tilingData->dFactor, PER_MX_FP16)],
                        curRowFactor, scaleDFactor, tilingData->scaleCol - scaleDFactor);
                }
                scaleQue.template FreeTensor(scaleLocal);

                // copy yOrigin to gm
                if constexpr (outputOrigin) {
                    int64_t yOriginGmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->splitD;
                    yOriginQue.template EnQue(yOriginLocal);
                    yOriginLocal = yOriginQue.template DeQue<T0>();
                    if constexpr (isMxQuantV2) {
                        CopyOutPaddedRows(
                            yOriginLocal,
                            yOriginGm[yOriginGmBaseOffset +
                                      rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                                      dLoopIdx * tilingData->dFactor],
                            curRowFactor, curDFactor, tilingData->dFactor, tilingData->splitD);
                    } else {
                        CopyOut(yOriginLocal,
                                yOriginGm[yOriginGmBaseOffset +
                                          rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                                          dLoopIdx * tilingData->dFactor],
                                curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                    }
                    yOriginQue.template FreeTensor(yOriginLocal);
                }
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightLocal);
            }
        }
    }

private:
    template <typename T>
    __aicore__ inline void CopyInPaddedRows(const GlobalTensor<T>& input, const LocalTensor<T>& local, uint16_t rows,
                                            uint32_t validCols, uint32_t storageCols, uint32_t inputRowStride)
    {
        const uint32_t localStride = RoundUp<T>(storageCols);
        if (validCols == localStride) {
            CopyIn(input, local, rows, validCols, inputRowStride - validCols);
            return;
        }
        Duplicate<T>(local, static_cast<T>(0), rows * localStride);
        const event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
        DataCopyExtParams params;
        params.blockCount = rows;
        params.blockLen = validCols * sizeof(T);
        params.srcStride = (inputRowStride - validCols) * sizeof(T);
        params.dstStride = (localStride - validCols) * sizeof(T) / 32;
        params.rsv = 0;
        DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
        DataCopyPad(local, input, params, padParams);
    }

    template <typename T>
    __aicore__ inline void CopyOutPaddedRows(const LocalTensor<T>& local, const GlobalTensor<T>& output,
                                             uint16_t rows, uint32_t validCols, uint32_t storageCols,
                                             uint32_t outputRowStride)
    {
        const uint32_t localStride = RoundUp<T>(storageCols);
        if (validCols == localStride) {
            CopyOut(local, output, rows, validCols, outputRowStride - validCols);
            return;
        }
        DataCopyExtParams params;
        params.blockCount = rows;
        params.blockLen = validCols * sizeof(T);
        params.srcStride = (localStride - validCols) * sizeof(T) / 32;
        params.dstStride = (outputRowStride - validCols) * sizeof(T);
        params.rsv = 0;
        DataCopyPad(output, local, params);
    }

    // Weight dtype and numerical policy are selected once at the kernel entry.
    // hasClampLimit/hasWeight also stay compile-time at the VF call site.
    template <bool hasClampLimit, bool hasWeight>
    __aicore__ inline void RunSwigluVf(const LocalTensor<T0>& yOriginLocal, const LocalTensor<T1>& yLocal,
                                       const LocalTensor<T2>& scaleLocal, uint16_t curRowFactor, uint32_t curDFactor)
    {
        LocalTensor<uint8_t> scaleU8 = scaleLocal.template ReinterpretCast<uint8_t>();
        if constexpr (isMxQuantV2) {
            SwigluGroupQuantAxis1::PrepareUAndScale<T0, T1, TW, hasClampLimit, hasWeight, outputOrigin>(
                yFp32Local, scaleU8, invScaleLocal, x0Local, x1Local, weightLocal, clampLimit_, alpha_, bias_,
                curRowFactor, tilingData->dFactor, curDFactor,
                outputOrigin ? (__ubuf__ T0*)yOriginLocal.GetPhyAddr() : nullptr);
        } else {
            VFProcessSwigluMxFp8InvScale<T0, T1, hasClampLimit, outputOrigin, hasWeight>(
                yOriginLocal, yFp32Local, scaleU8, invScaleLocal, x0Local, x1Local, weightLocal, clampLimit_,
                curRowFactor, curDFactor);
        }
    }

    TPipe* pipe;
    const TilingDataType* tilingData;
    GlobalTensor<T0> xGm;
    GlobalTensor<T1> yGm;
    GlobalTensor<T2> scaleGm;
    GlobalTensor<TW> weightGm;
    GlobalTensor<T0> yOriginGm;
    GlobalTensor<int64_t> groupIndexGm;

    TQue<QuePosition::VECIN, 1> x0Que;
    TQue<QuePosition::VECIN, 1> x1Que;
    TQue<QuePosition::VECOUT, 1> yQue;
    TQue<QuePosition::VECOUT, 1> scaleQue;
    TQue<QuePosition::VECIN, 1> weightQue;
    TQue<QuePosition::VECOUT, 1> yOriginQue;

    TQue<QuePosition::VECIN, 1> groupIndexQue;
    TBuf<QuePosition::VECCALC> groupIndexSumBuf;
    TBuf<QuePosition::VECCALC> yFp32Buf;
    TBuf<QuePosition::VECCALC> invScaleBuf;
    static constexpr uint8_t TBUF_POOL_SIZE = 12;
    TBufPool<QuePosition::VECCALC, TBUF_POOL_SIZE> tBufPool;

    LocalTensor<T0> x0Local;
    LocalTensor<T0> x1Local;
    LocalTensor<T1> yLocal;
    LocalTensor<T2> scaleLocal;
    LocalTensor<TW> weightLocal;
    LocalTensor<T0> yOriginLocal;
    LocalTensor<float> yFp32Local;
    LocalTensor<float> invScaleLocal;

    LocalTensor<int64_t> groupIndexLocal;
    LocalTensor<int64_t> groupSumLocal;

    float clampLimit_ = 448.0f;
    bool hasWeight_ = false;
    bool hasRoundScale_ = false;
    bool hasClampLimit_ = false;
    float alpha_ = 1.0f;
    float bias_ = 0.0f;

    bool hasGroupIndex_ = false;
    int64_t tailRowFactorOfTailBlock = 0;
    int64_t tailRowFactorOfFormerBlock = 0;
    int64_t rowLoopOfTailBlock = 0;
    int64_t rowLoopOfFormerBlock = 0;
    int64_t usedCoreNums = 0;
    int64_t rowOfFormerBlock = 0;
    int64_t rowOfTailBlock = 0;
};

} // namespace SwigluGroupQuant

#endif
