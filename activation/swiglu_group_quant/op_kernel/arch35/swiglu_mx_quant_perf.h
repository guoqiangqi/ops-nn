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
template <typename T0, typename T1, typename T2, bool outputOrigin>
class SwigluMxQuantPerf {
public:
    __aicore__ inline SwigluMxQuantPerf() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
                                GM_ADDR yOrigin, GM_ADDR workspace, const SwigluGroupQuantTilingData* tilingDataPtr,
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

        if (weight != nullptr) {
            hasWeight_ = true;
            weightGm.SetGlobalBuffer((__gm__ float*)weight);
            tBufPool.InitBuffer(weightQue, DOUBLE_BUFFER_NUM, RoundUp<float>(tilingData->rowFactor) * sizeof(float));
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
        tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM, RoundUp<T2>(tilingData->rowFactor * scaleColNum) * sizeof(T2));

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
        int64_t scaleGmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->scaleCol;
        int64_t weightGmBaseOffset = curBlockIdx * rowOfFormerBlock;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : tilingData->rowFactor;
            // copy in weight
            if (hasWeight_) {
                weightLocal = weightQue.template AllocTensor<float>();
                CopyIn(weightGm[weightGmBaseOffset + rowOuterIdx * tilingData->rowFactor], weightLocal, 1,
                       curRowFactor);
                weightQue.template EnQue(weightLocal);
                weightLocal = weightQue.template DeQue<float>();
            }

            for (int64_t dLoopIdx = 0; dLoopIdx < tilingData->dLoop; dLoopIdx++) {
                int64_t curDFactor = (dLoopIdx == tilingData->dLoop - 1) ? tilingData->tailDFactor :
                                                                           tilingData->dFactor;
                int64_t scaleDFactor = CeilDiv(curDFactor, PER_MX_FP16);
                int64_t xBaseOffset = rowOuterIdx * tilingData->rowFactor * tilingData->d +
                                      dLoopIdx * tilingData->dFactor;
                x0Local = x0Que.template AllocTensor<T0>();
                CopyIn(xGm[x0GmBaseOffset + xBaseOffset], x0Local, curRowFactor, curDFactor,
                       tilingData->d - curDFactor);
                x0Que.template EnQue(x0Local);
                x0Local = x0Que.template DeQue<T0>();

                x1Local = x1Que.template AllocTensor<T0>();
                CopyIn(xGm[x1GmBaseOffset + xBaseOffset], x1Local, curRowFactor, curDFactor,
                       tilingData->d - curDFactor);
                x1Que.template EnQue(x1Local);
                x1Local = x1Que.template DeQue<T0>();

                if constexpr (outputOrigin) {
                    yOriginLocal = yOriginQue.template AllocTensor<T0>();
                }

                yLocal = yQue.template AllocTensor<T1>();
                scaleLocal = scaleQue.template AllocTensor<T2>();
                if (hasClampLimit_) {
                    if (hasWeight_) {
                        VFProcessSwigluMxFp8InvScale<T0, T1, true, outputOrigin, true>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    } else {
                        VFProcessSwigluMxFp8InvScale<T0, T1, true, outputOrigin, false>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    }
                } else {
                    if (hasWeight_) {
                        VFProcessSwigluMxFp8InvScale<T0, T1, false, outputOrigin, true>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    } else {
                        VFProcessSwigluMxFp8InvScale<T0, T1, false, outputOrigin, false>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    }
                }

                VFProcessSwigluMxFp8Quant<T1>(yLocal, yFp32Local, invScaleLocal, curRowFactor, curDFactor);

                x0Que.template FreeTensor(x0Local);
                x1Que.template FreeTensor(x1Local);

                yQue.template EnQue(yLocal);
                yLocal = yQue.template DeQue<T1>();
                CopyOut(yLocal,
                        yGm[yGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                            dLoopIdx * tilingData->dFactor],
                        curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                yQue.template FreeTensor(yLocal);

                scaleQue.template EnQue(scaleLocal);
                scaleLocal = scaleQue.template DeQue<T2>();
                CopyOut<T2, AscendC::PaddingMode::Compact>(
                    scaleLocal,
                    scaleGm[scaleGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->scaleCol +
                            dLoopIdx * CeilDiv(tilingData->dFactor, PER_MX_FP16)],
                    curRowFactor, scaleDFactor, tilingData->scaleCol - scaleDFactor);
                scaleQue.template FreeTensor(scaleLocal);

                // copy yOrigin to gm
                if constexpr (outputOrigin) {
                    int64_t yOriginGmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->splitD;
                    yOriginQue.template EnQue(yOriginLocal);
                    yOriginLocal = yOriginQue.template DeQue<T0>();
                    CopyOut(yOriginLocal,
                            yOriginGm[yOriginGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                                      dLoopIdx * tilingData->dFactor],
                            curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                    yOriginQue.template FreeTensor(yOriginLocal);
                }
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightLocal);
            }
        }
    }

private:
    TPipe* pipe;
    const SwigluGroupQuantTilingData* tilingData;
    GlobalTensor<T0> xGm;
    GlobalTensor<T1> yGm;
    GlobalTensor<T2> scaleGm;
    GlobalTensor<float> weightGm;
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
    LocalTensor<float> weightLocal;
    LocalTensor<T0> yOriginLocal;
    LocalTensor<float> yFp32Local;
    LocalTensor<float> invScaleLocal;

    LocalTensor<int64_t> groupIndexLocal;
    LocalTensor<int64_t> groupSumLocal;

    float clampLimit_ = 448.0f;
    bool hasWeight_ = false;
    bool hasRoundScale_ = false;
    bool hasClampLimit_ = false;

    bool hasGroupIndex_ = false;
    int64_t tailRowFactorOfTailBlock = 0;
    int64_t tailRowFactorOfFormerBlock = 0;
    int64_t rowLoopOfTailBlock = 0;
    int64_t rowLoopOfFormerBlock = 0;
    int64_t usedCoreNums = 0;
    int64_t rowOfFormerBlock = 0;
    int64_t rowOfTailBlock = 0;
};
template <typename T0, typename T1, typename T2, bool outputOrigin>
struct MxQuantWithAttrsPolicy {
    using TilingData = SwigluGroupQuantWithAttrsTilingData;

    __aicore__ static inline int64_t UbSize(const TilingData* t) { return t->ubUserBytes; }
    __aicore__ static inline int64_t InputStride(const TilingData* t) { return 2 * t->h; }
    __aicore__ static inline int64_t OutputStride(const TilingData* t) { return t->h; }
    __aicore__ static inline int64_t ScaleStride(const TilingData* t) { return t->scale1RowBytes; }
    __aicore__ static inline int64_t RowFactor(const TilingData* t) { return t->rowFactor; }
    __aicore__ static inline int64_t DFactor(const TilingData* t) { return t->dFactor; }
    __aicore__ static inline int64_t DLoop(const TilingData* t) { return t->dLoop; }
    __aicore__ static inline int64_t TailDFactor(const TilingData* t) { return t->tailDFactor; }
    __aicore__ static inline int64_t ScaleBufferCols(const TilingData* t)
    {
        return CeilDiv(t->dFactor, PER_MX_FP16) + 1;
    }
    __aicore__ static inline int64_t ScaleCopyCols(const TilingData* t, int64_t curCols, bool isLast)
    {
        int64_t blocks = CeilDiv(curCols, PER_MX_FP16);
        if (isLast && (CeilDiv(t->h, PER_MX_FP16) & 1) != 0) {
            ++blocks;
        }
        return blocks;
    }

    __aicore__ static inline void CopyInPaddedRows(const GlobalTensor<T0>& input, const LocalTensor<T0>& local,
                                                   int64_t rowStride, uint16_t rows, uint32_t validCols,
                                                   uint32_t storageCols)
    {
        SwigluGroupQuantWithAttrs::CopyInPaddedRows(input, local, rowStride, rows, validCols, storageCols);
    }

    template <bool hasClampLimit, bool hasWeight, typename TW>
    __aicore__ static inline void Prepare(const LocalTensor<T0>& origin, const LocalTensor<float>& u,
                                          const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
                                          const LocalTensor<T0>& a, const LocalTensor<T0>& b,
                                          const LocalTensor<TW>& weight, float clampLimit, float alpha, float bias,
                                          uint16_t rows, uint32_t cols, uint32_t storageCols)
    {
        // FP4 derives its own scale from U below; skip the unused FP8 scale work.
        constexpr bool prepareScale1 =
            !(IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value);
        SwigluGroupQuantWithAttrs::PrepareUAndScale1<T0, T1, TW, hasClampLimit, hasWeight, prepareScale1, outputOrigin, true>(
            u, scale, invScale, a, b, weight, clampLimit, alpha, bias, rows, storageCols, cols,
            outputOrigin ? (__ubuf__ T0*)origin.GetPhyAddr() : nullptr);
    }

    __aicore__ static inline void Quantize(const LocalTensor<T1>& y, const LocalTensor<float>& u,
                                           const LocalTensor<float>& invScale, uint16_t rows, uint32_t cols,
                                           uint32_t storageCols)
    {
        // Fixed-U byte comparison against the bound scale_alg=1 primitive is a
        // required device test. The layout matches the legacy conversion helper.
        (void)cols;
        VFProcessSwigluMxFp8Quant<T1>(y, u, invScale, rows, storageCols);
    }

    __aicore__ static inline void CopyY(const LocalTensor<T1>& local, const GlobalTensor<T1>& output, uint16_t rows,
                                        uint32_t validCols, uint32_t storageCols, uint32_t outputStride)
    {
        SwigluGroupQuantWithAttrs::CopyOutStridedRows(local, output, rows, validCols, storageCols, outputStride);
    }
};

template <typename T0, typename T1, typename T2, bool outputOrigin>
class SwigluMxQuantWithAttrsPerf {
public:
    using Policy = MxQuantWithAttrsPolicy<T0, T1, T2, outputOrigin>;
    using TilingData = typename Policy::TilingData;
    __aicore__ inline SwigluMxQuantWithAttrsPerf() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
                                GM_ADDR yOrigin, GM_ADDR workspace, const TilingData* tilingDataPtr, TPipe* pipePtr)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;
        (void)groupIndex;

        inputStride_ = Policy::InputStride(tilingData);
        outputStride_ = Policy::OutputStride(tilingData);
        scaleStride_ = Policy::ScaleStride(tilingData);
        rowFactor_ = Policy::RowFactor(tilingData);
        dFactor_ = Policy::DFactor(tilingData);
        dLoop_ = Policy::DLoop(tilingData);
        tailDFactor_ = Policy::TailDFactor(tilingData);

        xGm.SetGlobalBuffer((__gm__ T0*)x);
        if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) {
            yByteGm.SetGlobalBuffer((__gm__ int8_t*)y);
        } else {
            yGm.SetGlobalBuffer((__gm__ T1*)y);
        }
        scaleGm.SetGlobalBuffer((__gm__ T2*)scale);

        pipe->InitBufPool(tBufPool, Policy::UbSize(tilingData));
        usedCoreNums = tilingData->usedCoreCount;
        rowOfFormerBlock = tilingData->rowOfFormerBlock;
        rowOfTailBlock = tilingData->rowOfTailBlock;
        rowLoopOfFormerBlock = tilingData->rowLoopOfFormerBlock;
        rowLoopOfTailBlock = tilingData->rowLoopOfTailBlock;
        tailRowFactorOfFormerBlock = tilingData->tailRowFactorOfFormerBlock;
        tailRowFactorOfTailBlock = tilingData->tailRowFactorOfTailBlock;
        alpha_ = tilingData->alpha;
        bias_ = tilingData->bias;
        hasClampLimit_ = (tilingData->flags & (1U << 2)) != 0;
        clampLimit_ = tilingData->clampLimit;

        if (weight != nullptr) {
            hasWeight_ = true;
            weightGm.SetGlobalBuffer((__gm__ uint8_t*)weight);
            tBufPool.InitBuffer(weightQue, DOUBLE_BUFFER_NUM, RoundUp<uint8_t>(rowFactor_ * sizeof(float)));
        }
        if constexpr (outputOrigin) {
            yOriginGm.SetGlobalBuffer((__gm__ T0*)yOrigin);
            tBufPool.InitBuffer(yOriginQue, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T0>(dFactor_) * sizeof(T0));
        }

        tBufPool.InitBuffer(x0Que, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T0>(dFactor_) * sizeof(T0));
        tBufPool.InitBuffer(x1Que, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T0>(dFactor_) * sizeof(T0));
        if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) {
            tBufPool.InitBuffer(yByteQue, DOUBLE_BUFFER_NUM,
                                (rowFactor_ * RoundUp<int8_t>(CeilDiv(dFactor_, FP4_PACK_NUM)) + 128) *
                                    sizeof(int8_t));
            int64_t fp4ScaleCols = CeilDiv(dFactor_, MX_BLOCK_SIZE_MXFP4);
            tBufPool.InitBuffer(fp4InputBuf, (rowFactor_ * RoundUp<float>(dFactor_) + 256) * sizeof(float));
            tBufPool.InitBuffer(maxExpFp4Buf,
                                (rowFactor_ * fp4ScaleCols + 8) * sizeof(uint16_t));
            tBufPool.InitBuffer(invScaleFp4Buf,
                                (rowFactor_ * fp4ScaleCols + 8) * sizeof(uint16_t));
            fp4InputLocal = fp4InputBuf.template Get<float>();
            maxExpFp4Local = maxExpFp4Buf.template Get<uint16_t>();
            invScaleFp4Local = invScaleFp4Buf.template Get<uint16_t>();
        } else {
            tBufPool.InitBuffer(yQue, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T1>(dFactor_) * sizeof(T1));
        }
        // scale 在ub内连续写，拷出时采用Compact模式进行搬出
        int64_t scaleColNum = Policy::ScaleBufferCols(tilingData);
        if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) {
            tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM, RoundUp<T2>(rowFactor_ * scaleColNum) * sizeof(T2));
        } else {
            tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM, CeilDiv(rowFactor_ * scaleColNum, 64L) * 256);
        }

        tBufPool.InitBuffer(yFp32Buf, rowFactor_ * RoundUp<float>(dFactor_) * sizeof(float));
        tBufPool.InitBuffer(invScaleBuf,
                            rowFactor_ * RoundUp<float>(CeilDiv(dFactor_, BLOCK_SIZE / sizeof(float))) * sizeof(float));

        yFp32Local = yFp32Buf.template Get<float>();
        invScaleLocal = invScaleBuf.template Get<float>();

        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= usedCoreNums) {
            return;
        }
        int64_t curBlockIdx = GetBlockIdx();
        int64_t rowOuterLoop = (curBlockIdx == usedCoreNums - 1) ? rowLoopOfTailBlock : rowLoopOfFormerBlock;
        int64_t tailRowFactor = (curBlockIdx == usedCoreNums - 1) ? tailRowFactorOfTailBlock :
                                                                    tailRowFactorOfFormerBlock;
        int64_t x0GmBaseOffset = curBlockIdx * rowOfFormerBlock * inputStride_;
        int64_t x1GmBaseOffset = x0GmBaseOffset + outputStride_;
        int64_t yGmBaseOffset = curBlockIdx * rowOfFormerBlock * outputStride_;
        int64_t scaleGmBaseOffset = curBlockIdx * rowOfFormerBlock * scaleStride_;
        int64_t weightGmBaseOffset = curBlockIdx * rowOfFormerBlock;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : rowFactor_;
            // copy in weight
            if (hasWeight_) {
                const uint32_t weightBytes = tilingData->weightType == 2 ? sizeof(float) : sizeof(uint16_t);
                weightRawLocal = weightQue.template AllocTensor<uint8_t>();
                CopyIn(weightGm[(weightGmBaseOffset + rowOuterIdx * rowFactor_) * weightBytes], weightRawLocal, 1,
                       curRowFactor * weightBytes);
                weightQue.template EnQue(weightRawLocal);
                weightRawLocal = weightQue.template DeQue<uint8_t>();
            }

            for (int64_t dLoopIdx = 0; dLoopIdx < dLoop_; dLoopIdx++) {
                const bool isLastDLoop = dLoopIdx == dLoop_ - 1;
                int64_t curDFactor = isLastDLoop ? tailDFactor_ : dFactor_;
                int64_t scaleDFactor = Policy::ScaleCopyCols(tilingData, curDFactor, isLastDLoop);
                int64_t xBaseOffset = rowOuterIdx * rowFactor_ * inputStride_ + dLoopIdx * dFactor_;
                x0Local = x0Que.template AllocTensor<T0>();
                x1Local = x1Que.template AllocTensor<T0>();
                Policy::CopyInPaddedRows(xGm[x0GmBaseOffset + xBaseOffset], x0Local, inputStride_, curRowFactor,
                                         curDFactor, dFactor_);
                Policy::CopyInPaddedRows(xGm[x1GmBaseOffset + xBaseOffset], x1Local, inputStride_, curRowFactor,
                                         curDFactor, dFactor_);
                x0Que.template EnQue(x0Local);
                x0Local = x0Que.template DeQue<T0>();
                x1Que.template EnQue(x1Local);
                x1Local = x1Que.template DeQue<T0>();

                if constexpr (outputOrigin) {
                    yOriginLocal = yOriginQue.template AllocTensor<T0>();
                }

                scaleLocal = scaleQue.template AllocTensor<T2>();
                if (hasClampLimit_) {
                    if (hasWeight_) {
                        Prepare<true, true>(curRowFactor, curDFactor);
                    } else {
                        Prepare<true, false>(curRowFactor, curDFactor);
                    }
                } else {
                    if (hasWeight_) {
                        Prepare<false, true>(curRowFactor, curDFactor);
                    } else {
                        Prepare<false, false>(curRowFactor, curDFactor);
                    }
                }

                if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) {
                    const uint32_t fp4Blocks = CeilDiv(curDFactor, MX_BLOCK_SIZE_MXFP4);
                    // Pad each row to an even block count.  The packed row is then 32-byte aligned,
                    // and an odd logical block count naturally produces the required zero scale lane.
                    const uint32_t fp4BlocksPadded = (fp4Blocks + 1U) & ~1U;
                    const uint32_t fp4Cols = fp4BlocksPadded * MX_BLOCK_SIZE_MXFP4;
                    const uint32_t fp4Elements = curRowFactor * fp4Cols;
                    const uint32_t fp4ElementsAlign = CeilAlign(static_cast<int32_t>(fp4Elements), 256);
                    Duplicate<float>(fp4InputLocal, 0.0f, fp4ElementsAlign);
                    for (uint16_t row = 0; row < curRowFactor; ++row) {
                        Copy(fp4InputLocal[row * fp4Cols], yFp32Local[row * RoundUp<float>(dFactor_)], curDFactor);
                    }
                    PipeBarrier<PIPE_V>();
                    Duplicate<uint8_t>(scaleLocal.template ReinterpretCast<uint8_t>(), static_cast<uint8_t>(0),
                                       RoundUp<uint8_t>(curRowFactor * Policy::ScaleBufferCols(tilingData)));
                    yByteLocal = yByteQue.template AllocTensor<int8_t>();
                    if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value) {
                        SwigluGroupQuantWithAttrs::QuantizeFp32<fp4x2_e2m1_t>(
                            fp4InputLocal, maxExpFp4Local, invScaleFp4Local,
                            scaleLocal.template ReinterpretCast<uint8_t>(), yByteLocal, fp4Elements,
                            Fp4MaxExponent());
                    } else {
                        SwigluGroupQuantWithAttrs::QuantizeFp32<fp4x2_e1m2_t>(
                            fp4InputLocal, maxExpFp4Local, invScaleFp4Local,
                            scaleLocal.template ReinterpretCast<uint8_t>(), yByteLocal, fp4Elements,
                            Fp4MaxExponent());
                    }
                } else {
                    yLocal = yQue.template AllocTensor<T1>();
                    Policy::Quantize(yLocal, yFp32Local, invScaleLocal, curRowFactor, curDFactor, dFactor_);
                }

                x0Que.template FreeTensor(x0Local);
                x1Que.template FreeTensor(x1Local);

                if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) {
                    const int64_t outputByteStride = CeilDiv(outputStride_, FP4_PACK_NUM);
                    yByteQue.template EnQue(yByteLocal);
                    yByteLocal = yByteQue.template DeQue<int8_t>();
                    const int64_t validBytes = CeilDiv(curDFactor, FP4_PACK_NUM);
                    CopyOut(yByteLocal,
                            yByteGm[curBlockIdx * rowOfFormerBlock * outputByteStride +
                                    rowOuterIdx * rowFactor_ * outputByteStride +
                                    dLoopIdx * (dFactor_ / FP4_PACK_NUM)],
                            curRowFactor, validBytes, outputByteStride - validBytes);
                    yByteQue.template FreeTensor(yByteLocal);
                } else {
                    yQue.template EnQue(yLocal);
                    yLocal = yQue.template DeQue<T1>();
                    Policy::CopyY(yLocal,
                                  yGm[yGmBaseOffset + rowOuterIdx * rowFactor_ * outputStride_ + dLoopIdx * dFactor_],
                                  curRowFactor, curDFactor, dFactor_, outputStride_);
                    yQue.template FreeTensor(yLocal);
                }

                scaleQue.template EnQue(scaleLocal);
                scaleLocal = scaleQue.template DeQue<T2>();
                if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) {
                    const int64_t fp4Blocks = CeilDiv(curDFactor, PER_MX_FP16);
                    scaleDFactor = (fp4Blocks + 1) & ~1LL;
                    CopyOut<T2, AscendC::PaddingMode::Compact>(
                        scaleLocal,
                        scaleGm[scaleGmBaseOffset + rowOuterIdx * rowFactor_ * scaleStride_ +
                                dLoopIdx * CeilDiv(dFactor_, PER_MX_FP16)],
                        curRowFactor, scaleDFactor, scaleStride_ - scaleDFactor);
                } else {
                    CopyOut<T2, AscendC::PaddingMode::Compact>(
                        scaleLocal,
                        scaleGm[scaleGmBaseOffset + rowOuterIdx * rowFactor_ * scaleStride_ +
                                dLoopIdx * CeilDiv(dFactor_, PER_MX_FP16)],
                        curRowFactor, scaleDFactor, scaleStride_ - scaleDFactor);
                }
                scaleQue.template FreeTensor(scaleLocal);

                // Copy the pre-weight activation; quantization keeps weighted FP32 U.
                if constexpr (outputOrigin) {
                    int64_t yOriginGmBaseOffset = curBlockIdx * rowOfFormerBlock * outputStride_;
                    yOriginQue.template EnQue(yOriginLocal);
                    yOriginLocal = yOriginQue.template DeQue<T0>();
                    SwigluGroupQuantWithAttrs::CopyOutStridedRows(
                        yOriginLocal,
                        yOriginGm[yOriginGmBaseOffset + rowOuterIdx * rowFactor_ * outputStride_ + dLoopIdx * dFactor_],
                        curRowFactor, curDFactor, dFactor_, outputStride_);
                    yOriginQue.template FreeTensor(yOriginLocal);
                }
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightRawLocal);
            }
        }
    }

private:
    template <bool hasClamp, bool hasWeight>
    __aicore__ inline void Prepare(uint16_t rows, uint32_t cols)
    {
        if constexpr (!hasWeight) {
            Policy::template Prepare<hasClamp, false>(
                yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal, x0Local,
                x1Local, weightRawLocal.template ReinterpretCast<float>(), clampLimit_, alpha_, bias_, rows, cols,
                dFactor_);
        } else if (tilingData->weightType == 0) {
            Policy::template Prepare<hasClamp, true>(
                yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal, x0Local,
                x1Local, weightRawLocal.template ReinterpretCast<half>(), clampLimit_, alpha_, bias_, rows, cols,
                dFactor_);
        } else if (tilingData->weightType == 1) {
            Policy::template Prepare<hasClamp, true>(
                yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal, x0Local,
                x1Local, weightRawLocal.template ReinterpretCast<bfloat16_t>(), clampLimit_, alpha_, bias_, rows, cols,
                dFactor_);
        } else {
            Policy::template Prepare<hasClamp, true>(
                yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal, x0Local,
                x1Local, weightRawLocal.template ReinterpretCast<float>(), clampLimit_, alpha_, bias_, rows, cols,
                dFactor_);
        }
    }

    __aicore__ inline uint16_t Fp4MaxExponent() const
    {
        if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value) {
            return FP4_E2M1_BF16_MAX_EXP;
        }
        return FP4_E1M2_MAX_EXP;
    }

    TPipe* pipe;
    const TilingData* tilingData;
    GlobalTensor<T0> xGm;
    GlobalTensor<T1> yGm;
    GlobalTensor<int8_t> yByteGm;
    GlobalTensor<T2> scaleGm;
    GlobalTensor<uint8_t> weightGm;
    GlobalTensor<T0> yOriginGm;

    TQue<QuePosition::VECIN, 1> x0Que;
    TQue<QuePosition::VECIN, 1> x1Que;
    TQue<QuePosition::VECOUT, 1> yQue;
    TQue<QuePosition::VECOUT, 1> yByteQue;
    TQue<QuePosition::VECOUT, 1> scaleQue;
    TQue<QuePosition::VECIN, 1> weightQue;
    TQue<QuePosition::VECOUT, 1> yOriginQue;

    TBuf<QuePosition::VECCALC> yFp32Buf;
    TBuf<QuePosition::VECCALC> invScaleBuf;
    TBuf<QuePosition::VECCALC> fp4InputBuf;
    TBuf<QuePosition::VECCALC> maxExpFp4Buf;
    TBuf<QuePosition::VECCALC> invScaleFp4Buf;
    // Five double-buffered queues (including optional weight), two TBufs,
    // plus three FP4 scratch TBufs and the optional double-buffered origin.
    // TBufPool counts each buffer, not each queue; undersizing corrupts its metadata.
    static constexpr uint32_t kPoolBufferCount = 5 * DOUBLE_BUFFER_NUM + 2 +
        ((IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) ? 3 : 0) +
        (outputOrigin ? DOUBLE_BUFFER_NUM : 0);
    TBufPool<QuePosition::VECCALC, kPoolBufferCount> tBufPool;

    LocalTensor<T0> x0Local;
    LocalTensor<T0> x1Local;
    LocalTensor<T1> yLocal;
    LocalTensor<int8_t> yByteLocal;
    LocalTensor<T2> scaleLocal;
    LocalTensor<uint8_t> weightRawLocal;
    LocalTensor<T0> yOriginLocal;
    LocalTensor<float> yFp32Local;
    LocalTensor<float> invScaleLocal;
    LocalTensor<float> fp4InputLocal;
    LocalTensor<uint16_t> maxExpFp4Local;
    LocalTensor<uint16_t> invScaleFp4Local;

    float clampLimit_ = 448.0f;
    float alpha_ = 1.0f;
    float bias_ = 0.0f;
    bool hasWeight_ = false;
    bool hasClampLimit_ = false;

    int64_t inputStride_ = 0;
    int64_t outputStride_ = 0;
    int64_t scaleStride_ = 0;
    int64_t rowFactor_ = 0;
    int64_t dFactor_ = 0;
    int64_t dLoop_ = 0;
    int64_t tailDFactor_ = 0;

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
