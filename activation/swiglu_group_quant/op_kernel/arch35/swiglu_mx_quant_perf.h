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
#ifndef SWIGLU_GROUP_QUANT_V2_COMPILE
#include "swiglu_mx_quant_policy.h"
#endif

namespace SwigluGroupQuant {
using namespace AscendC;
#ifdef SWIGLU_GROUP_QUANT_V2_COMPILE
template <typename T0, typename T1, typename T2, bool outputOrigin, typename Policy>
#else
template <typename T0, typename T1, typename T2, bool outputOrigin,
          typename Policy = LegacyMxPolicy<T0, T1, T2, outputOrigin> >
#endif
class SwigluMxQuantPerf {
public:
    using TilingData = typename Policy::TilingData;
    __aicore__ inline SwigluMxQuantPerf() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
                                GM_ADDR yOrigin, GM_ADDR workspace, const TilingData* tilingDataPtr, TPipe* pipePtr)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;

        inputStride_ = Policy::InputStride(tilingData);
        outputStride_ = Policy::OutputStride(tilingData);
        scaleStride_ = Policy::ScaleStride(tilingData);
        rowFactor_ = Policy::RowFactor(tilingData);
        dFactor_ = Policy::DFactor(tilingData);
        dLoop_ = Policy::DLoop(tilingData);
        tailDFactor_ = Policy::TailDFactor(tilingData);

        xGm.SetGlobalBuffer((__gm__ T0*)x);
        yGm.SetGlobalBuffer((__gm__ T1*)y);
        scaleGm.SetGlobalBuffer((__gm__ T2*)scale);

        pipe->InitBufPool(tBufPool, Policy::UbSize(tilingData));
        if constexpr (Policy::kIsV2) {
            hasGroupIndex_ = Policy::HasGroup(tilingData);
            if (hasGroupIndex_) {
                groupIndexGm.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
            }
            usedCoreNums = tilingData->usedCoreCount;
            rowOfFormerBlock = tilingData->rowOfFormerBlock;
            rowOfTailBlock = tilingData->rowOfTailBlock;
            rowLoopOfFormerBlock = tilingData->rowLoopOfFormerBlock;
            rowLoopOfTailBlock = tilingData->rowLoopOfTailBlock;
            tailRowFactorOfFormerBlock = tilingData->tailRowFactorOfFormerBlock;
            tailRowFactorOfTailBlock = tilingData->tailRowFactorOfTailBlock;
            alpha_ = tilingData->alpha;
            bias_ = tilingData->bias;
            interleaved_ = (tilingData->flags & (1U << 3)) != 0;
            hasClampLimit_ = (tilingData->flags & (1U << 2)) != 0;
            clampLimit_ = tilingData->clampLimit;
        } else {
            ProcessGroupIndexTiling(groupIndex, tilingData, tBufPool, groupIndexQue, groupIndexSumBuf, groupIndexGm,
                                    groupSumLocal, hasGroupIndex_, usedCoreNums, rowOfFormerBlock, rowOfTailBlock,
                                    rowLoopOfFormerBlock, rowLoopOfTailBlock, tailRowFactorOfFormerBlock,
                                    tailRowFactorOfTailBlock);
        }

        if (weight != nullptr) {
            hasWeight_ = true;
            weightGm.SetGlobalBuffer((__gm__ float*)weight);
            tBufPool.InitBuffer(weightQue, DOUBLE_BUFFER_NUM, RoundUp<float>(rowFactor_) * sizeof(float));
        }
        if constexpr (outputOrigin) {
            yOriginGm.SetGlobalBuffer((__gm__ T0*)yOrigin);
            tBufPool.InitBuffer(yOriginQue, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T0>(dFactor_) * sizeof(T0));
        }

        tBufPool.InitBuffer(x0Que, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T0>(dFactor_) * sizeof(T0));
        tBufPool.InitBuffer(x1Que, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T0>(dFactor_) * sizeof(T0));
        if constexpr (Policy::kIsV2) {
            if (interleaved_) {
                tBufPool.InitBuffer(rawInputQue, DOUBLE_BUFFER_NUM,
                                    rowFactor_ * RoundUp<T0>(2 * dFactor_) * sizeof(T0));
            }
        }
        tBufPool.InitBuffer(yQue, DOUBLE_BUFFER_NUM, rowFactor_ * RoundUp<T1>(dFactor_) * sizeof(T1));
        // scale 在ub内连续写，拷出时采用Compact模式进行搬出
        int64_t scaleColNum = Policy::ScaleBufferCols(tilingData);
        tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM, RoundUp<T2>(rowFactor_ * scaleColNum) * sizeof(T2));

        tBufPool.InitBuffer(yFp32Buf, rowFactor_ * RoundUp<float>(dFactor_) * sizeof(float));
        tBufPool.InitBuffer(invScaleBuf,
                            rowFactor_ * RoundUp<float>(CeilDiv(dFactor_, BLOCK_SIZE / sizeof(float))) * sizeof(float));

        yFp32Local = yFp32Buf.template Get<float>();
        invScaleLocal = invScaleBuf.template Get<float>();

        if constexpr (!Policy::kIsV2) {
            hasClampLimit_ = (tilingData->hasClampLimit == 1);
            hasRoundScale_ = (tilingData->roundScale == 1);
            clampLimit_ = tilingData->clampLimit;
        }
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }

    __aicore__ inline void Process()
    {
        if constexpr (Policy::kIsV2) {
            if (!ValidateV2Groups()) {
                return;
            }
        } else if (tilingData->bs == 0 || tilingData->splitD == 0) {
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
        int64_t x0GmBaseOffset = curBlockIdx * rowOfFormerBlock * inputStride_;
        int64_t x1GmBaseOffset = x0GmBaseOffset + outputStride_;
        int64_t yGmBaseOffset = curBlockIdx * rowOfFormerBlock * outputStride_;
        int64_t scaleGmBaseOffset = curBlockIdx * rowOfFormerBlock * scaleStride_;
        int64_t weightGmBaseOffset = curBlockIdx * rowOfFormerBlock;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : rowFactor_;
            // copy in weight
            if (hasWeight_) {
                weightLocal = weightQue.template AllocTensor<float>();
                CopyIn(weightGm[weightGmBaseOffset + rowOuterIdx * rowFactor_], weightLocal, 1, curRowFactor);
                weightQue.template EnQue(weightLocal);
                weightLocal = weightQue.template DeQue<float>();
            }

            for (int64_t dLoopIdx = 0; dLoopIdx < dLoop_; dLoopIdx++) {
                const bool isLastDLoop = dLoopIdx == dLoop_ - 1;
                int64_t curDFactor = isLastDLoop ? tailDFactor_ : dFactor_;
                int64_t scaleDFactor = Policy::ScaleCopyCols(tilingData, curDFactor, isLastDLoop);
                int64_t xBaseOffset = rowOuterIdx * rowFactor_ * inputStride_ + dLoopIdx * dFactor_;
                x0Local = x0Que.template AllocTensor<T0>();
                if constexpr (Policy::kIsV2) {
                    x1Local = x1Que.template AllocTensor<T0>();
                    if (interleaved_) {
                        rawInputLocal = rawInputQue.template AllocTensor<T0>();
                        const int64_t rawOffset = rowOuterIdx * rowFactor_ * inputStride_ + 2 * dLoopIdx * dFactor_;
                        Policy::CopyInPaddedRows(xGm[x0GmBaseOffset + rawOffset], rawInputLocal, inputStride_,
                                                 curRowFactor, 2 * curDFactor, 2 * dFactor_);
                        rawInputQue.template EnQue(rawInputLocal);
                        rawInputLocal = rawInputQue.template DeQue<T0>();
                        Policy::Deinterleave(rawInputLocal, x0Local, x1Local, curRowFactor, dFactor_);
                        rawInputQue.template FreeTensor(rawInputLocal);
                    } else {
                        Policy::CopyInPaddedRows(xGm[x0GmBaseOffset + xBaseOffset], x0Local, inputStride_, curRowFactor,
                                                 curDFactor, dFactor_);
                        Policy::CopyInPaddedRows(xGm[x1GmBaseOffset + xBaseOffset], x1Local, inputStride_, curRowFactor,
                                                 curDFactor, dFactor_);
                    }
                    x0Que.template EnQue(x0Local);
                    x0Local = x0Que.template DeQue<T0>();
                    x1Que.template EnQue(x1Local);
                    x1Local = x1Que.template DeQue<T0>();
                } else {
                    CopyIn(xGm[x0GmBaseOffset + xBaseOffset], x0Local, curRowFactor, curDFactor,
                           inputStride_ - curDFactor);
                    x0Que.template EnQue(x0Local);
                    x0Local = x0Que.template DeQue<T0>();

                    // Preserve the original Legacy allocation/enqueue order.
                    x1Local = x1Que.template AllocTensor<T0>();
                    CopyIn(xGm[x1GmBaseOffset + xBaseOffset], x1Local, curRowFactor, curDFactor,
                           inputStride_ - curDFactor);
                    x1Que.template EnQue(x1Local);
                    x1Local = x1Que.template DeQue<T0>();
                }

                if constexpr (outputOrigin) {
                    yOriginLocal = yOriginQue.template AllocTensor<T0>();
                }

                yLocal = yQue.template AllocTensor<T1>();
                scaleLocal = scaleQue.template AllocTensor<T2>();
                if (hasClampLimit_) {
                    if (hasWeight_) {
                        Policy::template Prepare<true, true>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, alpha_, bias_, curRowFactor, curDFactor,
                            dFactor_, interleaved_);
                    } else {
                        Policy::template Prepare<true, false>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, alpha_, bias_, curRowFactor, curDFactor,
                            dFactor_, interleaved_);
                    }
                } else {
                    if (hasWeight_) {
                        Policy::template Prepare<false, true>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, alpha_, bias_, curRowFactor, curDFactor,
                            dFactor_, interleaved_);
                    } else {
                        Policy::template Prepare<false, false>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, alpha_, bias_, curRowFactor, curDFactor,
                            dFactor_, interleaved_);
                    }
                }

                Policy::Quantize(yLocal, yFp32Local, invScaleLocal, curRowFactor, curDFactor, dFactor_);

                x0Que.template FreeTensor(x0Local);
                x1Que.template FreeTensor(x1Local);

                yQue.template EnQue(yLocal);
                yLocal = yQue.template DeQue<T1>();
                Policy::CopyY(yLocal,
                              yGm[yGmBaseOffset + rowOuterIdx * rowFactor_ * outputStride_ + dLoopIdx * dFactor_],
                              curRowFactor, curDFactor, dFactor_, outputStride_);
                yQue.template FreeTensor(yLocal);

                scaleQue.template EnQue(scaleLocal);
                scaleLocal = scaleQue.template DeQue<T2>();
                CopyOut<T2, AscendC::PaddingMode::Compact>(
                    scaleLocal,
                    scaleGm[scaleGmBaseOffset + rowOuterIdx * rowFactor_ * scaleStride_ +
                            dLoopIdx * CeilDiv(dFactor_, PER_MX_FP16)],
                    curRowFactor, scaleDFactor, scaleStride_ - scaleDFactor);
                scaleQue.template FreeTensor(scaleLocal);

                // copy yOrigin to gm
                if constexpr (outputOrigin) {
                    int64_t yOriginGmBaseOffset = curBlockIdx * rowOfFormerBlock * outputStride_;
                    yOriginQue.template EnQue(yOriginLocal);
                    yOriginLocal = yOriginQue.template DeQue<T0>();
                    CopyOut(
                        yOriginLocal,
                        yOriginGm[yOriginGmBaseOffset + rowOuterIdx * rowFactor_ * outputStride_ + dLoopIdx * dFactor_],
                        curRowFactor, curDFactor, outputStride_ - curDFactor);
                    yOriginQue.template FreeTensor(yOriginLocal);
                }
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightLocal);
            }
        }
    }

private:
    __aicore__ inline bool ValidateV2Groups()
    {
        if constexpr (!Policy::kIsV2) {
            return true;
        }
        if (!hasGroupIndex_) {
            return Policy::Keep(tilingData) > 0;
        }
        int64_t prefix = 0;
        for (int64_t i = 0; i < Policy::GroupCount(tilingData); ++i) {
            const int64_t count = groupIndexGm.GetValue(i);
            if (count < 0 || count > Policy::Keep(tilingData) - prefix) {
                return false;
            }
            prefix += count;
        }
        return prefix == Policy::Keep(tilingData);
    }

    TPipe* pipe;
    const TilingData* tilingData;
    GlobalTensor<T0> xGm;
    GlobalTensor<T1> yGm;
    GlobalTensor<T2> scaleGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<T0> yOriginGm;
    GlobalTensor<int64_t> groupIndexGm;

    TQue<QuePosition::VECIN, 1> x0Que;
    TQue<QuePosition::VECIN, 1> x1Que;
    TQue<QuePosition::VECIN, 1> rawInputQue;
    TQue<QuePosition::VECOUT, 1> yQue;
    TQue<QuePosition::VECOUT, 1> scaleQue;
    TQue<QuePosition::VECIN, 1> weightQue;
    TQue<QuePosition::VECOUT, 1> yOriginQue;

    TQue<QuePosition::VECIN, 1> groupIndexQue;
    TBuf<QuePosition::VECCALC> groupIndexSumBuf;
    TBuf<QuePosition::VECCALC> yFp32Buf;
    TBuf<QuePosition::VECCALC> invScaleBuf;
    static constexpr uint8_t TBUF_POOL_SIZE = Policy::kIsV2 ? 13 : 12;
    TBufPool<QuePosition::VECCALC, TBUF_POOL_SIZE> tBufPool;

    LocalTensor<T0> x0Local;
    LocalTensor<T0> x1Local;
    LocalTensor<T0> rawInputLocal;
    LocalTensor<T1> yLocal;
    LocalTensor<T2> scaleLocal;
    LocalTensor<float> weightLocal;
    LocalTensor<T0> yOriginLocal;
    LocalTensor<float> yFp32Local;
    LocalTensor<float> invScaleLocal;

    LocalTensor<int64_t> groupIndexLocal;
    LocalTensor<int64_t> groupSumLocal;

    float clampLimit_ = 448.0f;
    float alpha_ = 1.0f;
    float bias_ = 0.0f;
    bool interleaved_ = false;
    bool hasWeight_ = false;
    bool hasRoundScale_ = false;
    bool hasClampLimit_ = false;

    int64_t inputStride_ = 0;
    int64_t outputStride_ = 0;
    int64_t scaleStride_ = 0;
    int64_t rowFactor_ = 0;
    int64_t dFactor_ = 0;
    int64_t dLoop_ = 0;
    int64_t tailDFactor_ = 0;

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
