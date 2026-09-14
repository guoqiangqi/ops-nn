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
 * \file swiglu_mx_quant_v2_perf.h
 * \brief
 */

#ifndef OPS_NN_SWIGLU_MX_QUANT_V2_PERF_H
#define OPS_NN_SWIGLU_MX_QUANT_V2_PERF_H

#include "kernel_operator.h"
#include "swiglu_group_quant_base.h"
#include "swiglu_group_quant_v2_fp4.h"
#include "swiglu_group_quant_v2_policy.h"

namespace SwigluGroupQuant {
using namespace AscendC;
template <typename T0, typename T1, typename T2, bool outputOrigin>
class SwigluMxQuantV2Perf {
public:
    using Policy = V2MxPolicy<T0, T1, T2, outputOrigin>;
    using TilingData = typename Policy::TilingData;
    __aicore__ inline SwigluMxQuantV2Perf() {}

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
        if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value) {
            yByteGm.SetGlobalBuffer((__gm__ int8_t*)y);
        } else {
            yGm.SetGlobalBuffer((__gm__ T1*)y);
        }
        scaleGm.SetGlobalBuffer((__gm__ T2*)scale);

        pipe->InitBufPool(tBufPool, Policy::UbSize(tilingData));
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
        if (!ResolveV2Groups()) {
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
                        SwigluGroupQuantV2Kernel::QuantizeFp32<fp4x2_e2m1_t>(
                            fp4InputLocal, maxExpFp4Local, invScaleFp4Local,
                            scaleLocal.template ReinterpretCast<uint8_t>(), yByteLocal, fp4Elements,
                            Fp4MaxExponent());
                    } else {
                        SwigluGroupQuantV2Kernel::QuantizeFp32<fp4x2_e1m2_t>(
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
                    SwigluGroupQuantV2Kernel::CopyOutStridedRows(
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

    __aicore__ inline bool ResolveV2Groups()
    {
        if (!hasGroupIndex_) {
            return Policy::Keep(tilingData) > 0;
        }
        int64_t prefix = 0;
        for (int64_t i = 0; i < Policy::GroupCount(tilingData); ++i) {
            const int64_t count = groupIndexGm.GetValue(i);
            if (count < 0 || count > tilingData->t - prefix) {
                return false;
            }
            prefix += count;
        }
        if (prefix <= 0 || prefix > tilingData->t) {
            return false;
        }
        rowOfFormerBlock = CeilDiv(prefix, static_cast<int64_t>(tilingData->usedCoreCount));
        usedCoreNums = CeilDiv(prefix, rowOfFormerBlock);
        rowOfTailBlock = prefix - (usedCoreNums - 1) * rowOfFormerBlock;
        rowLoopOfFormerBlock = CeilDiv(rowOfFormerBlock, rowFactor_);
        rowLoopOfTailBlock = CeilDiv(rowOfTailBlock, rowFactor_);
        tailRowFactorOfFormerBlock = rowOfFormerBlock % rowFactor_ == 0 ? rowFactor_ : rowOfFormerBlock % rowFactor_;
        tailRowFactorOfTailBlock = rowOfTailBlock % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock % rowFactor_;
        return true;
    }

    TPipe* pipe;
    const TilingData* tilingData;
    GlobalTensor<T0> xGm;
    GlobalTensor<T1> yGm;
    GlobalTensor<int8_t> yByteGm;
    GlobalTensor<T2> scaleGm;
    GlobalTensor<uint8_t> weightGm;
    GlobalTensor<T0> yOriginGm;
    GlobalTensor<int64_t> groupIndexGm;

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
