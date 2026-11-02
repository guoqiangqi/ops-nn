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
 * \file situ_glu_group_kernel.h
 * \brief SituGluGroup Arch35 (Ascend 950) regbase VF kernel.
 *
 * y = beta * tanh(gate / beta) * sigmoid(gate) * up'  (up' = linear_beta * tanh(up / linear_beta)
 * when linear_beta > 0, else up), optionally scaled per row by weight and truncated to the first
 * realBs = min(sum(group_index), bs) rows.
 */

#ifndef SITU_GLU_GROUP_KERNEL_H
#define SITU_GLU_GROUP_KERNEL_H

#include "kernel_operator.h"

namespace SituGluGroupOp {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
constexpr int32_t BLOCK_SIZE = 32;
constexpr int32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t REPEAT_SIZE = 256;
constexpr uint16_t FOUR_UNFOLD = 4;

__aicore__ inline int32_t CeilDiv(int32_t a, int b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline int32_t CeilAlign(int32_t a, int b) { return CeilDiv(a, b) * b; }

template <typename T>
__aicore__ inline int32_t RoundUp(int32_t num)
{
    int32_t elemNum = BLOCK_SIZE / sizeof(T);
    return CeilAlign(num, elemNum);
}

// group_index (count mode) helpers, mirrored from swiglu_group_base.h: realBs = min(sum(group_index), bs).
template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexSmallVf(__ubuf__ T* yLocalAddr, __ubuf__ T* xLocalAddr, uint16_t curColNum,
                                                   uint16_t vlLen, uint16_t loopCount)
{
    RegTensor<T> x;
    RegTensor<T> sum;
    MaskReg pregMain = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(sum, static_cast<T>(0), pregMain);
    uint32_t sreg = curColNum;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = UpdateMask<T>(sreg);
        LoadAlign(x, xLocalAddr + i * vlLen);
        Adds(x, x, static_cast<T>(0), pregLoop);
        Add(sum, sum, x, pregMain);
    }
    Reduce<ReduceType::SUM>(sum, sum, pregMain);
    if (withUbReduce) {
        RegTensor<T> origin;
        LoadAlign(origin, yLocalAddr);
        Add(sum, sum, origin, pregMerge);
    }
    StoreAlign(yLocalAddr, sum, pregMerge);
}

template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexLargeVf(__ubuf__ T* yLocalAddr, __ubuf__ T* xLocalAddr, uint16_t vlLen,
                                                   uint16_t fourLoopCount, uint16_t tailLoopNum, uint32_t tailReminder)
{
    RegTensor<T> x0;
    RegTensor<T> x1;
    RegTensor<T> x2;
    RegTensor<T> x3;
    RegTensor<T> sum0;
    RegTensor<T> sum1;
    RegTensor<T> sum2;
    RegTensor<T> sum3;
    MaskReg pregMain = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(sum0, static_cast<T>(0), pregMain);
    Duplicate(sum1, static_cast<T>(0), pregMain);
    Duplicate(sum2, static_cast<T>(0), pregMain);
    Duplicate(sum3, static_cast<T>(0), pregMain);
    MaskReg pregLoop;
    for (uint16_t i = 0; i < fourLoopCount; i++) {
        LoadAlign(x0, xLocalAddr + i * FOUR_UNFOLD * vlLen);
        Add(sum0, sum0, x0, pregMain);
        LoadAlign(x1, xLocalAddr + (i * FOUR_UNFOLD + 1) * vlLen);
        Add(sum1, sum1, x1, pregMain);
        LoadAlign(x2, xLocalAddr + (i * FOUR_UNFOLD + 2) * vlLen);
        Add(sum2, sum2, x2, pregMain);
        LoadAlign(x3, xLocalAddr + (i * FOUR_UNFOLD + 3) * vlLen);
        Add(sum3, sum3, x3, pregMain);
    }
    uint32_t sreg = tailReminder;
    for (uint16_t i = 0; i < tailLoopNum; i++) {
        pregLoop = UpdateMask<T>(sreg);
        LoadAlign(x0, xLocalAddr + (fourLoopCount * FOUR_UNFOLD + i) * vlLen);
        Adds(x0, x0, static_cast<T>(0), pregLoop);
        Add(sum0, sum0, x0, pregMain);
    }
    Add(sum0, sum0, sum1, pregMain);
    Add(sum2, sum2, sum3, pregMain);
    Add(sum0, sum0, sum2, pregMain);
    Reduce<ReduceType::SUM>(sum0, sum0, pregMain);
    if (withUbReduce) {
        RegTensor<T> origin;
        LoadAlign(origin, yLocalAddr);
        Add(sum0, sum0, origin, pregMerge);
    }
    StoreAlign(yLocalAddr, sum0, pregMerge);
}

template <typename T, bool withUbReduce = false>
__aicore__ inline void VFProcessGroupIndex(const LocalTensor<T>& yLocal, const LocalTensor<T>& xLocal,
                                           uint16_t curColNum)
{
    __ubuf__ T* yLocalAddr = (__ubuf__ T*)yLocal.GetPhyAddr();
    __ubuf__ T* xLocalAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    uint16_t vlLen = REPEAT_SIZE / sizeof(T);
    uint16_t loopCount = CeilDiv(curColNum, vlLen);
    uint16_t fullBlocks = curColNum / vlLen;
    uint16_t fourLoopCount = fullBlocks / FOUR_UNFOLD;
    uint16_t tailLoopNum = loopCount - fourLoopCount * FOUR_UNFOLD;
    uint32_t tailReminder = curColNum - fourLoopCount * vlLen * FOUR_UNFOLD;
    if (loopCount < FOUR_UNFOLD) {
        AscendC::VF_CALL<VFProcessGroupIndexSmallVf<T, withUbReduce>>(yLocalAddr, xLocalAddr, curColNum, vlLen,
                                                                      loopCount);
    } else {
        AscendC::VF_CALL<VFProcessGroupIndexLargeVf<T, withUbReduce>>(yLocalAddr, xLocalAddr, vlLen, fourLoopCount,
                                                                      tailLoopNum, tailReminder);
    }
}

template <typename T>
__aicore__ inline void CopyIn(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor, const uint16_t nBurst,
                              const uint32_t copyLen, uint32_t srcStride = 0)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(inputTensor, inputGm, dataCoptExtParams, dataCopyPadExtParams);
}

__aicore__ inline void SetDefaultBlockTiling(const SituGluGroupTilingData* tilingData, int64_t& usedCoreNums,
                                             int64_t& rowOfFormerBlock, int64_t& rowOfTailBlock,
                                             int64_t& rowLoopOfFormerBlock, int64_t& rowLoopOfTailBlock,
                                             int64_t& tailRowFactorOfFormerBlock, int64_t& tailRowFactorOfTailBlock)
{
    rowOfFormerBlock = tilingData->rowOfFormerBlock;
    rowOfTailBlock = tilingData->rowOfTailBlock;
    rowLoopOfFormerBlock = tilingData->rowLoopOfFormerBlock;
    rowLoopOfTailBlock = tilingData->rowLoopOfTailBlock;
    tailRowFactorOfFormerBlock = tilingData->tailRowFactorOfFormerBlock;
    tailRowFactorOfTailBlock = tilingData->tailRowFactorOfTailBlock;
    usedCoreNums = GetBlockNum();
}

__aicore__ inline void SetGroupIndexBlockTiling(const SituGluGroupTilingData* tilingData, int64_t realBs,
                                                int64_t& usedCoreNums, int64_t& rowOfFormerBlock,
                                                int64_t& rowOfTailBlock, int64_t& rowLoopOfFormerBlock,
                                                int64_t& rowLoopOfTailBlock, int64_t& tailRowFactorOfFormerBlock,
                                                int64_t& tailRowFactorOfTailBlock)
{
    if (realBs <= 0) {
        usedCoreNums = 0;
        return;
    }

    rowOfFormerBlock = CeilDiv(realBs, static_cast<int64_t>(tilingData->coreNumAll));
    usedCoreNums = CeilDiv(realBs, rowOfFormerBlock) < tilingData->coreNumAll ? CeilDiv(realBs, rowOfFormerBlock) :
                                                                                tilingData->coreNumAll;
    rowOfTailBlock = realBs - (usedCoreNums - 1) * rowOfFormerBlock;

    rowLoopOfFormerBlock = CeilDiv(rowOfFormerBlock, tilingData->rowFactor);
    rowLoopOfTailBlock = CeilDiv(rowOfTailBlock, tilingData->rowFactor);
    tailRowFactorOfFormerBlock = rowOfFormerBlock % tilingData->rowFactor == 0 ?
                                     tilingData->rowFactor :
                                     rowOfFormerBlock % tilingData->rowFactor;
    tailRowFactorOfTailBlock = rowOfTailBlock % tilingData->rowFactor == 0 ? tilingData->rowFactor :
                                                                             rowOfTailBlock % tilingData->rowFactor;
}

template <typename TBufPoolType>
__aicore__ inline void ProcessGroupIndexTiling(GM_ADDR groupIndex, const SituGluGroupTilingData* tilingData,
                                               TBufPoolType& tBufPool, TQue<QuePosition::VECIN, 1>& groupIndexQue,
                                               TBuf<QuePosition::VECCALC>& groupIndexSumBuf,
                                               GlobalTensor<int64_t>& groupIndexGm, LocalTensor<int64_t>& groupSumLocal,
                                               bool& hasGroupIndex, int64_t& usedCoreNums, int64_t& rowOfFormerBlock,
                                               int64_t& rowOfTailBlock, int64_t& rowLoopOfFormerBlock,
                                               int64_t& rowLoopOfTailBlock, int64_t& tailRowFactorOfFormerBlock,
                                               int64_t& tailRowFactorOfTailBlock)
{
    if (groupIndex == nullptr) {
        SetDefaultBlockTiling(tilingData, usedCoreNums, rowOfFormerBlock, rowOfTailBlock, rowLoopOfFormerBlock,
                              rowLoopOfTailBlock, tailRowFactorOfFormerBlock, tailRowFactorOfTailBlock);
        return;
    }

    hasGroupIndex = true;
    groupIndexGm.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
    tBufPool.InitBuffer(groupIndexQue, DOUBLE_BUFFER_NUM, RoundUp<int64_t>(tilingData->gFactor) * sizeof(int64_t));
    tBufPool.InitBuffer(groupIndexSumBuf, BLOCK_SIZE);
    groupSumLocal = groupIndexSumBuf.Get<int64_t>();
    for (int64_t idx = 0; idx < tilingData->gLoop; idx++) {
        int64_t curGFactor = (idx == tilingData->gLoop - 1) ? tilingData->tailGFactor : tilingData->gFactor;
        LocalTensor<int64_t> groupIndexLocal = groupIndexQue.template AllocTensor<int64_t>();
        CopyIn(groupIndexGm[idx * tilingData->gFactor], groupIndexLocal, 1, curGFactor);
        groupIndexQue.template EnQue(groupIndexLocal);
        groupIndexLocal = groupIndexQue.template DeQue<int64_t>();
        if (idx == 0) {
            VFProcessGroupIndex<int64_t, false>(groupSumLocal, groupIndexLocal, curGFactor);
        } else {
            VFProcessGroupIndex<int64_t, true>(groupSumLocal, groupIndexLocal, curGFactor);
        }
        groupIndexQue.template FreeTensor(groupIndexLocal);
    }
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
    int64_t groupSum = groupSumLocal.GetValue(0);
    int64_t realBs = groupSum > tilingData->dimBatchSize ? tilingData->dimBatchSize : groupSum;
    SetGroupIndexBlockTiling(tilingData, realBs, usedCoreNums, rowOfFormerBlock, rowOfTailBlock, rowLoopOfFormerBlock,
                             rowLoopOfTailBlock, tailRowFactorOfFormerBlock, tailRowFactorOfTailBlock);
    tBufPool.Reset();
}

template <typename T, AscendC::PaddingMode mode = AscendC::PaddingMode::Normal>
__aicore__ inline void CopyOut(const LocalTensor<T>& outputTensor, const GlobalTensor<T>& outputGm,
                               const uint16_t nBurst, const uint32_t copyLen, uint32_t dstStride = 0)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = nBurst;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = dstStride * sizeof(T);
    DataCopyPad<T, mode>(outputGm, outputTensor, dataCopyParams);
}

template <typename T>
class SituGluGroupKernel {
public:
    __aicore__ inline SituGluGroupKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y,
                                const SituGluGroupTilingData* tilingDataPtr, TPipe* pipePtr)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;

        xGm.SetGlobalBuffer((__gm__ T*)x);
        yGm.SetGlobalBuffer((__gm__ T*)y);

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

        tBufPool.InitBuffer(gateQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T>(tilingData->dFactor) * sizeof(T));
        tBufPool.InitBuffer(upQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T>(tilingData->dFactor) * sizeof(T));
        tBufPool.InitBuffer(yQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T>(tilingData->dFactor) * sizeof(T));
        hasLinearBeta_ = (tilingData->linearBeta > 0.0f);
        // activateLeft == 1: gate is the front half [0, splitD); otherwise gate is the back half.
        gateHalfOffset_ = (tilingData->activateLeft == 1) ? 0 : tilingData->splitD;
        upHalfOffset_ = (tilingData->activateLeft == 1) ? tilingData->splitD : 0;

        // fp32 scratch for the classic adv_api activation (per-row extent = aligned dFactor).
        int64_t scratchElems = RoundUp<T>(tilingData->dFactor) * static_cast<int64_t>(sizeof(float));
        if constexpr (!IsSameType<T, float>::value) {
            tBufPool.InitBuffer(gateFBuf, scratchElems);
            tBufPool.InitBuffer(upFBuf, scratchElems);
            tBufPool.InitBuffer(yFBuf, scratchElems);
        }
        tBufPool.InitBuffer(tmp1Buf, scratchElems);
        tBufPool.InitBuffer(tmp2Buf, scratchElems);
    }

    __aicore__ inline void Process()
    {
        if (tilingData->dimBatchSize == 0 || tilingData->splitD == 0) {
            // Empty input (zero row count or zero cut-dim extent): nothing to compute.
            return;
        }
        if (GetBlockIdx() >= usedCoreNums) {
            return;
        }
        int64_t curBlockIdx = GetBlockIdx();
        int64_t rowOuterLoop = (curBlockIdx == usedCoreNums - 1) ? rowLoopOfTailBlock : rowLoopOfFormerBlock;
        int64_t tailRowFactor = (curBlockIdx == usedCoreNums - 1) ? tailRowFactorOfTailBlock :
                                                                    tailRowFactorOfFormerBlock;
        int64_t rowGmBase = curBlockIdx * rowOfFormerBlock;
        int64_t gateGmBaseOffset = rowGmBase * tilingData->dim2H + gateHalfOffset_;
        int64_t upGmBaseOffset = rowGmBase * tilingData->dim2H + upHalfOffset_;
        int64_t yGmBaseOffset = rowGmBase * tilingData->splitD;
        int64_t weightGmBaseOffset = rowGmBase;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : tilingData->rowFactor;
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
                int64_t xBaseOffset = rowOuterIdx * tilingData->rowFactor * tilingData->dim2H +
                                      dLoopIdx * tilingData->dFactor;
                gateLocal = gateQue.template AllocTensor<T>();
                CopyIn(xGm[gateGmBaseOffset + xBaseOffset], gateLocal, curRowFactor, curDFactor,
                       tilingData->dim2H - curDFactor);
                gateQue.template EnQue(gateLocal);
                gateLocal = gateQue.template DeQue<T>();

                upLocal = upQue.template AllocTensor<T>();
                CopyIn(xGm[upGmBaseOffset + xBaseOffset], upLocal, curRowFactor, curDFactor,
                       tilingData->dim2H - curDFactor);
                upQue.template EnQue(upLocal);
                upLocal = upQue.template DeQue<T>();

                yLocal = yQue.template AllocTensor<T>();

                ComputeClassic(yLocal, gateLocal, upLocal, weightLocal, curRowFactor, curDFactor);

                gateQue.template FreeTensor(gateLocal);
                upQue.template FreeTensor(upLocal);

                yQue.template EnQue(yLocal);
                yLocal = yQue.template DeQue<T>();
                CopyOut(yLocal,
                        yGm[yGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                            dLoopIdx * tilingData->dFactor],
                        curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                yQue.template FreeTensor(yLocal);
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightLocal);
            }
        }
    }

    // Classic adv_api activation path (the same library Tanh/Sigmoid the A2 situ_glu kernel uses).
    // situ_a = beta * tanh(gate / beta) * sigmoid(gate); y = situ_a * up' where
    // up' = alpha * tanh(up / alpha) when linear_beta > 0, else up. Computed in fp32.
    __aicore__ inline void SituCoreClassic(const LocalTensor<float>& gate, const LocalTensor<float>& up,
                                           const LocalTensor<float>& t1, const LocalTensor<float>& t2,
                                           const LocalTensor<float>& y, uint32_t n, float invBeta, float beta,
                                           float invAlpha, float alpha)
    {
        AscendC::Muls(t1, gate, invBeta, n);
        AscendC::Tanh(t1, t1, n);
        AscendC::Muls(t1, t1, beta, n);
        AscendC::Sigmoid(t2, gate, n);
        AscendC::Mul(y, t1, t2, n);
        AscendC::PipeBarrier<PIPE_V>();
        if (hasLinearBeta_) {
            AscendC::Muls(t1, up, invAlpha, n);
            AscendC::Tanh(t1, t1, n);
            AscendC::Muls(t1, t1, alpha, n);
            AscendC::Mul(y, y, t1, n);
        } else {
            AscendC::Mul(y, y, up, n);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeClassic(LocalTensor<T>& yLocal, LocalTensor<T>& gateLocal, LocalTensor<T>& upLocal,
                                          LocalTensor<float>& weightLocal, int64_t curRowFactor, int64_t curDFactor)
    {
        uint32_t n = static_cast<uint32_t>(curDFactor);
        int64_t rowStride = RoundUp<T>(curDFactor);
        float beta = tilingData->beta;
        float alpha = tilingData->linearBeta;
        float invBeta = 1.0f / beta;
        float invAlpha = hasLinearBeta_ ? (1.0f / alpha) : 0.0f;
        LocalTensor<float> t1 = tmp1Buf.template Get<float>();
        LocalTensor<float> t2 = tmp2Buf.template Get<float>();
        if (hasWeight_) {
            // weight is a per-row scalar read via GetValue (scalar pipe); barrier so the
            // DataCopyPad (MTE) write is visible to scalar reads (same as gelu_quant per-tensor).
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if constexpr (IsSameType<T, float>::value) {
            for (int64_t r = 0; r < curRowFactor; r++) {
                int64_t off = r * rowStride;
                LocalTensor<float> gateRow = gateLocal[off];
                LocalTensor<float> upRow = upLocal[off];
                LocalTensor<float> yRow = yLocal[off];
                SituCoreClassic(gateRow, upRow, t1, t2, yRow, n, invBeta, beta, invAlpha, alpha);
                if (hasWeight_) {
                    float w = weightLocal.GetValue(r);
                    AscendC::Muls(yRow, yRow, w, n);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        } else {
            LocalTensor<float> gateF = gateFBuf.template Get<float>();
            LocalTensor<float> upF = upFBuf.template Get<float>();
            LocalTensor<float> yF = yFBuf.template Get<float>();
            for (int64_t r = 0; r < curRowFactor; r++) {
                int64_t off = r * rowStride;
                LocalTensor<T> gateRow = gateLocal[off];
                LocalTensor<T> upRow = upLocal[off];
                LocalTensor<T> yRow = yLocal[off];
                AscendC::Cast(gateF, gateRow, AscendC::RoundMode::CAST_NONE, n);
                AscendC::Cast(upF, upRow, AscendC::RoundMode::CAST_NONE, n);
                AscendC::PipeBarrier<PIPE_V>();
                SituCoreClassic(gateF, upF, t1, t2, yF, n, invBeta, beta, invAlpha, alpha);
                if (hasWeight_) {
                    float w = weightLocal.GetValue(r);
                    AscendC::Muls(yF, yF, w, n);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if constexpr (IsSameType<T, bfloat16_t>::value) {
                    AscendC::Cast(yRow, yF, AscendC::RoundMode::CAST_RINT, n);
                } else {
                    AscendC::Cast(yRow, yF, AscendC::RoundMode::CAST_NONE, n);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
    }

private:
    TPipe* pipe;
    const SituGluGroupTilingData* tilingData;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<int64_t> groupIndexGm;

    TQue<QuePosition::VECIN, 1> gateQue;
    TQue<QuePosition::VECIN, 1> upQue;
    TQue<QuePosition::VECOUT, 1> yQue;
    TQue<QuePosition::VECIN, 1> weightQue;

    TQue<QuePosition::VECIN, 1> groupIndexQue;
    TBuf<QuePosition::VECCALC> groupIndexSumBuf;
    // fp32 scratch for the classic adv_api activation path (per-row, no double buffer).
    TBuf<QuePosition::VECCALC> gateFBuf;
    TBuf<QuePosition::VECCALC> upFBuf;
    TBuf<QuePosition::VECCALC> yFBuf;
    TBuf<QuePosition::VECCALC> tmp1Buf;
    TBuf<QuePosition::VECCALC> tmp2Buf;
    TBufPool<QuePosition::VECCALC, 16> tBufPool;

    LocalTensor<T> gateLocal;
    LocalTensor<T> upLocal;
    LocalTensor<T> yLocal;
    LocalTensor<float> weightLocal;

    LocalTensor<int64_t> groupIndexLocal;
    LocalTensor<int64_t> groupSumLocal;

    bool hasWeight_ = false;
    bool hasLinearBeta_ = false;
    int64_t gateHalfOffset_ = 0;
    int64_t upHalfOffset_ = 0;

    bool hasGroupIndex_ = false;
    int64_t tailRowFactorOfTailBlock = 0;
    int64_t tailRowFactorOfFormerBlock = 0;
    int64_t rowLoopOfTailBlock = 0;
    int64_t rowLoopOfFormerBlock = 0;
    int64_t usedCoreNums = 0;
    int64_t rowOfFormerBlock = 0;
    int64_t rowOfTailBlock = 0;
};

} // namespace SituGluGroupOp

#endif // SITU_GLU_GROUP_KERNEL_H
