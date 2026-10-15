/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_ar_reduce_common.h
 * \brief group_norm_grad NC->C AR reduce 公共kernel（stage4 提取件）
 * 从 GroupNormGradMixBase 的 stage2Mode1 路径完整复制提取，仅作为新增件
 * 供 c_per_g 模板使用，不改变原有模板代码。
 * 输入workspace为 [reduceNCnt][C] 的fp32数据，沿N轴AR reduce得到 [C] 输出。
 */
#ifndef GROUP_NORM_GRAD_AR_REDUCE_COMMON_H
#define GROUP_NORM_GRAD_AR_REDUCE_COMMON_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"

namespace GroupNormGrad {
using namespace AscendC;

// stage4：NC reduce成C 的AR reduce公共kernel，按ar_reduce_common tiling切分
template <typename U>
class GroupNormGradArReduceCommon : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradArReduceCommon() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradArReduceCommon(){};

    // 解析tiling并初始化buffer（每stage调用一次，调用前需保证pipe已Reset）
    // cTotal: workspace的行宽（即输出C总长）
    __aicore__ inline void Init(TPipe* pipeIn, const ar_reduce_common* __restrict tilingData, int64_t cTotal)
    {
        pipe = pipeIn;
        curBlockIdx = GetBlockIdx();
        cTotal_ = static_cast<uint32_t>(cTotal);
        cFactor_ = tilingData->stage4_c_factor;
        cBlockFactor_ = tilingData->stage4_c_block_factor;
        cTailBlockFactor_ = tilingData->stage4_c_tail_block_factor;
        coreUsed_ = tilingData->stage4_core_used;
        reduceNCnt_ = tilingData->stage4_reduce_n_cnt;
        binaryAddQuotient_ = tilingData->stage4_binary_add_quotient;
        binaryAddK_ = tilingData->stage4_binary_add_k;
        InitBuffer();
    }

    // workspace: [reduceNCnt][C] fp32；gmOut: [C] U类型输出
    __aicore__ inline void Process(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut)
    {
        if (curBlockIdx >= coreUsed_) {
            return;
        }
        uint32_t stage4CurCoreCNum =
            (curBlockIdx == (coreUsed_ - 1)) ? cTailBlockFactor_ : cBlockFactor_;
        uint32_t quotient = (stage4CurCoreCNum + cFactor_ - 1) / cFactor_;
        for (uint32_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t cOffset = ubLoopIdx * cFactor_ + curBlockIdx * cBlockFactor_;
            uint32_t currentC = (ubLoopIdx == (quotient - 1)) ? (stage4CurCoreCNum - (quotient - 1) * cFactor_) :
                                                                cFactor_;
            if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
                stage4Mode1B16Compute(inQueChannel_, calQueReduce_, outTbufChannel_, tempBuf_, workspace, gmOut,
                                      cOffset, currentC);
            } else {
                stage4Mode1B32Compute(inQueChannel_, calQueReduce_, outTbufChannel_, tempBuf_, workspace, gmOut,
                                      cOffset, currentC);
            }
        }
    }

private:
    __aicore__ inline void InitBuffer()
    {
        uint32_t cFactorAlign = (((cFactor_ * sizeof(U) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) / sizeof(U);
        uint32_t tempSize = static_cast<uint32_t>(CeilDiv(static_cast<int64_t>(reduceNCnt_), SCALE_COEF_EIGHT)) *
                            cFactorAlign * sizeof(float);
        pipe->InitBuffer(calQueReduce_, DOUBLE_BUFFER, cFactorAlign * sizeof(U));
        pipe->InitBuffer(inQueChannel_, DOUBLE_BUFFER, (reduceNCnt_ + 1) * cFactorAlign * sizeof(float));
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            pipe->InitBuffer(outTbufChannel_, cFactorAlign * sizeof(float));
        }
        if (reduceNCnt_ > SCALE_COEF_EIGHT) {
            pipe->InitBuffer(tempBuf_, tempSize);
        }
    }

    __aicore__ inline void reduceNMode1Wsp2Ub(TQue<QuePosition::VECIN, 1>& vecInQue,
                                               const GlobalTensor<float>& workspaceIn, int64_t gmOffset,
                                               uint32_t currentCNum)
    {
        LocalTensor<float> vecInTensor = vecInQue.AllocTensor<float>();
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        DataCopyPadExtParams<float> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = (currentCNum != currentANumAlign);
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = (currentANumAlign - currentCNum);
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = reduceNCnt_;
        copyInParams.blockLen = currentCNum * sizeof(float);
        copyInParams.srcStride = (static_cast<int64_t>(cTotal_) - currentCNum) * sizeof(float);
        copyInParams.dstStride = 0;
        DataCopyPad(vecInTensor, workspaceIn[gmOffset], copyInParams, dataCopyPadExtParams);
        vecInQue.EnQue(vecInTensor);
    }

    __aicore__ inline void stage4Mode1B32Compute(TQue<QuePosition::VECIN, 1>& inQue,
                                                 TQue<QuePosition::VECOUT, 1>& calQue,
                                                 TBuf<TPosition::VECCALC>& outTbuf, TBuf<TPosition::VECCALC>& tempTbuf,
                                                 const GlobalTensor<float>& workspaceIn, GlobalTensor<U>& gmOut,
                                                 int64_t cOffset, uint32_t currentCNum)
    {
        reduceNMode1Wsp2Ub(inQue, workspaceIn, cOffset, currentCNum);
        LocalTensor<float> inUb = inQue.template DeQue<float>();
        LocalTensor<float> calUb = calQue.AllocTensor<float>();
        __ubuf__ float* inUbAddr = (__ubuf__ float*)inUb.GetPhyAddr();
        __ubuf__ float* calUbAddr = (__ubuf__ float*)calUb.GetPhyAddr();
        if (reduceNCnt_ <= SCALE_COEF_TWO) {
            reduceNMode1LessThan2(inUbAddr, calUbAddr, currentCNum);
        } else if (reduceNCnt_ <= SCALE_COEF_FOUR) {
            reduceNMode1LessThan4(inUbAddr, calUbAddr, currentCNum);
        } else if (reduceNCnt_ <= SCALE_COEF_EIGHT) {
            reduceNMode1LessThan8(inUbAddr, calUbAddr, currentCNum);
        } else {
            LocalTensor<float> tempUb = tempTbuf.AllocTensor<float>();
            __ubuf__ float* tempUbAddr = (__ubuf__ float*)tempUb.GetPhyAddr();
            reduceNMode1MoreThan8(inUbAddr, tempUbAddr, calUbAddr, currentCNum);
        }
        inQue.FreeTensor(inUb);
        calQue.EnQue(calUb);
        LocalTensor<float> calOutUb = calQue.template DeQue<float>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentCNum * sizeof(float)), 0, 0, 0};
        DataCopyPad(gmOut[cOffset], calOutUb, copyParams);
        calQue.FreeTensor(calOutUb);
    }

    __aicore__ inline void stage4Mode1B16Compute(TQue<QuePosition::VECIN, 1>& inQue,
                                                 TQue<QuePosition::VECOUT, 1>& calQue,
                                                 TBuf<TPosition::VECCALC>& outTbuf, TBuf<TPosition::VECCALC>& tempTbuf,
                                                 const GlobalTensor<float>& workspaceIn, GlobalTensor<U>& gmOut,
                                                 int64_t cOffset, uint32_t currentCNum)
    {
        reduceNMode1Wsp2Ub(inQue, workspaceIn, cOffset, currentCNum);
        LocalTensor<float> inUb = inQue.template DeQue<float>();
        LocalTensor<U> calUb = calQue.AllocTensor<U>();
        __ubuf__ float* inUbAddr = (__ubuf__ float*)inUb.GetPhyAddr();
        __ubuf__ U* calUbAddr = (__ubuf__ U*)calUb.GetPhyAddr();
        LocalTensor<float> outTbufUb = outTbuf.Get<float>();
        __ubuf__ float* outTbufUbAddr = (__ubuf__ float*)outTbufUb.GetPhyAddr();
        if (reduceNCnt_ <= SCALE_COEF_TWO) {
            reduceNMode1LessThan2(inUbAddr, outTbufUbAddr, currentCNum);
        } else if (reduceNCnt_ <= SCALE_COEF_FOUR) {
            reduceNMode1LessThan4(inUbAddr, outTbufUbAddr, currentCNum);
        } else if (reduceNCnt_ <= SCALE_COEF_EIGHT) {
            reduceNMode1LessThan8(inUbAddr, outTbufUbAddr, currentCNum);
        } else {
            LocalTensor<float> tempUb = tempTbuf.AllocTensor<float>();
            __ubuf__ float* tempUbAddr = (__ubuf__ float*)tempUb.GetPhyAddr();
            reduceNMode1MoreThan8(inUbAddr, tempUbAddr, outTbufUbAddr, currentCNum);
        }
        VFCastFloat2T<U>((__ubuf__ U*)calUbAddr, (__ubuf__ float*)outTbufUbAddr, currentCNum, VecLen_);
        inQue.FreeTensor(inUb);
        calQue.EnQue(calUb);
        LocalTensor<U> calOutUb = calQue.template DeQue<U>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentCNum * sizeof(U)), 0, 0, 0};
        DataCopyPad(gmOut[cOffset], calOutUb, copyParams);
        calQue.FreeTensor(calOutUb);
    }

    __aicore__ inline void reduceNMode1LessThan2(__ubuf__ float* inUbAddr, __ubuf__ float* calUbAddr,
                                                 uint32_t currentCNum)
    {
        uint32_t rStride = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                           sizeof(float);
        uint16_t rLoopCount = static_cast<uint16_t>(reduceNCnt_);
        uint16_t cLoopCount = CeilDiv(currentCNum, VecLen_);

        __VEC_SCOPE__
        {
            RegTensor<float> inld;
            RegTensor<float> sum;

            MaskReg pregLoop;
            uint32_t sreg0 = currentCNum;
            for (uint16_t k = 0; k < cLoopCount; k++) {
                pregLoop = UpdateMask<float>(sreg0);
                Duplicate(sum, 0.0, pregLoop);
                for (uint16_t i = 0; i < rLoopCount; i++) {
                    LoadAlign(inld, ((__ubuf__ float*)inUbAddr + i * rStride + k * VecLen_));
                    Add(sum, sum, inld, pregLoop);
                }
                StoreAlign(((__ubuf__ float*)calUbAddr + k * VecLen_), sum, pregLoop);
            }
        }
    }

    __aicore__ inline void reduceNMode1LessThan4(__ubuf__ float* inUbAddr, __ubuf__ float* calUbAddr,
                                                 uint32_t currentCNum)
    {
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        uint32_t remainderOffset = SCALE_COEF_TWO * currentANumAlign;
        uint32_t aLength = currentANumAlign;
        uint32_t validNumInXUb = reduceNCnt_ * currentANumAlign;
        uint16_t remainderTailCount = reduceNCnt_ - SCALE_COEF_TWO;
        uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
        uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;

        uint16_t aLoopCount = CeilDiv(currentCNum, VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> x1;
            RegTensor<float> nextRow;
            RegTensor<float> rem;
            RegTensor<float> remNextRow;

            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> zero;
            Duplicate(zero, 0.0, pregMain);

            MaskReg pregLoop;
            uint32_t sreg0 = currentCNum;
            for (uint16_t k = 0; k < aLoopCount; k++) {
                pregLoop = UpdateMask<float>(sreg0);
                uint32_t aLoopOffset = k * VecLen_;
                StoreAlign(((__ubuf__ float*)inUbAddr + validNumInXUb + aLoopOffset), zero, pregLoop);
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                TwoRowAddWithTail(x1, inUbAddr, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                                  aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow,
                                  remNextRow);
                StoreAlign(((__ubuf__ float*)calUbAddr + aLoopOffset), x1, pregLoop);
            }
        }
    }

    __aicore__ inline void reduceNMode1LessThan8(__ubuf__ float* inUbAddr, __ubuf__ float* calUbAddr,
                                                 uint32_t currentCNum)
    {
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        uint32_t remainderOffset = SCALE_COEF_FOUR * currentANumAlign;
        uint32_t aLength = currentANumAlign;
        uint32_t validNumInXUb = reduceNCnt_ * currentANumAlign;
        uint16_t remainderTailCount = reduceNCnt_ - SCALE_COEF_FOUR;
        uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
        uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;
        uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ? validNumInXUb :
                                                                         remainderOffset + ROW_TWO_OFFSET * aLength;
        uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                            validNumInXUb :
                                            remainderOffset + ROW_THREE_OFFSET * aLength;

        uint16_t aLoopCount = CeilDiv(currentCNum, VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> x1;
            RegTensor<float> x2;
            RegTensor<float> nextRow;
            RegTensor<float> rem;
            RegTensor<float> remNextRow;

            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> zero;
            Duplicate(zero, 0.0, pregMain);

            MaskReg pregLoop;
            uint32_t sreg0 = currentCNum;
            for (uint16_t k = 0; k < aLoopCount; k++) {
                pregLoop = UpdateMask<float>(sreg0);
                uint32_t aLoopOffset = k * VecLen_;
                StoreAlign(((__ubuf__ float*)inUbAddr + validNumInXUb + aLoopOffset), zero, pregLoop);
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                TwoRowAddWithTail(x1, inUbAddr, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                                  aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow,
                                  remNextRow);
                TwoRowAddWithTail(x2, inUbAddr, pregLoop, ROW_TWO_OFFSET * aLength + aLoopOffset,
                                  remainderTailOffset2 + aLoopOffset, ROW_THREE_OFFSET * aLength + aLoopOffset,
                                  remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
                Add(x1, x1, x2, pregLoop);
                StoreAlign(((__ubuf__ float*)calUbAddr + aLoopOffset), x1, pregLoop);
            }
        }
    }

    __aicore__ inline void reduceNMode1MoreThan8(__ubuf__ float* inUbAddr, __ubuf__ float* tempUbAddr,
                                                 __ubuf__ float* calUbAddr, uint32_t currentCNum)
    {
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        uint16_t remainderLoopCount =
            (reduceNCnt_ - binaryAddQuotient_ + SCALE_COEF_EIGHT - 1) / SCALE_COEF_EIGHT;
        uint16_t quotientLoopCount = (binaryAddQuotient_ / SCALE_COEF_EIGHT) - remainderLoopCount;
        uint32_t remainderOffset = binaryAddQuotient_ * currentANumAlign;

        uint32_t baseLineOffset = SCALE_COEF_EIGHT * currentANumAlign;
        uint32_t aLength = currentANumAlign;
        uint16_t binaryAddKLoop = binaryAddK_;
        uint16_t binaryAddInnerLoop = binaryAddQuotient_ / SCALE_COEF_EIGHT;
        uint32_t validNumInXUb = reduceNCnt_ * currentANumAlign;

        uint16_t remainderTailCount = (reduceNCnt_ - binaryAddQuotient_) - (remainderLoopCount - 1) *
                                    SCALE_COEF_EIGHT;
        uint32_t quotientTailOffset = (remainderLoopCount - 1) * baseLineOffset;
        uint32_t remainderTailOffset = quotientTailOffset + remainderOffset;
        uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderTailOffset;
        uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderTailOffset + aLength;
        uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ? validNumInXUb :
                                                                         remainderTailOffset + ROW_TWO_OFFSET * aLength;
        uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                            validNumInXUb :
                                            remainderTailOffset + ROW_THREE_OFFSET * aLength;
        uint32_t remainderTailOffset4 = (ROW_FOUR > remainderTailCount) ? validNumInXUb :
                                                                           remainderTailOffset + ROW_FOUR_OFFSET *
                                                                                               aLength;
        uint32_t remainderTailOffset5 = (ROW_FIVE > remainderTailCount) ? validNumInXUb :
                                                                           remainderTailOffset + ROW_FIVE_OFFSET *
                                                                                               aLength;
        uint32_t remainderTailOffset6 = (ROW_SIX > remainderTailCount) ? validNumInXUb :
                                                                         remainderTailOffset + ROW_SIX_OFFSET * aLength;
        uint32_t remainderTailOffset7 = (ROW_SEVEN > remainderTailCount) ?
                                            validNumInXUb :
                                            remainderTailOffset + ROW_SEVEN_OFFSET * aLength;

        uint32_t rowTwoOffset = ROW_TWO_OFFSET;
        uint32_t rowThreeOffset = ROW_THREE_OFFSET;
        uint32_t rowFourOffset = ROW_FOUR_OFFSET;
        uint32_t rowFiveOffset = ROW_FIVE_OFFSET;
        uint32_t rowSixOffset = ROW_SIX_OFFSET;
        uint32_t rowSevenOffset = ROW_SEVEN_OFFSET;

        uint16_t aLoopCount = CeilDiv(currentCNum, VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> x1;
            RegTensor<float> x2;
            RegTensor<float> x3;
            RegTensor<float> x4;

            RegTensor<float> nextRow;
            RegTensor<float> rem;
            RegTensor<float> remNextRow;

            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> zero;
            Duplicate(zero, 0.0, pregMain);

            MaskReg pregLoop;
            uint32_t sreg0 = currentCNum;
            for (uint16_t k = 0; k < aLoopCount; k++) {
                pregLoop = UpdateMask<float>(sreg0);
                uint32_t aLoopOffset = k * VecLen_;
                StoreAlign(((__ubuf__ float*)inUbAddr + validNumInXUb + aLoopOffset), zero, pregLoop);
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                // 前半部分与后半部分中，都为8行的部分
                for (uint16_t i = 0; i < static_cast<uint16_t>(remainderLoopCount - 1); i++) {
                    uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                    uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                    TwoRowAddWithTail(x1, inUbAddr, pregLoop, quotOffset, remOffset, quotOffset + aLength,
                                      remOffset + aLength, rem, nextRow, remNextRow);
                    TwoRowAddWithTail(x2, inUbAddr, pregLoop, quotOffset + rowTwoOffset * aLength,
                                      remOffset + rowTwoOffset * aLength, quotOffset + rowThreeOffset * aLength,
                                      remOffset + rowThreeOffset * aLength, rem, nextRow, remNextRow);
                    Add(x1, x1, x2, pregLoop);
                    TwoRowAddWithTail(x3, inUbAddr, pregLoop, quotOffset + rowFourOffset * aLength,
                                      remOffset + rowFourOffset * aLength, quotOffset + rowFiveOffset * aLength,
                                      remOffset + rowFiveOffset * aLength, rem, nextRow, remNextRow);
                    TwoRowAddWithTail(x4, inUbAddr, pregLoop, quotOffset + rowSixOffset * aLength,
                                      remOffset + rowSixOffset * aLength, quotOffset + rowSevenOffset * aLength,
                                      remOffset + rowSevenOffset * aLength, rem, nextRow, remNextRow);
                    Add(x3, x3, x4, pregLoop);
                    Add(x1, x1, x3, pregLoop);
                    StoreAlign(((__ubuf__ float*)tempUbAddr + i * aLength + aLoopOffset), x1, pregLoop);
                }
                // 前半部分为8行，后半部分可能不足8行
                {
                    TwoRowAddWithTail(x1, inUbAddr, pregLoop, quotientTailOffset + aLoopOffset,
                                      remainderTailOffset0 + aLoopOffset, quotientTailOffset + aLength + aLoopOffset,
                                      remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
                    TwoRowAddWithTail(x2, inUbAddr, pregLoop,
                                      quotientTailOffset + rowTwoOffset * aLength + aLoopOffset,
                                      remainderTailOffset2 + aLoopOffset,
                                      quotientTailOffset + rowThreeOffset * aLength + aLoopOffset,
                                      remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
                    Add(x1, x1, x2, pregLoop);
                    TwoRowAddWithTail(x3, inUbAddr, pregLoop,
                                      quotientTailOffset + rowFourOffset * aLength + aLoopOffset,
                                      remainderTailOffset4 + aLoopOffset,
                                      quotientTailOffset + rowFiveOffset * aLength + aLoopOffset,
                                      remainderTailOffset5 + aLoopOffset, rem, nextRow, remNextRow);
                    TwoRowAddWithTail(x4, inUbAddr, pregLoop,
                                      quotientTailOffset + rowSixOffset * aLength + aLoopOffset,
                                      remainderTailOffset6 + aLoopOffset,
                                      quotientTailOffset + rowSevenOffset * aLength + aLoopOffset,
                                      remainderTailOffset7 + aLoopOffset, rem, nextRow, remNextRow);
                    Add(x3, x3, x4, pregLoop);
                    Add(x1, x1, x3, pregLoop);
                    StoreAlign(((__ubuf__ float*)tempUbAddr + (remainderLoopCount - 1) * aLength + aLoopOffset), x1,
                               pregLoop);
                }
                // 剩余的前半部分，一次for循环，处理8行
                for (uint16_t i = 0; i < quotientLoopCount; i++) {
                    uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                    TwoRowAdd(x1, inUbAddr, pregLoop, baseOffset, baseOffset + aLength, nextRow);
                    TwoRowAdd(x2, inUbAddr, pregLoop, baseOffset + rowTwoOffset * aLength,
                              baseOffset + rowThreeOffset * aLength, nextRow);
                    Add(x1, x1, x2, pregLoop);
                    TwoRowAdd(x3, inUbAddr, pregLoop, baseOffset + rowFourOffset * aLength,
                              baseOffset + rowFiveOffset * aLength, nextRow);
                    TwoRowAdd(x4, inUbAddr, pregLoop, baseOffset + rowSixOffset * aLength,
                              baseOffset + rowSevenOffset * aLength, nextRow);
                    Add(x3, x3, x4, pregLoop);
                    Add(x1, x1, x3, pregLoop);
                    StoreAlign(((__ubuf__ float*)tempUbAddr + (remainderLoopCount + i) * aLength + aLoopOffset), x1,
                               pregLoop);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                uint16_t curBinaryAddInnerLoop = binaryAddInnerLoop;
                for (uint16_t i = 0; i < binaryAddKLoop; i++) {
                    curBinaryAddInnerLoop = curBinaryAddInnerLoop / 2;
                    for (uint16_t j = 0; j < curBinaryAddInnerLoop; j++) {
                        LoadAlign(x1, ((__ubuf__ float*)tempUbAddr) + j * aLength + aLoopOffset);
                        LoadAlign(x2, ((__ubuf__ float*)tempUbAddr) + (j + curBinaryAddInnerLoop) * aLength +
                                             aLoopOffset);
                        Add(x1, x1, x2, pregLoop);
                        StoreAlign(((__ubuf__ float*)tempUbAddr + j * aLength + aLoopOffset), x1, pregLoop);
                    }
                    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                }
                LoadAlign(x1, ((__ubuf__ float*)tempUbAddr) + aLoopOffset);
                StoreAlign(((__ubuf__ float*)calUbAddr + aLoopOffset), x1, pregLoop);
            }
        }
    }

    __aicore__ inline void TwoRowAddWithTail(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                             uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                             RegTensor<float>& rem, RegTensor<float>& nextRow,
                                             RegTensor<float>& remNextRow)
    {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
        LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
        Add(dst, dst, rem, preg);
        LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
        LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
        Add(nextRow, nextRow, remNextRow, preg);
        Add(dst, dst, nextRow, preg);
    }

    __aicore__ inline void TwoRowAdd(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg, uint32_t offset1,
                                     uint32_t offset2, RegTensor<float>& nextRow)
    {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
        LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset2)));
        Add(dst, dst, nextRow, preg);
    }

private:
    TPipe* pipe = nullptr;
    TQue<QuePosition::VECIN, 1> inQueChannel_;
    TQue<QuePosition::VECOUT, 1> calQueReduce_;
    TBuf<TPosition::VECCALC> outTbufChannel_;
    TBuf<TPosition::VECCALC> tempBuf_;
    int32_t curBlockIdx = 0;
    uint32_t cTotal_ = 0; // 输出C总长（workspace行宽）
    uint32_t cFactor_ = 0;
    uint32_t cBlockFactor_ = 0;
    uint32_t cTailBlockFactor_ = 0;
    uint32_t coreUsed_ = 0;
    int32_t reduceNCnt_ = 0;
    int32_t binaryAddQuotient_ = 0;
    int32_t binaryAddK_ = 0;

    const int64_t SCALE_COEF_TWO = 2;
    const int64_t SCALE_COEF_FOUR = 4;
    const int64_t SCALE_COEF_EIGHT = 8;
    const uint16_t ROW_ZERO = 0;
    const uint16_t ROW_ONE = 1;
    const uint16_t ROW_TWO = 2;
    const uint16_t ROW_THREE = 3;
    const uint16_t ROW_FOUR = 4;
    const uint16_t ROW_FIVE = 5;
    const uint16_t ROW_SIX = 6;
    const uint16_t ROW_SEVEN = 7;
    const uint32_t ROW_TWO_OFFSET = 2;
    const uint32_t ROW_THREE_OFFSET = 3;
    const uint32_t ROW_FOUR_OFFSET = 4;
    const uint32_t ROW_FIVE_OFFSET = 5;
    const uint32_t ROW_SIX_OFFSET = 6;
    const uint32_t ROW_SEVEN_OFFSET = 7;
};
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_AR_REDUCE_COMMON_H
