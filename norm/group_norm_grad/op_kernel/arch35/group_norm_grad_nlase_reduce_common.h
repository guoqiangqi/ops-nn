/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_nlase_reduce_common.h
 * \brief group_norm_grad NC->C RA reduce 公共kernel（stage4 提取件）
 * 从 GroupNormGradMixBase 的 stage2Mode1/stage2Mode2 路径完整复制提取（含两个mode），
 * 仅作为新增件供 split_c_per_g 模板使用，不改变原有模板代码。
 * 输入workspace为 [reduceNCnt][C] 的fp32数据，沿N轴RA reduce得到 [C] 输出。
 * mode=1：cFactor切C轴 + 核内二分折叠；mode=2：N轴nFactor分块 + 主块折叠块 + UpdataCache。
 */
#ifndef GROUP_NORM_GRAD_NLASE_REDUCE_COMMON_H
#define GROUP_NORM_GRAD_NLASE_REDUCE_COMMON_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"

namespace GroupNormGrad {
using namespace AscendC;

// stage4 buffer pool 类型：与 split_c_per_g 主kernel共用同一pool类型共享UB区域
static constexpr uint32_t NLASE_REDUCE_BUF_POOL_SIZE = 32;
using NlaseReduceBufPool = TBufPool<TPosition::VECCALC, NLASE_REDUCE_BUF_POOL_SIZE>;

// stage4：NC reduce成C 的RA reduce公共kernel，按ra_reduce_common tiling切分
template <typename U>
class GroupNormGradNlaseReduceCommon : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradNlaseReduceCommon() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradNlaseReduceCommon(){};

    // 供调用方分配buffer使用的tiling访问器
    __aicore__ inline uint32_t GetStage4Mode() const { return stage4Mode; }
    __aicore__ inline uint32_t GetCFactor() const { return cFactor; }
    __aicore__ inline int32_t GetReduceNCnt() const { return reduceNCnt; }
    __aicore__ inline int64_t GetCFactorMode2() const { return cFactorMode2; }
    __aicore__ inline int64_t GetNFactorMode2() const { return nFactorMode2; }
    __aicore__ inline int64_t GetCacheBufferCount() const { return cacheBufferCount; }

    // 解析tiling（buffer由调用方从其stage pool分配后经Process参数传入）
    // cTotal: workspace的行宽（即输出C总长）
    __aicore__ inline void Init(const ra_reduce_common* __restrict tilingData, int64_t cTotal)
    {
        curBlockIdx_ = GetBlockIdx();
        cTotal = static_cast<uint32_t>(cTotal);
        cFactor = tilingData->stage4_c_factor;
        cBlockFactor = tilingData->stage4_c_block_factor;
        cTailBlockFactor = tilingData->stage4_c_tail_block_factor;
        coreUsed = tilingData->stage4_core_used;
        reduceNCnt = tilingData->stage4_reduce_n_cnt;
        binaryAddQuotient = tilingData->stage4_binary_add_quotient;
        binaryAddK = tilingData->stage4_binary_add_k;
        stage4Mode = tilingData->stage4_mode;
        GetStage4Mode2TilingData(tilingData);
    }

    // buffer集合（由调用方从其stage pool分配）
    struct Stage4Mode1Buffer {
        TQue<QuePosition::VECIN, 2>& inQueueChannel;
        TQue<QuePosition::VECOUT, 2>& outQueueReduce;
        TBuf<TPosition::VECCALC>& castTmpBuf;
        TBuf<TPosition::VECCALC>& foldTmpBuf;
    };
    struct Stage4Mode2Buffer {
        TQue<QuePosition::VECIN, 3>& inQueueChannel;
        TQue<QuePosition::VECOUT, 2>& outQueueReduce;
        TBuf<TPosition::VECCALC>& cacheBuf;
    };

    // workspace: [reduceNCnt][C] fp32；gmOut: [C] U类型输出（mode1）
    __aicore__ inline void Process(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut,
                                   Stage4Mode1Buffer& buf1)
    {
        if (curBlockIdx_ >= coreUsed || stage4Mode != STAGE4_MODE_1) {
            return;
        }
        uint32_t stage4CurCoreCNum = (curBlockIdx_ == (coreUsed - 1)) ? cTailBlockFactor : cBlockFactor;
        uint32_t quotient = (stage4CurCoreCNum + cFactor - 1) / cFactor;
        for (uint32_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t cOffset = ubLoopIdx * cFactor + curBlockIdx_ * cBlockFactor;
            uint32_t currentC = (ubLoopIdx == (quotient - 1)) ? (stage4CurCoreCNum - (quotient - 1) * cFactor) :
                                                                cFactor;
            if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
                Stage4Mode1B16Compute(buf1.inQueueChannel, buf1.outQueueReduce, buf1.castTmpBuf, buf1.foldTmpBuf,
                                      workspace, gmOut, cOffset, currentC);
            } else {
                Stage4Mode1B32Compute(buf1.inQueueChannel, buf1.outQueueReduce, buf1.castTmpBuf, buf1.foldTmpBuf,
                                      workspace, gmOut, cOffset, currentC);
            }
        }
    }

    // workspace: [reduceNCnt][C] fp32；gmOut: [C] U类型输出（mode2）
    __aicore__ inline void Process(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut,
                                   Stage4Mode2Buffer& buf2)
    {
        if (curBlockIdx_ >= coreUsed || stage4Mode != STAGE4_MODE_2) {
            return;
        }
        Stage4Mode2Compute(workspace, gmOut, buf2.inQueueChannel, buf2.outQueueReduce, buf2.cacheBuf);
    }

private:
    __aicore__ inline void GetStage4Mode2TilingData(const ra_reduce_common* __restrict tilingData)
    {
        cFactorMode2 = tilingData->stage4_c_factor_mode2;
        nFactorMode2 = tilingData->stage4_n_factor_mode2;
        nLoop = tilingData->stage4_n_loop;
        nMainFoldCount = tilingData->stage4_n_main_fold_count;
        nTail = tilingData->stage4_n_tail;
        cacheBufferCount = tilingData->stage4_cache_buffer_count;
        resultCacheID = tilingData->stage4_result_cache_id;
        cLoopMainBlock = tilingData->stage4_c_loop_main_block;
        cTailMainBlock = tilingData->stage4_c_tail_main_block;
        if (curBlockIdx_ == (coreUsed - 1)) {
            cBlockLoop = tilingData->stage4_c_loop_tail_block;
            cTail = tilingData->stage4_c_tail_tail_block;
        } else {
            cBlockLoop = tilingData->stage4_c_loop_main_block;
            cTail = tilingData->stage4_c_tail_main_block;
        }
    }

    // ---------------- mode1：提取自 stage2Mode1Process ----------------
    __aicore__ inline void ReduceNMode1Wsp2Ub(TQue<QuePosition::VECIN, 2>& inQueue,
                                              const GlobalTensor<float>& workspaceIn, int64_t gmOffset,
                                              uint32_t currentCNum)
    {
        LocalTensor<float> vecInTensor = inQueue.AllocTensor<float>();
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        DataCopyPadExtParams<float> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = (currentCNum != currentANumAlign);
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = (currentANumAlign - currentCNum);
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = reduceNCnt;
        copyInParams.blockLen = currentCNum * sizeof(float);
        copyInParams.srcStride = static_cast<uint32_t>((static_cast<int64_t>(cTotal) - currentCNum) * sizeof(float));
        copyInParams.dstStride = 0;
        DataCopyPad(vecInTensor, workspaceIn[gmOffset], copyInParams, dataCopyPadExtParams);
        inQueue.EnQue(vecInTensor);
    }

    __aicore__ inline void Stage4Mode1B32Compute(TQue<QuePosition::VECIN, 2>& inQueue,
                                                 TQue<QuePosition::VECOUT, 2>& outQueue,
                                                 TBuf<TPosition::VECCALC>& castTmpBuf,
                                                 TBuf<TPosition::VECCALC>& foldTmpBuf,
                                                 const GlobalTensor<float>& workspaceIn, GlobalTensor<U>& gmOut,
                                                 int64_t cOffset, uint32_t currentCNum)
    {
        ReduceNMode1Wsp2Ub(inQueue, workspaceIn, cOffset, currentCNum);
        LocalTensor<float> inUb = inQueue.template DeQue<float>();
        LocalTensor<float> outUb = outQueue.AllocTensor<float>();
        __ubuf__ float* inUbAddr = (__ubuf__ float*)inUb.GetPhyAddr();
        __ubuf__ float* outUbAddr = (__ubuf__ float*)outUb.GetPhyAddr();
        if (reduceNCnt <= SCALE_COEF_TWO) {
            ReduceNMode1LessThan2(inUbAddr, outUbAddr, currentCNum);
        } else if (reduceNCnt <= SCALE_COEF_FOUR) {
            ReduceNMode1LessThan4(inUbAddr, outUbAddr, currentCNum);
        } else if (reduceNCnt <= SCALE_COEF_EIGHT) {
            ReduceNMode1LessThan8(inUbAddr, outUbAddr, currentCNum);
        } else {
            LocalTensor<float> tempUb = foldTmpBuf.AllocTensor<float>();
            __ubuf__ float* tempUbAddr = (__ubuf__ float*)tempUb.GetPhyAddr();
            ReduceNMode1MoreThan8(inUbAddr, tempUbAddr, outUbAddr, currentCNum);
        }
        inQueue.FreeTensor(inUb);
        outQueue.EnQue(outUb);
        LocalTensor<float> outResultUb = outQueue.template DeQue<float>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentCNum * sizeof(float)), 0, 0, 0};
        DataCopyPad(gmOut[cOffset], outResultUb, copyParams);
        outQueue.FreeTensor(outResultUb);
    }

    __aicore__ inline void Stage4Mode1B16Compute(TQue<QuePosition::VECIN, 2>& inQueue,
                                                 TQue<QuePosition::VECOUT, 2>& outQueue,
                                                 TBuf<TPosition::VECCALC>& castTmpBuf,
                                                 TBuf<TPosition::VECCALC>& foldTmpBuf,
                                                 const GlobalTensor<float>& workspaceIn, GlobalTensor<U>& gmOut,
                                                 int64_t cOffset, uint32_t currentCNum)
    {
        ReduceNMode1Wsp2Ub(inQueue, workspaceIn, cOffset, currentCNum);
        LocalTensor<float> inUb = inQueue.template DeQue<float>();
        LocalTensor<U> outUb = outQueue.AllocTensor<U>();
        __ubuf__ float* inUbAddr = (__ubuf__ float*)inUb.GetPhyAddr();
        __ubuf__ U* outUbAddr = (__ubuf__ U*)outUb.GetPhyAddr();
        LocalTensor<float> castTmpUb = castTmpBuf.Get<float>();
        __ubuf__ float* castTmpUbAddr = (__ubuf__ float*)castTmpUb.GetPhyAddr();
        if (reduceNCnt <= SCALE_COEF_TWO) {
            ReduceNMode1LessThan2(inUbAddr, castTmpUbAddr, currentCNum);
        } else if (reduceNCnt <= SCALE_COEF_FOUR) {
            ReduceNMode1LessThan4(inUbAddr, castTmpUbAddr, currentCNum);
        } else if (reduceNCnt <= SCALE_COEF_EIGHT) {
            ReduceNMode1LessThan8(inUbAddr, castTmpUbAddr, currentCNum);
        } else {
            LocalTensor<float> tempUb = foldTmpBuf.AllocTensor<float>();
            __ubuf__ float* tempUbAddr = (__ubuf__ float*)tempUb.GetPhyAddr();
            ReduceNMode1MoreThan8(inUbAddr, tempUbAddr, castTmpUbAddr, currentCNum);
        }
        VFCastFloat2T<U>((__ubuf__ U*)outUbAddr, (__ubuf__ float*)castTmpUbAddr, currentCNum, VecLen_);
        inQueue.FreeTensor(inUb);
        outQueue.EnQue(outUb);
        LocalTensor<U> outResultUb = outQueue.template DeQue<U>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentCNum * sizeof(U)), 0, 0, 0};
        DataCopyPad(gmOut[cOffset], outResultUb, copyParams);
        outQueue.FreeTensor(outResultUb);
    }

    __aicore__ inline void ReduceNMode1LessThan2(__ubuf__ float* inUbAddr, __ubuf__ float* outUbAddr,
                                                 uint32_t currentCNum)
    {
        uint32_t rStride = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                           sizeof(float);
        uint16_t rLoopCount = static_cast<uint16_t>(reduceNCnt);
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
                StoreAlign(((__ubuf__ float*)outUbAddr + k * VecLen_), sum, pregLoop);
            }
        }
    }

    __aicore__ inline void ReduceNMode1LessThan4(__ubuf__ float* inUbAddr, __ubuf__ float* outUbAddr,
                                                 uint32_t currentCNum)
    {
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        uint32_t remainderOffset = SCALE_COEF_TWO * currentANumAlign;
        uint32_t aLength = currentANumAlign;
        uint32_t validNumInXUb = reduceNCnt * currentANumAlign;
        uint16_t remainderTailCount = reduceNCnt - SCALE_COEF_TWO;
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
                                  aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
                StoreAlign(((__ubuf__ float*)outUbAddr + aLoopOffset), x1, pregLoop);
            }
        }
    }

    __aicore__ inline void ReduceNMode1LessThan8(__ubuf__ float* inUbAddr, __ubuf__ float* outUbAddr,
                                                 uint32_t currentCNum)
    {
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        uint32_t remainderOffset = SCALE_COEF_FOUR * currentANumAlign;
        uint32_t aLength = currentANumAlign;
        uint32_t validNumInXUb = reduceNCnt * currentANumAlign;
        uint16_t remainderTailCount = reduceNCnt - SCALE_COEF_FOUR;
        uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
        uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;
        uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ? validNumInXUb :
                                                                         remainderOffset + ROW_TWO_OFFSET * aLength;
        uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ? validNumInXUb :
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
                                  aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
                TwoRowAddWithTail(x2, inUbAddr, pregLoop, ROW_TWO_OFFSET * aLength + aLoopOffset,
                                  remainderTailOffset2 + aLoopOffset, ROW_THREE_OFFSET * aLength + aLoopOffset,
                                  remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
                Add(x1, x1, x2, pregLoop);
                StoreAlign(((__ubuf__ float*)outUbAddr + aLoopOffset), x1, pregLoop);
            }
        }
    }

    __aicore__ inline void ReduceNMode1MoreThan8(__ubuf__ float* inUbAddr, __ubuf__ float* tempUbAddr,
                                                 __ubuf__ float* outUbAddr, uint32_t currentCNum)
    {
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        uint16_t remainderLoopCount = (reduceNCnt - binaryAddQuotient + SCALE_COEF_EIGHT - 1) / SCALE_COEF_EIGHT;
        uint16_t quotientLoopCount = (binaryAddQuotient / SCALE_COEF_EIGHT) - remainderLoopCount;
        uint32_t remainderOffset = binaryAddQuotient * currentANumAlign;

        uint32_t baseLineOffset = SCALE_COEF_EIGHT * currentANumAlign;
        uint32_t aLength = currentANumAlign;
        uint16_t binaryAddKLoop = binaryAddK;
        uint16_t binaryAddInnerLoop = binaryAddQuotient / SCALE_COEF_EIGHT;
        uint32_t validNumInXUb = reduceNCnt * currentANumAlign;

        uint16_t remainderTailCount = (reduceNCnt - binaryAddQuotient) - (remainderLoopCount - 1) * SCALE_COEF_EIGHT;
        uint32_t quotientTailOffset = (remainderLoopCount - 1) * baseLineOffset;
        uint32_t remainderTailOffset = quotientTailOffset + remainderOffset;
        uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderTailOffset;
        uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderTailOffset + aLength;
        uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ? validNumInXUb :
                                                                         remainderTailOffset + ROW_TWO_OFFSET * aLength;
        uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                            validNumInXUb :
                                            remainderTailOffset + ROW_THREE_OFFSET * aLength;
        uint32_t remainderTailOffset4 = (ROW_FOUR > remainderTailCount) ?
                                            validNumInXUb :
                                            remainderTailOffset + ROW_FOUR_OFFSET * aLength;
        uint32_t remainderTailOffset5 = (ROW_FIVE > remainderTailCount) ?
                                            validNumInXUb :
                                            remainderTailOffset + ROW_FIVE_OFFSET * aLength;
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
                    TwoRowAddWithTail(x2, inUbAddr, pregLoop, quotientTailOffset + rowTwoOffset * aLength + aLoopOffset,
                                      remainderTailOffset2 + aLoopOffset,
                                      quotientTailOffset + rowThreeOffset * aLength + aLoopOffset,
                                      remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
                    Add(x1, x1, x2, pregLoop);
                    TwoRowAddWithTail(
                        x3, inUbAddr, pregLoop, quotientTailOffset + rowFourOffset * aLength + aLoopOffset,
                        remainderTailOffset4 + aLoopOffset, quotientTailOffset + rowFiveOffset * aLength + aLoopOffset,
                        remainderTailOffset5 + aLoopOffset, rem, nextRow, remNextRow);
                    TwoRowAddWithTail(x4, inUbAddr, pregLoop, quotientTailOffset + rowSixOffset * aLength + aLoopOffset,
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
                        LoadAlign(x2,
                                  ((__ubuf__ float*)tempUbAddr) + (j + curBinaryAddInnerLoop) * aLength + aLoopOffset);
                        Add(x1, x1, x2, pregLoop);
                        StoreAlign(((__ubuf__ float*)tempUbAddr + j * aLength + aLoopOffset), x1, pregLoop);
                    }
                    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                }
                LoadAlign(x1, ((__ubuf__ float*)tempUbAddr) + aLoopOffset);
                StoreAlign(((__ubuf__ float*)outUbAddr + aLoopOffset), x1, pregLoop);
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

    // ---------------- mode2：提取自 ProcessStage2Mode2 ----------------
    __aicore__ inline void Stage4Mode2Compute(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut,
                                              TQue<QuePosition::VECIN, 3>& inQueueChannel,
                                              TQue<QuePosition::VECOUT, 2>& outQueueReduce,
                                              TBuf<TPosition::VECCALC>& cacheBuf)
    {
        for (int64_t i = 0; i < cBlockLoop - 1; i++) {
            Stage4Mode2ComputeOnce(i, cFactorMode2, workspace, gmOut, inQueueChannel, outQueueReduce, cacheBuf);
        }
        Stage4Mode2ComputeOnce(cBlockLoop - 1, cTail, workspace, gmOut, inQueueChannel, outQueueReduce, cacheBuf);
    }

    __aicore__ inline void Stage4Mode2ComputeOnce(int64_t ubTimes, int64_t currentCNum,
                                                  const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut,
                                                  TQue<QuePosition::VECIN, 3>& inQueueChannel,
                                                  TQue<QuePosition::VECOUT, 2>& outQueueReduce,
                                                  TBuf<TPosition::VECCALC>& cacheBuf)
    {
        int64_t baseOffset = ((cLoopMainBlock - 1) * cFactorMode2 + cTailMainBlock) * curBlockIdx_;
        int64_t resultOffset = baseOffset + ubTimes * cFactorMode2;
        int64_t currentCAlignNum = (currentCNum + (BLOCK_BYTES / sizeof(float)) - 1) / (BLOCK_BYTES / sizeof(float)) *
                                   (BLOCK_BYTES / sizeof(float));
        LocalTensor<float> sumAllCacheUb = cacheBuf.Get<float>();

        for (int64_t basicBlockIdx = 0; basicBlockIdx < nLoop; basicBlockIdx++) {
            int64_t sum1Offset = ubTimes * cFactorMode2 + basicBlockIdx * nFactorMode2 * cTotal;
            CopyInMode2(inQueueChannel, workspace[baseOffset], sum1Offset, nFactorMode2, currentCNum);
            LocalTensor<float> sum1Ub = inQueueChannel.DeQue<float>();
            __ubuf__ float* sum1Local = (__ubuf__ float*)sum1Ub.GetPhyAddr();

            int64_t sum2Offset = ubTimes * cFactorMode2 + (basicBlockIdx + nLoop) * nFactorMode2 * cTotal;
            if (basicBlockIdx < nMainFoldCount) {
                CopyInMode2(inQueueChannel, workspace[baseOffset], sum2Offset, nFactorMode2, currentCNum);
                LocalTensor<float> sum2Ub = inQueueChannel.DeQue<float>();
                __ubuf__ float* sum2Local = (__ubuf__ float*)sum2Ub.GetPhyAddr();
                FlodSumVF(sum1Local, sum2Local, nFactorMode2 * currentCAlignNum);
                inQueueChannel.FreeTensor(sum2Ub);
            } else if ((basicBlockIdx == nMainFoldCount) && (nTail > 0)) {
                CopyInMode2(inQueueChannel, workspace[baseOffset], sum2Offset, nTail, currentCNum);
                LocalTensor<float> sum2Ub = inQueueChannel.DeQue<float>();
                __ubuf__ float* sum2Local = (__ubuf__ float*)sum2Ub.GetPhyAddr();
                FlodSumVF(sum1Local, sum2Local, nTail * currentCAlignNum);
                inQueueChannel.FreeTensor(sum2Ub);
            }
            int64_t cacheId = GetCacheId(basicBlockIdx);
            int64_t tempIndex = cacheBufferCount * cFactorMode2;
            uint32_t shape[] = {static_cast<uint32_t>(nFactorMode2), static_cast<uint32_t>(currentCAlignNum)};
            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sumAllCacheUb[tempIndex], sum1Ub, shape, false);
            inQueueChannel.FreeTensor(sum1Ub);
            UpdateCacheStage2Mode2<float>(sumAllCacheUb, sumAllCacheUb[tempIndex], cacheId, cFactorMode2, currentCNum);
        }

        LocalTensor<U> outTensor = outQueueReduce.template AllocTensor<U>();
        if constexpr (IsSameType<U, float>::value) {
            DataCopy(
                outTensor, sumAllCacheUb[resultCacheID * cFactorMode2],
                Aligned(static_cast<int64_t>(cFactorMode2), static_cast<int64_t>(GetUbBlockSize() / sizeof(float))));
        } else {
            __ubuf__ U* outLocal = (__ubuf__ U*)outTensor.GetPhyAddr();
            __ubuf__ float* sumResultCacheLocal = (__ubuf__ float*)sumAllCacheUb[resultCacheID * cFactorMode2]
                                                      .GetPhyAddr();
            VFCastFloat2T<U>(outLocal, sumResultCacheLocal, cFactorMode2, GetVRegSize());
        }
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = static_cast<uint32_t>(currentCNum * sizeof(U));
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        outQueueReduce.EnQue(outTensor);
        outTensor = outQueueReduce.template DeQue<U>();
        DataCopyPad(gmOut[resultOffset], outTensor, copyOutParams);
        outQueueReduce.FreeTensor(outTensor);
    }

    __aicore__ inline void CopyInMode2(TQue<QuePosition::VECIN, 3>& inQueue, const GlobalTensor<float>& inGm,
                                       int64_t offset, int64_t currentNNum, int64_t currentCNum)
    {
        DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = currentNNum;
        dataCopyExtParams.blockLen = static_cast<uint32_t>(currentCNum * sizeof(float));
        dataCopyExtParams.srcStride = static_cast<uint32_t>((static_cast<int64_t>(cTotal) - currentCNum) *
                                                            sizeof(float));
        dataCopyExtParams.dstStride = 0;
        DataCopyPadExtParams<float> dataCopyPadExtParams{false, 0, 0, 0};
        LocalTensor<float> sumUb = inQueue.AllocTensor<float>();
        DataCopyPad(sumUb, inGm[offset], dataCopyExtParams, dataCopyPadExtParams);
        inQueue.EnQue(sumUb);
    }

    __aicore__ inline void FlodSumVF(__ubuf__ float* src1, __ubuf__ float* src2, int32_t num)
    {
        uint16_t vlFp32 = GetVRegSize() / sizeof(float);
        __VEC_SCOPE__
        {
            RegTensor<float> src1Reg;
            RegTensor<float> src2Reg;
            MaskReg mask;
            uint16_t flodTimes = CeilDivision(num, vlFp32);
            uint32_t width = num;

            for (uint16_t i = 0; i < flodTimes; i++) {
                mask = UpdateMask<float>(width);
                auto src1Addr = src1 + i * vlFp32;
                auto src2Addr = src2 + i * vlFp32;
                LoadAlign<float, LoadDist::DIST_NORM>(src1Reg, src1Addr);
                LoadAlign<float, LoadDist::DIST_NORM>(src2Reg, src2Addr);
                Add(src1Reg, src1Reg, src2Reg, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(src1Addr, src1Reg, mask);
            }
        }
    }

private:
    int32_t curBlockIdx_ = 0;
    uint32_t stage4Mode = 1;
    uint32_t cTotal = 0; // 输出C总长（workspace行宽）
    uint32_t cFactor = 0;
    uint32_t cBlockFactor = 0;
    uint32_t cTailBlockFactor = 0;
    uint32_t coreUsed = 0;
    int32_t reduceNCnt = 0;
    int32_t binaryAddQuotient = 0;
    int32_t binaryAddK = 0;
    // mode2
    int64_t cFactorMode2 = 0;
    int64_t cBlockLoop = 0;
    int64_t cTail = 0;
    int64_t nFactorMode2 = 0;
    int64_t nLoop = 0;
    int64_t nMainFoldCount = 0;
    int64_t nTail = 0;
    int64_t cacheBufferCount = 0;
    int64_t cLoopMainBlock = 0;
    int64_t cTailMainBlock = 0;
    int64_t resultCacheID = 0;

    const int32_t STAGE4_MODE_1 = 1;
    const int32_t STAGE4_MODE_2 = 2;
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
#endif // GROUP_NORM_GRAD_NLASE_REDUCE_COMMON_H
