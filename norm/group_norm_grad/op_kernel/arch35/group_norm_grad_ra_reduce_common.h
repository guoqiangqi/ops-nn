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
 * \file group_norm_grad_ra_reduce_common.h
 * \brief group_norm_grad NC->C RA reduce 公共kernel（stage4 提取件）
 * 从 GroupNormGradMixBase 的 stage2Mode1/stage2Mode2 路径完整复制提取（含两个mode），
 * 仅作为新增件供 split_c_per_g 模板使用，不改变原有模板代码。
 * 输入workspace为 [reduceNCnt][C] 的fp32数据，沿N轴RA reduce得到 [C] 输出。
 * mode=1：cFactor切C轴 + 核内二分折叠；mode=2：N轴nFactor分块 + 主块折叠块 + UpdataCache；
 * mode=3：N轴多核切分（C偏小N偏大）：各核对本核N行按mode2逻辑partial reduce（C轴1VL切块）
 * 写workspace partial区本核行，SyncAll后第0核取全部核中间结果做一次RA reduce（lngv3
 * transpose_gamma_beta Stage1/Stage2同构，无transpose）。
 * tiling解析、buffer分配（分配前reset本类pool并挂回basePool）与执行核数包裹均由本类
 * Init/Process自管理；调用方仅需传入tilingdata指针与复用的pipe/basePool，
 * mode1/mode2/mode3与buffer细节对外不可见。
 * tilingdata只下发公共字段（N/C/CPerCore/CTailCore/coreNum/CFactorAlign/ReduceMode）
 * 与各mode专属字段（mode1: binaryAdd*；mode2: BasicBlock/ResultCacheId/NFactor；
 * mode3: NPerCore/NTailCore），loop/tail类派生量（mode2/mode3的cBlockLoop/cTail/
 * nMainFoldCount/nTail及mode3的NFactor/主块轮数/cache层数）参考stage2在Init内直接计算。
 */
#ifndef GROUP_NORM_GRAD_RA_REDUCE_COMMON_H
#define GROUP_NORM_GRAD_RA_REDUCE_COMMON_H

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

    // 解析tiling并自管理本stage的init与buffer分配：
    // tilingData为调用方GET_TILING_DATA_MEMBER得到的本地子tilingdata指针（公共与各mode专属
    // 切分量tiling时已算好，非本mode字段为0）；pipeIn/ubSizeIn/basePool为主kernel复用的pipe与pool。
    // 分配空间前先把本类pool reset并挂回basePool（与主kernel各stage Init同模式）；
    // 执行核数包裹收敛于此：非参与核在pool reset前直接返回，不做任何分配。
    __aicore__ inline void Init(const ra_reduce_common* __restrict tilingData, TPipe* pipeIn, uint32_t ubSizeIn,
                                NlaseReduceBufPool& basePool)
    {
        curBlockIdx_ = GetBlockIdx();
        cTotal = static_cast<uint32_t>(tilingData->C);
        reduceNCnt = tilingData->N;
        cFactor = tilingData->CFactorAlign;
        cBlockFactor = tilingData->CPerCore;
        cTailBlockFactor = tilingData->CTailCore;
        coreUsed = tilingData->coreNum;
        stage4Mode = tilingData->ReduceMode;
        binaryAddQuotient = tilingData->binaryAddQuotient;
        binaryAddK = tilingData->binaryAddK;
        if (curBlockIdx_ >= static_cast<int32_t>(coreUsed)) {
            return;
        }
        pipe_ = pipeIn;
        ubSize = ubSizeIn;
        bufPool.Reset();
        pipe_->InitBufPool(bufPool, ubSize, basePool);
        if (stage4Mode == STAGE4_MODE_1) {
            InitMode1Buffer();
        } else if (stage4Mode == STAGE4_MODE_3) {
            InitMode3Tiling(tilingData);
            InitMode3Buffer();
        } else {
            InitMode2Tiling(tilingData);
            InitMode2Buffer();
        }
    }

    // workspace: [reduceNCnt][C] fp32；partialWorkspace: mode3各核中间结果区[coreNum][pitch] fp32
    // （mode1/mode2不使用，调用方传占位tensor即可）；gmOut: [C] U类型输出
    // 执行核数包裹与mode1/mode2/mode3派发均在内部消化，调用方不感知
    __aicore__ inline void Process(const GlobalTensor<float>& workspace, const GlobalTensor<float>& partialWorkspace,
                                   GlobalTensor<U>& gmOut)
    {
        if (stage4Mode == STAGE4_MODE_3) {
            // mode3：非参与核也需抵达SyncAll（全核栅栏，lngv3同构）；partial落地后第0核合并
            if (curBlockIdx_ < static_cast<int32_t>(coreUsed)) {
                ProcessMode3Partial(workspace, partialWorkspace);
            }
            SyncAll();
            if (curBlockIdx_ == 0) {
                ProcessMode3Final(partialWorkspace, gmOut);
            }
            return;
        }
        if (curBlockIdx_ >= static_cast<int32_t>(coreUsed)) {
            return;
        }
        if (stage4Mode == STAGE4_MODE_1) {
            ProcessMode1(workspace, gmOut);
        } else {
            ProcessMode2(workspace, gmOut);
        }
    }

private:
    // mode1 buffer分配（分配参数复制自原InitStage2Mode1Buffer）
    __aicore__ inline void InitMode1Buffer()
    {
        uint32_t cFactorAlign = (((cFactor * sizeof(U) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) / sizeof(U);
        uint32_t tempSize = static_cast<uint32_t>((static_cast<int64_t>(reduceNCnt) + 7) / 8) * cFactorAlign *
                            sizeof(float);
        bufPool.InitBuffer(outQueueReduce, DOUBLE_BUFFER, cFactorAlign * sizeof(U));
        bufPool.InitBuffer(inQueueChannel, DOUBLE_BUFFER,
                           static_cast<uint32_t>(reduceNCnt + 1) * cFactorAlign * sizeof(float));
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            bufPool.InitBuffer(castTmpBuf, cFactorAlign * sizeof(float));
        }
        if (reduceNCnt > 8) {
            bufPool.InitBuffer(foldTmpBuf, tempSize);
        }
    }

    // mode2 buffer分配（分配参数复制自原InitStage2Mode2Buffer；cache多分配1行作ReduceSum
    // 临时行——ComputeOnce的tempIndex=cacheBufferCount*cFactor槽位需在分配口径内）
    __aicore__ inline void InitMode2Buffer()
    {
        bufPool.InitBuffer(inQueueChannelM2, TRIPLE_BUFFER,
                           static_cast<uint32_t>(nFactor) * static_cast<uint32_t>(cFactor) * sizeof(float));
        bufPool.InitBuffer(outQueueReduceM2, DOUBLE_BUFFER, static_cast<uint32_t>(cFactor) * sizeof(U));
        bufPool.InitBuffer(
            cacheBufM2, static_cast<uint32_t>(cacheBufferCount + 1) * static_cast<uint32_t>(cFactor) * sizeof(float));
    }

    // mode1：cFactor切C轴 + 核内二分折叠
    __aicore__ inline void ProcessMode1(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut)
    {
        uint32_t stage4CurCoreCNum = (curBlockIdx_ == (coreUsed - 1)) ? cTailBlockFactor : cBlockFactor;
        uint32_t quotient = (stage4CurCoreCNum + cFactor - 1) / cFactor;
        for (uint32_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t cOffset = ubLoopIdx * cFactor + curBlockIdx_ * cBlockFactor;
            uint32_t currentC = (ubLoopIdx == (quotient - 1)) ? (stage4CurCoreCNum - (quotient - 1) * cFactor) :
                                                                cFactor;
            if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
                Stage4Mode1B16Compute(inQueueChannel, outQueueReduce, castTmpBuf, foldTmpBuf, workspace, gmOut, cOffset,
                                      currentC);
            } else {
                Stage4Mode1B32Compute(inQueueChannel, outQueueReduce, castTmpBuf, foldTmpBuf, workspace, gmOut, cOffset,
                                      currentC);
            }
        }
    }

    // mode2：N轴nFactor分块 + 主块折叠块 + UpdataCache
    __aicore__ inline void ProcessMode2(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut)
    {
        Stage4Mode2Compute(workspace, gmOut, inQueueChannelM2, outQueueReduceM2, cacheBufM2);
    }
    // mode2：解析专属tiling字段，其余loop/tail参考stage2在init内直接计算
    // （所有核处理同样的N数量，N不分主尾核；C轴主尾核块数由CPerCore/CTailCore算出）
    __aicore__ inline void InitMode2Tiling(const ra_reduce_common* __restrict tilingData)
    {
        nFactor = tilingData->NFactor;
        basicBlockLoop = tilingData->BasicBlock;
        resultCacheID = tilingData->ResultCacheId;
        int64_t nFullLoop = reduceNCnt / nFactor; // N轴满块轮数
        nMainFoldCount = nFullLoop - basicBlockLoop;
        nTail = reduceNCnt - nFullLoop * nFactor;
        cacheBufferCount = tilingData->cacheBufferCount;
        int64_t curCoreC = (curBlockIdx_ == static_cast<int32_t>(coreUsed) - 1) ? cTailBlockFactor : cBlockFactor;
        cBlockLoop = CeilDiv(curCoreC, static_cast<int64_t>(cFactor));
        cTail = curCoreC - (cBlockLoop - 1) * cFactor;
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
            Stage4Mode2ComputeOnce(i, cFactor, workspace, gmOut, inQueueChannel, outQueueReduce, cacheBuf);
        }
        Stage4Mode2ComputeOnce(cBlockLoop - 1, cTail, workspace, gmOut, inQueueChannel, outQueueReduce, cacheBuf);
    }

    __aicore__ inline void Stage4Mode2ComputeOnce(int64_t ubTimes, int64_t currentCNum,
                                                  const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut,
                                                  TQue<QuePosition::VECIN, 3>& inQueueChannel,
                                                  TQue<QuePosition::VECOUT, 2>& outQueueReduce,
                                                  TBuf<TPosition::VECCALC>& cacheBuf)
    {
        int64_t baseOffset = static_cast<int64_t>(cBlockFactor) * curBlockIdx_; // 本核C slice起点
        int64_t resultOffset = baseOffset + ubTimes * cFactor;
        int64_t currentCAlignNum = (currentCNum + (BLOCK_BYTES / sizeof(float)) - 1) / (BLOCK_BYTES / sizeof(float)) *
                                   (BLOCK_BYTES / sizeof(float));
        LocalTensor<float> sumAllCacheUb = cacheBuf.Get<float>();

        for (int64_t basicBlockIdx = 0; basicBlockIdx < basicBlockLoop; basicBlockIdx++) {
            int64_t sum1Offset = ubTimes * cFactor + basicBlockIdx * nFactor * cTotal;
            CopyInMode2(inQueueChannel, workspace[baseOffset], sum1Offset, nFactor, currentCNum);
            LocalTensor<float> sum1Ub = inQueueChannel.DeQue<float>();
            __ubuf__ float* sum1Local = (__ubuf__ float*)sum1Ub.GetPhyAddr();

            int64_t sum2Offset = ubTimes * cFactor + (basicBlockIdx + basicBlockLoop) * nFactor * cTotal;
            if (basicBlockIdx < nMainFoldCount) {
                CopyInMode2(inQueueChannel, workspace[baseOffset], sum2Offset, nFactor, currentCNum);
                LocalTensor<float> sum2Ub = inQueueChannel.DeQue<float>();
                __ubuf__ float* sum2Local = (__ubuf__ float*)sum2Ub.GetPhyAddr();
                FlodSumVF(sum1Local, sum2Local, nFactor * currentCAlignNum);
                inQueueChannel.FreeTensor(sum2Ub);
            } else if ((basicBlockIdx == nMainFoldCount) && (nTail > 0)) {
                CopyInMode2(inQueueChannel, workspace[baseOffset], sum2Offset, nTail, currentCNum);
                LocalTensor<float> sum2Ub = inQueueChannel.DeQue<float>();
                __ubuf__ float* sum2Local = (__ubuf__ float*)sum2Ub.GetPhyAddr();
                FlodSumVF(sum1Local, sum2Local, nTail * currentCAlignNum);
                inQueueChannel.FreeTensor(sum2Ub);
            }
            int64_t cacheId = GetCacheId(basicBlockIdx);
            int64_t tempIndex = cacheBufferCount * cFactor;
            uint32_t shape[] = {static_cast<uint32_t>(nFactor), static_cast<uint32_t>(currentCAlignNum)};
            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sumAllCacheUb[tempIndex], sum1Ub, shape, false);
            inQueueChannel.FreeTensor(sum1Ub);
            UpdateCacheStage2Mode2<float>(sumAllCacheUb, sumAllCacheUb[tempIndex], cacheId, cFactor, currentCNum);
        }

        LocalTensor<U> outTensor = outQueueReduce.template AllocTensor<U>();
        if constexpr (IsSameType<U, float>::value) {
            DataCopy(outTensor, sumAllCacheUb[resultCacheID * cFactor],
                     Aligned(static_cast<int64_t>(cFactor), static_cast<int64_t>(GetUbBlockSize() / sizeof(float))));
        } else {
            __ubuf__ U* outLocal = (__ubuf__ U*)outTensor.GetPhyAddr();
            __ubuf__ float* sumResultCacheLocal = (__ubuf__ float*)sumAllCacheUb[resultCacheID * cFactor].GetPhyAddr();
            VFCastFloat2T<U>(outLocal, sumResultCacheLocal, cFactor, GetVRegSize());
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

    // ---------------- mode3：N轴多核切分（C偏小N偏大，lngv3 transpose同构无transpose）----------------
    // 第一步：本核N行partial reduce（mode2同款主块/折叠块+UpdataCache，C轴1VL等宽切块，
    // 尾块溢读列随结果丢弃），结果行CopyUB2UB过出队后fp32写partial区本核行
    __aicore__ inline void ProcessMode3Partial(const GlobalTensor<float>& workspace,
                                               const GlobalTensor<float>& partialWorkspace)
    {
        for (int64_t i = 0; i < cBlockLoop - 1; i++) {
            Stage4Mode3PartialComputeOnce(i, workspace, partialWorkspace);
        }
        Stage4Mode3PartialComputeOnce(cBlockLoop - 1, workspace, partialWorkspace);
    }

    // mode3单块partial计算：本核N行按主块/折叠块+UpdataCache累加（mode2 ComputeOnce同构，
    // N行基换成nRowBase*cTotal），cache结果行写出partial区本核行（fp32无cast）
    __aicore__ inline void Stage4Mode3PartialComputeOnce(int64_t ubTimes, const GlobalTensor<float>& workspace,
                                                         const GlobalTensor<float>& partialWorkspace)
    {
        int64_t baseOffset = nRowBase * cTotal; // 本核N行基（元素）
        LocalTensor<float> sumAllCacheUb = cacheBufM2.Get<float>();
        int64_t loopCnt = basicBlockLoop ? basicBlockLoop : 1; // 无主块也至少1个尾块（lngv3同构）
        for (int64_t basicBlockIdx = 0; basicBlockIdx < loopCnt; basicBlockIdx++) {
            int64_t curN = (basicBlockLoop != 0) ? nFactor : nTail;
            int64_t sum1Offset = ubTimes * cFactor + basicBlockIdx * nFactor * cTotal;
            CopyInMode2(inQueueChannelM2, workspace[baseOffset], sum1Offset, curN, cFactor);
            LocalTensor<float> sum1Ub = inQueueChannelM2.DeQue<float>();
            __ubuf__ float* sum1Local = (__ubuf__ float*)sum1Ub.GetPhyAddr();
            // 折叠块：非2的幂部分累加到主块上（mode2同款；无主块时无折叠）
            if (basicBlockLoop != 0 &&
                ((basicBlockIdx < nMainFoldCount) || (basicBlockIdx == nMainFoldCount && nTail > 0))) {
                int64_t foldN = (basicBlockIdx < nMainFoldCount) ? nFactor : nTail;
                int64_t sum2Offset = ubTimes * cFactor + (basicBlockIdx + basicBlockLoop) * nFactor * cTotal;
                CopyInMode2(inQueueChannelM2, workspace[baseOffset], sum2Offset, foldN, cFactor);
                LocalTensor<float> sum2Ub = inQueueChannelM2.DeQue<float>();
                __ubuf__ float* sum2Local = (__ubuf__ float*)sum2Ub.GetPhyAddr();
                FlodSumVF(sum1Local, sum2Local, static_cast<int32_t>(foldN * cFactor));
                inQueueChannelM2.FreeTensor(sum2Ub);
            }
            int64_t cacheId = GetCacheId(basicBlockIdx);
            int64_t tempIndex = cacheBufferCount * cFactor;
            uint32_t shape[] = {static_cast<uint32_t>(curN), static_cast<uint32_t>(cFactor)};
            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sumAllCacheUb[tempIndex], sum1Ub, shape, false);
            inQueueChannelM2.FreeTensor(sum1Ub);
            UpdateCacheStage2Mode2<float>(sumAllCacheUb, sumAllCacheUb[tempIndex], cacheId, cFactor, cFactor);
        }
        // 本核partial行写出（fp32无cast）：cache结果行CopyUB2UB过出队再搬出（lngv3 CopyOutData样式）
        LocalTensor<float> partialUb = outQueuePartialM3.AllocTensor<float>();
        CopyUB2UB(partialUb, sumAllCacheUb[resultCacheID * cFactor], cFactor);
        outQueuePartialM3.EnQue(partialUb);
        partialUb = outQueuePartialM3.DeQue<float>();
        CopyOut<float>(partialWorkspace[curBlockIdx_ * nRowPitch + ubTimes * cFactor], partialUb, cFactor);
        outQueuePartialM3.FreeTensor(partialUb);
    }

    // mode3第二步：第0核取全部核中间结果做一次RA reduce（lngv3 Stage2同构），按C轴1VL等宽
    // 切块（尾块溢读列随结果丢弃），cast后写出
    __aicore__ inline void ProcessMode3Final(const GlobalTensor<float>& partialWorkspace, GlobalTensor<U>& gmOut)
    {
        for (int64_t i = 0; i < cBlockLoop - 1; i++) {
            Stage4Mode3FinalComputeOnce(i, cFactor, partialWorkspace, gmOut);
        }
        Stage4Mode3FinalComputeOnce(cBlockLoop - 1, cTail, partialWorkspace, gmOut);
    }

    // mode3单块合并计算：[coreUsed,cFactor]跨核RA归约（merge块cFactor列全宽，输出仅写有效列）
    __aicore__ inline void Stage4Mode3FinalComputeOnce(int64_t ubTimes, int64_t currentCNum,
                                                       const GlobalTensor<float>& partialWorkspace,
                                                       GlobalTensor<U>& gmOut)
    {
        CopyInMode3Merge(inQueueMergeM3, partialWorkspace[ubTimes * cFactor], coreUsed, nRowPitch);
        LocalTensor<float> mergeUb = inQueueMergeM3.DeQue<float>();
        uint32_t shape[] = {static_cast<uint32_t>(coreUsed), static_cast<uint32_t>(cFactor)};
        LocalTensor<U> outTensor = outQueueReduceM2.template AllocTensor<U>();
        if constexpr (IsSameType<U, float>::value) {
            // 输出即float，ReduceSum直接写入outTensor
            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(outTensor, mergeUb, shape, false);
        } else {
            // 输出非float：先归约到cache临时行（tempIndex槽位，mode2同款）再cast
            LocalTensor<float> sumAllCacheUb = cacheBufM2.Get<float>();
            __ubuf__ U* outLocal = (__ubuf__ U*)outTensor.GetPhyAddr();
            __ubuf__ float* sumLocal = (__ubuf__ float*)sumAllCacheUb[cacheBufferCount * cFactor].GetPhyAddr();
            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sumAllCacheUb[cacheBufferCount * cFactor], mergeUb,
                                                                 shape, false);
            VFCastFloat2T<U>(outLocal, sumLocal, cFactor, GetVRegSize());
        }
        inQueueMergeM3.FreeTensor(mergeUb);
        outQueueReduceM2.EnQue(outTensor);
        outTensor = outQueueReduceM2.template DeQue<U>();
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = static_cast<uint32_t>(currentCNum * sizeof(U));
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        DataCopyPad(gmOut[ubTimes * cFactor], outTensor, copyOutParams);
        outQueueReduceM2.FreeTensor(outTensor);
    }

    // mode3合并搬入：[rowCnt,cFactor]块（GM行距srcRowWidth，UB行距cFactor连续）
    __aicore__ inline void CopyInMode3Merge(TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<float>& inGm,
                                            int64_t rowCnt, int64_t srcRowWidth)
    {
        DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = static_cast<uint32_t>(rowCnt);
        dataCopyExtParams.blockLen = static_cast<uint32_t>(cFactor * sizeof(float));
        dataCopyExtParams.srcStride = static_cast<uint32_t>((srcRowWidth - cFactor) * sizeof(float));
        dataCopyExtParams.dstStride = 0;
        DataCopyPadExtParams<float> dataCopyPadExtParams{false, 0, 0, 0};
        LocalTensor<float> mergeUb = inQueue.AllocTensor<float>();
        DataCopyPad(mergeUb, inGm, dataCopyExtParams, dataCopyPadExtParams);
        inQueue.EnQue(mergeUb);
    }

    // mode3：解析N轴切分字段，其余NFactor/主块轮数/cache层数等loop类派生量参考mode2在init内
    // 按本核N行直接计算（NFactor取UB预算内最大2的幂，放不下则砍半重试；nTotalLoop==1时主块
    // 轮数为0——lngv3退化约定，kernel按“无主块也至少处理1个尾块”处理）
    __aicore__ inline void InitMode3Tiling(const ra_reduce_common* __restrict tilingData)
    {
        nPerCore = tilingData->NPerCore;
        nTailCore = tilingData->NTailCore;
        curCoreN = (curBlockIdx_ == static_cast<int32_t>(coreUsed) - 1) ? nTailCore : nPerCore;
        nRowBase = static_cast<int64_t>(curBlockIdx_) * nPerCore;
        // NFactor初值：预算粗解的最大2的幂（合并块/出队占用先扣除，cache层数在循环内精确校验）
        int64_t nFactorCap = (static_cast<int64_t>(ubSize) / (cFactor * static_cast<int64_t>(sizeof(float))) -
                              SCALE_COEF_TWO - static_cast<int64_t>(coreUsed)) /
                             SCALE_COEF_THREE;
        nFactor = (nFactorCap >= SCALE_COEF_ONE) ? FindNearestPower2(nFactorCap + SCALE_COEF_ONE) : SCALE_COEF_ONE;
        // 精确口径校验循环：主块轮数/cache层数随NFactor变化，放不下则砍半重试（nFactor=1时
        // cache层数有界、总占用恒可行）
        while (true) {
            int64_t nFullLoop = curCoreN / nFactor; // N轴满块轮数
            int64_t nTotalLoop = (curCoreN + nFactor - 1) / nFactor;
            basicBlockLoop = 0;
            if (nTotalLoop > SCALE_COEF_FOUR) {
                basicBlockLoop = SCALE_COEF_ONE
                                 << (SCALE_COEF_SIXTY_THREE - __builtin_clzl(nTotalLoop - SCALE_COEF_ONE));
            } else if (nTotalLoop > SCALE_COEF_TWO) {
                basicBlockLoop = SCALE_COEF_TWO;
            } else if (nTotalLoop > SCALE_COEF_ONE) {
                basicBlockLoop = SCALE_COEF_ONE;
            }
            nMainFoldCount = nFullLoop - basicBlockLoop;
            nTail = curCoreN - nFullLoop * nFactor;
            cacheBufferCount = (basicBlockLoop != 0) ? SCALE_COEF_SIXTY_FOUR - __builtin_clzl(basicBlockLoop) :
                                                       SCALE_COEF_ONE;
            resultCacheID = (basicBlockLoop != 0) ?
                                __builtin_popcountll((basicBlockLoop - SCALE_COEF_ONE) ^ basicBlockLoop) -
                                    SCALE_COEF_ONE :
                                0;
            // buffer精确占用：inQueue(3)+cache(层数+1临时行)+partial出队(2)+out出队(2)+合并块(2核数)
            int64_t bytes = (SCALE_COEF_THREE * nFactor + cacheBufferCount + SCALE_COEF_ONE + SCALE_COEF_TWO +
                             SCALE_COEF_TWO + SCALE_COEF_TWO * static_cast<int64_t>(coreUsed)) *
                            cFactor * static_cast<int64_t>(sizeof(float));
            if (bytes <= static_cast<int64_t>(ubSize) || nFactor == SCALE_COEF_ONE) {
                break;
            }
            nFactor /= SCALE_COEF_TWO;
        }
        // C轴1VL等宽切块（C不分核全列参与），partial区行距=cBlockLoop*cFactor
        cBlockLoop = CeilDiv(static_cast<int64_t>(cTotal), static_cast<int64_t>(cFactor));
        cTail = cTotal - (cBlockLoop - 1) * cFactor;
        nRowPitch = cBlockLoop * cFactor;
    }

    // mode3 buffer分配：复用mode2的inQueueChannelM2/cacheBufM2/outQueueReduceM2（mode互斥），
    // 新增partial fp32行出队与第0核合并块入队；cache多分配1行作ReduceSum临时行（与mode2口径一致）
    __aicore__ inline void InitMode3Buffer()
    {
        bufPool.InitBuffer(inQueueChannelM2, TRIPLE_BUFFER,
                           static_cast<uint32_t>(nFactor) * static_cast<uint32_t>(cFactor) * sizeof(float));
        bufPool.InitBuffer(
            cacheBufM2, static_cast<uint32_t>(cacheBufferCount + 1) * static_cast<uint32_t>(cFactor) * sizeof(float));
        bufPool.InitBuffer(outQueuePartialM3, DOUBLE_BUFFER, static_cast<uint32_t>(cFactor) * sizeof(float));
        bufPool.InitBuffer(inQueueMergeM3, DOUBLE_BUFFER,
                           static_cast<uint32_t>(coreUsed) * static_cast<uint32_t>(cFactor) * sizeof(float));
        bufPool.InitBuffer(outQueueReduceM2, DOUBLE_BUFFER, static_cast<uint32_t>(cFactor) * sizeof(U));
    }

private:
    int32_t curBlockIdx_ = 0;
    // init/buffer自管理所需：复用主kernel的pipe，本类pool分配前reset并挂回basePool
    TPipe* pipe_ = nullptr;
    uint32_t ubSize = 0;
    NlaseReduceBufPool bufPool;
    // mode1 buffer（Init内从bufPool分配，与主kernel各stage同模式）
    TQue<QuePosition::VECIN, 2> inQueueChannel;
    TQue<QuePosition::VECOUT, 2> outQueueReduce;
    TBuf<TPosition::VECCALC> castTmpBuf;
    TBuf<TPosition::VECCALC> foldTmpBuf;
    // mode2/mode3 buffer（mode互斥复用同一组；partial出队/合并入队为mode3新增）
    TQue<QuePosition::VECIN, 3> inQueueChannelM2;
    TQue<QuePosition::VECOUT, 2> outQueueReduceM2;
    TBuf<TPosition::VECCALC> cacheBufM2;
    TQue<QuePosition::VECOUT, 2> outQueuePartialM3;
    TQue<QuePosition::VECIN, 2> inQueueMergeM3;
    // 公共tiling字段（ra_reduce_common公共部分）
    uint32_t stage4Mode = 1;       // ReduceMode：模式（1/2/3）
    uint32_t cTotal = 0;           // C：输出C总长（workspace行宽）
    uint32_t cFactor = 0;          // CFactorAlign：单次UB处理的C数量（各mode共用）
    uint32_t cBlockFactor = 0;     // CPerCore：主核处理的C数量（mode1/mode2）
    uint32_t cTailBlockFactor = 0; // CTailCore：尾核处理的C数量（mode1/mode2）
    uint32_t coreUsed = 0;         // coreNum：使用的核数
    int32_t reduceNCnt = 0;        // N：reduce的N数量（workspace行数）
    int32_t binaryAddQuotient = 0; // mode1: N>8时二分折叠前半长度
    int32_t binaryAddK = 0;        // mode1: N>8时二分折叠层数
    // mode2/mode3 tiling字段（mode2下发NFactor/BasicBlock/ResultCacheId/cacheBufferCount）
    int64_t nFactor = 0;          // NFactor：单次N轴切分数量（mode3为kernel侧派生）
    int64_t basicBlockLoop = 0;   // BasicBlock：主块轮数（mode3为kernel侧派生）
    int64_t resultCacheID = 0;    // ResultCacheId：cache result索引（mode3为kernel侧派生）
    int64_t cacheBufferCount = 0; // cacheBufferCount：UpdataCache层数（mode3为kernel侧派生）
    // mode3 tiling字段（NPerCore/NTailCore下发）
    int64_t nPerCore = 0;  // NPerCore：主核处理的N数量（r轴多核切分）
    int64_t nTailCore = 0; // NTailCore：尾核处理的N数量
    // mode2/mode3 init内参考stage2直接计算（tiling不下发）
    int64_t nMainFoldCount = 0; // 折叠块数 = N/NFactor - BasicBlock（mode3为本核N行口径）
    int64_t nTail = 0;          // N方向尾块（mode3为本核N行口径）
    int64_t cBlockLoop = 0;     // 本核C满块数（mode2为本核C slice，mode3为整C切块）
    int64_t cTail = 0;          // 本核C尾块（mode3为C轴末块有效宽度）
    // mode3 init内直接计算（tiling不下发）
    int64_t curCoreN = 0;  // 本核N行数（主核NPerCore/尾核NTailCore）
    int64_t nRowBase = 0;  // 本核N行基（元素，= blockIdx*NPerCore）
    int64_t nRowPitch = 0; // partial区行距（元素，= cBlockLoop*cFactor）

    const int32_t STAGE4_MODE_1 = 1;
    const int32_t STAGE4_MODE_2 = 2;
    const int32_t STAGE4_MODE_3 = 3;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t TRIPLE_BUFFER = 3;
    const int64_t SCALE_COEF_ONE = 1;
    const int64_t SCALE_COEF_TWO = 2;
    const int64_t SCALE_COEF_THREE = 3;
    const int64_t SCALE_COEF_FOUR = 4;
    const int64_t SCALE_COEF_EIGHT = 8;
    const int64_t SCALE_COEF_SIXTY_THREE = 63;
    const int64_t SCALE_COEF_SIXTY_FOUR = 64;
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
#endif // GROUP_NORM_GRAD_RA_REDUCE_COMMON_H
