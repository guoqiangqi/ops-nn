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
 * mode=1：cFactor切C轴 + 核内二分折叠；mode=2：N轴nFactor分块 + 主块折叠块 + UpdataCache。
 * tiling解析、buffer分配（分配前reset本类pool并挂回basePool）与执行核数包裹均由本类
 * Init/Process自管理；调用方仅需传入tilingdata指针与复用的pipe/basePool，
 * mode1/mode2与buffer细节对外不可见。
 * tilingdata只下发公共字段（N/C/CPerCore/CTailCore/coreNum/CFactorAlign/ReduceMode）
 * 与各mode专属字段（mode1: binaryAdd*；mode2: BasicBlock/ResultCacheId/NFactor），
 * loop/tail类派生量（mode2的cBlockLoop/cTail/nMainFoldCount/nTail）
 * 参考stage2在Init内直接计算。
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

    // 解析tiling并自管理本stage的init与buffer分配（dgamma/dbeta双流三段式）：
    // tilingData为调用方GET_TILING_DATA_MEMBER得到的本地子tilingdata指针（公共与各mode专属
    // 切分量tiling时已算好，非本mode字段为0）；pipeIn/ubSizeIn/basePool为主kernel复用的pipe与pool；
    // dgammaRequired/dbetaRequired为两输出流的require开关（自调用方收纳，Process三段各自判断，
    // 两流buffer按需独立分配——单require时退化为单流）。分配空间前先把本类pool reset并挂回
    // basePool（与主kernel各stage Init同模式）；执行核数包裹收敛于此：非参与核在pool reset前
    // 直接返回，不做任何分配。
    __aicore__ inline void Init(const ra_reduce_common* __restrict tilingData, TPipe* pipeIn, uint32_t ubSizeIn,
                                NlaseReduceBufPool& basePool, bool dgammaRequired, bool dbetaRequired)
    {
        curBlockIdx_ = GetBlockIdx();
        dgammaRequired_ = dgammaRequired;
        dbetaRequired_ = dbetaRequired;
        cTotal = static_cast<uint32_t>(tilingData->C);
        reduceNCnt = static_cast<int32_t>(tilingData->N);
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
        } else {
            InitMode2Tiling(tilingData);
            InitMode2Buffer();
        }
    }

    // dgWorkspace/dbWorkspace: [reduceNCnt][C] fp32；dgammaOut/dbetaOut: [C] U类型输出
    // 双流三段式：dgamma/dbeta两流的搬运/计算/搬出段在公共件内各自判断require并交织推进
    // （两流互为流水掩盖，替代调用方分输出两次串行整流水）；执行核数包裹与mode1/mode2派发
    // 均在内部消化，调用方不感知
    __aicore__ inline void Process(const GlobalTensor<float>& dgWorkspace, GlobalTensor<U>& dgammaOut,
                                   const GlobalTensor<float>& dbWorkspace, GlobalTensor<U>& dbetaOut)
    {
        if (curBlockIdx_ >= static_cast<int32_t>(coreUsed)) {
            return;
        }
        if (stage4Mode == STAGE4_MODE_1) {
            ProcessMode1(dgWorkspace, dgammaOut, dbWorkspace, dbetaOut);
        } else {
            ProcessMode2(dgWorkspace, dgammaOut, dbWorkspace, dbetaOut);
        }
    }

private:
    // mode1 buffer分配（分配参数复制自原InitStage2Mode1Buffer；两流按require独立分配，
    // castTmp需跨计算/搬出两段持有故各流独立，foldTmp为计算段内scratch两流共享）
    __aicore__ inline void InitMode1Buffer()
    {
        uint32_t cFactorAlign = (((cFactor * sizeof(U) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) / sizeof(U);
        uint32_t tempSize = static_cast<uint32_t>((static_cast<int64_t>(reduceNCnt) + 7) / 8) * cFactorAlign *
                            sizeof(float);
        if (dgammaRequired_) {
            bufPool.InitBuffer(inQueueChannelDg, DOUBLE_BUFFER,
                               static_cast<uint32_t>(reduceNCnt + 1) * cFactorAlign * sizeof(float));
            bufPool.InitBuffer(outQueueReduceDg, DOUBLE_BUFFER, cFactorAlign * sizeof(U));
            if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
                bufPool.InitBuffer(castTmpBufDg, cFactorAlign * sizeof(float));
            }
        }
        if (dbetaRequired_) {
            bufPool.InitBuffer(inQueueChannelDb, DOUBLE_BUFFER,
                               static_cast<uint32_t>(reduceNCnt + 1) * cFactorAlign * sizeof(float));
            bufPool.InitBuffer(outQueueReduceDb, DOUBLE_BUFFER, cFactorAlign * sizeof(U));
            if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
                bufPool.InitBuffer(castTmpBufDb, cFactorAlign * sizeof(float));
            }
        }
        if (reduceNCnt > 8) {
            bufPool.InitBuffer(foldTmpBuf, tempSize);
        }
    }

    // mode2 buffer分配（分配参数复制自原InitStage2Mode2Buffer；cache多分配1行作ReduceSum
    // 临时行——ComputeOnce的tempIndex=cacheBufferCount*cFactor槽位需在分配口径内；
    // 两流按require独立分配，cache跨basicBlock累积故各流独立）
    __aicore__ inline void InitMode2Buffer()
    {
        if (dgammaRequired_) {
            bufPool.InitBuffer(inQueueChannelM2Dg, TRIPLE_BUFFER,
                               static_cast<uint32_t>(nFactor) * static_cast<uint32_t>(cFactor) * sizeof(float));
            bufPool.InitBuffer(outQueueReduceM2Dg, DOUBLE_BUFFER, static_cast<uint32_t>(cFactor) * sizeof(U));
            bufPool.InitBuffer(cacheBufM2Dg, static_cast<uint32_t>(cacheBufferCount + 1) *
                                                 static_cast<uint32_t>(cFactor) * sizeof(float));
        }
        if (dbetaRequired_) {
            bufPool.InitBuffer(inQueueChannelM2Db, TRIPLE_BUFFER,
                               static_cast<uint32_t>(nFactor) * static_cast<uint32_t>(cFactor) * sizeof(float));
            bufPool.InitBuffer(outQueueReduceM2Db, DOUBLE_BUFFER, static_cast<uint32_t>(cFactor) * sizeof(U));
            bufPool.InitBuffer(cacheBufM2Db, static_cast<uint32_t>(cacheBufferCount + 1) *
                                                 static_cast<uint32_t>(cFactor) * sizeof(float));
        }
    }

    // mode1：cFactor切C轴 + 核内二分折叠（双流三段式：搬运/计算/搬出段各自按require判断，
    // 两流交织推进互为流水掩盖——第二流的搬运与第一流的计算由队列双buffer重叠，替代
    // 两输出各走一遍完整串行流水）
    __aicore__ inline void ProcessMode1(const GlobalTensor<float>& dgWorkspace, GlobalTensor<U>& dgammaOut,
                                        const GlobalTensor<float>& dbWorkspace, GlobalTensor<U>& dbetaOut)
    {
        uint32_t stage4CurCoreCNum = (curBlockIdx_ == (coreUsed - 1)) ? cTailBlockFactor : cBlockFactor;
        uint32_t quotient = (stage4CurCoreCNum + cFactor - 1) / cFactor;
        for (uint32_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t cOffset = ubLoopIdx * cFactor + curBlockIdx_ * cBlockFactor;
            uint32_t currentC = (ubLoopIdx == (quotient - 1)) ? (stage4CurCoreCNum - (quotient - 1) * cFactor) :
                                                                cFactor;
            // ===== 搬运段：两流workspace tile各自按需搬入 =====
            if (dgammaRequired_) {
                ReduceNMode1Wsp2Ub(inQueueChannelDg, dgWorkspace, cOffset, currentC);
            }
            if (dbetaRequired_) {
                ReduceNMode1Wsp2Ub(inQueueChannelDb, dbWorkspace, cOffset, currentC);
            }
            // ===== 计算段：各自DeQue→折叠→EnQue（castTmp各流独立，foldTmp共享scratch） =====
            if (dgammaRequired_) {
                Mode1ComputeOnce(inQueueChannelDg, outQueueReduceDg, castTmpBufDg, foldTmpBuf, currentC);
            }
            if (dbetaRequired_) {
                Mode1ComputeOnce(inQueueChannelDb, outQueueReduceDb, castTmpBufDb, foldTmpBuf, currentC);
            }
            // ===== 搬出段：各自DeQue→DataCopyPad→Free =====
            if (dgammaRequired_) {
                Mode1CopyOutOnce(outQueueReduceDg, dgammaOut, cOffset, currentC);
            }
            if (dbetaRequired_) {
                Mode1CopyOutOnce(outQueueReduceDb, dbetaOut, cOffset, currentC);
            }
        }
    }

    // mode1单流计算段：DeQue→按N档位折叠→EnQue（fp32直接折叠写入outQue tensor，b16先折叠
    // 到castTmp再VFCastFloat2T——两dtype路径统一于此；N档位选择与原B32/B16Compute逐字一致）
    __aicore__ inline void Mode1ComputeOnce(TQue<QuePosition::VECIN, 2>& inQueue,
                                            TQue<QuePosition::VECOUT, 2>& outQueue,
                                            TBuf<TPosition::VECCALC>& castTmpBuf, TBuf<TPosition::VECCALC>& foldTmpBuf,
                                            uint32_t currentCNum)
    {
        LocalTensor<float> inUb = inQueue.template DeQue<float>();
        LocalTensor<U> outUb = outQueue.AllocTensor<U>();
        __ubuf__ float* inUbAddr = (__ubuf__ float*)inUb.GetPhyAddr();
        __ubuf__ U* outUbAddr = (__ubuf__ U*)outUb.GetPhyAddr();
        __ubuf__ float* resultAddr = (__ubuf__ float*)outUbAddr; // fp32：直接写outQue tensor
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            LocalTensor<float> castTmpUb = castTmpBuf.Get<float>();
            resultAddr = (__ubuf__ float*)castTmpUb.GetPhyAddr(); // b16：先折叠到castTmp再cast
        }
        if (reduceNCnt <= SCALE_COEF_TWO) {
            ReduceNMode1LessThan2(inUbAddr, resultAddr, currentCNum);
        } else if (reduceNCnt <= SCALE_COEF_FOUR) {
            ReduceNMode1LessThan4(inUbAddr, resultAddr, currentCNum);
        } else if (reduceNCnt <= SCALE_COEF_EIGHT) {
            ReduceNMode1LessThan8(inUbAddr, resultAddr, currentCNum);
        } else {
            LocalTensor<float> tempUb = foldTmpBuf.AllocTensor<float>();
            __ubuf__ float* tempUbAddr = (__ubuf__ float*)tempUb.GetPhyAddr();
            ReduceNMode1MoreThan8(inUbAddr, tempUbAddr, resultAddr, currentCNum);
        }
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            VFCastFloat2T<U>(outUbAddr, resultAddr, currentCNum, VecLen_);
        }
        inQueue.FreeTensor(inUb);
        outQueue.EnQue(outUb);
    }

    // mode1单流搬出段：DeQue→DataCopyPad→Free
    __aicore__ inline void Mode1CopyOutOnce(TQue<QuePosition::VECOUT, 2>& outQueue, GlobalTensor<U>& gmOut,
                                            int64_t cOffset, uint32_t currentCNum)
    {
        LocalTensor<U> outResultUb = outQueue.template DeQue<U>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentCNum * sizeof(U)), 0, 0, 0};
        DataCopyPad(gmOut[cOffset], outResultUb, copyParams);
        outQueue.FreeTensor(outResultUb);
    }

    // mode2：N轴nFactor分块 + 主块折叠块 + UpdataCache（双流按c块交织：每c块两流各自
    // ComputeOnce，块内TRIPLE_BUFFER流水已覆盖延迟；两流buffer/cache独立）
    __aicore__ inline void ProcessMode2(const GlobalTensor<float>& dgWorkspace, GlobalTensor<U>& dgammaOut,
                                        const GlobalTensor<float>& dbWorkspace, GlobalTensor<U>& dbetaOut)
    {
        for (int64_t i = 0; i < cBlockLoop - 1; i++) {
            if (dgammaRequired_) {
                Stage4Mode2ComputeOnce(i, cFactor, dgWorkspace, dgammaOut, inQueueChannelM2Dg, outQueueReduceM2Dg,
                                       cacheBufM2Dg);
            }
            if (dbetaRequired_) {
                Stage4Mode2ComputeOnce(i, cFactor, dbWorkspace, dbetaOut, inQueueChannelM2Db, outQueueReduceM2Db,
                                       cacheBufM2Db);
            }
        }
        if (dgammaRequired_) {
            Stage4Mode2ComputeOnce(cBlockLoop - 1, cTail, dgWorkspace, dgammaOut, inQueueChannelM2Dg,
                                   outQueueReduceM2Dg, cacheBufM2Dg);
        }
        if (dbetaRequired_) {
            Stage4Mode2ComputeOnce(cBlockLoop - 1, cTail, dbWorkspace, dbetaOut, inQueueChannelM2Db, outQueueReduceM2Db,
                                   cacheBufM2Db);
        }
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

private:
    int32_t curBlockIdx_ = 0;
    // init/buffer自管理所需：复用主kernel的pipe，本类pool分配前reset并挂回basePool
    TPipe* pipe_ = nullptr;
    uint32_t ubSize = 0;
    NlaseReduceBufPool bufPool;
    // mode1 buffer（Init内从bufPool分配，与主kernel各stage同模式；两流按require独立分配，
    // castTmp跨计算/搬出两段持有故各流独立，foldTmp为计算段内scratch两流共享）
    TQue<QuePosition::VECIN, 2> inQueueChannelDg;
    TQue<QuePosition::VECIN, 2> inQueueChannelDb;
    TQue<QuePosition::VECOUT, 2> outQueueReduceDg;
    TQue<QuePosition::VECOUT, 2> outQueueReduceDb;
    TBuf<TPosition::VECCALC> castTmpBufDg;
    TBuf<TPosition::VECCALC> castTmpBufDb;
    TBuf<TPosition::VECCALC> foldTmpBuf;
    // mode2 buffer（两流按require独立分配，cache跨basicBlock累积故各流独立）
    TQue<QuePosition::VECIN, 3> inQueueChannelM2Dg;
    TQue<QuePosition::VECIN, 3> inQueueChannelM2Db;
    TQue<QuePosition::VECOUT, 2> outQueueReduceM2Dg;
    TQue<QuePosition::VECOUT, 2> outQueueReduceM2Db;
    TBuf<TPosition::VECCALC> cacheBufM2Dg;
    TBuf<TPosition::VECCALC> cacheBufM2Db;
    // 双流require（Init自调用方收纳，Process三段各自判断；单require退化为单流）
    bool dgammaRequired_ = true;
    bool dbetaRequired_ = true;
    // 公共tiling字段（ra_reduce_common公共部分）
    uint32_t stage4Mode = 1;       // ReduceMode：模式（1/2）
    uint32_t cTotal = 0;           // C：输出C总长（workspace行宽）
    uint32_t cFactor = 0;          // CFactorAlign：单次UB处理的C数量（两mode共用）
    uint32_t cBlockFactor = 0;     // CPerCore：主核处理的C数量
    uint32_t cTailBlockFactor = 0; // CTailCore：尾核处理的C数量
    uint32_t coreUsed = 0;         // coreNum：使用的核数
    int32_t reduceNCnt = 0;        // N：reduce的N数量（workspace行数）
    int32_t binaryAddQuotient = 0; // mode1: N>8时二分折叠前半长度
    int32_t binaryAddK = 0;        // mode1: N>8时二分折叠层数
    // mode2 tiling字段
    int64_t nFactor = 0;          // NFactor：单次N轴切分数量
    int64_t basicBlockLoop = 0;   // BasicBlock：主块轮数
    int64_t resultCacheID = 0;    // ResultCacheId：cache result索引
    int64_t cacheBufferCount = 0; // cacheBufferCount：UpdataCache层数
    // mode2 init内参考stage2直接计算（tiling不下发）
    int64_t nMainFoldCount = 0; // 折叠块数 = N/NFactor - BasicBlock
    int64_t nTail = 0;          // N方向尾块
    int64_t cBlockLoop = 0;     // 本核C满块数
    int64_t cTail = 0;          // 本核C尾块

    const int32_t STAGE4_MODE_1 = 1;
    const int32_t STAGE4_MODE_2 = 2;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t TRIPLE_BUFFER = 3;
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
#endif // GROUP_NORM_GRAD_RA_REDUCE_COMMON_H
