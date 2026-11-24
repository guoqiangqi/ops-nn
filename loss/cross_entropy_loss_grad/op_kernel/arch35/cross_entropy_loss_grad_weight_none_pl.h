/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file cross_entropy_loss_grad_weight_none_pl.h
 * \brief weight-none arch35 kernel.
 *        sizeof(T1)==2 && labelSmoothing==0: double-buffered prefetch pipeline (in/out queues each hold two
 *        physical buffers), register-fused low precision store (no fp32 UB staging) and per-row scalar hoist.
 *        sizeof(T1)!=2 || labelSmoothing!=0: baseline implementation, kept verbatim.
 */
#ifndef CROSS_ENTROPY_LOSS_GRAD_WEIGHT_NONE_PL_H
#define CROSS_ENTROPY_LOSS_GRAD_WEIGHT_NONE_PL_H

#include "cross_entropy_loss_grad_base.h"

namespace CrossEntropyLossGradRegbase {

template <typename T1, typename T2>
class CrossEntropyLossGradWeightNonePl : protected CrossEntropyLossGradBase<T1, T2> {
public:
    __aicore__ inline CrossEntropyLossGradWeightNonePl(){};
    __aicore__ inline void Init(GM_ADDR grad_loss, GM_ADDR log_prob, GM_ADDR target, GM_ADDR weight, GM_ADDR grad_zloss,
                                GM_ADDR lse_for_zloss, GM_ADDR x_grad, GM_ADDR workspace,
                                const CrossEntropyLossGradRegbaseTilingData& tilingData);
    __aicore__ inline void Process();

protected:
    /* baseline path: sizeof(T1)!=2 or labelSmoothing!=0, identical to CrossEntropyLossGradWeightNone */
    __aicore__ inline void ComputerEachBatch(uint64_t nLoopIdx, uint64_t peerLoopN, uint64_t nLoopNum);
    __aicore__ inline void ComputeLog(uint64_t nLoopIdx, uint64_t peerLoopN, uint64_t cLoopIdx, uint64_t calcLen);
    __aicore__ inline void SmoothLabel(uint64_t nLoopIdx, uint64_t calcLen, LocalTensor<T1>& logProbLocal);
    __aicore__ inline void InitUBBase();
    /* low precision pipelined path: sizeof(T1)==2 && labelSmoothing==0 */
    __aicore__ inline void InitUBLowp();
    __aicore__ inline void CopyInLowp(uint64_t nLoopIdx, uint64_t cLoopIdx, uint64_t calcLen);
    __aicore__ inline void CopyOutLowp(uint64_t nLoopIdx, uint64_t cLoopIdx, uint64_t calcLen);
    __aicore__ inline uint64_t ChunkLenLowp(uint64_t cLoopIdx);
    __aicore__ inline void ComputeChunkLowp(uint64_t calcLen, float nllLossGradScalar, bool fixTarget, uint64_t fixLane);
    __aicore__ inline void ProcessRowLowp(uint64_t nLoopIdx, uint64_t peerLoopN, float nllLossGradScalar,
                                          uint64_t targetValue);
    __aicore__ inline void ProcessPerCoreLowp(uint64_t peerLoopNIdx, uint64_t nLoopNum);
    __aicore__ inline void ProcessPerCore(uint64_t peerLoopNIdx, uint64_t nLoopNum);

private:
    TBuf<TPosition::VECCALC> fp32Buf4;

    LocalTensor<T1> xGradLocal;
    LocalTensor<float> fp32Buf4Local;

    TQue<QuePosition::VECIN, 3> inQueLogProbPl_;
    TQue<QuePosition::VECOUT, 2> outQueXGradPl_;
    bool lowpPipeline = false;
};

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::Init(
    GM_ADDR grad_loss, GM_ADDR log_prob, GM_ADDR target, GM_ADDR weight, GM_ADDR grad_zloss, GM_ADDR lse_for_zloss,
    GM_ADDR x_grad, GM_ADDR workspace, const CrossEntropyLossGradRegbaseTilingData& tilingData)
{
    this->InitData(tilingData);
    this->coreIndex = GetBlockIdx();
    if constexpr (sizeof(T1) == 2) {
        lowpPipeline = (this->labelSmoothing == 0);
        if (lowpPipeline) {
            InitUBLowp();
        } else {
            InitUBBase();
        }
    } else {
        InitUBBase();
    }

    if (this->coreIndex < this->frontCoreNum) {
        this->logOffset = this->coreIndex * this->colVal * this->frontRowNum;
        this->targetOffset = this->coreIndex * this->frontRowNum;
        this->nPeerCoreNum = this->frontRowNum;
    } else {
        this->logOffset = this->frontCoreNum * this->colVal * this->frontRowNum +
                          (this->coreIndex - this->frontCoreNum) * this->colVal * this->tailRowNum;
        this->targetOffset =
            this->frontCoreNum * this->frontRowNum + (this->coreIndex - this->frontCoreNum) * this->tailRowNum;
        this->nPeerCoreNum = this->tailRowNum; // 确定该核需要处理多少行，target一次处理多少个数
    }

    this->nLoopTimes = this->nPeerCoreNum / this->alignNLoopNum;
    this->nLoopTail = this->nPeerCoreNum % this->alignNLoopNum;
    this->gradLossGm.SetGlobalBuffer((__gm__ T1*)grad_loss);
    this->logProbGm.SetGlobalBuffer((__gm__ T1*)log_prob + this->logOffset);
    this->targetGm.SetGlobalBuffer((__gm__ T2*)target);
    this->weightGm.SetGlobalBuffer((__gm__ float*)weight);
    this->xGradGm.SetGlobalBuffer((__gm__ T1*)x_grad + this->logOffset);
    this->workspaceGm.SetGlobalBuffer((__gm__ float*)workspace);
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::InitUBBase()
{
    uint32_t inOutQueInputSize = MASK;
    inOutQueInputSize = this->alignNCNum > this->colLoopNumTail ? this->alignNCNum :
                                                                  AlignUp(this->colLoopNumTail, MASK);
    this->pipe.InitBuffer(this->inQueLogProb_, BUFFER_NUM, inOutQueInputSize * sizeof(T1)); // c
    this->pipe.InitBuffer(this->outQueXGrad_, BUFFER_NUM, inOutQueInputSize * sizeof(T1));  // c
    this->pipe.InitBuffer(this->inQueTarget_, BUFFER_NUM, this->targetSize);
    if (this->reduction == REDUCTION_NONE) {
        this->pipe.InitBuffer(this->inQueGradLoss_, BUFFER_NUM, this->gradLossSize);
    }
    this->pipe.InitBuffer(this->ignoreSelectBuf_, this->ignoreSize);
    this->pipe.InitBuffer(this->targetCastBuf_, this->targetCastSize);
    if (this->labelSmoothing != 0) {
        this->pipe.InitBuffer(this->smoothBuf_, this->smoothSize);
        this->smoothLocal = this->smoothBuf_.template Get<float>();
    }
    if (this->reduction == REDUCTION_MEAN) {
        this->pipe.InitBuffer(this->blockBuf2, this->tBuf2Size);
        this->pipe.InitBuffer(this->blockBuf3, this->tBuf2Size);
        this->pipe.InitBuffer(this->weightMask, this->tBuf3Size);
        this->blockBuf2Local = this->blockBuf2.template Get<float>();
        this->blockBuf3Local = this->blockBuf3.template Get<float>();
        this->weightMaskLocal = this->weightMask.template Get<float>();
    }
    this->ignoreSelect = this->ignoreSelectBuf_.template Get<float>();
    this->targetCast = this->targetCastBuf_.template Get<float>();

    uint64_t bufferSize = this->alignColLoopNum > this->colLoopNumTail ? this->alignColLoopNum :
                                                                         AlignUp(this->colLoopNumTail, MASK);
    bufferSize = bufferSize > 256 ? bufferSize : 256;
    this->pipe.InitBuffer(fp32Buf4, bufferSize * sizeof(float));
    fp32Buf4Local = fp32Buf4.Get<float>();
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::InitUBLowp()
{
    uint32_t inOutQueInputSize = MASK;
    inOutQueInputSize = this->alignNCNum > this->colLoopNumTail ? this->alignNCNum :
                                                                  AlignUp(this->colLoopNumTail, MASK);
    this->pipe.InitBuffer(inQueLogProbPl_, 3, inOutQueInputSize * sizeof(T1)); // c, three physical buffers
    this->pipe.InitBuffer(outQueXGradPl_, 2, inOutQueInputSize * sizeof(T1));  // c, two physical buffers
    this->pipe.InitBuffer(this->inQueTarget_, BUFFER_NUM, this->targetSize);
    if (this->reduction == REDUCTION_NONE) {
        this->pipe.InitBuffer(this->inQueGradLoss_, BUFFER_NUM, this->gradLossSize);
    }
    this->pipe.InitBuffer(this->ignoreSelectBuf_, this->ignoreSize);
    this->pipe.InitBuffer(this->targetCastBuf_, this->targetCastSize);
    if (this->reduction == REDUCTION_MEAN) {
        this->pipe.InitBuffer(this->blockBuf2, this->tBuf2Size);
        this->pipe.InitBuffer(this->blockBuf3, this->tBuf2Size);
        this->pipe.InitBuffer(this->weightMask, this->tBuf3Size);
        this->blockBuf2Local = this->blockBuf2.template Get<float>();
        this->blockBuf3Local = this->blockBuf3.template Get<float>();
        this->weightMaskLocal = this->weightMask.template Get<float>();
    }
    this->ignoreSelect = this->ignoreSelectBuf_.template Get<float>();
    this->targetCast = this->targetCastBuf_.template Get<float>();
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::SmoothLabel(uint64_t nLoopIdx, uint64_t calcLen,
                                                                            LocalTensor<T1>& logProbLocal)
{
    this->PipeV2S();
    float smoothGradScalar = this->smoothLocal.GetValue(nLoopIdx);

    this->PipeS2V();
    float smoothGradreduceSum = smoothGradScalar * this->colVal;
    uint32_t oneRepeat = platform::GetVRegSize() / sizeof(float);
    uint32_t totalLen = calcLen;
    uint32_t repeatTimes = CeilDivision(totalLen, oneRepeat);
    auto logProbAddr = (__ubuf__ T1*)logProbLocal.GetPhyAddr();
    auto xGradTmpAddr = (__ubuf__ float*)fp32Buf4Local.GetPhyAddr();
    auto xGradAddr = (__ubuf__ T1*)xGradLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::MaskReg pregUp;
        Reg::MaskReg pregT;
        Reg::RegTensor<float> regLogProb;
        Reg::RegTensor<float> regXGrad;
        Reg::RegTensor<float> regSmooth;
        Reg::RegTensor<float> regSmoothGrad;
        for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
            pregUp = Reg::UpdateMask<float>(totalLen);
            this->LoadRegTensor(regLogProb, logProbAddr, pregUp, (int32_t)oneRepeat);
            Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(regXGrad, xGradTmpAddr, (int32_t)oneRepeat);
            Reg::Exp(regLogProb, regLogProb, pregUp);
            Reg::Muls(regSmooth, regLogProb, smoothGradreduceSum, pregUp);
            Reg::Duplicate(regSmoothGrad, smoothGradScalar, pregUp);
            Reg::Sub(regSmooth, regSmooth, regSmoothGrad, pregUp);
            Reg::Add(regSmooth, regSmooth, regXGrad, pregUp);
            this->CopyOutRegTensor(xGradAddr, regSmooth, pregUp, (int32_t)oneRepeat);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::ComputeLog(uint64_t nLoopIdx, uint64_t peerLoopN,
                                                                           uint64_t cLoopIdx, uint64_t calcLen)
{
    LocalTensor<T1> logProbLocal = this->inQueLogProb_.template DeQue<T1>();
    this->ComputeLogPre(logProbLocal, fp32Buf4Local, nLoopIdx, peerLoopN, cLoopIdx, calcLen);
    xGradLocal = this->outQueXGrad_.template AllocTensor<T1>();
    if (this->labelSmoothing == 0) {
        if constexpr (IsSameType<T1, float>::value) {
            uint32_t peerLoopNum = B8_MAX_NUM * MASK;
            uint32_t repeatLoop = calcLen / peerLoopNum;
            uint32_t tailNum = calcLen % peerLoopNum;
            for (int32_t i = 0; i < repeatLoop; i++) {
                Copy(xGradLocal[i * peerLoopNum], fp32Buf4Local[i * peerLoopNum], MASK, B8_MAX_NUM, {1, 1, 8, 8});
            }
            if (tailNum != 0) {
                Copy(xGradLocal[repeatLoop * peerLoopNum], fp32Buf4Local[repeatLoop * peerLoopNum], MASK,
                     (tailNum + MASK - 1) / MASK, {1, 1, 8, 8});
            }
        } else {
            Cast(xGradLocal, fp32Buf4Local, RoundMode::CAST_RINT, calcLen);
        }
    } else {
        SmoothLabel(nLoopIdx, calcLen, logProbLocal);
    }
    this->inQueLogProb_.template FreeTensor(logProbLocal);
    this->outQueXGrad_.template EnQue<T1>(xGradLocal);
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::ComputerEachBatch(uint64_t nLoopIdx,
                                                                                   uint64_t peerLoopN,
                                                                                   uint64_t nLoopNum)
{
    for (uint64_t cLoopIdx = 0; cLoopIdx < this->colLoop; cLoopIdx++) {
        this->CopyInLog(nLoopIdx + peerLoopN, cLoopIdx, this->alignColLoopNum);
        ComputeLog(nLoopIdx, peerLoopN, cLoopIdx, this->alignColLoopNum);
        this->CopyOutLog(nLoopIdx + peerLoopN, cLoopIdx, this->alignColLoopNum);
    }
    if (this->colLoopNumTail != 0) {
        this->CopyInLog(nLoopIdx + peerLoopN, this->colLoop, this->colLoopNumTail);
        ComputeLog(nLoopIdx, peerLoopN, this->colLoop, this->colLoopNumTail);
        this->CopyOutLog(nLoopIdx + peerLoopN, this->colLoop, this->colLoopNumTail);
    }
}

template <typename T1, typename T2>
__aicore__ inline uint64_t CrossEntropyLossGradWeightNonePl<T1, T2>::ChunkLenLowp(uint64_t cLoopIdx)
{
    return (cLoopIdx < this->colLoop) ? this->alignColLoopNum : this->colLoopNumTail;
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::CopyInLowp(uint64_t nLoopIdx, uint64_t cLoopIdx,
                                                                            uint64_t calcLen)
{
    LocalTensor<T1> logProbLocal = inQueLogProbPl_.AllocTensor<T1>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(calcLen * sizeof(T1)), 0, 0, 0};
    DataCopyPadExtParams<T1> padParams{false, 0, 0, 0};
    DataCopyPad(logProbLocal, this->logProbGm[nLoopIdx * this->colVal + cLoopIdx * this->alignColLoopNum], copyParams,
                padParams);
    inQueLogProbPl_.EnQue(logProbLocal);
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::CopyOutLowp(uint64_t nLoopIdx, uint64_t cLoopIdx,
                                                                             uint64_t calcLen)
{
    LocalTensor<T1> xGradOutLocal = outQueXGradPl_.DeQue<T1>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(calcLen * sizeof(T1)), 0, 0, 0};
    DataCopyPad(this->xGradGm[nLoopIdx * this->colVal + cLoopIdx * this->alignColLoopNum], xGradOutLocal, copyParams);
    outQueXGradPl_.FreeTensor(xGradOutLocal);
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::ComputeChunkLowp(uint64_t calcLen,
                                                                                  float nllLossGradScalar,
                                                                                  bool fixTarget, uint64_t fixLane)
{
    LocalTensor<T1> logProbLocal = inQueLogProbPl_.template DeQue<T1>();
    xGradLocal = outQueXGradPl_.template AllocTensor<T1>();
    uint32_t oneRepeat = platform::GetVRegSize() / sizeof(float);
    uint32_t totalLen = calcLen;
    uint32_t repeatTimes = CeilDivision(totalLen, oneRepeat);
    auto logProbAddr = (__ubuf__ T1*)logProbLocal.GetPhyAddr();
    auto xGradAddr = (__ubuf__ T1*)xGradLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::MaskReg pregUp;
        Reg::RegTensor<float> regLogProb;
        for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
            pregUp = Reg::UpdateMask<float>(totalLen);
            this->LoadRegTensor(regLogProb, logProbAddr, pregUp, (int32_t)oneRepeat);
            Reg::Exp(regLogProb, regLogProb, pregUp);
            Reg::Muls(regLogProb, regLogProb, nllLossGradScalar, pregUp);
            this->CopyOutRegTensor(xGradAddr, regLogProb, pregUp, (int32_t)oneRepeat);
        }
    }
    if (fixTarget) {
        uint64_t groupOff = fixLane - (fixLane % oneRepeat);
        uint64_t fixLanes = calcLen - groupOff;
        fixLanes = fixLanes > oneRepeat ? oneRepeat : fixLanes;
        uint32_t laneInGroup = static_cast<uint32_t>(fixLane - groupOff);
        uint32_t fixCount = static_cast<uint32_t>(fixLanes);
        float negGradScalar = -nllLossGradScalar;
        uint32_t fixCountUpd = fixCount;
        uint32_t hiCountUpd = laneInGroup + 1;
        uint32_t loCountUpd = laneInGroup;
        auto fixSrcAddr = (__ubuf__ T1*)logProbLocal.GetPhyAddr() + groupOff;
        auto fixDstAddr = (__ubuf__ T1*)xGradLocal.GetPhyAddr() + groupOff;
        __VEC_SCOPE__
        {
            Reg::MaskReg pregAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::MaskReg pregFix = Reg::UpdateMask<float>(fixCountUpd);
            Reg::MaskReg pregHi = Reg::UpdateMask<float>(hiCountUpd);
            Reg::MaskReg pregLo = Reg::UpdateMask<float>(loCountUpd);
            Reg::MaskReg pregFixT;
            Reg::RegTensor<float> regHi;
            Reg::RegTensor<float> regLo;
            Reg::RegTensor<float> regOneHot;
            Reg::RegTensor<float> regDelta;
            Reg::RegTensor<float> regFix;
            Reg::RegTensor<T1> regIn;
            Reg::RegTensor<T1> regTmp;
            Reg::RegTensor<T1> regOut;
            Reg::Duplicate(regHi, 1.0f, pregHi);
            Reg::Duplicate(regLo, 1.0f, pregLo);
            Reg::Sub(regOneHot, regHi, regLo, pregAll);
            Reg::Muls(regDelta, regOneHot, negGradScalar, pregAll);
            Reg::LoadAlign<T1>(regIn, fixSrcAddr);
            Reg::UnPack((Reg::RegTensor<int32_t>&)regTmp, (Reg::RegTensor<int16_t>&)regIn);
            Reg::Cast<float, T1, CrossEntropyLossGradBase<T1, T2>::castTrait0>(regFix, regTmp, pregAll);
            Reg::Exp(regFix, regFix, pregAll);
            Reg::Muls(regFix, regFix, nllLossGradScalar, pregAll);
            Reg::Add<float, Reg::MaskMergeMode::MERGING>(regFix, regFix, regDelta, pregFix);
            Reg::Cast<T1, float, CrossEntropyLossGradBase<T1, T2>::castTrait1>(regTmp, regFix, pregAll);
            Reg::Pack((Reg::RegTensor<uint16_t>&)regOut, (Reg::RegTensor<uint32_t>&)regTmp);
            Reg::Pack(pregFixT, pregFix);
            Reg::StoreAlign<T1>(fixDstAddr, regOut, pregFixT);
        }
    }
    inQueLogProbPl_.template FreeTensor(logProbLocal);
    outQueXGradPl_.template EnQue<T1>(xGradLocal);
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::ProcessRowLowp(uint64_t nLoopIdx, uint64_t peerLoopN,
                                                                                float nllLossGradScalar,
                                                                                uint64_t targetValue)
{
    uint64_t chunkNum = this->colLoop + ((this->colLoopNumTail != 0) ? 1 : 0);
    uint64_t fixChunk = targetValue / this->alignColLoopNum;
    uint64_t fixLane = targetValue % this->alignColLoopNum;

    for (uint64_t cLoopIdx = 0; cLoopIdx < chunkNum; cLoopIdx++) {
        ComputeChunkLowp(ChunkLenLowp(cLoopIdx), nllLossGradScalar, cLoopIdx == fixChunk, fixLane);
        if (cLoopIdx + 2 < chunkNum) {
            CopyInLowp(nLoopIdx + peerLoopN, cLoopIdx + 2, ChunkLenLowp(cLoopIdx + 2));
        }
        if (cLoopIdx > 0) {
            CopyOutLowp(nLoopIdx + peerLoopN, cLoopIdx - 1, ChunkLenLowp(cLoopIdx - 1));
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::ProcessPerCoreLowp(uint64_t peerLoopNIdx,
                                                                                    uint64_t nLoopNum)
{
    if (nLoopNum == 0) {
        return;
    }
    uint64_t chunkNum = this->colLoop + ((this->colLoopNumTail != 0) ? 1 : 0);
    /* targetCast is produced by the reduction VF above: one V->S handover serves all rows of this group, the
       per-row scalar/target reads below stay outside the chunk loop and no V<->S traffic remains inside it */
    this->PipeV2S();
    /* two-chunk read-ahead prologue: row 0's first min(2, chunkNum) chunks are in flight before row 0's scalar reads */
    CopyInLowp(peerLoopNIdx, 0, ChunkLenLowp(0));
    if (chunkNum > 1) {
        CopyInLowp(peerLoopNIdx, 1, ChunkLenLowp(1));
    }
    for (uint64_t nLoopIdx = 0; nLoopIdx < nLoopNum; nLoopIdx++) {
        float nllLossGradScalar = this->targetCast.GetValue(nLoopIdx);
        this->PipeS2V();
        uint64_t targetValue = this->targetGm.GetValue(this->targetOffset + nLoopIdx + peerLoopNIdx);
        assert((0 <= targetValue && targetValue < this->colVal), "target data %lu out of range[%d %d)!\n", targetValue,
               0, this->colVal);
        if (nLoopIdx > 0) {
            /* the previous row's last CopyOut waits here, after this row's scalar reads */
            CopyOutLowp(peerLoopNIdx + nLoopIdx - 1, chunkNum - 1, ChunkLenLowp(chunkNum - 1));
        }
        ProcessRowLowp(nLoopIdx, peerLoopNIdx, nllLossGradScalar, targetValue);
        if (nLoopIdx + 1 < nLoopNum) {
            /* cross-row read-ahead: the next row's first min(2, chunkNum) CopyIns are issued before this row's last CopyOut */
            CopyInLowp(peerLoopNIdx + nLoopIdx + 1, 0, ChunkLenLowp(0));
            if (chunkNum > 1) {
                CopyInLowp(peerLoopNIdx + nLoopIdx + 1, 1, ChunkLenLowp(1));
            }
        }
    }
    CopyOutLowp(peerLoopNIdx + nLoopNum - 1, chunkNum - 1, ChunkLenLowp(chunkNum - 1));
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::ProcessPerCore(uint64_t peerLoopNIdx,
                                                                                uint64_t nLoopNum)
{
    if (this->ignoreIndex >= 0) {
        this->ComputeIgnoreMask(nLoopNum, peerLoopNIdx);
    }
    if (this->reduction == REDUCTION_NONE) {
        if (this->labelSmoothing == 0) {
            this->GradReductionNone(nLoopNum, peerLoopNIdx);
        } else {
            this->GradReductionNoneSmooth(nLoopNum, peerLoopNIdx);
        }
    } else if (this->reduction == REDUCTION_MEAN) {
        float reduceFactor = this->rowVal;
        if (this->ignoreIndex >= 0) {
            if (this->nLoopTimes == 0) {
                this->WeightReduceSumTailN(nLoopNum, peerLoopNIdx, this->ignoreSelect);
                this->PipeV2S();
            }
            reduceFactor = this->blockBuf2Local.GetValue(0);
            this->PipeS2V();
        }
        if (this->labelSmoothing == 0) {
            this->GradReductionMeanSum(reduceFactor, nLoopNum);
        } else {
            this->GradReductionMeanSumSmooth(reduceFactor, nLoopNum);
        }
    } else {
        if (this->labelSmoothing == 0) {
            this->GradReductionMeanSum(1.0f, nLoopNum);
        } else {
            this->GradReductionMeanSumSmooth(1.0f, nLoopNum);
        }
    }
    if constexpr (sizeof(T1) == 2) {
        if (lowpPipeline) {
            ProcessPerCoreLowp(peerLoopNIdx, nLoopNum);
            return;
        }
    }
    for (uint64_t nLoopIdx = 0; nLoopIdx < nLoopNum; nLoopIdx++) {
        ComputerEachBatch(nLoopIdx, peerLoopNIdx, nLoopNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void CrossEntropyLossGradWeightNonePl<T1, T2>::Process()
{
    if (this->reduction == REDUCTION_MEAN && this->ignoreIndex >= 0 && this->nLoopTimes != 0) {
        this->WeightReduceSum();
    }
    for (uint64_t n = 0; n < this->nLoopTimes; n++) {
        ProcessPerCore(n * this->alignNLoopNum, this->alignNLoopNum);
    }
    if (this->nLoopTail != 0) {
        ProcessPerCore(this->nLoopTimes * this->alignNLoopNum, this->nLoopTail);
    }
}

} // namespace CrossEntropyLossGradRegbase
#endif // CROSS_ENTROPY_LOSS_GRAD_WEIGHT_NONE_PL_H
