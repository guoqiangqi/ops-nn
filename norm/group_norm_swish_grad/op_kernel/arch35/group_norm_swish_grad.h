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
 * \file group_norm_swish_grad.h
 * \brief
 */
#ifndef GROUP_NORM_SWISH_GRAD_H
#define GROUP_NORM_SWISH_GRAD_H

#include "kernel_operator.h"
using namespace AscendC;

template <typename T, bool isDeterministic>
class GroupNormSwishGrad
{
public:
    __aicore__ inline GroupNormSwishGrad(
        GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR dx, GM_ADDR dgamma,
        GM_ADDR dbeta, GM_ADDR workspace, GroupNormSwishGradTilingData* tilingData);

    __aicore__ inline void Process();

private:
    //----------------------------------------------MODE0--------------------------------------//
    __aicore__ inline void CopyInMode0(int32_t taskIdx);

    __aicore__ inline void ComputeMode0(int32_t taskIdx);

    //----------------------------------------------MODE1--------------------------------------//
    __aicore__ inline void ComputeMode1(int32_t taskIdx);

    //----------------------------------------------MODE3--------------------------------------//
    __aicore__ inline void CopyInX(uint32_t offset, uint32_t processNum);

    __aicore__ inline void ComputeDgamma(int32_t iterCGIdx, const LocalTensor<float>& temp1Local,
        const LocalTensor<float>& temp2Local, uint32_t offset, uint32_t processNum);

    __aicore__ inline void ComputeMode3(int32_t taskIdx);

    //----------------------------------------------tools_func--------------------------------------//
    __aicore__ inline void InitOutputGm();

    __aicore__ inline void InitUnifiedBuffer(GroupNormSwishGradTilingData* tilingData);

    __aicore__ inline void GetMeanRstd(int32_t taskIdx);

    __aicore__ inline void CustomDataCopyIn(
        const LocalTensor<float>& inLocal, TBuf<TPosition::VECCALC>& tbuf, const GlobalTensor<T>& gm, const uint32_t offset,
        const uint32_t count);

    __aicore__ inline void CustomDataCopyIn(
        LocalTensor<float>& inLocal, const uint32_t ubOffset, TBuf<TPosition::VECCALC>& tbuf, GlobalTensor<T>& gm,
        const uint32_t gmOffset, const uint32_t count);

    __aicore__ inline void CustomDataCopyOut(
        LocalTensor<float>& outLocal, const uint32_t gmOffset, TBuf<TPosition::VECCALC>& tbuf, const uint32_t count);

    __aicore__ inline void CustomDataCopyOut(
        LocalTensor<float>& outLocal, const uint32_t ubOffset, const uint32_t gmOffset, TBuf<TPosition::VECCALC>& tbuf,
        const uint32_t count);

    __aicore__ inline void CustomDataCopyOut(
        LocalTensor<float>& outLocal, GlobalTensor<T>& gmOut, const uint32_t gmOffset, TBuf<TPosition::VECCALC>& tbuf,
        const uint32_t count);

    __aicore__ inline void Fp32DgammaDbeta2Gm(
        uint32_t channelIdx, GlobalTensor<float>& dgammaOut, const LocalTensor<float>& dgammaUb,
        GlobalTensor<float>& dbetaOut, const LocalTensor<float>& dbetaUb);

    __aicore__ inline void NonFp32DgammaDbeta2Gm(
        uint32_t channelIdx, GlobalTensor<T>& dgammaOut, const LocalTensor<float>& dgammaUb,
        GlobalTensor<T>& dbetaOut, const LocalTensor<float>& dbetaUb, TBuf<TPosition::VECCALC>& dgammaTbuf,
        TBuf<TPosition::VECCALC>& dbetaTbuf);

    __aicore__ inline void ModeSelection(
        int32_t taskIdx, const LocalTensor<float>& dgammaUb, const LocalTensor<float>& dbetaUb);

    __aicore__ inline uint32_t DivCeil(uint32_t a, uint32_t b);

    __aicore__ inline uint32_t Ceil(uint32_t a, uint32_t b);

    __aicore__ inline uint32_t Floor(uint32_t a, uint32_t b);

    static __simd_vf__ inline void MulsAddsVf(__ubuf__ float* src0Ptr,
                                              float mulsScalarValue,
                                              float addsScalarValue,
                                              uint32_t calCount);

    __aicore__ inline void MulsAddsTemplate(const LocalTensor<float>& srcLocal, float addsScalarValue,
        float mulsScalarValue, int32_t calCount);

    static __simd_vf__ inline void SwishGradMulXVf(__ubuf__ float* dyNewPtr,
                                                   __ubuf__ float* xMulDyPtr,
                                                   __ubuf__ float* xPtr,
                                                   __ubuf__ float* dyPtr,
                                                   float gamma,
                                                   float beta,
                                                   float scaleFactor,
                                                   uint32_t calCount);

    __aicore__ inline void SwishGradMulXTemplate(const LocalTensor<float>& dyNewLocal,
        const LocalTensor<float>& xMulDyLocal, const LocalTensor<float>& xLocal, const LocalTensor<float>& dyLocal,
        float gamma, float beta, float scaleFactor, uint32_t calCount);

    static __simd_vf__ inline void SwishGradMulXReduceVf(__ubuf__ float* temp1Ptr,
                                                          __ubuf__ float* temp2Ptr,
                                                          __ubuf__ float* dyNewSumPtr,
                                                          __ubuf__ float* xMulDySumPtr,
                                                          __ubuf__ float* xPtr,
                                                          __ubuf__ float* dyPtr,
                                                          uint32_t cGIdx,
                                                          float gamma,
                                                          float beta,
                                                          float scaleFactor,
                                                          uint32_t calCount);

    __aicore__ inline void SwishGradMulXReduceTemplate(const LocalTensor<float>& temp1Local,
        const LocalTensor<float>& temp2Local, const LocalTensor<float>& dyNewSumLocal,
        const LocalTensor<float>& xMulDySumLocal, const LocalTensor<float>& xLocal, const LocalTensor<float>& dyLocal,
        uint32_t cGIdx, float gamma, float beta, float scaleFactor, uint32_t calCount);

    static __simd_vf__ inline void SwishGradMulXReduceUnAlignVf(__ubuf__ float* temp1Ptr,
                                                                 __ubuf__ float* temp2Ptr,
                                                                 __ubuf__ float* dyNewSumPtr,
                                                                 __ubuf__ float* xMulDySumPtr,
                                                                 __ubuf__ float* xPtr,
                                                                 __ubuf__ float* dyPtr,
                                                                 uint32_t cGIdx,
                                                                 float gamma,
                                                                 float beta,
                                                                 float scaleFactor,
                                                                 uint32_t calCount);

    __aicore__ inline void SwishGradMulXReduceUnAlignTemplate(const LocalTensor<float>& temp1Local,
        const LocalTensor<float>& temp2Local, const LocalTensor<float>& dyNewSumLocal,
        const LocalTensor<float>& xMulDySumLocal, const LocalTensor<float>& xLocal, const LocalTensor<float>& dyLocal,
        uint32_t cGIdx, float gamma, float beta, float scaleFactor, uint32_t calCount);

    static __simd_vf__ inline void SwishDxVf(__ubuf__ float* dxPtr,
                                             __ubuf__ float* xPtr,
                                             __ubuf__ float* dyPtr,
                                             float gamma,
                                             float beta,
                                             float scaleFactor,
                                             float rstdGamma,
                                             float c1Scale,
                                             float c2Scale,
                                             uint32_t calCount);

    __aicore__ inline void SwishDxTemplate(const LocalTensor<float>& dxLocal, const LocalTensor<float>& xLocal,
        const LocalTensor<float>& dyLocal, float gamma, float beta, float scaleFactor, float rstdGamma, float c1Scale,
        float c2Scale, uint32_t calCount);

    static __simd_vf__ inline void SwishDxUnAlignVf(__ubuf__ float* dxPtr,
                                                    __ubuf__ float* xPtr,
                                                    __ubuf__ float* dyPtr,
                                                    float gamma,
                                                    float beta,
                                                    float scaleFactor,
                                                    float rstdGamma,
                                                    float c1Scale,
                                                    float c2Scale,
                                                    uint32_t calCount);

    __aicore__ inline void SwishDxUnAlignTemplate(const LocalTensor<float>& dxLocal, const LocalTensor<float>& xLocal,
        const LocalTensor<float>& dyLocal, float gamma, float beta, float scaleFactor, float rstdGamma, float c1Scale,
        float c2Scale, uint32_t calCount);

    static __simd_vf__ inline void DualMulReduceSumVf(__ubuf__ float* src0Ptr,
                                             __ubuf__ float* src1Ptr,
                                             __ubuf__ float* src2Ptr,
                                             uint32_t calCount);

    __aicore__ inline void MulReduceSumTemplate(const LocalTensor<float>& dstLocal1,
        const LocalTensor<float>& dstLocal2, const LocalTensor<float>& srcLocal, uint32_t calCount, float& res1,
        float& res2);

    __aicore__ inline void InitBuffer4Stage2Mode0();

    __aicore__ inline void InitBuffer4Stage2Mode1();

    __aicore__ inline void InitBuffer4Stage2Mode2();

    __aicore__ inline void CastDgammaDbetaWsp2Gm(uint32_t channelIdx, uint32_t count);

    __aicore__ inline void ReduceAxisNWsp2Ub(
        TQue<QuePosition::VECIN, 1>& vecInQue, const GlobalTensor<float>& workspace, uint32_t workspaceOffset,
        uint32_t repeatTime, uint32_t count, const LocalTensor<float>& dstLocal);

    __aicore__ inline void ReduceDgammaDbetaWsp2Gm(
        uint32_t startOffset, uint32_t channelIdx, uint32_t count, uint32_t reduceAxisNum);

    __aicore__ inline void ReduceCastDgammaDbetaWsp2Gm(
        uint32_t channelIdx, uint32_t count, uint32_t reduceAxisNum);

private:
    // Pipe object
    TPipe pipe;
    // Que object
    TQue<QuePosition::VECIN, 1> inQueueDy, inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma, inQueueBeta;
    TQue<QuePosition::VECIN, 1> inQueueDgammaChannel, inQueueDbetaChannel;
    TQue<QuePosition::VECIN, 1> calQueueDgammaReduce, calQueueDbetaReduce;
    TBuf<TPosition::VECCALC> inTbufDyT, inTbufXT;
    TBuf<TPosition::VECCALC> inTbufGammaT, inTbufBetaT;
    TBuf<TPosition::VECCALC> outTbufDyNew, outTbufDswish;
    TBuf<TPosition::VECCALC> outTbufDgammaT, outTbufDbetaT;
    TBuf<TPosition::VECCALC> outTbufDgammaChannelT, outTbufDbetaChannelT;
    // Que for output
    TQue<QuePosition::VECOUT, 1> outQueueDgamma, outQueueDbeta, tempQueueHxw;
    // Global Memory
    GlobalTensor<T> dyGm, meanGm, rstdGm, xGm, gammaGm, betaGm;
    GlobalTensor<float> dgammaWorkspace, dbetaWorkspace;
    GlobalTensor<T> dxGm, dgammaGm, dbetaGm;
    uint32_t tilingKey;
    bool isGammaEqual = true;
    static constexpr uint32_t oneRepeatSizeB32 = AscendC::GetVecLen() / sizeof(float);
    uint32_t n;
    uint32_t c;
    uint32_t g;
    uint32_t hxw;
    uint32_t nxg;
    uint32_t cG;
    uint32_t allEleNum;
    // number of calculations on each core
    uint32_t eleNumPerGroup;
    // number of tiles on each core
    uint32_t eleNumPerChannel;
    uint32_t taskIdx;
    // number of calculations in each tile
    uint32_t tileLength;
    uint32_t taskNumPerCore;
    uint32_t taskNumPerTailCore;
    uint32_t tailCore;
    uint32_t curCoreTaskNum;
    uint32_t workspaceSize;
    uint32_t stage2CoreUsed;
    uint32_t castEleNum;
    uint32_t tailCastNum;
    int32_t curBlockIdx;
    int32_t startTaskId;
    float meanScalar;
    float rstdScalar;
    uint32_t mode2UbCapacityEle;
    uint32_t mode2UbIterationNum;
    uint32_t mode2UbTailNum;
    uint32_t coreBatchParts = 0;
    bool dxIsRequire;
    bool dgammaIsRequire;
    bool dbetaIsRequire;
    float swishScale;
    uint32_t tPerBlock;
    const uint32_t floatPerBlock = 8;
    const uint16_t dstBlkStride = 1;
    const uint16_t srcBlkStride = 1;
    const uint8_t dstRepStride = 8;
    const uint8_t srcRepStride = 8;
    const uint32_t blockBytes = 32;
    const uint32_t maxRepeatTimes = 255;
    const uint32_t comRepeatTimes = 64;
    const int32_t mode0 = 0;
    const int32_t mode1 = 1;
    const int32_t mode2 = 2;
    const int32_t mode3 = 3;
    const int doubleBuffer = 2;
    const int32_t vectorOnceBytes = 256;
};

template <typename T, bool isDeterministic>
__aicore__ inline GroupNormSwishGrad<T, isDeterministic>::GroupNormSwishGrad(
    GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR dx, GM_ADDR dgamma,
    GM_ADDR dbeta, GM_ADDR workspace, GroupNormSwishGradTilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    this->curBlockIdx = GetBlockIdx();
    this->tilingKey = tilingData->Tiling_key;
    this->n = tilingData->N;
    this->c = tilingData->C;
    this->g = tilingData->G;
    this->hxw = tilingData->HXW;
    this->nxg = tilingData->NXG;
    this->cG = tilingData->C_G;
    this->taskNumPerCore = tilingData->task_num_per_core;
    this->taskNumPerTailCore = tilingData->task_num_per_tail_core;
    this->tailCore = tilingData->tail_core;
    this->workspaceSize = tilingData->workSpaceSize;
    this->allEleNum = n * c * hxw;
    this->eleNumPerGroup = cG * hxw;
    this->eleNumPerChannel = hxw;
    this->dgammaIsRequire = static_cast<bool>(tilingData->dgamma_is_require);
    this->dbetaIsRequire = static_cast<bool>(tilingData->dbeta_is_require);
    this->swishScale = tilingData->swish_scale;
    this->stage2CoreUsed = tilingData->stage2CoreUsed;
    this->castEleNum = tilingData->castEleNum;
    this->tailCastNum = tilingData->tailCastNum;
    this->coreBatchParts = tilingData->coreBatchParts;
    this->curCoreTaskNum = this->taskNumPerCore;
    this->startTaskId = this->taskNumPerCore * this->curBlockIdx;

    if (this->curBlockIdx >= this->tailCore) {
        this->curCoreTaskNum = this->taskNumPerTailCore;
        this->startTaskId = this->taskNumPerTailCore * this->curBlockIdx + this->tailCore;
    }
    this->tPerBlock = blockBytes / sizeof(T);
    dyGm.SetGlobalBuffer((__gm__ T*)dy, this->allEleNum);
    meanGm.SetGlobalBuffer((__gm__ T*)mean, this->nxg);
    rstdGm.SetGlobalBuffer((__gm__ T*)rstd, this->nxg);
    xGm.SetGlobalBuffer((__gm__ T*)x, this->allEleNum);
    gammaGm.SetGlobalBuffer((__gm__ T*)gamma, this->c);
    betaGm.SetGlobalBuffer((__gm__ T*)beta, this->c);
    dxGm.SetGlobalBuffer((__gm__ T*)dx, this->allEleNum);
    dgammaGm.SetGlobalBuffer((__gm__ T*)dgamma, this->c);
    dbetaGm.SetGlobalBuffer((__gm__ T*)dbeta, this->c);
    dgammaWorkspace.SetGlobalBuffer((__gm__ float*)workspace, this->workspaceSize);
    dbetaWorkspace.SetGlobalBuffer((__gm__ float*)workspace + this->workspaceSize, this->workspaceSize);
    // init output or workspace
    InitOutputGm();
    // init unified buffer
    InitUnifiedBuffer(tilingData);
#ifndef __CCE_KT_TEST__
    // wait core
    SyncAll();
#endif
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::Process()
{
    // tiling strategy, pipeline parallel
    if (tilingKey == mode0) {
        for (int32_t taskIdx = 0; taskIdx < this->curCoreTaskNum; taskIdx++) {
            CopyInMode0(taskIdx + this->startTaskId);
            ComputeMode0(taskIdx + this->startTaskId);
        }
    } else if (tilingKey == mode1) {
        for (int32_t taskIdx = 0; taskIdx < this->curCoreTaskNum; taskIdx++) {
            GetMeanRstd(taskIdx + this->startTaskId);
            ComputeMode1(taskIdx + this->startTaskId);
        }
    } else if (tilingKey == mode3) {
        for (int32_t taskIdx = 0; taskIdx < this->curCoreTaskNum; taskIdx++) {
            GetMeanRstd(taskIdx + this->startTaskId);
            ComputeMode3(taskIdx + this->startTaskId);
        }
    }
    pipe.Reset();
    constexpr uint32_t splitCount = 2;
    if constexpr (!isDeterministic && !IsSameType<T, float>::value) {
#ifndef __CCE_KT_TEST__
        // wait core
        SyncAll();
#endif
        if (n != 1 && curBlockIdx < stage2CoreUsed) {
            InitBuffer4Stage2Mode0();
            // cast TO GM
            if (curBlockIdx < stage2CoreUsed - 1) {
                CastDgammaDbetaWsp2Gm(curBlockIdx * castEleNum, castEleNum);
            } else if (curBlockIdx == stage2CoreUsed - 1) {
                CastDgammaDbetaWsp2Gm(curBlockIdx * castEleNum, tailCastNum);
            }
        }
    } else if constexpr (isDeterministic && IsSameType<T, float>::value) {
#ifndef __CCE_KT_TEST__
        // wait core
        SyncAll();
#endif
        InitBuffer4Stage2Mode1();
        // reduceSUM TO GM
        //  0 ~ stage2CoreUsed - 2
        if (curBlockIdx < stage2CoreUsed - 1) {
            ReduceDgammaDbetaWsp2Gm(
                0, curBlockIdx * castEleNum, castEleNum, DivCeil(DivCeil(n, splitCount), splitCount));
        }
        // stage2CoreUsed ~ 2 * stage2CoreUsed -1
        else if (stage2CoreUsed <= curBlockIdx && curBlockIdx < splitCount * stage2CoreUsed - 1) {
            ReduceDgammaDbetaWsp2Gm(
                DivCeil(DivCeil(n, splitCount), splitCount) * c, (curBlockIdx % stage2CoreUsed) * castEleNum,
                castEleNum, (DivCeil(n, splitCount) - DivCeil(DivCeil(n, splitCount), splitCount)));
        }
        // stage2CoreUsed -1
        else if (curBlockIdx == stage2CoreUsed - 1) {
            ReduceDgammaDbetaWsp2Gm(
                0, curBlockIdx * castEleNum, tailCastNum, DivCeil(DivCeil(n, splitCount), splitCount));
        }
        // 2 * stage2CoreUsed -1
        else if (curBlockIdx == splitCount * stage2CoreUsed - 1) {
            ReduceDgammaDbetaWsp2Gm(
                DivCeil(DivCeil(n, splitCount), splitCount) * c, (curBlockIdx % stage2CoreUsed) * castEleNum,
                tailCastNum, (DivCeil(n, splitCount) - DivCeil(DivCeil(n, splitCount), splitCount)));
        }
    } else if constexpr (isDeterministic && !IsSameType<T, float>::value) {
#ifndef __CCE_KT_TEST__
        // wait core
        SyncAll();
#endif
        InitBuffer4Stage2Mode2();
        // reduceSUM And Cast TO GM
        if (curBlockIdx < stage2CoreUsed - 1) {
            ReduceCastDgammaDbetaWsp2Gm(curBlockIdx * castEleNum, castEleNum, DivCeil(n, splitCount));
        } else if (curBlockIdx == stage2CoreUsed - 1) {
            ReduceCastDgammaDbetaWsp2Gm(curBlockIdx * castEleNum, tailCastNum, DivCeil(n, splitCount));
        }
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CopyInMode0(int32_t taskIdx)
{
    // alloc tensor from queue memory
    uint32_t offset = taskIdx * this->eleNumPerGroup;
    uint32_t onceProcessEleNum = this->eleNumPerGroup;
    LocalTensor<float> dyLocal = inQueueDy.AllocTensor<float>();
    CustomDataCopyIn(dyLocal, inTbufDyT, dyGm, offset, onceProcessEleNum);
    inQueueDy.EnQue(dyLocal);
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    CustomDataCopyIn(xLocal, inTbufXT, xGm, offset, onceProcessEleNum);
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    GetMeanRstd(taskIdx);
    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    MulsAddsTemplate(xLocal, (float(-1.0) * this->meanScalar * this->rstdScalar), this->rstdScalar,
        this->eleNumPerGroup);
    inQueueX.EnQue(xLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ComputeMode0(int32_t taskIdx)
{
    // deque input tensors from VECIN queue
    uint32_t channelIdx = (taskIdx % this->g) * this->cG;
    LocalTensor<float> dyLocal = inQueueDy.DeQue<float>();
    LocalTensor<float> xLocal = inQueueX.DeQue<float>();
    LocalTensor<float> gammaLocal = inQueueGamma.AllocTensor<float>();
    LocalTensor<float> betaLocal = inQueueBeta.AllocTensor<float>();
    LocalTensor<float> temp1Local = outQueueDbeta.AllocTensor<float>();
    LocalTensor<float> temp2Local = outQueueDgamma.AllocTensor<float>();
    LocalTensor<float> tempHxwLocal = tempQueueHxw.AllocTensor<float>();
    LocalTensor<float> dyNew = outTbufDyNew.Get<float>(this->eleNumPerGroup);
    LocalTensor<float> dswishRes = outTbufDswish.Get<float>(this->eleNumPerGroup);
    Duplicate(temp1Local, 0.0f, this->cG);
    Duplicate(temp2Local, 0.0f, this->cG);
    PipeBarrier<PIPE_V>();

    CustomDataCopyIn(gammaLocal, inTbufGammaT, gammaGm, channelIdx, this->cG);
    CustomDataCopyIn(betaLocal, inTbufBetaT, betaGm, channelIdx, this->cG);
    // event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    // SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    // WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    float gamma = 0;
    float beta = 0;
    float scaleFactor = this->swishScale * float(-1.0);
    for (int32_t cGIdx = 0; cGIdx < this->cG; cGIdx++) {
        int32_t isAlign = (cGIdx * this->eleNumPerChannel) % this->floatPerBlock;
        gamma = gammaLocal.GetValue(cGIdx);
        beta = betaLocal.GetValue(cGIdx);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        if (isAlign == 0) {
            uint32_t offset = cGIdx * this->eleNumPerChannel;
            SwishGradMulXReduceTemplate(temp1Local, temp2Local, dyNew, dswishRes, xLocal[offset], dyLocal[offset],
                static_cast<uint32_t>(cGIdx), gamma, beta, scaleFactor, this->eleNumPerChannel);
        } else {
            uint32_t offset = cGIdx * this->eleNumPerChannel;
            SwishGradMulXReduceUnAlignTemplate(temp1Local, temp2Local, dyNew, dswishRes, xLocal[offset],
                dyLocal[offset], static_cast<uint32_t>(cGIdx), gamma, beta, scaleFactor, this->eleNumPerChannel);
        }
    }
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    ModeSelection(taskIdx, temp2Local, temp1Local);
    float c1 = 0;
    float c2 = 0;
    MulReduceSumTemplate(temp1Local, temp2Local, gammaLocal, cG, c1, c2);
    event_t eventIdMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    for (int32_t cGIdx = 0; cGIdx < this->cG; cGIdx++) {
        int32_t isAlign = (cGIdx * this->eleNumPerChannel) % this->tPerBlock;
        uint32_t gmOffset = taskIdx * this->eleNumPerGroup + cGIdx * this->eleNumPerChannel;
        gamma = gammaLocal.GetValue(cGIdx);
        beta = betaLocal.GetValue(cGIdx);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        if (isAlign == 0) {
            uint32_t offset = cGIdx * this->eleNumPerChannel;
            SwishDxTemplate(tempHxwLocal, xLocal[offset], dyLocal[offset], gamma, beta, scaleFactor,
                this->rstdScalar * gamma, this->rstdScalar * c1, this->rstdScalar * c2,
                this->eleNumPerChannel);
            event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            CustomDataCopyOut(tempHxwLocal, gmOffset, inTbufDyT, eleNumPerChannel);
        } else {
            uint32_t offset = cGIdx * this->eleNumPerChannel;
            SwishDxUnAlignTemplate(tempHxwLocal, xLocal[offset], dyLocal[offset], gamma, beta, scaleFactor,
                this->rstdScalar * gamma, this->rstdScalar * c1, this->rstdScalar * c2,
                this->eleNumPerChannel);
            event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            CustomDataCopyOut(tempHxwLocal, gmOffset, inTbufDyT, eleNumPerChannel);
        }
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    }
    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    tempQueueHxw.FreeTensor(tempHxwLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueGamma.FreeTensor(gammaLocal);
    inQueueBeta.FreeTensor(betaLocal);
    outQueueDbeta.FreeTensor(temp1Local);
    outQueueDgamma.FreeTensor(temp2Local);
    inQueueDy.FreeTensor(dyLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ComputeMode1(int32_t taskIdx)
{
    LocalTensor<float> temp1Local = outQueueDbeta.AllocTensor<float>();
    LocalTensor<float> temp2Local = outQueueDgamma.AllocTensor<float>();
    uint32_t baseOffset = taskIdx * this->eleNumPerGroup;
    uint32_t onceProcessEleNum = this->eleNumPerChannel;
    uint32_t channelIdx = (taskIdx % this->g) * this->cG;

    LocalTensor<T> dyTLocal;
    LocalTensor<T> xTLocal;
    LocalTensor<float> dyLocal;
    LocalTensor<float> xLocal;
    LocalTensor<float> tempHxwLocal;
    LocalTensor<float> dyNew = outTbufDyNew.Get<float>(this->eleNumPerChannel);
    LocalTensor<float> dswishRes = outTbufDswish.Get<float>(this->eleNumPerChannel);
    LocalTensor<float> gammaLocal = inQueueGamma.AllocTensor<float>();
    LocalTensor<float> betaLocal = inQueueBeta.AllocTensor<float>();
    Duplicate(temp1Local, 0.0f, this->cG);
    Duplicate(temp2Local, 0.0f, this->cG);
    PipeBarrier<PIPE_V>();
    CustomDataCopyIn(gammaLocal, inTbufGammaT, gammaGm, channelIdx, this->cG);
    CustomDataCopyIn(betaLocal, inTbufBetaT, betaGm, channelIdx, this->cG);
    // event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    // SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    // WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    float gamma = 0;
    float beta = 0;
    float scaleFactor = this->swishScale * float(-1.0);
    for (int32_t cGIdx = 0; cGIdx < this->cG; cGIdx++) {
        uint32_t offset = baseOffset + cGIdx * this->eleNumPerChannel;
        xLocal = inQueueX.AllocTensor<float>();
        dyLocal = inQueueDy.AllocTensor<float>();
        CustomDataCopyIn(xLocal, inTbufXT, xGm, offset, onceProcessEleNum);
        CustomDataCopyIn(dyLocal, inTbufDyT, dyGm, offset, onceProcessEleNum);
        event_t eventIdMte2ToV0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        MulsAddsTemplate(xLocal, (-1.0f * this->meanScalar * this->rstdScalar), (this->rstdScalar),
            this->eleNumPerChannel);
        gamma = gammaLocal.GetValue(cGIdx);
        beta = betaLocal.GetValue(cGIdx);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        SwishGradMulXReduceTemplate(temp1Local, temp2Local, dyNew, dswishRes, xLocal, dyLocal,
            static_cast<uint32_t>(cGIdx), gamma, beta, scaleFactor, this->eleNumPerChannel);
        inQueueX.FreeTensor(xLocal);
        inQueueDy.FreeTensor(dyLocal);
    }
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    ModeSelection(taskIdx, temp2Local, temp1Local);
    float c1 = 0;
    float c2 = 0;
    MulReduceSumTemplate(temp1Local, temp2Local, gammaLocal, cG, c1, c2);
    outQueueDbeta.FreeTensor(temp1Local);
    outQueueDgamma.FreeTensor(temp2Local);
    for (int32_t cGIdx = 0; cGIdx < this->cG; cGIdx++) {
        uint32_t offset = baseOffset + cGIdx * this->eleNumPerChannel;
        xLocal = inQueueX.AllocTensor<float>();
        dyLocal = inQueueDy.AllocTensor<float>();
        tempHxwLocal = tempQueueHxw.AllocTensor<float>();
        CustomDataCopyIn(xLocal, inTbufXT, xGm, offset, onceProcessEleNum);
        CustomDataCopyIn(dyLocal, inTbufDyT, dyGm, offset, onceProcessEleNum);
        event_t eventIdMte2ToV0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        MulsAddsTemplate(xLocal, (-1.0f * this->meanScalar * this->rstdScalar), (this->rstdScalar),
            this->eleNumPerChannel);
        gamma = (float)gammaLocal.GetValue(cGIdx);
        beta = (float)betaLocal.GetValue(cGIdx);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        SwishDxTemplate(tempHxwLocal, xLocal, dyLocal, gamma, beta, scaleFactor,
            this->rstdScalar * gamma, this->rstdScalar * c1, this->rstdScalar * c2,
            this->eleNumPerChannel);
        inQueueX.FreeTensor(xLocal);
        inQueueDy.FreeTensor(dyLocal);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        CustomDataCopyOut(tempHxwLocal, offset, inTbufDyT, eleNumPerChannel);
        tempQueueHxw.FreeTensor(tempHxwLocal);
    }
    inQueueGamma.FreeTensor(gammaLocal);
    inQueueBeta.FreeTensor(betaLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CopyInX(uint32_t offset, uint32_t processNum)
{
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    LocalTensor<float> dyLocal = inQueueDy.AllocTensor<float>();
    CustomDataCopyIn(xLocal, inTbufXT, xGm, offset, processNum);
    CustomDataCopyIn(dyLocal, inTbufDyT, dyGm, offset, processNum);
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    MulsAddsTemplate(xLocal, (-1.0f * this->meanScalar * this->rstdScalar), (this->rstdScalar),
        this->mode2UbCapacityEle);
    inQueueX.EnQue(xLocal);
    inQueueDy.EnQue(dyLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ComputeDgamma(int32_t iterCGIdx,
    const LocalTensor<float>& temp1Local, const LocalTensor<float>& temp2Local, uint32_t offset, uint32_t processNum)
{
    LocalTensor<float> xLocal = inQueueX.DeQue<float>();
    LocalTensor<float> dyLocal = inQueueDy.DeQue<float>();
    LocalTensor<float> gammaLocal = inQueueGamma.DeQue<float>();
    LocalTensor<float> betaLocal = inQueueBeta.DeQue<float>();
    LocalTensor<float> dyNew = outTbufDyNew.Get<float>(Ceil(this->mode2UbCapacityEle, tPerBlock));
    LocalTensor<float> dswishRes = outTbufDswish.Get<float>(Ceil(this->mode2UbCapacityEle, tPerBlock));

    float gamma = 0;
    float beta = 0;
    float scaleFactor = this->swishScale * float(-1.0);
    gamma = (float)gammaLocal.GetValue(iterCGIdx / this->mode2UbIterationNum);
    beta = (float)betaLocal.GetValue(iterCGIdx / this->mode2UbIterationNum);
    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
    uint32_t cGIdx = static_cast<uint32_t>(iterCGIdx / this->mode2UbIterationNum);
    SwishGradMulXReduceTemplate(
        temp1Local, temp2Local, dyNew, dswishRes, xLocal, dyLocal, cGIdx, gamma, beta, scaleFactor, processNum);
    inQueueDy.FreeTensor(dyLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ComputeMode3(int32_t taskIdx)
{
    // deque input tensors from VECIN queue
    LocalTensor<float> gammaLocal = inQueueGamma.AllocTensor<float>();
    LocalTensor<float> betaLocal = inQueueBeta.AllocTensor<float>();
    LocalTensor<float> temp1Local = outQueueDbeta.AllocTensor<float>();
    LocalTensor<float> temp2Local = outQueueDgamma.AllocTensor<float>();
    uint32_t channelIdx = (taskIdx % this->g) * this->cG;
    Duplicate(temp1Local, 0.0f, this->cG);
    Duplicate(temp2Local, 0.0f, this->cG);
    PipeBarrier<PIPE_V>();
    CustomDataCopyIn(gammaLocal, inTbufGammaT, gammaGm, channelIdx, this->cG);
    CustomDataCopyIn(betaLocal, inTbufBetaT, betaGm, channelIdx, this->cG);
    inQueueGamma.EnQue(gammaLocal);
    inQueueBeta.EnQue(betaLocal);
    for (int32_t iterCGIdx = 0; iterCGIdx < this->cG * this->mode2UbIterationNum; iterCGIdx++) {
        uint32_t offset = taskIdx * this->eleNumPerGroup +
                          iterCGIdx / this->mode2UbIterationNum * this->eleNumPerChannel +
                          iterCGIdx % this->mode2UbIterationNum * this->mode2UbCapacityEle;
        if (iterCGIdx % this->mode2UbIterationNum != this->mode2UbIterationNum - 1) {
            CopyInX(offset, this->mode2UbCapacityEle);
            ComputeDgamma(iterCGIdx, temp1Local, temp2Local, offset, this->mode2UbCapacityEle);
        } else {
            CopyInX(offset, this->mode2UbTailNum);
            ComputeDgamma(iterCGIdx, temp1Local, temp2Local, offset, this->mode2UbTailNum);
        }
    }
    ModeSelection(taskIdx, temp2Local, temp1Local);
    float gamma = 0;
    float beta = 0;
    float scaleFactor = this->swishScale * float(-1.0);
    float c1 = 0;
    float c2 = 0;
    MulReduceSumTemplate(temp1Local, temp2Local, gammaLocal, cG, c1, c2);
    outQueueDbeta.FreeTensor(temp1Local);
    outQueueDgamma.FreeTensor(temp2Local);
    for (int32_t iterCGIdx = 0; iterCGIdx < this->cG * this->mode2UbIterationNum; iterCGIdx++) {
        uint32_t offset = taskIdx * this->eleNumPerGroup +
                          iterCGIdx / this->mode2UbIterationNum * this->eleNumPerChannel +
                          iterCGIdx % this->mode2UbIterationNum * this->mode2UbCapacityEle;
        gamma = (float)gammaLocal.GetValue(iterCGIdx / this->mode2UbIterationNum);
        beta = (float)betaLocal.GetValue(iterCGIdx / this->mode2UbIterationNum);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        if (iterCGIdx % this->mode2UbIterationNum != this->mode2UbIterationNum - 1) {
            LocalTensor<float> tempHxwLocal = tempQueueHxw.AllocTensor<float>();
            CopyInX(offset, this->mode2UbCapacityEle);
            LocalTensor<float> xLocal = inQueueX.DeQue<float>();
            LocalTensor<float> dyLocal = inQueueDy.DeQue<float>();
            SwishDxTemplate(tempHxwLocal, xLocal, dyLocal, gamma, beta, scaleFactor,
                this->rstdScalar * gamma, this->rstdScalar * c1, this->rstdScalar * c2,
                this->mode2UbCapacityEle);
            inQueueX.FreeTensor(xLocal);
            inQueueDy.FreeTensor(dyLocal);
            event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            CustomDataCopyOut(tempHxwLocal, offset, inTbufDyT, mode2UbCapacityEle);
            tempQueueHxw.FreeTensor(tempHxwLocal);
        } else {
            LocalTensor<float> tempHxwLocal = tempQueueHxw.AllocTensor<float>();
            CopyInX(offset, this->mode2UbTailNum);
            LocalTensor<float> xLocal = inQueueX.DeQue<float>();
            LocalTensor<float> dyLocal = inQueueDy.DeQue<float>();
            SwishDxTemplate(tempHxwLocal, xLocal, dyLocal, gamma, beta, scaleFactor,
                this->rstdScalar * gamma, this->rstdScalar * c1, this->rstdScalar * c2,
                this->mode2UbTailNum);
            inQueueX.FreeTensor(xLocal);
            inQueueDy.FreeTensor(dyLocal);
            event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            CustomDataCopyOut(tempHxwLocal, offset, inTbufDyT, mode2UbTailNum);
            tempQueueHxw.FreeTensor(tempHxwLocal);
        }
    }
    inQueueGamma.FreeTensor(gammaLocal);
    inQueueBeta.FreeTensor(betaLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::InitOutputGm()
{
    if constexpr (!isDeterministic && IsSameType<T, float>::value) {
        if (this->curBlockIdx == 0) {
            InitOutput<float>(dgammaGm, c, 0.0f);
            InitOutput<float>(dbetaGm, c, 0.0f);
        }
    } else if constexpr (!isDeterministic && !IsSameType<T, float>::value) {
        if (this->curBlockIdx == 0) {
            InitOutput<float>(dgammaWorkspace, c, 0.0f);
            InitOutput<float>(dbetaWorkspace, c, 0.0f);
        }
    } else if constexpr (isDeterministic && IsSameType<T, float>::value) {
        if (this->curBlockIdx == 0) {
            InitOutput<float>(dgammaWorkspace, workspaceSize, 0.0f);
            InitOutput<float>(dbetaWorkspace, workspaceSize, 0.0f);
            InitOutput<float>(dgammaGm, c, 0.0f);
            InitOutput<float>(dbetaGm, c, 0.0f);
        }
    } else if constexpr (isDeterministic && !IsSameType<T, float>::value) {
        if (this->curBlockIdx == 0) {
            InitOutput<float>(dgammaWorkspace, workspaceSize, 0.0f);
            InitOutput<float>(dbetaWorkspace, workspaceSize, 0.0f);
        }
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::InitUnifiedBuffer(GroupNormSwishGradTilingData* tilingData)
{
    if constexpr (IsSameType<T, float>::value) {
        if (tilingKey == mode0) {
            // VEC_IN
            uint32_t hxwAllocSpace = Ceil(this->eleNumPerChannel, tPerBlock) * sizeof(T);
            uint32_t cGxHxwAllocSpace = Ceil(this->eleNumPerGroup, tPerBlock) * sizeof(T);
            uint32_t nxgAllocSpace = tPerBlock * sizeof(T);
            uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock) * sizeof(T);
            pipe.InitBuffer(inQueueDy, 1, cGxHxwAllocSpace);
            pipe.InitBuffer(inQueueX, 1, cGxHxwAllocSpace);
            pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace);
            pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace);
            // VEC_OUT
            pipe.InitBuffer(outTbufDyNew, hxwAllocSpace);
            pipe.InitBuffer(outTbufDswish, hxwAllocSpace);
            pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace);
            pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace);
            pipe.InitBuffer(tempQueueHxw, 1, cGxHxwAllocSpace);
        } else if (tilingKey == mode1) {
            // VEC_IN
            uint32_t hxwAllocSpace = Ceil(this->eleNumPerChannel, tPerBlock) * sizeof(float);
            uint32_t nxgAllocSpace = tPerBlock * sizeof(float);
            uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock) * sizeof(float);
            pipe.InitBuffer(inQueueDy, 1, hxwAllocSpace);
            pipe.InitBuffer(inQueueX, 1, hxwAllocSpace);
            pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace);
            pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace);
            pipe.InitBuffer(outTbufDyNew, hxwAllocSpace);
            pipe.InitBuffer(outTbufDswish, hxwAllocSpace);
            // VEC_OUT
            pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace);
            pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace);
            pipe.InitBuffer(tempQueueHxw, 1, hxwAllocSpace);
        } else if (tilingKey == mode3) {
            this->mode2UbCapacityEle = tilingData->mode2_ub_capacity_ele;
            this->mode2UbIterationNum = tilingData->mode2_ub_iteration_num;
            this->mode2UbTailNum = tilingData->mode2_ub_tail_num;
            // VEC_IN
            uint32_t capacityEleAllocSpace = Ceil(this->mode2UbCapacityEle, tPerBlock) * sizeof(float);
            uint32_t nxgAllocSpace = tPerBlock * sizeof(float);
            uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock) * sizeof(float);
            pipe.InitBuffer(inQueueDy, 1, capacityEleAllocSpace);
            pipe.InitBuffer(inQueueX, 1, capacityEleAllocSpace);
            pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace);
            pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace);
            // VEC_OUT
            pipe.InitBuffer(outTbufDyNew, capacityEleAllocSpace);
            pipe.InitBuffer(outTbufDswish, capacityEleAllocSpace);
            pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace);
            pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace);
            pipe.InitBuffer(tempQueueHxw, 1, capacityEleAllocSpace);
        }
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        if (tilingKey == mode0) {
            uint32_t hxwAllocSpace = Ceil(this->eleNumPerChannel, tPerBlock);
            uint32_t cGxHxwAllocSpace = Ceil(this->eleNumPerGroup, tPerBlock);
            uint32_t nxgAllocSpace = tPerBlock;
            uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock);
            // VEC_IN
            pipe.InitBuffer(inQueueDy, 1, cGxHxwAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufDyT, cGxHxwAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueX, 1, cGxHxwAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufXT, cGxHxwAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufGammaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufBetaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outTbufDyNew, cGxHxwAllocSpace * sizeof(float));
            pipe.InitBuffer(outTbufDswish, cGxHxwAllocSpace * sizeof(float));
            // VEC_OUT
            pipe.InitBuffer(outTbufDgammaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outTbufDbetaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(tempQueueHxw, 1, cGxHxwAllocSpace * sizeof(float));
        } else if (tilingKey == mode1) {
            // VEC_IN
            uint32_t hxwAllocSpace = Ceil(this->eleNumPerChannel, tPerBlock);
            uint32_t nxgAllocSpace = tPerBlock;
            uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock);
            pipe.InitBuffer(inQueueDy, 1, hxwAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufDyT, hxwAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueX, 1, hxwAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufXT, hxwAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufGammaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufBetaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outTbufDyNew, hxwAllocSpace * sizeof(float));
            pipe.InitBuffer(outTbufDswish, hxwAllocSpace * sizeof(float));
            // VEC_OUT
            pipe.InitBuffer(outTbufDgammaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outTbufDbetaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(tempQueueHxw, 1, hxwAllocSpace * sizeof(float));
        } else if (tilingKey == mode3) {
            this->mode2UbCapacityEle = tilingData->mode2_ub_capacity_ele;
            this->mode2UbIterationNum = tilingData->mode2_ub_iteration_num;
            this->mode2UbTailNum = tilingData->mode2_ub_tail_num;
            uint32_t capacityEleAllocSpace = Ceil(this->mode2UbCapacityEle, tPerBlock);
            uint32_t nxgAllocSpace = tPerBlock;
            uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock);
            // VEC_IN
            pipe.InitBuffer(inQueueDy, 1, capacityEleAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufDyT, capacityEleAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueX, 1, capacityEleAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufXT, capacityEleAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufGammaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(inTbufBetaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outTbufDyNew, capacityEleAllocSpace * sizeof(float));
            pipe.InitBuffer(outTbufDswish, capacityEleAllocSpace * sizeof(float));
            // VEC_OUT
            pipe.InitBuffer(outTbufDgammaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outTbufDbetaT, cGAllocSpace * sizeof(T));
            pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace * sizeof(float));
            pipe.InitBuffer(tempQueueHxw, 1, capacityEleAllocSpace * sizeof(float));
        }
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::GetMeanRstd(int32_t taskIdx)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        this->meanScalar = ToFloat(meanGm.GetValue(taskIdx));
        this->rstdScalar = ToFloat(rstdGm.GetValue(taskIdx));
    } else {
        this->meanScalar = float(meanGm.GetValue(taskIdx));
        this->rstdScalar = float(rstdGm.GetValue(taskIdx));
    }
    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CustomDataCopyIn(
    const LocalTensor<float>& inLocal, TBuf<TPosition::VECCALC>& tbuf, const GlobalTensor<T>& gm, const uint32_t offset,
    const uint32_t count)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if constexpr (IsSameType<T, float>::value) {
        DataCopyPad(inLocal, gm[offset], copyParams, padParams);
    } else {
        LocalTensor<T> temp = tbuf.Get<T>(count);
        DataCopyPad(temp, gm[offset], copyParams, padParams);
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        Cast(inLocal, temp, RoundMode::CAST_NONE, count);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CustomDataCopyIn(
    LocalTensor<float>& inLocal, const uint32_t ubOffset, TBuf<TPosition::VECCALC>& tbuf, GlobalTensor<T>& gm,
    const uint32_t gmOffset, const uint32_t count)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if constexpr (IsSameType<T, float>::value) {
        DataCopyPad(inLocal[ubOffset], gm[gmOffset], copyParams, padParams);
    } else {
        LocalTensor<T> temp = tbuf.Get<T>(count);
        DataCopyPad(temp, gm[gmOffset], copyParams, padParams);
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        Cast(inLocal[ubOffset], temp, RoundMode::CAST_NONE, count);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CustomDataCopyOut(
    LocalTensor<float>& outLocal, const uint32_t gmOffset, TBuf<TPosition::VECCALC>& tbuf, const uint32_t count)
{
    DataCopyParams copyParams{1, (uint16_t)(count * sizeof(T)), 0, 0};
    if constexpr (IsSameType<T, float>::value) {
        DataCopyPad(dxGm[gmOffset], outLocal, copyParams);
    } else {
        LocalTensor<T> temp = tbuf.Get<T>(count);
        Cast(temp, outLocal, RoundMode::CAST_ROUND, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(dxGm[gmOffset], temp, copyParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CustomDataCopyOut(
    LocalTensor<float>& outLocal, const uint32_t ubOffset, const uint32_t gmOffset, TBuf<TPosition::VECCALC>& tbuf,
    const uint32_t count)
{
    DataCopyParams copyParams{1, (uint16_t)(count * sizeof(T)), 0, 0};
    if constexpr (IsSameType<T, float>::value) {
        DataCopyPad(dxGm[gmOffset], outLocal[ubOffset], copyParams);
    } else {
        LocalTensor<T> temp = tbuf.Get<T>(count);
        Cast(temp, outLocal[ubOffset], RoundMode::CAST_ROUND, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(dxGm[gmOffset], temp, copyParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CustomDataCopyOut(
    LocalTensor<float>& outLocal, GlobalTensor<T>& gmOut, const uint32_t gmOffset, TBuf<TPosition::VECCALC>& tbuf,
    const uint32_t count)
{
    DataCopyParams copyParams{1, (uint16_t)(count * sizeof(T)), 0, 0};
    if constexpr (IsSameType<T, float>::value) {
        DataCopyPad(gmOut[gmOffset], outLocal, copyParams);
    } else {
        LocalTensor<T> temp = tbuf.Get<T>(count);
        Cast(temp, outLocal, RoundMode::CAST_ROUND, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(gmOut[gmOffset], temp, copyParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::Fp32DgammaDbeta2Gm(
    uint32_t channelIdx, GlobalTensor<float>& dgammaOut, const LocalTensor<float>& dgammaUb,
    GlobalTensor<float>& dbetaOut, const LocalTensor<float>& dbetaUb)
{
    SetAtomicAdd<float>();
    DataCopyParams copyParams{1, (uint16_t)(this->cG * sizeof(float)), 0, 0};
    if (dbetaIsRequire) {
        event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        DataCopyPad(dbetaOut[channelIdx], dbetaUb, copyParams);
    }
    if (dgammaIsRequire) {
        event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        DataCopyPad(dgammaOut[channelIdx], dgammaUb, copyParams);
    }
    SetAtomicNone();
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::NonFp32DgammaDbeta2Gm(
    uint32_t channelIdx, GlobalTensor<T>& dgammaOut, const LocalTensor<float>& dgammaUb,
    GlobalTensor<T>& dbetaOut, const LocalTensor<float>& dbetaUb, TBuf<TPosition::VECCALC>& dgammaTbuf,
    TBuf<TPosition::VECCALC>& dbetaTbuf)
{
    DataCopyParams copyParams{1, (uint16_t)(this->cG * sizeof(T)), 0, 0};
    if (dbetaIsRequire) {
        LocalTensor<T> dbetaTemp = dbetaTbuf.Get<T>(this->cG);
        PipeBarrier<PIPE_V>();
        Cast(dbetaTemp, dbetaUb, RoundMode::CAST_ROUND, this->cG);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyPad(dbetaOut[channelIdx], dbetaTemp, copyParams);
    }
    if (dgammaIsRequire) {
        LocalTensor<T> dgammaTemp = dgammaTbuf.Get<T>(this->cG);
        PipeBarrier<PIPE_V>();
        Cast(dgammaTemp, dgammaUb, RoundMode::CAST_ROUND, this->cG);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyPad(dgammaOut[channelIdx], dgammaTemp, copyParams);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ModeSelection(
    int32_t taskIdx, const LocalTensor<float>& dgammaUb, const LocalTensor<float>& dbetaUb)
{
    uint32_t outChannelIdx;
    constexpr uint32_t splitCount = 2;
    if constexpr (!isDeterministic && IsSameType<T, float>::value) {
        outChannelIdx = (taskIdx % this->g) * this->cG;
        Fp32DgammaDbeta2Gm(outChannelIdx, dgammaGm, dgammaUb, dbetaGm, dbetaUb);
    } else if constexpr (!isDeterministic && !IsSameType<T, float>::value) {
        outChannelIdx = (taskIdx % this->g) * this->cG;
        if (n == 1) {
            NonFp32DgammaDbeta2Gm(
                outChannelIdx, dgammaGm, dgammaUb, dbetaGm, dbetaUb, outTbufDgammaT, outTbufDbetaT);
        } else {
            Fp32DgammaDbeta2Gm(outChannelIdx, dgammaWorkspace, dgammaUb, dbetaWorkspace, dbetaUb);
        }
    } else if constexpr (isDeterministic) {
        outChannelIdx = ((taskIdx / this->g) / splitCount * this->g + (taskIdx % this->g)) * this->cG;
        Fp32DgammaDbeta2Gm(outChannelIdx, dgammaWorkspace, dgammaUb, dbetaWorkspace, dbetaUb);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline uint32_t GroupNormSwishGrad<T, isDeterministic>::DivCeil(uint32_t a, uint32_t b)
{
    if (b != 0) {
        return (a - 1) / b + 1;
    } else {
        return 0;
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline uint32_t GroupNormSwishGrad<T, isDeterministic>::Ceil(uint32_t a, uint32_t b)
{
    if (b != 0) {
        return ((a - 1) / b + 1) * b;
    } else {
        return 0;
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline uint32_t GroupNormSwishGrad<T, isDeterministic>::Floor(uint32_t a, uint32_t b)
{
    if (b != 0) {
        return (a / b * b);
    } else {
        return 0;
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::MulsAddsTemplate(const LocalTensor<float>& srcLocal, float addsScalarValue,
    float mulsScalarValue, int32_t calCount)
{
    __ubuf__ float* src0Ptr = (__ubuf__ float*)srcLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    MulsAddsVf(src0Ptr, mulsScalarValue, addsScalarValue, calCount);
    PipeBarrier<PIPE_V>();
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishGradMulXTemplate(const LocalTensor<float>& dyNewLocal,
    const LocalTensor<float>& xMulDyLocal, const LocalTensor<float>& xLocal, const LocalTensor<float>& dyLocal,
    float gamma, float beta, float scaleFactor, uint32_t calCount)
{
    __ubuf__ float* dyNewPtr = (__ubuf__ float*)dyNewLocal.GetPhyAddr();
    __ubuf__ float* xMulDyPtr = (__ubuf__ float*)xMulDyLocal.GetPhyAddr();
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* dyPtr = (__ubuf__ float*)dyLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SwishGradMulXVf(dyNewPtr, xMulDyPtr, xPtr, dyPtr, gamma, beta, scaleFactor, calCount);
    PipeBarrier<PIPE_V>();
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishGradMulXReduceTemplate(
    const LocalTensor<float>& temp1Local, const LocalTensor<float>& temp2Local,
    const LocalTensor<float>& dyNewSumLocal, const LocalTensor<float>& xMulDySumLocal,
    const LocalTensor<float>& xLocal, const LocalTensor<float>& dyLocal, uint32_t cGIdx, float gamma, float beta,
    float scaleFactor, uint32_t calCount)
{
    __ubuf__ float* temp1Ptr = (__ubuf__ float*)temp1Local.GetPhyAddr();
    __ubuf__ float* temp2Ptr = (__ubuf__ float*)temp2Local.GetPhyAddr();
    __ubuf__ float* dyNewSumPtr = (__ubuf__ float*)dyNewSumLocal.GetPhyAddr();
    __ubuf__ float* xMulDySumPtr = (__ubuf__ float*)xMulDySumLocal.GetPhyAddr();
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* dyPtr = (__ubuf__ float*)dyLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SwishGradMulXReduceVf(
        temp1Ptr, temp2Ptr, dyNewSumPtr, xMulDySumPtr, xPtr, dyPtr, cGIdx, gamma, beta, scaleFactor, calCount);
    PipeBarrier<PIPE_V>();
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishGradMulXReduceUnAlignTemplate(
    const LocalTensor<float>& temp1Local, const LocalTensor<float>& temp2Local,
    const LocalTensor<float>& dyNewSumLocal, const LocalTensor<float>& xMulDySumLocal,
    const LocalTensor<float>& xLocal, const LocalTensor<float>& dyLocal, uint32_t cGIdx, float gamma, float beta,
    float scaleFactor, uint32_t calCount)
{
    __ubuf__ float* temp1Ptr = (__ubuf__ float*)temp1Local.GetPhyAddr();
    __ubuf__ float* temp2Ptr = (__ubuf__ float*)temp2Local.GetPhyAddr();
    __ubuf__ float* dyNewSumPtr = (__ubuf__ float*)dyNewSumLocal.GetPhyAddr();
    __ubuf__ float* xMulDySumPtr = (__ubuf__ float*)xMulDySumLocal.GetPhyAddr();
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* dyPtr = (__ubuf__ float*)dyLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SwishGradMulXReduceUnAlignVf(
        temp1Ptr, temp2Ptr, dyNewSumPtr, xMulDySumPtr, xPtr, dyPtr, cGIdx, gamma, beta, scaleFactor, calCount);
    PipeBarrier<PIPE_V>();
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishDxTemplate(const LocalTensor<float>& dxLocal, const LocalTensor<float>& xLocal,
    const LocalTensor<float>& dyLocal, float gamma, float beta, float scaleFactor, float rstdGamma, float c1Scale,
    float c2Scale, uint32_t calCount)
{
    __ubuf__ float* dxPtr = (__ubuf__ float*)dxLocal.GetPhyAddr();
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* dyPtr = (__ubuf__ float*)dyLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SwishDxVf(dxPtr, xPtr, dyPtr, gamma, beta, scaleFactor, rstdGamma, c1Scale, c2Scale, calCount);
    PipeBarrier<PIPE_V>();
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishDxUnAlignTemplate(
    const LocalTensor<float>& dxLocal, const LocalTensor<float>& xLocal, const LocalTensor<float>& dyLocal,
    float gamma, float beta, float scaleFactor, float rstdGamma, float c1Scale, float c2Scale, uint32_t calCount)
{
    __ubuf__ float* dxPtr = (__ubuf__ float*)dxLocal.GetPhyAddr();
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* dyPtr = (__ubuf__ float*)dyLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SwishDxUnAlignVf(dxPtr, xPtr, dyPtr, gamma, beta, scaleFactor, rstdGamma, c1Scale, c2Scale, calCount);
    PipeBarrier<PIPE_V>();
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::MulReduceSumTemplate(const LocalTensor<float>& dstLocal1,
    const LocalTensor<float>& dstLocal2, const LocalTensor<float>& srcLocal, uint32_t calCount, float& res1,
    float& res2)
{
    __ubuf__ float* src0Ptr = (__ubuf__ float*)dstLocal1.GetPhyAddr();
    __ubuf__ float* src1Ptr = (__ubuf__ float*)dstLocal2.GetPhyAddr();
    __ubuf__ float* src2Ptr = (__ubuf__ float*)srcLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    DualMulReduceSumVf(src0Ptr, src1Ptr, src2Ptr, calCount);
    PipeBarrier<PIPE_V>();
    res1 = dstLocal1.GetValue(0) / this->eleNumPerGroup;
    res2 = dstLocal2.GetValue(0) / this->eleNumPerGroup;
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::InitBuffer4Stage2Mode0()
{
    pipe.InitBuffer(inQueueDgammaChannel, 1, castEleNum * sizeof(float));
    pipe.InitBuffer(inQueueDbetaChannel, 1, castEleNum * sizeof(float));
    pipe.InitBuffer(outTbufDgammaChannelT, castEleNum * sizeof(T));
    pipe.InitBuffer(outTbufDbetaChannelT, castEleNum * sizeof(T));
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::InitBuffer4Stage2Mode1()
{
    pipe.InitBuffer(calQueueDgammaReduce, 1, castEleNum * sizeof(float));
    pipe.InitBuffer(calQueueDbetaReduce, 1, castEleNum * sizeof(float));
    pipe.InitBuffer(inQueueDgammaChannel, 1, coreBatchParts * castEleNum * sizeof(float));
    pipe.InitBuffer(inQueueDbetaChannel, 1, coreBatchParts * castEleNum * sizeof(float));
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::InitBuffer4Stage2Mode2()
{
    pipe.InitBuffer(calQueueDgammaReduce, 1, castEleNum * sizeof(float));
    pipe.InitBuffer(calQueueDbetaReduce, 1, castEleNum * sizeof(float));
    pipe.InitBuffer(inQueueDgammaChannel, 1, coreBatchParts * castEleNum * sizeof(float));
    pipe.InitBuffer(inQueueDbetaChannel, 1, coreBatchParts * castEleNum * sizeof(float));
    pipe.InitBuffer(outTbufDgammaChannelT, castEleNum * sizeof(T));
    pipe.InitBuffer(outTbufDbetaChannelT, castEleNum * sizeof(T));
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::CastDgammaDbetaWsp2Gm(uint32_t channelIdx, uint32_t count)
{
    DataCopyExtParams copyParamsFp16{1, (uint16_t)(count * sizeof(half)), 0, 0, 0};
    DataCopyExtParams copyParamsFp32{1, (uint16_t)(count * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    if (dgammaIsRequire) {
        LocalTensor<float> dgammaLocal = inQueueDgammaChannel.AllocTensor<float>();
        DataCopyPad(dgammaLocal, dgammaWorkspace[channelIdx], copyParamsFp32, padParams);
        LocalTensor<T> dgammaTemp = outTbufDgammaChannelT.Get<T>(count);
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        Cast(dgammaTemp, dgammaLocal, RoundMode::CAST_ROUND, count);
        inQueueDgammaChannel.FreeTensor(dgammaLocal);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyPad(dgammaGm[channelIdx], dgammaTemp, copyParamsFp16);
    }
    if (dbetaIsRequire) {
        LocalTensor<float> dbetaLocal = inQueueDbetaChannel.AllocTensor<float>();
        DataCopyPad(dbetaLocal, dbetaWorkspace[channelIdx], copyParamsFp32, padParams);
        LocalTensor<T> dbetaTemp = outTbufDbetaChannelT.Get<T>(count);
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        Cast(dbetaTemp, dbetaLocal, RoundMode::CAST_ROUND, count);
        inQueueDbetaChannel.FreeTensor(dbetaLocal);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyPad(dbetaGm[channelIdx], dbetaTemp, copyParamsFp16);
    }
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ReduceAxisNWsp2Ub(
    TQue<QuePosition::VECIN, 1>& vecInQue, const GlobalTensor<float>& workspace, uint32_t workspaceOffset,
    uint32_t repeatTime, uint32_t count, const LocalTensor<float>& dstLocal)
{
    LocalTensor<float> vecInLocal = vecInQue.AllocTensor<float>();
    DataCopyExtParams copyParamsIn{
        (uint16_t)repeatTime, (uint16_t)(count * sizeof(float)), (uint16_t)((c - count) * sizeof(float)),
        (uint16_t)((castEleNum - count) / floatPerBlock), 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(vecInLocal, workspace[workspaceOffset], copyParamsIn, padParams);
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    for (uint32_t reduceIdx = 1; reduceIdx < repeatTime; reduceIdx++) {
        PipeBarrier<PIPE_V>();
        Add(vecInLocal, vecInLocal[reduceIdx * castEleNum], vecInLocal, count);
        PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_V>();
    Add(dstLocal, vecInLocal, dstLocal, count);
    vecInQue.FreeTensor(vecInLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ReduceDgammaDbetaWsp2Gm(
    uint32_t startOffset, uint32_t channelIdx, uint32_t count, uint32_t reduceAxisNum)
{
    uint32_t repeatTime = 0;
    LocalTensor<float> dbetaSumLocal = calQueueDbetaReduce.AllocTensor<float>();
    LocalTensor<float> dgammaSumLocal = calQueueDgammaReduce.AllocTensor<float>();
    Duplicate<float>(dbetaSumLocal, 0.0f, castEleNum);
    Duplicate<float>(dgammaSumLocal, 0.0f, castEleNum);
    PipeBarrier<PIPE_V>();
    for (uint32_t loopIdx = 0; loopIdx < DivCeil(reduceAxisNum, coreBatchParts); loopIdx++) {
        uint32_t loopOffset = loopIdx * coreBatchParts * c;
        if (loopIdx < DivCeil(reduceAxisNum, coreBatchParts) - 1) {
            repeatTime = coreBatchParts;
        } else if (loopIdx == DivCeil(reduceAxisNum, coreBatchParts) - 1) {
            repeatTime = reduceAxisNum % coreBatchParts == 0 ? coreBatchParts : reduceAxisNum % coreBatchParts;
        }
        if (dgammaIsRequire) {
            ReduceAxisNWsp2Ub(
                inQueueDgammaChannel, dgammaWorkspace, startOffset + loopOffset + channelIdx, repeatTime,
                count, dgammaSumLocal);
        }
        if (dbetaIsRequire) {
            ReduceAxisNWsp2Ub(
                inQueueDbetaChannel, dbetaWorkspace, startOffset + loopOffset + channelIdx, repeatTime,
                count, dbetaSumLocal);
        }
    }
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
    DataCopyExtParams copyParamsOut{1, (uint16_t)(count * sizeof(float)), 0, 0, 0};
    if (dgammaIsRequire) {
        SetAtomicAdd<float>();
        DataCopyPad(dgammaGm[channelIdx], dgammaSumLocal, copyParamsOut);
        SetAtomicNone();
    }
    calQueueDgammaReduce.FreeTensor(dgammaSumLocal);
    if (dbetaIsRequire) {
        SetAtomicAdd<float>();
        DataCopyPad(dbetaGm[channelIdx], dbetaSumLocal, copyParamsOut);
        SetAtomicNone();
    }
    calQueueDbetaReduce.FreeTensor(dbetaSumLocal);
}

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ReduceCastDgammaDbetaWsp2Gm(
    uint32_t channelIdx, uint32_t count, uint32_t reduceAxisNum)
{
    uint32_t repeatTime = 0;
    LocalTensor<float> dbetaSumLocal = calQueueDbetaReduce.AllocTensor<float>();
    LocalTensor<float> dgammaSumLocal = calQueueDgammaReduce.AllocTensor<float>();
    Duplicate<float>(dbetaSumLocal, 0.0f, castEleNum);
    Duplicate<float>(dgammaSumLocal, 0.0f, castEleNum);
    PipeBarrier<PIPE_V>();
    for (uint32_t loopIdx = 0; loopIdx < DivCeil(reduceAxisNum, coreBatchParts); loopIdx++) {
        uint32_t loopOffset = loopIdx * coreBatchParts * c;
        if (loopIdx < DivCeil(reduceAxisNum, coreBatchParts) - 1) {
            repeatTime = coreBatchParts;
        } else if (loopIdx == DivCeil(reduceAxisNum, coreBatchParts) - 1) {
            repeatTime = reduceAxisNum % coreBatchParts == 0 ? coreBatchParts : reduceAxisNum % coreBatchParts;
        }
        if (dgammaIsRequire) {
            ReduceAxisNWsp2Ub(
                inQueueDgammaChannel, dgammaWorkspace, loopOffset + channelIdx, repeatTime, count,
                dgammaSumLocal);
        }
        if (dbetaIsRequire) {
            ReduceAxisNWsp2Ub(
                inQueueDbetaChannel, dbetaWorkspace, loopOffset + channelIdx, repeatTime, count,
                dbetaSumLocal);
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams copyParamsOut{1, (uint16_t)(count * sizeof(T)), 0, 0, 0};
    if (dgammaIsRequire) {
        CustomDataCopyOut(dgammaSumLocal, dgammaGm, channelIdx, outTbufDgammaChannelT, count);
    }
    calQueueDgammaReduce.FreeTensor(dgammaSumLocal);
    if (dbetaIsRequire) {
        CustomDataCopyOut(dbetaSumLocal, dbetaGm, channelIdx, outTbufDbetaChannelT, count);
    }
    calQueueDbetaReduce.FreeTensor(dbetaSumLocal);
}

template <typename T, bool isDeterministic>
__simd_vf__ inline void GroupNormSwishGrad<T, isDeterministic>::MulsAddsVf(__ubuf__ float* src0Ptr,
                                                                           float mulsScalarValue,
                                                                           float addsScalarValue,
                                                                           uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vSrc0, vSrc1;
    AscendC::MicroAPI::RegTensor<float> vTmp0, vTmp1;
    AscendC::MicroAPI::RegTensor<float> vOut0, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offsetA = i * 2 * oneRepeatSizeB32;
        uint32_t offsetB = offsetA + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vSrc0, src0Ptr + offsetA);
        AscendC::MicroAPI::LoadAlign(vSrc1, src0Ptr + offsetB);
        AscendC::MicroAPI::Muls(vTmp0, vSrc0, mulsScalarValue, maskFull0);
        AscendC::MicroAPI::Muls(vTmp1, vSrc1, mulsScalarValue, maskFull1);
        AscendC::MicroAPI::Adds(vOut0, vTmp0, addsScalarValue, maskFull0);
        AscendC::MicroAPI::Adds(vOut1, vTmp1, addsScalarValue, maskFull1);
        AscendC::MicroAPI::StoreAlign(src0Ptr + offsetA, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(src0Ptr + offsetB, vOut1, maskFull1);
    }
}

template <typename T, bool isDeterministic>
__simd_vf__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishGradMulXVf(__ubuf__ float* dyNewPtr,
                                                                                __ubuf__ float* xMulDyPtr,
                                                                                __ubuf__ float* xPtr,
                                                                                __ubuf__ float* dyPtr,
                                                                                float gamma,
                                                                                float beta,
                                                                                float scaleFactor,
                                                                                uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vX0, vDy0, vYMul0, vY0, vDenScaled0, vDenExp0, vDen0;
    AscendC::MicroAPI::RegTensor<float> vDswish0, vDyNew0, vXMulDy0;
    AscendC::MicroAPI::RegTensor<float> vX1, vDy1, vYMul1, vY1, vDenScaled1, vDenExp1, vDen1;
    AscendC::MicroAPI::RegTensor<float> vDswish1, vDyNew1, vXMulDy1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vDy0, dyPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vDy1, dyPtr + offset1);
        AscendC::MicroAPI::Muls(vYMul0, vX0, gamma, maskFull0);
        AscendC::MicroAPI::Muls(vYMul1, vX1, gamma, maskFull1);
        AscendC::MicroAPI::Adds(vY0, vYMul0, beta, maskFull0);
        AscendC::MicroAPI::Adds(vY1, vYMul1, beta, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDenScaled0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDenScaled1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::Sub(vDenExp0, vY0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Sub(vDenExp1, vY1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vYMul0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vYMul1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDswish0, vYMul0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDswish1, vYMul1, vDen1, maskFull1);
        AscendC::MicroAPI::Mul(vDyNew0, vDswish0, vDy0, maskFull0);
        AscendC::MicroAPI::Mul(vDyNew1, vDswish1, vDy1, maskFull1);
        AscendC::MicroAPI::Mul(vXMulDy0, vX0, vDyNew0, maskFull0);
        AscendC::MicroAPI::Mul(vXMulDy1, vX1, vDyNew1, maskFull1);
        AscendC::MicroAPI::StoreAlign(dyNewPtr + offset0, vDyNew0, maskFull0);
        AscendC::MicroAPI::StoreAlign(dyNewPtr + offset1, vDyNew1, maskFull1);
        AscendC::MicroAPI::StoreAlign(xMulDyPtr + offset0, vXMulDy0, maskFull0);
        AscendC::MicroAPI::StoreAlign(xMulDyPtr + offset1, vXMulDy1, maskFull1);
    }
}

template <typename T, bool isDeterministic>
__simd_vf__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishGradMulXReduceVf(__ubuf__ float* temp1Ptr,
                                                                                      __ubuf__ float* temp2Ptr,
                                                                                      __ubuf__ float* dyNewSumPtr,
                                                                                      __ubuf__ float* xMulDySumPtr,
                                                                                      __ubuf__ float* xPtr,
                                                                                      __ubuf__ float* dyPtr,
                                                                                      uint32_t cGIdx,
                                                                                      float gamma,
                                                                                      float beta,
                                                                                      float scaleFactor,
                                                                                      uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForStore uStoreDyNewSum;
    AscendC::MicroAPI::UnalignRegForStore uStoreXMulDySum;
    AscendC::MicroAPI::UnalignRegForStore uStoreTemp1;
    AscendC::MicroAPI::UnalignRegForStore uStoreTemp2;
    AscendC::MicroAPI::RegTensor<float> vX0, vDy0, vYMul0, vY0, vDenScaled0, vDenExp0, vDen0;
    AscendC::MicroAPI::RegTensor<float> vDswish0, vDyNew0, vXMulDy0, vTemp1Acc;
    AscendC::MicroAPI::RegTensor<float> vX1, vDy1, vYMul1, vY1, vDenScaled1, vDenExp1, vDen1;
    AscendC::MicroAPI::RegTensor<float> vDswish1, vDyNew1, vXMulDy1, vTemp2Acc;
    uint32_t storeCount = 1;
    maskScalar = AscendC::MicroAPI::UpdateMask<float>(storeCount);

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    __ubuf__ float* dyNewSumStorePtr = dyNewSumPtr;
    __ubuf__ float* xMulDySumStorePtr = xMulDySumPtr;
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vDy0, dyPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vDy1, dyPtr + offset1);
        AscendC::MicroAPI::Muls(vYMul0, vX0, gamma, maskFull0);
        AscendC::MicroAPI::Muls(vYMul1, vX1, gamma, maskFull1);
        AscendC::MicroAPI::Adds(vY0, vYMul0, beta, maskFull0);
        AscendC::MicroAPI::Adds(vY1, vYMul1, beta, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDenScaled0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDenScaled1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::Sub(vDenExp0, vY0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Sub(vDenExp1, vY1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vYMul0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vYMul1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDswish0, vYMul0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDswish1, vYMul1, vDen1, maskFull1);
        AscendC::MicroAPI::Mul(vDyNew0, vDswish0, vDy0, maskFull0);
        AscendC::MicroAPI::Mul(vDyNew1, vDswish1, vDy1, maskFull1);
        AscendC::MicroAPI::Mul(vXMulDy0, vX0, vDyNew0, maskFull0);
        AscendC::MicroAPI::Mul(vXMulDy1, vX1, vDyNew1, maskFull1);
        AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vYMul1, vDyNew1, maskFull1);
        AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vDenScaled1, vXMulDy1, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul0, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul1, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled0, uStoreXMulDySum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled1, uStoreXMulDySum, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(dyNewSumStorePtr, uStoreDyNewSum, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(xMulDySumStorePtr, uStoreXMulDySum, static_cast<int32_t>(0));
    uint32_t sumReduceCount = fullRepeatTimes;
    uint32_t sumRepeatTimes = (fullRepeatTimes + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    dyNewSumStorePtr = dyNewSumPtr;
    xMulDySumStorePtr = xMulDySumPtr;
    for (uint16_t i = 0; i < sumRepeatTimes; i++) {
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(sumReduceCount);
        uint32_t offset = i * oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vDyNew0, dyNewSumPtr + offset);
        AscendC::MicroAPI::LoadAlign(vXMulDy0, xMulDySumPtr + offset);
        AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul0, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled0, uStoreXMulDySum, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(dyNewSumStorePtr, uStoreDyNewSum, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(xMulDySumStorePtr, uStoreXMulDySum, static_cast<int32_t>(0));

    uint32_t finalReduceCount0 = sumRepeatTimes;
    uint32_t finalReduceCount1 = sumRepeatTimes;
    uint32_t finalRepeatTimes = (sumRepeatTimes + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    dyNewSumStorePtr = dyNewSumPtr;
    xMulDySumStorePtr = xMulDySumPtr;
    for (uint16_t i = 0; i < finalRepeatTimes; i++) {
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(finalReduceCount0);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(finalReduceCount1);
        uint32_t offset = i * oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vDyNew0, dyNewSumPtr + offset);
        AscendC::MicroAPI::LoadAlign(vXMulDy0, xMulDySumPtr + offset);
        AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul0, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled0, uStoreXMulDySum, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(dyNewSumStorePtr, uStoreDyNewSum, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(xMulDySumStorePtr, uStoreXMulDySum, static_cast<int32_t>(0));

    uint32_t lastReduceCount0 = finalRepeatTimes;
    uint32_t lastReduceCount1 = finalRepeatTimes;
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    maskFull0 = AscendC::MicroAPI::UpdateMask<float>(lastReduceCount0);
    maskFull1 = AscendC::MicroAPI::UpdateMask<float>(lastReduceCount1);
    AscendC::MicroAPI::LoadAlign(vDyNew0, dyNewSumPtr);
    AscendC::MicroAPI::LoadAlign(vXMulDy0, xMulDySumPtr);
    AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
    AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull1);
    __ubuf__ float* temp1LoadPtr = temp1Ptr + cGIdx;
    __ubuf__ float* temp2LoadPtr = temp2Ptr + cGIdx;
    __ubuf__ float* temp1StorePtr = temp1Ptr + cGIdx;
    __ubuf__ float* temp2StorePtr = temp2Ptr + cGIdx;
    // AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vTemp1Acc, temp1LoadPtr);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vTemp2Acc, temp2LoadPtr);
    AscendC::MicroAPI::Add(vYMul1, vYMul0, vTemp1Acc, maskScalar);
    AscendC::MicroAPI::Add(vDenScaled1, vDenScaled0, vTemp2Acc, maskScalar);
    AscendC::MicroAPI::StoreUnAlign(temp1StorePtr, vYMul1, uStoreTemp1, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(temp1StorePtr, uStoreTemp1, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlign(temp2StorePtr, vDenScaled1, uStoreTemp2, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(temp2StorePtr, uStoreTemp2, static_cast<int32_t>(0));
}

template <typename T, bool isDeterministic>
__simd_vf__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishGradMulXReduceUnAlignVf(
    __ubuf__ float* temp1Ptr, __ubuf__ float* temp2Ptr, __ubuf__ float* dyNewSumPtr,
    __ubuf__ float* xMulDySumPtr, __ubuf__ float* xPtr, __ubuf__ float* dyPtr, uint32_t cGIdx, float gamma,
    float beta, float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForLoad uLoadX;
    AscendC::MicroAPI::UnalignRegForLoad uLoadDy;
    AscendC::MicroAPI::UnalignRegForStore uStoreDyNewSum;
    AscendC::MicroAPI::UnalignRegForStore uStoreXMulDySum;
    AscendC::MicroAPI::UnalignRegForStore uStoreTemp1;
    AscendC::MicroAPI::UnalignRegForStore uStoreTemp2;
    AscendC::MicroAPI::RegTensor<float> vX0, vDy0, vYMul0, vY0, vDenScaled0, vDenExp0, vDen0;
    AscendC::MicroAPI::RegTensor<float> vDswish0, vDyNew0, vXMulDy0, vTemp1Acc;
    AscendC::MicroAPI::RegTensor<float> vX1, vDy1, vYMul1, vY1, vDenScaled1, vDenExp1, vDen1;
    AscendC::MicroAPI::RegTensor<float> vDswish1, vDyNew1, vXMulDy1, vTemp2Acc;
    uint32_t storeCount = 1;
    maskScalar = AscendC::MicroAPI::UpdateMask<float>(storeCount);

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    __ubuf__ float* dyNewSumStorePtr = dyNewSumPtr;
    __ubuf__ float* xMulDySumStorePtr = xMulDySumPtr;
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadUnAlignPre(uLoadX, xPtr + offset0);
        AscendC::MicroAPI::LoadUnAlign(vX0, uLoadX, xPtr + offset0);
        AscendC::MicroAPI::LoadUnAlignPre(uLoadDy, dyPtr + offset0);
        AscendC::MicroAPI::LoadUnAlign(vDy0, uLoadDy, dyPtr + offset0);
        AscendC::MicroAPI::LoadUnAlignPre(uLoadX, xPtr + offset1);
        AscendC::MicroAPI::LoadUnAlign(vX1, uLoadX, xPtr + offset1);
        AscendC::MicroAPI::LoadUnAlignPre(uLoadDy, dyPtr + offset1);
        AscendC::MicroAPI::LoadUnAlign(vDy1, uLoadDy, dyPtr + offset1);
        AscendC::MicroAPI::Muls(vYMul0, vX0, gamma, maskFull0);
        AscendC::MicroAPI::Muls(vYMul1, vX1, gamma, maskFull1);
        AscendC::MicroAPI::Adds(vY0, vYMul0, beta, maskFull0);
        AscendC::MicroAPI::Adds(vY1, vYMul1, beta, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDenScaled0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDenScaled1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::Sub(vDenExp0, vY0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Sub(vDenExp1, vY1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vYMul0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vYMul1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDswish0, vYMul0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDswish1, vYMul1, vDen1, maskFull1);
        AscendC::MicroAPI::Mul(vDyNew0, vDswish0, vDy0, maskFull0);
        AscendC::MicroAPI::Mul(vDyNew1, vDswish1, vDy1, maskFull1);
        AscendC::MicroAPI::Mul(vXMulDy0, vX0, vDyNew0, maskFull0);
        AscendC::MicroAPI::Mul(vXMulDy1, vX1, vDyNew1, maskFull1);
        AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vYMul1, vDyNew1, maskFull1);
        AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vDenScaled1, vXMulDy1, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul0, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul1, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled0, uStoreXMulDySum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled1, uStoreXMulDySum, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(dyNewSumStorePtr, uStoreDyNewSum, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(xMulDySumStorePtr, uStoreXMulDySum, static_cast<int32_t>(0));
    uint32_t sumReduceCount = fullRepeatTimes;
    uint32_t sumRepeatTimes = (fullRepeatTimes + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    dyNewSumStorePtr = dyNewSumPtr;
    xMulDySumStorePtr = xMulDySumPtr;
    for (uint16_t i = 0; i < sumRepeatTimes; i++) {
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(sumReduceCount);
        uint32_t offset = i * oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vDyNew0, dyNewSumPtr + offset);
        AscendC::MicroAPI::LoadAlign(vXMulDy0, xMulDySumPtr + offset);
        AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul0, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled0, uStoreXMulDySum, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(dyNewSumStorePtr, uStoreDyNewSum, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(xMulDySumStorePtr, uStoreXMulDySum, static_cast<int32_t>(0));

    uint32_t finalReduceCount0 = sumRepeatTimes;
    uint32_t finalReduceCount1 = sumRepeatTimes;
    uint32_t finalRepeatTimes = (sumRepeatTimes + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    dyNewSumStorePtr = dyNewSumPtr;
    xMulDySumStorePtr = xMulDySumPtr;
    for (uint16_t i = 0; i < finalRepeatTimes; i++) {
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(finalReduceCount0);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(finalReduceCount1);
        uint32_t offset = i * oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vDyNew0, dyNewSumPtr + offset);
        AscendC::MicroAPI::LoadAlign(vXMulDy0, xMulDySumPtr + offset);
        AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(dyNewSumStorePtr, vYMul0, uStoreDyNewSum, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(xMulDySumStorePtr, vDenScaled0, uStoreXMulDySum, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(dyNewSumStorePtr, uStoreDyNewSum, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(xMulDySumStorePtr, uStoreXMulDySum, static_cast<int32_t>(0));

    uint32_t lastReduceCount0 = finalRepeatTimes;
    uint32_t lastReduceCount1 = finalRepeatTimes;
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    maskFull0 = AscendC::MicroAPI::UpdateMask<float>(lastReduceCount0);
    maskFull1 = AscendC::MicroAPI::UpdateMask<float>(lastReduceCount1);
    AscendC::MicroAPI::LoadAlign(vDyNew0, dyNewSumPtr);
    AscendC::MicroAPI::LoadAlign(vXMulDy0, xMulDySumPtr);
    AscendC::MicroAPI::ReduceSum(vYMul0, vDyNew0, maskFull0);
    AscendC::MicroAPI::ReduceSum(vDenScaled0, vXMulDy0, maskFull1);
    __ubuf__ float* temp1LoadPtr = temp1Ptr + cGIdx;
    __ubuf__ float* temp2LoadPtr = temp2Ptr + cGIdx;
    __ubuf__ float* temp1StorePtr = temp1Ptr + cGIdx;
    __ubuf__ float* temp2StorePtr = temp2Ptr + cGIdx;
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vTemp1Acc, temp1LoadPtr);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vTemp2Acc, temp2LoadPtr);
    AscendC::MicroAPI::Add(vYMul1, vYMul0, vTemp1Acc, maskScalar);
    AscendC::MicroAPI::Add(vDenScaled1, vDenScaled0, vTemp2Acc, maskScalar);
    AscendC::MicroAPI::StoreUnAlign(temp1StorePtr, vYMul1, uStoreTemp1, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(temp1StorePtr, uStoreTemp1, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlign(temp2StorePtr, vDenScaled1, uStoreTemp2, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(temp2StorePtr, uStoreTemp2, static_cast<int32_t>(0));
}

template <typename T, bool isDeterministic>
__simd_vf__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishDxVf(__ubuf__ float* dxPtr,
                                                                          __ubuf__ float* xPtr,
                                                                          __ubuf__ float* dyPtr,
                                                                          float gamma,
                                                                          float beta,
                                                                          float scaleFactor,
                                                                          float rstdGamma,
                                                                          float c1Scale,
                                                                          float c2Scale,
                                                                          uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vX0, vDy0, vYMul0, vY0, vDenScaled0, vDenExp0, vDen0;
    AscendC::MicroAPI::RegTensor<float> vDswish0, vDyNew0, vCorrectionMul0, vCorrection0, vDx0;
    AscendC::MicroAPI::RegTensor<float> vX1, vDy1, vYMul1, vY1, vDenScaled1, vDenExp1, vDen1;
    AscendC::MicroAPI::RegTensor<float> vDswish1, vDyNew1, vCorrectionMul1, vCorrection1, vDx1;
    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vDy0, dyPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vDy1, dyPtr + offset1);
        AscendC::MicroAPI::Muls(vYMul0, vX0, gamma, maskFull0);
        AscendC::MicroAPI::Muls(vYMul1, vX1, gamma, maskFull1);
        AscendC::MicroAPI::Adds(vY0, vYMul0, beta, maskFull0);
        AscendC::MicroAPI::Adds(vY1, vYMul1, beta, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDenScaled0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDenScaled1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::Sub(vDenExp0, vY0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Sub(vDenExp1, vY1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vYMul0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vYMul1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDswish0, vYMul0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDswish1, vYMul1, vDen1, maskFull1);
        AscendC::MicroAPI::Mul(vDyNew0, vDswish0, vDy0, maskFull0);
        AscendC::MicroAPI::Mul(vDyNew1, vDswish1, vDy1, maskFull1);
        AscendC::MicroAPI::Muls(vDswish0, vDyNew0, rstdGamma, maskFull0);
        AscendC::MicroAPI::Muls(vDswish1, vDyNew1, rstdGamma, maskFull1);
        AscendC::MicroAPI::Muls(vCorrectionMul0, vX0, c2Scale, maskFull0);
        AscendC::MicroAPI::Muls(vCorrectionMul1, vX1, c2Scale, maskFull1);
        AscendC::MicroAPI::Adds(vCorrection0, vCorrectionMul0, c1Scale, maskFull0);
        AscendC::MicroAPI::Adds(vCorrection1, vCorrectionMul1, c1Scale, maskFull1);
        AscendC::MicroAPI::Sub(vDx0, vDswish0, vCorrection0, maskFull0);
        AscendC::MicroAPI::Sub(vDx1, vDswish1, vCorrection1, maskFull1);
        AscendC::MicroAPI::StoreAlign(dxPtr + offset0, vDx0, maskFull0);
        AscendC::MicroAPI::StoreAlign(dxPtr + offset1, vDx1, maskFull1);
    }
}

template <typename T, bool isDeterministic>
__simd_vf__ inline void GroupNormSwishGrad<T, isDeterministic>::SwishDxUnAlignVf(__ubuf__ float* dxPtr,
                                                                                 __ubuf__ float* xPtr,
                                                                                 __ubuf__ float* dyPtr,
                                                                                 float gamma,
                                                                                 float beta,
                                                                                 float scaleFactor,
                                                                                 float rstdGamma,
                                                                                 float c1Scale,
                                                                                 float c2Scale,
                                                                                 uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::Reg::UnalignRegForLoad uLoadX;
    AscendC::Reg::UnalignRegForLoad uLoadDy;
    AscendC::MicroAPI::RegTensor<float> vX0, vDy0, vYMul0, vY0, vDenScaled0, vDenExp0, vDen0;
    AscendC::MicroAPI::RegTensor<float> vDswish0, vDyNew0, vCorrectionMul0, vCorrection0, vDx0;
    AscendC::MicroAPI::RegTensor<float> vX1, vDy1, vYMul1, vY1, vDenScaled1, vDenExp1, vDen1;
    AscendC::MicroAPI::RegTensor<float> vDswish1, vDyNew1, vCorrectionMul1, vCorrection1, vDx1;
    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        AscendC::Reg::LoadUnAlignPre(uLoadX, xPtr + offset0);
        AscendC::Reg::LoadUnAlign(vX0, uLoadX, xPtr + offset0);
        AscendC::Reg::LoadUnAlignPre(uLoadDy, dyPtr + offset0);
        AscendC::Reg::LoadUnAlign(vDy0, uLoadDy, dyPtr + offset0);
        AscendC::Reg::LoadUnAlignPre(uLoadX, xPtr + offset1);
        AscendC::Reg::LoadUnAlign(vX1, uLoadX, xPtr + offset1);
        AscendC::Reg::LoadUnAlignPre(uLoadDy, dyPtr + offset1);
        AscendC::Reg::LoadUnAlign(vDy1, uLoadDy, dyPtr + offset1);
        AscendC::MicroAPI::Muls(vYMul0, vX0, gamma, maskFull0);
        AscendC::MicroAPI::Muls(vYMul1, vX1, gamma, maskFull1);
        AscendC::MicroAPI::Adds(vY0, vYMul0, beta, maskFull0);
        AscendC::MicroAPI::Adds(vY1, vYMul1, beta, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDenScaled0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDenScaled1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::Sub(vDenExp0, vY0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Sub(vDenExp1, vY1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vYMul0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vYMul1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vDswish0, vYMul0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vDswish1, vYMul1, vDen1, maskFull1);
        AscendC::MicroAPI::Mul(vDyNew0, vDswish0, vDy0, maskFull0);
        AscendC::MicroAPI::Mul(vDyNew1, vDswish1, vDy1, maskFull1);
        AscendC::MicroAPI::Muls(vDswish0, vDyNew0, rstdGamma, maskFull0);
        AscendC::MicroAPI::Muls(vDswish1, vDyNew1, rstdGamma, maskFull1);
        AscendC::MicroAPI::Muls(vCorrectionMul0, vX0, c2Scale, maskFull0);
        AscendC::MicroAPI::Muls(vCorrectionMul1, vX1, c2Scale, maskFull1);
        AscendC::MicroAPI::Adds(vCorrection0, vCorrectionMul0, c1Scale, maskFull0);
        AscendC::MicroAPI::Adds(vCorrection1, vCorrectionMul1, c1Scale, maskFull1);
        AscendC::MicroAPI::Sub(vDx0, vDswish0, vCorrection0, maskFull0);
        AscendC::MicroAPI::Sub(vDx1, vDswish1, vCorrection1, maskFull1);
        AscendC::MicroAPI::StoreAlign(dxPtr + offset0, vDx0, maskFull0);
        AscendC::MicroAPI::StoreAlign(dxPtr + offset1, vDx1, maskFull1);
    }
}

template <typename T, bool isDeterministic>
__simd_vf__ inline void GroupNormSwishGrad<T, isDeterministic>::DualMulReduceSumVf(__ubuf__ float* dstLocal0,
                                                                          __ubuf__ float* dstLocal1,
                                                                          __ubuf__ float* dstLocal2,
                                                                          uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskTail;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::MaskReg reduceMask;
    AscendC::MicroAPI::UnalignRegForStore uStoreDst0;
    AscendC::MicroAPI::UnalignRegForStore uStoreDst1;
    AscendC::MicroAPI::RegTensor<float> vDst0, vDst1, vDst2;
    AscendC::MicroAPI::RegTensor<float> vTmp1, vTmp2;
    AscendC::MicroAPI::RegTensor<float> vSum1, vSum2;
    uint32_t storeCount = 1;
    __ubuf__ float* oriDstLocal0 = dstLocal0;
    __ubuf__ float* oriDstLocal1 = dstLocal1;
    __ubuf__ float* oriDstLocal2 = dstLocal2;
    maskScalar = AscendC::MicroAPI::UpdateMask<float>(storeCount);
    uint32_t repeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t offset = i * oneRepeatSizeB32;
        maskTail = AscendC::MicroAPI::UpdateMask<float>(calCount);
        AscendC::MicroAPI::LoadAlign(vDst0, oriDstLocal0 + offset);
        AscendC::MicroAPI::LoadAlign(vDst1, oriDstLocal1 + offset);
        AscendC::MicroAPI::LoadAlign(vDst2, oriDstLocal2 + offset);
        AscendC::MicroAPI::Mul(vTmp1, vDst0, vDst2, maskTail);
        AscendC::MicroAPI::Mul(vTmp2, vDst1, vDst2, maskTail);
        AscendC::MicroAPI::ReduceSum(vSum1, vTmp1, maskTail);
        AscendC::MicroAPI::ReduceSum(vSum2, vTmp2, maskTail);
        AscendC::MicroAPI::StoreUnAlign(dstLocal0, vSum1, uStoreDst0, static_cast<uint32_t>(1));
        AscendC::MicroAPI::StoreUnAlign(dstLocal1, vSum2, uStoreDst1, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(dstLocal0, uStoreDst0, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(dstLocal1, uStoreDst1, static_cast<int32_t>(0));
    reduceMask = AscendC::MicroAPI::UpdateMask<float>(repeatTimes);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    AscendC::MicroAPI::LoadAlign(vDst1, oriDstLocal0);
    AscendC::MicroAPI::LoadAlign(vDst2, oriDstLocal1);
    AscendC::MicroAPI::ReduceSum(vSum1, vDst1, reduceMask);
    AscendC::MicroAPI::ReduceSum(vSum2, vDst2, reduceMask);
    AscendC::MicroAPI::StoreUnAlign(oriDstLocal0, vSum1, uStoreDst0, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlign(oriDstLocal1, vSum2, uStoreDst1, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(oriDstLocal0, uStoreDst0, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(oriDstLocal1, uStoreDst1, static_cast<int32_t>(0));
}

#endif // GROUP_NORM_SWISH_GRAD_H
