/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_g_full_load.h
 * \brief
 */
#ifndef GROUP_NORM_GRAD_G_FULL_LOAD_H
#define GROUP_NORM_GRAD_G_FULL_LOAD_H
#pragma once

#include "kernel_operator.h"
#include "group_norm_grad_mix_base.h"
#include "group_norm_grad_common.h"

namespace GroupNormGrad {
template <typename T, typename U>
class GroupNormGradGFullLoad : public GroupNormGradMixBase<T, U> {
public:
    __aicore__ inline GroupNormGradGFullLoad() : GroupNormGradMixBase<T, U>(){};
    __aicore__ inline ~GroupNormGradGFullLoad(){};
    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace,
                                const GroupNormGradRegBaseTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitBuffer(const GroupNormGradRegBaseTilingData* tilingData);
    __aicore__ inline void Compute(int32_t taskIdx, const LocalTensor<T>& xTensor, const LocalTensor<T>& dyTensor,
                                   const LocalTensor<T>& dxTensor, const float mean, const float rstd);
    __aicore__ inline void VFMode0DbetaDsOneHw(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                               const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma);
    __aicore__ inline void ComputeMode0Dx(int32_t taskIdx, const LocalTensor<T>& xTensor,
                                          const LocalTensor<T>& dyTensor, const LocalTensor<T>& dxTensor,
                                          LocalTensor<float>& dbetaTensor, LocalTensor<float>& dsTensor,
                                          const float mean, const float rstd);
    __aicore__ inline void VFComputeMode0DxOneHw(const LocalTensor<T>& dstTensor, const LocalTensor<T>& xTensor,
                                                 const LocalTensor<T>& dyTensor, const LocalTensor<float>& gammaTensor,
                                                 const float C2, const float C3, const float rstd);
    __aicore__ inline void VFComputeMode0Dx(const LocalTensor<T>& dstTensor, const LocalTensor<T>& xTensor,
                                            const LocalTensor<T>& dyTensor, const LocalTensor<float>& gammaTensor,
                                            const float C2, const float C3, const float rstd);
    __aicore__ inline void Stage1Process();
};

template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                          GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
                                                          GM_ADDR workspace,
                                                          const GroupNormGradRegBaseTilingData* __restrict tilingData,
                                                          TPipe* pipeIn)
{
    this->pipe = pipeIn;
    this->InitCommon(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, workspace, tilingData);
    this->InitOutPutOrWorkSpace();
    InitBuffer(tilingData);
    // wait core
    SyncAll();
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::Process()
{
    if (this->curBlockIdx_ < this->stage1CoreUsed_) {
        this->Stage1Process();
    }
    this->Stage2Process();
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::Stage1Process()
{
    int64_t baseOffset = this->startTaskId_ * this->eleNumPerG_;
    uint32_t ubLoopCnt = (this->curCoreTaskNum_ + this->mode0UbCapGNum_ - 1) / this->mode0UbCapGNum_;
    // 将本 core 全部 mean/rstd 一次性批量搬入 UB：原先每个 group 都要走一次
    // LoadDataToUb(DataCopyPad) + EnQue/DeQue，引入 2 次 MTE2->V 同步打断 scalar 流水；
    // 批量搬入后每 group 仅剩一次 GetValue 标量读取，显著减少同步次数。
    this->LoadDataToUb(this->inQueMean_, this->tempMeanBuf_, this->meanGm_, this->startTaskId_, this->curCoreTaskNum_);
    this->LoadDataToUb(this->inQueRstd_, this->tempRstdBuf_, this->rstdGm_, this->startTaskId_, this->curCoreTaskNum_);
    LocalTensor<float> meanTensor = this->inQueMean_.template DeQue<float>();
    LocalTensor<float> rstdTensor = this->inQueRstd_.template DeQue<float>();

    // 软件流水：把下一次迭代的 x/dy 搬运提前到当前迭代 compute 之前发起，使 MTE2 搬运与
    // vec 计算 / MTE3 回写并行。此前每次迭代都严格"搬入->DeQue 等待->计算->搬出"串行，
    // MTE2 占 ~55% 但总耗时远大于 MTE2 耗时，说明搬运与计算之间被 scalar 同步打断形成气泡。
    uint32_t currGNum0 = this->mode0UbCapGNum_;
    if ((ubLoopCnt == 1) && (this->curCoreTaskNum_ % this->mode0UbCapGNum_ != 0)) {
        currGNum0 = this->curCoreTaskNum_ % this->mode0UbCapGNum_;
    }
    LocalTensor<T> xTensor = this->inQueX_.template AllocTensor<T>();
    LocalTensor<T> dyTensor = this->inQueDy_.template AllocTensor<T>();
    this->CopyInDyAndX(dyTensor, xTensor, baseOffset, this->eleNumPerG_ * currGNum0);
    this->inQueX_.EnQue(xTensor);
    this->inQueDy_.EnQue(dyTensor);

    for (uint32_t loopIdx = 0; loopIdx < ubLoopCnt; loopIdx++) {
        auto currGNum = this->mode0UbCapGNum_;
        if ((loopIdx == ubLoopCnt - 1) && (this->curCoreTaskNum_ % this->mode0UbCapGNum_ != 0)) {
            currGNum = this->curCoreTaskNum_ % this->mode0UbCapGNum_;
        }

        xTensor = this->inQueX_.template DeQue<T>();
        dyTensor = this->inQueDy_.template DeQue<T>();

        // 预取下一次迭代的 x/dy（与本次 compute 并行）
        if (loopIdx + 1 < ubLoopCnt) {
            uint32_t nextGNum = this->mode0UbCapGNum_;
            if ((loopIdx + 1 == ubLoopCnt - 1) && (this->curCoreTaskNum_ % this->mode0UbCapGNum_ != 0)) {
                nextGNum = this->curCoreTaskNum_ % this->mode0UbCapGNum_;
            }
            int64_t nextOffset = baseOffset + (loopIdx + 1) * (this->eleNumPerG_ * this->mode0UbCapGNum_);
            LocalTensor<T> nextX = this->inQueX_.template AllocTensor<T>();
            LocalTensor<T> nextDy = this->inQueDy_.template AllocTensor<T>();
            this->CopyInDyAndX(nextDy, nextX, nextOffset, this->eleNumPerG_ * nextGNum);
            this->inQueX_.EnQue(nextX);
            this->inQueDy_.EnQue(nextDy);
        }

        LocalTensor<T> dxTensor = this->outQueDx_.template AllocTensor<T>();
        int64_t baseTaskId = this->startTaskId_ + loopIdx * this->mode0UbCapGNum_;
        for (int32_t gIdx = 0; gIdx < currGNum; gIdx++) {
            int64_t meanRstdIdx = loopIdx * this->mode0UbCapGNum_ + gIdx;
            LocalTensor<T> xSubTensor = xTensor[gIdx * this->eleNumPerG_];
            LocalTensor<T> dySubTensor = dyTensor[gIdx * this->eleNumPerG_];
            LocalTensor<T> dxSubTensor = dxTensor[gIdx * this->eleNumPerG_];
            float mean = meanTensor.GetValue(meanRstdIdx);
            float rstd = rstdTensor.GetValue(meanRstdIdx);
            TEventID eventIDSToV0 = GetTPipePtr()->FetchEventID(HardEvent::S_V);
            SetFlag<HardEvent::S_V>(eventIDSToV0);
            WaitFlag<HardEvent::S_V>(eventIDSToV0);
            Compute(baseTaskId + gIdx, xSubTensor, dySubTensor, dxSubTensor, mean, rstd);
            TEventID eventIDVToS0 = GetTPipePtr()->FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(eventIDVToS0);
            WaitFlag<HardEvent::V_S>(eventIDVToS0);
        }
        this->inQueX_.FreeTensor(xTensor);
        this->inQueDy_.FreeTensor(dyTensor);
        this->outQueDx_.EnQue(dxTensor);
        this->StoreDxToGm(this->outQueDx_, baseTaskId * this->eleNumPerG_, currGNum * this->eleNumPerG_);
    }
    this->inQueMean_.FreeTensor(meanTensor);
    this->inQueRstd_.FreeTensor(rstdTensor);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::InitBuffer(const GroupNormGradRegBaseTilingData* tilingData)
{
    // for cast mean, rstd, for store sum1, sum2
    // mean/rstd 改为整 core 批量加载，buffer 按 curCoreTaskNum_ 扩容（远小于 UB 预算）
    this->pipe->InitBuffer(this->tempMeanBuf_, CeilAlign(this->curCoreTaskNum_, this->elemUPerBlock_) * sizeof(U));
    this->pipe->InitBuffer(this->tempRstdBuf_, CeilAlign(this->curCoreTaskNum_, this->elemUPerBlock_) * sizeof(U));
    uint32_t gElemAllocSpace = CeilAlign(static_cast<uint32_t>(this->eleNumPerG_ * this->mode0UbCapGNum_),
                                         this->elemTPerBlock_) *
                               sizeof(T);
    uint32_t cGAllocSpace = CeilAlign(this->C_G_, this->elemUPerBlock_) * sizeof(float);
    // VEC_IN
    this->pipe->InitBuffer(this->inQueDy_, DOUBLE_BUFFER, gElemAllocSpace);
    this->pipe->InitBuffer(this->inQueX_, DOUBLE_BUFFER, gElemAllocSpace);
    this->pipe->InitBuffer(this->inQueMean_, 1, CeilAlign(this->curCoreTaskNum_, PF32_PER_BLOCK) * sizeof(float));
    this->pipe->InitBuffer(this->inQueRstd_, 1, CeilAlign(this->curCoreTaskNum_, PF32_PER_BLOCK) * sizeof(float));
    this->pipe->InitBuffer(this->inQueGamma_, 1, cGAllocSpace);
    // VEC_OUT
    this->pipe->InitBuffer(this->outQueDx_, DOUBLE_BUFFER, gElemAllocSpace);
    this->pipe->InitBuffer(this->outQueDs_, 1, cGAllocSpace);
    this->pipe->InitBuffer(this->outQueDgamma_, 1, cGAllocSpace);
    this->pipe->InitBuffer(this->outQueDbeta_, 1, cGAllocSpace);
    if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
        uint32_t cGAllocSpaceNum = CeilAlign(this->C_G_, this->elemUPerBlock_);
        this->pipe->InitBuffer(this->tBufGamma_, cGAllocSpaceNum * sizeof(U));
        this->pipe->InitBuffer(this->tBufDbeta_, cGAllocSpaceNum * sizeof(U));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::Compute(int32_t taskIdx, const LocalTensor<T>& xTensor,
                                                             const LocalTensor<T>& dyTensor,
                                                             const LocalTensor<T>& dxTensor, const float mean,
                                                             const float rstd)
{
    LocalTensor<float> dbetaTensor = this->outQueDbeta_.template AllocTensor<float>();
    LocalTensor<float> dsTensor = this->outQueDs_.template AllocTensor<float>();
    if (this->eleNumPerC_ == 1) {
        VFMode0DbetaDsOneHw(xTensor, dyTensor, dbetaTensor, dsTensor);
    } else if (this->eleNumPerC_ <= VecLen_) {
        VFComputeDbetaDs<T>(xTensor, dyTensor, dbetaTensor, dsTensor, this->eleNumPerC_, VecLen_, 0,
                            static_cast<uint16_t>(this->C_G_));
    } else {
        this->VFDbetaDgammaBinaryFoldCommon(xTensor, dyTensor, dbetaTensor, dsTensor, 0, this->C_G_);
    }
    this->outQueDbeta_.EnQue(dbetaTensor);
    this->outQueDs_.EnQue(dsTensor);
    dsTensor = this->outQueDs_.template DeQue<float>();
    dbetaTensor = this->outQueDbeta_.template DeQue<float>();
    this->StoreDgammaDbeta(taskIdx, dsTensor, dbetaTensor, mean, rstd);
    if (this->dxIsRequire_) {
        ComputeMode0Dx(taskIdx, xTensor, dyTensor, dxTensor, dbetaTensor, dsTensor, mean, rstd);
    }
    this->outQueDbeta_.FreeTensor(dbetaTensor);
    this->outQueDs_.FreeTensor(dsTensor);
}

/*
  this->C_G_ < 65535, limited in tiling
  dbeta = reducesum(dy)
  dgamma = reducesum(x * dy)
*/
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::VFMode0DbetaDsOneHw(const LocalTensor<T>& x,
                                                                         const LocalTensor<T>& dy,
                                                                         const LocalTensor<float>& dbeta,
                                                                         const LocalTensor<float>& dgamma)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint32_t sregvl = (uint32_t)VecLen_;
    uint16_t loopCnt = this->C_G_ / sregvl;
    uint32_t tailNum = this->C_G_ % sregvl;

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcDy;
        UnalignRegForStore uDbeta;
        UnalignRegForStore uDgamma;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        LoadUnAlignPre(uSrcX, ubX);
        LoadUnAlignPre(uSrcDy, ubDy);
        uint32_t sreg = (uint32_t)this->C_G_;
        for (uint16_t i = 0; i < loopCnt; i++) {
            MaskReg preg = UpdateMask<float>(sreg);
            LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, sregvl);
            LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, sregvl);
            Mul(vregX, vregX, vregDy, preg);
            StoreUnAlignOneTensor(ubDbeta, vregDy, uDbeta, preg, sregvl);
            StoreUnAlignOneTensor(ubDgamma, vregX, uDgamma, preg, sregvl);
        }
        {
            uint32_t tail = tailNum;
            MaskReg preg = UpdateMask<float>(tail);
            LoadUnAlignPre(uSrcX, ubX);
            LoadUnAlignPre(uSrcDy, ubDy);
            LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, tailNum);
            LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, tailNum);
            Mul(vregX, vregX, vregDy, preg);
            StoreUnAlignOneTensor(ubDbeta, vregDy, uDbeta, preg, tailNum);
            StoreUnAlignOneTensor(ubDgamma, vregX, uDgamma, preg, tailNum);
        }
        StoreUnAlignPost(ubDbeta, uDbeta, 0);
        StoreUnAlignPost(ubDgamma, uDgamma, 0);
    }
}

/*
  dbeta = reducesum(dy)
  dgamma = reduceSum(x * dy)
*/
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::ComputeMode0Dx(
    int32_t taskIdx, const LocalTensor<T>& xTensor, const LocalTensor<T>& dyTensor, const LocalTensor<T>& dxTensor,
    LocalTensor<float>& dbetaTensor, LocalTensor<float>& dsTensor, const float mean, const float rstd)
{
    int64_t channelIdx = (taskIdx % this->G_) * this->C_G_;
    this->LoadDataToUb(this->inQueGamma_, this->tBufGamma_, this->gammaGm_, channelIdx, this->C_G_);
    LocalTensor<float> gammaTensor = this->inQueGamma_.template DeQue<float>();
    float sum1 = 0;
    float sum2 = 0;
    this->ComputeSum1Sum2(dbetaTensor, dsTensor, gammaTensor, sum1, sum2);
    float s = 1.0f / this->eleNumPerG_;
    float C2 = (sum2 * mean + (0 - sum1)) * rstd * rstd * rstd * s;
    float C3 = (0 - C2) * mean + (0 - sum2 * rstd * s);
    if (this->eleNumPerC_ == 1) {
        VFComputeMode0DxOneHw(dxTensor, xTensor, dyTensor, gammaTensor, C2, C3, rstd);
    } else {
        VFComputeMode0Dx(dxTensor, xTensor, dyTensor, gammaTensor, C2, C3, rstd);
    }
    this->inQueGamma_.FreeTensor(gammaTensor);
}

/*
xTensor = xTensor * mulScalar
xTensor = xTensor + addScalar
dyTensor = dyTensor * rstd * gamma
dyTensor = dyTensor - xTensor
*/
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::VFComputeMode0DxOneHw(
    const LocalTensor<T>& dstTensor, const LocalTensor<T>& xTensor, const LocalTensor<T>& dyTensor,
    const LocalTensor<float>& gammaTensor, const float C2, const float C3, float rstdScalar)

{
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubDst = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaTensor.GetPhyAddr();
    uint32_t sregvl = (uint32_t)VecLen_;
    uint16_t loopCnt = this->C_G_ / sregvl;
    uint32_t tailNum = this->C_G_ % sregvl;

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcDy;
        UnalignRegForStore uValue;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> vregGamma;
        LoadUnAlignPre(uSrcX, ubX);
        LoadUnAlignPre(uSrcDy, ubDy);
        for (uint16_t i = 0; i < loopCnt; ++i) {
            uint32_t dataLen = (uint32_t)loopCnt * sregvl;
            MaskReg preg = UpdateMask<float>(dataLen);
            LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, sregvl);
            LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, sregvl);
            LoadOneTensorForDtypeT<float>(ubGamma, vregGamma, preg, i * sregvl);
            Muls(vregGamma, vregGamma, rstdScalar, preg);
            Muls(vregX, vregX, C2, preg);
            MulAddDst(vregX, vregDy, vregGamma, preg);
            Adds(vregX, vregX, C3, preg);
            StoreUnAlignOneTensor<T>(ubDst, vregX, uValue, preg, sregvl);
        }
        {
            uint32_t tail = tailNum;
            MaskReg preg = UpdateMask<float>(tail);
            LoadUnAlignPre(uSrcX, ubX);
            LoadUnAlignPre(uSrcDy, ubDy);
            LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, (uint32_t)tailNum);
            LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, (uint32_t)tailNum);
            LoadOneTensorForDtypeT<float>(ubGamma, vregGamma, preg, loopCnt * sregvl);
            Muls(vregGamma, vregGamma, rstdScalar, preg);
            Muls(vregX, vregX, C2, preg);
            MulAddDst(vregX, vregDy, vregGamma, preg);
            Adds(vregX, vregX, C3, preg);
            StoreUnAlignOneTensor<T>(ubDst, vregX, uValue, preg, tailNum);
        }
        StoreUnAlignPost(ubDst, uValue, 0);
    }
}

/*
xTensor = xTensor * mulScalar
xTensor = xTensor + addScalar
dyTensor = dyTensor * rstd * gamma
dyTensor = dyTensor - xTensor
*/
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoad<T, U>::VFComputeMode0Dx(const LocalTensor<T>& dstTensor,
                                                                      const LocalTensor<T>& xTensor,
                                                                      const LocalTensor<T>& dyTensor,
                                                                      const LocalTensor<float>& gammaTensor,
                                                                      const float C2, const float C3, float rstdScalar)

{
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubDst = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaTensor.GetPhyAddr();
    uint32_t eleNumPerC = this->eleNumPerC_;
    uint32_t sregvl = (uint32_t)VecLen_;
    uint16_t loopCnt = eleNumPerC / sregvl;
    uint32_t tailNum = eleNumPerC % sregvl;
    __ubuf__ T* curUbDst;
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbDy;

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcDy;
        UnalignRegForStore uValue;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> vregGamma;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t cgIdx = 0; cgIdx < static_cast<uint16_t>(this->C_G_); cgIdx++) {
            MaskReg preg;
            uint32_t ubOffSet = cgIdx * eleNumPerC;
            curUbX = ubX + ubOffSet;
            curUbDy = ubDy + ubOffSet;
            curUbDst = ubDst + ubOffSet;
            uint32_t dataLen = (uint32_t)loopCnt * sregvl;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(vregGamma, ubGamma + cgIdx);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            Muls(vregGamma, vregGamma, rstdScalar, pregAll);
            for (uint16_t i = 0; i < (uint16_t)loopCnt; ++i) {
                preg = UpdateMask<float>(dataLen);
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
                Muls(vregX, vregX, C2, preg);
                MulAddDst(vregX, vregDy, vregGamma, preg);
                Adds(vregX, vregX, C3, preg);
                StoreUnAlignOneTensor<T>(curUbDst, vregX, uValue, preg, sregvl);
            }
            {
                uint32_t tail = tailNum;
                preg = UpdateMask<float>(tail);
                LoadUnAlignPre(uSrcX, curUbX);
                LoadUnAlignPre(uSrcDy, curUbDy);
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, tailNum);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, tailNum);
                Muls(vregX, vregX, C2, preg);
                MulAddDst(vregX, vregDy, vregGamma, preg);
                Adds(vregX, vregX, C3, preg);
                StoreUnAlignOneTensor<T>(curUbDst, vregX, uValue, preg, tailNum);
            }
            StoreUnAlignPost(curUbDst, uValue, 0);
        }
    }
}
} // namespace GroupNormGrad
#endif
