/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_large_cg.h
 * \brief GroupNormGrad for large CPerG scenario (CPerG > 8000)
 */
#ifndef GROUP_NORM_GRAD_LARGE_CG_H
#define GROUP_NORM_GRAD_LARGE_CG_H

#pragma once

#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"

namespace GroupNormGrad {
template <typename T, typename U>
class GroupNormGradLargeCG : public GroupNormGradBase<T, U> {
public:
    __aicore__ inline GroupNormGradLargeCG() : GroupNormGradBase<T, U>(){};
    __aicore__ inline ~GroupNormGradLargeCG(){};
    __aicore__ inline void Init(
        GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
        GM_ADDR workspace, const GroupNormGradRegBaseTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void InitStage1Buffer();
    __aicore__ inline void InitStage3Buffer();
    __aicore__ inline void Stage1Process();
    __aicore__ inline void Stage3Process();
    __aicore__ inline void Stage1Compute(int32_t taskIdx);
    __aicore__ inline void Stage3Compute(int32_t taskIdx);
    __aicore__ inline void VFComputeDbetaDsDgamma(
        const LocalTensor<T>& x, const LocalTensor<T>& dy, const LocalTensor<float>& dbeta,
        const LocalTensor<float>& ds, const LocalTensor<float>& dgamma, const float mean, const float rstd,
        const uint32_t curK);
    __aicore__ inline void VFComputeDx(
        const LocalTensor<T>& dstTensor, const LocalTensor<T>& xTensor, const LocalTensor<T>& dyTensor,
        const LocalTensor<float>& gammaTensor, const float C2, const float C3, const uint32_t curT);
    __aicore__ inline void StoreStage1Results(
        const int32_t taskIdx, const LocalTensor<float>& dbetaTensor, const LocalTensor<float>& dsTensor,
        const LocalTensor<float>& dgammaTensor, float& sum1, float& sum2, uint32_t blockOffset);
    __aicore__ inline void LoadSum1Sum2(int32_t taskIdx, float& sum1, float& sum2);
    __aicore__ inline void StoreSum1Sum2(int32_t taskIdx, float sum1, float sum2);
};

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::Init(
    GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
    GM_ADDR workspace, const GroupNormGradRegBaseTilingData* __restrict tilingData, TPipe* pipeIn)
{
    this->pipe = pipeIn;
    this->curBlockIdx_ = GetBlockIdx();
    
    auto tiling = tilingData;
    this->N_ = tiling->gNGBaseParams.N;
    this->C_ = tiling->gNGBaseParams.C;
    this->G_ = tiling->gNGBaseParams.G;
    this->HXW_ = tiling->gNGBaseParams.HXW;
    this->NXG_ = this->N_ * this->G_;
    this->NXC_ = this->N_ * this->C_;
    this->C_G_ = this->C_ / this->G_;
    this->allEleNum_ = this->N_ * this->C_ * this->HXW_;
    this->eleNumPerG_ = this->C_G_ * this->HXW_;
    this->eleNumPerC_ = this->HXW_;
    this->taskNumPerCore_ = tiling->gNGBaseParams.taskNumPerCore;
    this->taskNumPerTailCore_ = tiling->gNGBaseParams.taskNumPerTailCore;
    this->tailCore_ = tiling->gNGBaseParams.tailCore;
    this->stage1CoreUsed_ = tiling->gNGBaseParams.stage1CoreUsed;
    this->workSpaceSize_ = tiling->gNGBaseParams.workSpaceSize;
    this->dxIsRequire_ = tiling->gNGBaseParams.dxIsRequire;
    this->dgammaIsRequire_ = tiling->gNGBaseParams.dgammaIsRequire;
    this->dbetaIsRequire_ = tiling->gNGBaseParams.dbetaIsRequire;
    this->binaryAddQuotient_ = tiling->gNGReduceParams.binaryAddQuotient;
    this->binaryAddK_ = tiling->gNGReduceParams.binaryAddK;
    this->binaryAddLastNum_ = tiling->gNGReduceParams.binaryAddLastNum;
    this->binaryCGQuotient_ = tiling->gNGReduceParams.binaryCGQuotient;
    this->binaryCGK_ = tiling->gNGReduceParams.binaryCGK;
    this->binaryCGLastNum_ = tiling->gNGReduceParams.binaryCGLastNum;
    this->cFactor_ = tiling->gNGKernel2Params.cFactor;
    this->cBlockFactor_ = tiling->gNGKernel2Params.cBlockFactor;
    this->cTailBlockFactor_ = tiling->gNGKernel2Params.cTailBlockFactor;
    this->stage2CoreUsed_ = tiling->gNGKernel2Params.stage2CoreUsed;
    this->stage2Mode_ = tiling->gNGKernel2Params.stage2Mode;
    this->reduceNCnt_ = tiling->gNGKernel2Params.reduceNCnt;
    this->stage2BinaryAddQuotient_ = tiling->gNGKernel2Params.stage2BinaryAddQuotient;
    this->stage2BinaryAddK_ = tiling->gNGKernel2Params.stage2BinaryAddK;
    this->cNumMode2PerCore_ = tiling->gNGKernel2Params.cNumMode2PerCore;
    this->tailcNumMode2PerCore_ = tiling->gNGKernel2Params.tailcNumMode2PerCore;
    this->stage2LoopCnt_ = tiling->gNGKernel2Params.stage2LoopCnt;
    this->stage2FactorN_ = tiling->gNGKernel2Params.stage2FactorN;
    
    this->elemTPerBlock_ = BLOCK_BYTES / sizeof(T);
    this->elemUPerBlock_ = BLOCK_BYTES / sizeof(U);
    
    if (this->curBlockIdx_ >= this->tailCore_) {
        this->curCoreTaskNum_ = this->taskNumPerTailCore_;
        this->startTaskId_ = this->taskNumPerTailCore_ * this->curBlockIdx_ + this->tailCore_;
    } else {
        this->curCoreTaskNum_ = this->taskNumPerCore_;
        this->startTaskId_ = this->taskNumPerCore_ * this->curBlockIdx_;
    }
    
    dyGm_.SetGlobalBuffer((__gm__ T*)dy, this->allEleNum_);
    xGm_.SetGlobalBuffer((__gm__ T*)x, this->allEleNum_);
    dxGm_.SetGlobalBuffer((__gm__ T*)dx, this->allEleNum_);
    meanGm_.SetGlobalBuffer((__gm__ U*)mean, this->NXG_);
    rstdGm_.SetGlobalBuffer((__gm__ U*)rstd, this->NXG_);
    gammaGm_.SetGlobalBuffer((__gm__ U*)gamma, this->C_);
    dgammaGm_.SetGlobalBuffer((__gm__ U*)dgamma, this->C_);
    dbetaGm_.SetGlobalBuffer((__gm__ U*)dbeta, this->C_);
    dgammaWorkSpace_.SetGlobalBuffer((__gm__ float*)workspace, this->workSpaceSize_);
    dbetaWorkspace_.SetGlobalBuffer((__gm__ float*)workspace + this->workSpaceSize_, this->workSpaceSize_);
    
    uint32_t sum1Offset = this->workSpaceSize_ * 2;
    uint32_t sum2Offset = this->workSpaceSize_ * 2 + this->NXG_;
    sum1WorkSpace_.SetGlobalBuffer((__gm__ float*)workspace + sum1Offset, this->NXG_);
    sum2WorkSpace_.SetGlobalBuffer((__gm__ float*)workspace + sum2Offset, this->NXG_);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::Process()
{
    Stage1Process();
    
    SyncAll();
    
    if (this->N_ > 2) {
        this->Stage2Process();
    }
    
    if (this->dxIsRequire_) {
        Stage3Process();
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::InitStage1Buffer()
{
    uint32_t capElemAllocSpace =
        CeilAlign(static_cast<uint32_t>(this->eleNumPerC_ * this->mode1UbCapCNum_), this->elemTPerBlock_) * sizeof(T);
    uint32_t kAllocSpace = CeilAlign(this->mode1UbCapCNum_, this->elemUPerBlock_) * sizeof(float);
    
    this->pipe->InitBuffer(this->tempMeanBuf_, this->BLOCK_BYTES);
    this->pipe->InitBuffer(this->tempRstdBuf_, this->BLOCK_BYTES);
    this->pipe->InitBuffer(this->inQueDy_, this->DOUBLE_BUFFER, capElemAllocSpace);
    this->pipe->InitBuffer(this->inQueX_, this->DOUBLE_BUFFER, capElemAllocSpace);
    this->pipe->InitBuffer(this->inQueGamma_, 1, kAllocSpace);
    this->pipe->InitBuffer(this->outQueDbeta_, 1, kAllocSpace);
    this->pipe->InitBuffer(this->outQueDs_, 1, kAllocSpace);
    this->pipe->InitBuffer(this->outQueDgamma_, 1, kAllocSpace);
    
    if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
        uint32_t kAllocSpaceNum = CeilAlign(this->mode1UbCapCNum_, this->elemUPerBlock_);
        this->pipe->InitBuffer(this->tBufGamma_, kAllocSpaceNum * sizeof(U));
        this->pipe->InitBuffer(this->tBufDbeta_, kAllocSpaceNum * sizeof(U));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::InitStage3Buffer()
{
    uint32_t capElemAllocSpace =
        CeilAlign(static_cast<uint32_t>(this->eleNumPerC_ * this->mode1UbCapCNum_), this->elemTPerBlock_) * sizeof(T);
    uint32_t tAllocSpace = CeilAlign(this->mode1UbCapCNum_, this->elemUPerBlock_) * sizeof(float);
    
    this->pipe->InitBuffer(this->tempMeanBuf_, this->BLOCK_BYTES);
    this->pipe->InitBuffer(this->tempRstdBuf_, this->BLOCK_BYTES);
    this->pipe->InitBuffer(this->inQueDy_, this->DOUBLE_BUFFER, capElemAllocSpace);
    this->pipe->InitBuffer(this->inQueX_, this->DOUBLE_BUFFER, capElemAllocSpace);
    this->pipe->InitBuffer(this->inQueGamma_, 1, tAllocSpace);
    this->pipe->InitBuffer(this->outQueDx_, this->DOUBLE_BUFFER, capElemAllocSpace);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::Stage1Process()
{
    if (this->curBlockIdx_ < this->stage1CoreUsed_) {
        InitStage1Buffer();
        for (int32_t taskIdx = 0; taskIdx < this->curCoreTaskNum_; taskIdx++) {
            Stage1Compute(taskIdx + this->startTaskId_);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::Stage3Process()
{
    if (this->curBlockIdx_ < this->stage1CoreUsed_) {
        this->pipe->Reset();
        SyncAll();
        InitStage3Buffer();
        for (int32_t taskIdx = 0; taskIdx < this->curCoreTaskNum_; taskIdx++) {
            Stage3Compute(taskIdx + this->startTaskId_);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::Stage1Compute(int32_t taskIdx)
{
    LocalTensor<float> dbetaTensor = this->outQueDbeta_.template AllocTensor<float>();
    LocalTensor<float> dsTensor = this->outQueDs_.template AllocTensor<float>();
    LocalTensor<float> dgammaTensor = this->outQueDgamma_.template AllocTensor<float>();
    
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    
    this->LoadMeanRstd(taskIdx);
    
    uint32_t baseOffset = taskIdx * this->eleNumPerG_;
    uint32_t ubLoopCnt = (this->C_G_ + this->mode1UbCapCNum_ - 1) / this->mode1UbCapCNum_;
    
    for (uint32_t loopIdx = 0; loopIdx < ubLoopCnt; loopIdx++) {
        int64_t offset = baseOffset + loopIdx * this->eleNumPerC_ * this->mode1UbCapCNum_;
        auto curK = this->mode1UbCapCNum_;
        if ((loopIdx == ubLoopCnt - 1) && (this->C_G_ % this->mode1UbCapCNum_ != 0)) {
            curK = this->C_G_ % this->mode1UbCapCNum_;
        }
        
        LocalTensor<T> xTensor = this->inQueX_.template AllocTensor<T>();
        LocalTensor<T> dyTensor = this->inQueDy_.template AllocTensor<T>();
        this->CopyInDyAndX(dyTensor, xTensor, offset, this->eleNumPerC_ * curK);
        this->inQueX_.EnQue(xTensor);
        this->inQueDy_.EnQue(dyTensor);
        
        xTensor = this->inQueX_.template DeQue<T>();
        dyTensor = this->inQueDy_.template DeQue<T>();
        
        VFComputeDbetaDsDgamma(xTensor, dyTensor, dbetaTensor, dsTensor, dgammaTensor, 
                              this->meanScalar_, this->rstdScalar_, curK);
        
        this->inQueX_.FreeTensor(xTensor);
        this->inQueDy_.FreeTensor(dyTensor);
        
        uint32_t channelIdx = (taskIdx % this->G_) * this->C_G_ + loopIdx * this->mode1UbCapCNum_;
        this->LoadDataToUb(this->inQueGamma_, this->tBufGamma_, this->gammaGm_, channelIdx, curK);
        LocalTensor<float> gammaTensor = this->inQueGamma_.template DeQue<float>();
        
        __ubuf__ float* ubDs = (__ubuf__ float*)dsTensor.GetPhyAddr();
        __ubuf__ float* ubDbeta = (__ubuf__ float*)dbetaTensor.GetPhyAddr();
        __ubuf__ float* ubGamma = (__ubuf__ float*)gammaTensor.GetPhyAddr();
        
        __VEC_SCOPE__
        {
            RegTensor<float> vregSum1;
            RegTensor<float> vregSum2;
            RegTensor<float> vregDs;
            RegTensor<float> vregDbeta;
            RegTensor<float> vregGamma;
            MaskReg preg;
            uint32_t sreg = curK;
            uint32_t sregvl = this->VecLen_;
            uint16_t repeatTimes = CeilDiv(curK, sregvl);
            
            Duplicate(vregSum1, 0.0f, CreateMask<float, MaskPattern::ALL>());
            Duplicate(vregSum2, 0.0f, CreateMask<float, MaskPattern::ALL>());
            
            for (uint16_t i = 0; i < repeatTimes; ++i) {
                preg = UpdateMask<float>(sreg);
                DataCopy(vregDs, ubDs + i * sregvl);
                DataCopy(vregDbeta, ubDbeta + i * sregvl);
                DataCopy(vregGamma, ubGamma + i * sregvl);
                
                RegTensor<float> temp1;
                RegTensor<float> temp2;
                Mul(temp1, vregDs, vregGamma, preg);
                Mul(temp2, vregDbeta, vregGamma, preg);
                Add(vregSum1, vregSum1, temp1, preg);
                Add(vregSum2, vregSum2, temp2, preg);
            }
            
            ReduceSum(vregSum1, vregSum1, CreateMask<float, MaskPattern::ALL>());
            ReduceSum(vregSum2, vregSum2, CreateMask<float, MaskPattern::ALL>());
            
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            LocalTensor<float> outSum1 = this->tempMeanBuf_.Get<float>();
            LocalTensor<float> outSum2 = this->tempRstdBuf_.Get<float>();
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outSum1, vregSum1, pregMerge);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outSum2, vregSum2, pregMerge);
            
            TEventID eventIDVtoS1 = GetTPipePtr()->FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(eventIDVtoS1);
            WaitFlag<HardEvent::V_S>(eventIDVtoS1);
            
            sum1 += outSum1.GetValue(0);
            sum2 += outSum2.GetValue(0);
        }
        
        this->inQueGamma_.FreeTensor(gammaTensor);
        
        StoreStage1Results(taskIdx, dbetaTensor, dsTensor, dgammaTensor, sum1, sum2, loopIdx * this->mode1UbCapCNum_);
    }
    
    this->outQueDbeta_.FreeTensor(dbetaTensor);
    this->outQueDs_.FreeTensor(dsTensor);
    this->outQueDgamma_.FreeTensor(dgammaTensor);
    
    StoreSum1Sum2(taskIdx, sum1, sum2);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::Stage3Compute(int32_t taskIdx)
{
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    LoadSum1Sum2(taskIdx, sum1, sum2);
    
    this->LoadMeanRstd(taskIdx);
    
    float s = 1.0f / static_cast<float>(this->eleNumPerG_);
    float C2 = (sum2 * this->meanScalar_ - sum1) * this->rstdScalar_ * this->rstdScalar_ * this->rstdScalar_ * s;
    float C3 = -C2 * this->meanScalar_ - sum2 * this->rstdScalar_ * s;
    
    uint32_t baseOffset = taskIdx * this->eleNumPerG_;
    uint32_t ubLoopCnt = (this->C_G_ + this->mode1UbCapCNum_ - 1) / this->mode1UbCapCNum_;
    
    for (uint32_t loopIdx = 0; loopIdx < ubLoopCnt; loopIdx++) {
        int64_t offset = baseOffset + loopIdx * this->eleNumPerC_ * this->mode1UbCapCNum_;
        auto curT = this->mode1UbCapCNum_;
        if ((loopIdx == ubLoopCnt - 1) && (this->C_G_ % this->mode1UbCapCNum_ != 0)) {
            curT = this->C_G_ % this->mode1UbCapCNum_;
        }
        
        LocalTensor<T> xTensor = this->inQueX_.template AllocTensor<T>();
        LocalTensor<T> dyTensor = this->inQueDy_.template AllocTensor<T>();
        this->CopyInDyAndX(dyTensor, xTensor, offset, this->eleNumPerC_ * curT);
        this->inQueX_.EnQue(xTensor);
        this->inQueDy_.EnQue(dyTensor);
        
        xTensor = this->inQueX_.template DeQue<T>();
        dyTensor = this->inQueDy_.template DeQue<T>();
        
        uint32_t channelIdx = (taskIdx % this->G_) * this->C_G_ + loopIdx * this->mode1UbCapCNum_;
        this->LoadDataToUb(this->inQueGamma_, this->tBufGamma_, this->gammaGm_, channelIdx, curT);
        LocalTensor<float> gammaTensor = this->inQueGamma_.template DeQue<float>();
        
        LocalTensor<T> dxTensor = this->outQueDx_.template AllocTensor<T>();
        VFComputeDx(dxTensor, xTensor, dyTensor, gammaTensor, C2, C3, curT);
        
        this->inQueX_.FreeTensor(xTensor);
        this->inQueDy_.FreeTensor(dyTensor);
        this->inQueGamma_.FreeTensor(gammaTensor);
        this->outQueDx_.EnQue(dxTensor);
        
        this->StoreDxToGm(this->outQueDx_, offset, this->eleNumPerC_ * curT);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::VFComputeDbetaDsDgamma(
    const LocalTensor<T>& x, const LocalTensor<T>& dy, const LocalTensor<float>& dbeta,
    const LocalTensor<float>& ds, const LocalTensor<float>& dgamma, const float mean, const float rstd,
    const uint32_t curK)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)ds.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    
    uint32_t eleNumPerC = this->eleNumPerC_;
    uint16_t repeatTimes = CeilDiv(eleNumPerC, this->VecLen_);
    
    __VEC_SCOPE__
    {
        UnalignReg uSrcX;
        UnalignReg uSrcDy;
        RegTensor<float> vregDbeta;
        RegTensor<float> vregDs;
        RegTensor<float> vregDgamma;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        
        for (uint16_t idx = 0; idx < static_cast<uint16_t>(curK); idx++) {
            MaskReg preg;
            uint32_t sreg = eleNumPerC;
            uint32_t sregvl = this->VecLen_;
            uint32_t ubOffSet = idx * eleNumPerC;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            
            Duplicate(vregDbeta, 0, pregAll);
            Duplicate(vregDs, 0, pregAll);
            
            DataCopyUnAlignPre(uSrcX, ubX + ubOffSet);
            DataCopyUnAlignPre(uSrcDy, ubDy + ubOffSet);
            
            for (uint16_t i = 0; i < repeatTimes; ++i) {
                preg = UpdateMask<float>(sreg);
                LoadUnAlignOneTensor<T>(ubX + ubOffSet, vregX, uSrcX, preg, sregvl);
                LoadUnAlignOneTensor<T>(ubDy + ubOffSet, vregDy, uSrcDy, preg, sregvl);
                
                RegTensor<float> tempDbeta;
                RegTensor<float> tempDs;
                RegTensor<float> tempDgamma;
                
                Mul(vregX, vregX, vregDy, preg);
                Add(tempDbeta, vregDbeta, vregDy, preg);
                Add(tempDs, vregDs, vregX, preg);
                
                Copy<float, AscendC::MicroAPI::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
                Copy<float, AscendC::MicroAPI::MaskMergeMode::MERGING>(vregDs, tempDs, preg);
            }
            
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            ReduceSum(vregDbeta, vregDbeta, pregAll);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + idx, vregDbeta, pregMerge);
            ReduceSum(vregDs, vregDs, pregAll);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDs + idx, vregDs, pregMerge);
            
            RegTensor<float> vregMean;
            RegTensor<float> vregRstd;
            Duplicate(vregMean, mean, pregMerge);
            Duplicate(vregRstd, rstd, pregMerge);
            
            RegTensor<float> tempDgamma;
            Mul(vregMean, vregDbeta, vregMean, pregMerge);
            Sub(vregDs, vregDs, vregMean, pregMerge);
            Mul(vregDgamma, vregDs, vregRstd, pregMerge);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + idx, vregDgamma, pregMerge);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::VFComputeDx(
    const LocalTensor<T>& dstTensor, const LocalTensor<T>& xTensor, const LocalTensor<T>& dyTensor,
    const LocalTensor<float>& gammaTensor, const float C2, const float C3, const uint32_t curT)
{
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubDst = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaTensor.GetPhyAddr();
    
    uint32_t eleNumPerC = this->eleNumPerC_;
    float rstdScalar = this->rstdScalar_;
    uint32_t sregvl = this->VecLen_;
    uint16_t repeatTimes = CeilDiv(eleNumPerC, sregvl);
    
    __VEC_SCOPE__
    {
        UnalignReg uSrcX;
        UnalignReg uSrcDy;
        UnalignReg uValue;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> vregGamma;
        
        for (uint16_t idx = 0; idx < static_cast<uint16_t>(curT); idx++) {
            MaskReg preg;
            uint32_t ubOffSet = idx * eleNumPerC;
            uint32_t dataLen = repeatTimes * sregvl;
            
            DataCopy<float, LoadDist::DIST_BRC_B32>(vregGamma, ubGamma + idx);
            DataCopyUnAlignPre(uSrcX, ubX + ubOffSet);
            DataCopyUnAlignPre(uSrcDy, ubDy + ubOffSet);
            
            for (uint16_t i = 0; i < repeatTimes; ++i) {
                preg = UpdateMask<float>(dataLen);
                LoadUnAlignOneTensor<T>(ubX + ubOffSet, vregX, uSrcX, preg, sregvl);
                LoadUnAlignOneTensor<T>(ubDy + ubOffSet, vregDy, uSrcDy, preg, sregvl);
                
                Muls(vregX, vregX, C2, preg);
                Mul(vregDy, vregDy, vregGamma, preg);
                Muls(vregDy, vregDy, rstdScalar, preg);
                Add(vregX, vregX, vregDy, preg);
                Adds(vregX, vregX, C3, preg);
                
                StoreUnAlignOneTensor<T>(ubDst + ubOffSet, vregX, uValue, preg, sregvl);
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::StoreStage1Results(
    const int32_t taskIdx, const LocalTensor<float>& dbetaTensor, const LocalTensor<float>& dsTensor,
    const LocalTensor<float>& dgammaTensor, float& sum1, float& sum2, uint32_t blockOffset)
{
    uint32_t cIdx;
    if (this->N_ <= 2) {
        cIdx = (taskIdx % this->G_) * this->C_G_ + blockOffset;
        if constexpr (IsSameType<U, float>::value) {
            this->Fp32DgammaDbeta2GM(cIdx, this->dgammaGm_, dsTensor, this->dbetaGm_, dbetaTensor, 
                                     this->meanScalar_, this->rstdScalar_);
        } else {
            this->NonFp32DgammaDbeta2GM(cIdx, dsTensor, dbetaTensor, this->meanScalar_, this->rstdScalar_);
        }
    } else {
        cIdx = ((taskIdx / this->G_) / this->SPLIT_COUNT * this->G_ + (taskIdx % this->G_)) * this->C_G_ + blockOffset;
        this->Fp32DgammaDbeta2GM(cIdx, this->dgammaWorkSpace_, dsTensor, this->dbetaWorkspace_, dbetaTensor, 
                                 this->meanScalar_, this->rstdScalar_);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::LoadSum1Sum2(int32_t taskIdx, float& sum1, float& sum2)
{
    sum1 = this->sum1WorkSpace_.GetValue(taskIdx);
    sum2 = this->sum2WorkSpace_.GetValue(taskIdx);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradLargeCG<T, U>::StoreSum1Sum2(int32_t taskIdx, float sum1, float sum2)
{
    LocalTensor<float> sum1Tensor = this->tempMeanBuf_.Get<float>();
    LocalTensor<float> sum2Tensor = this->tempRstdBuf_.Get<float>();
    sum1Tensor.SetValue(0, sum1);
    sum2Tensor.SetValue(0, sum2);
    
    DataCopyExtParams copyParams{1, sizeof(float), 0, 0, 0};
    DataCopyPad(this->sum1WorkSpace_[taskIdx], sum1Tensor, copyParams);
    DataCopyPad(this->sum2WorkSpace_[taskIdx], sum2Tensor, copyParams);
}

} // namespace GroupNormGrad
#endif
