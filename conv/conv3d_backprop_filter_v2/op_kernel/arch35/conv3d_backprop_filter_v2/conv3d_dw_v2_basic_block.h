/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FILTER_BASIC_BLOCK_H
#define CONV3D_BACKPROP_FILTER_BASIC_BLOCK_H

#include "utils/std/algorithm.h"
#include "conv3d_backprop_filter_v2.h"

constexpr uint32_t STREAMK_BATCHDOUT = 1;
constexpr uint32_t STREAMK_HWOUT = 2;

namespace AscendC {
template <typename xType, int xFormat, typename dedyType, int dedyFormat, typename yType, int yFormat, bool isSplitKernelHW, bool groupEnlarge>
class Conv3dDwBasicBlockMNStreamK : public Conv3dDw<xType, xFormat, dedyType, dedyFormat, yType, yFormat, isSplitKernelHW, groupEnlarge> {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR dedy,
        GM_ADDR y, GM_ADDR workSpace,
        const conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData* tilingData)
    {
        this->InitTilingData(tilingData);
        this->CalBasicBlockCnt();
        this->xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xType*>(x));
        this->dedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ dedyType*>(dedy));
        this->yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(y));
        this->dw_.Init(&(tilingData->dwTiling));
        this->workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workSpace));
    }

    __aicore__ inline void Process()
    {
        if (block_idx >= this->blockTiling_->usedCoreNum) {
            return;
        }

        uint64_t basicBlockIdx = block_idx;
        this->CalBasicBlock(basicBlockIdx);
        CalcStreamK(basicBlockIdx);
        this->dw_.End();
    }

protected:
    GlobalTensor<float> workspaceGm_;
    uint32_t deterAddCoreNum_ = 0;
    uint64_t offsetCubeWorkSpaceC_ = 0;
    static constexpr uint64_t SYNC_MODE0 = 0;
    static constexpr uint64_t SYNC_MODE2 = 2;
    static constexpr uint16_t SYNC_AIC_ONLY_ALL_DET_FLAG = 4;
    static constexpr uint16_t SYNC_AIC_AIV_DET_FLAG = 8;
    static constexpr uint64_t CUBE_WORKSPACE = AscendC::TOTAL_L0C_SIZE >> 2;

    __aicore__ inline void SetDeterAddCore4StreamK(uint64_t batchDoutIdx, bool isNoDeter)
    {
        uint32_t batchCoreInx = batchDoutIdx / this->blockTiling_->singleCoreBatchDout;
        uint32_t deterAddCoreInx = this->kCoreIndx_ + batchCoreInx;
        uint32_t coreInx = block_idx / deterAddCoreNum_;
        uint32_t addCoreStartInx = coreInx * deterAddCoreNum_;
        this->offsetCubeWorkSpaceC_ = (deterAddCoreInx + coreInx * deterAddCoreNum_) * this->CUBE_WORKSPACE;
        this->dw_.SetDeterministicCoreInfo(deterAddCoreNum_, deterAddCoreInx, addCoreStartInx, isNoDeter);
    }

    __aicore__ inline void CalcIterateCube(uint64_t batchDoutIdx, uint64_t batchdoutCurrentCore, uint32_t groupIdx, uint32_t dkIdx, uint64_t kCnt)
    {
        uint64_t kCoreTail = this->k_ - (kCnt - 1) * this->blockTiling_->singleCoreK;
        uint64_t kCoreUse = this->kCoreIndx_ == (kCnt - 1) ? kCoreTail : this->blockTiling_->singleCoreK;
        uint64_t hoCoreUse = kCoreUse / this->tiling_->wo;

        uint64_t reduceSegmentsH = 0;
        uint64_t reduceSegmentsND = 0;
        this->CalcReduceSegments(batchdoutCurrentCore, hoCoreUse, this->tiling_->wo, reduceSegmentsH, reduceSegmentsND);

        this->singleShapeBatch_ = reduceSegmentsND;
        this->dw_.ctx.singleShapeBatch_ = this->singleShapeBatch_;
        ConvolutionBackpropFunc::Out2L1ScalarParams out2L1Params;
        ConvolutionBackpropFunc::Out2L1ScalarParams out2L1ParamsFollow;
        out2L1ParamsFollow.isLoad2L1A = true;
        out2L1ParamsFollow.isFreeAL1 = true;
        out2L1ParamsFollow.isLoad2L1B = true;
        out2L1ParamsFollow.isFreeBL1 = true;
        if (!this->dw_.UpdateMNIdx(out2L1Params)) {
            return;
        }

        uint64_t hoStartIdx = this->kCoreIndx_ * this->tiling_->singleCoreHo;

        for (uint64_t batchdout = 0; batchdout < batchdoutCurrentCore; batchdout += reduceSegmentsND) {
            uint64_t curbatchDoutIdx = batchDoutIdx + batchdout;
            uint64_t batchIdx = curbatchDoutIdx / this->tiling_->dout;
            uint64_t doutIdx = curbatchDoutIdx - batchIdx * this->tiling_->dout;
            if (batchdout + reduceSegmentsND > batchdoutCurrentCore) {
                this->singleShapeBatch_ = batchdoutCurrentCore - batchdout;
                this->dw_.ctx.singleShapeBatch_ = this->singleShapeBatch_;
            }

            for (uint64_t hoOffset = 0; hoOffset < hoCoreUse; hoOffset += reduceSegmentsH) {
                uint64_t hoIdx = hoStartIdx + hoOffset;

                this->CalcOffset(batchIdx, doutIdx, groupIdx, dkIdx, hoIdx);
                this->ReCalDkCinSingleCoreShape(doutIdx, groupIdx, dkIdx);
                bool isComputeInner = true;
                if (this->singleShapeNInCurrentHo_ == 0 || this->singleShapeMInCurrentHo_ == 0) {
                    isComputeInner = false;
                } else {
                    this->dw_.SetOutBackprop(this->dedyGm_[this->offsetA_]);
                    this->dw_.SetStartIdx(curbatchDoutIdx, hoIdx, dkIdx);
                    this->dw_.SetFmap(this->xGm_[this->offsetB_]);
                    this->dw_.SetSingleShapeK(AscendC::Std::min(hoCoreUse - hoOffset, reduceSegmentsH) * this->tiling_->wo);
                }
                if (isComputeInner) {
                    this->dw_.Compute(out2L1Params);
                    this->dw_.GetTensorC(this->workspaceGm_[this->offsetCubeWorkSpaceC_], 1, true);
                }
                out2L1Params = out2L1ParamsFollow;
            }
        }
    }

    __aicore__ inline void CalcSingleShape(uint64_t kCnt, bool isCompute)
    {
        uint32_t ciCoreUse = (this->nCoreIndx_ == (this->nCnt_ - 1)) ? this->ciCoreTail_ : this->tiling_->singleCoreCin;
        uint64_t mCoreUse = (this->mCoreIndx_ == (this->mCnt_ - 1)) ? this->mCoreTail_ : this->blockTiling_->singleCoreM;
        uint64_t nCoreUse = (this->nCoreIndx_ == (this->nCnt_ - 1)) ? this->nCoreTail_ : this->blockTiling_->singleCoreN;
        if (isCompute) {
            nCoreUse = nCoreUse > this->singleShapeNInCurrentHo_ ? this->singleShapeNInCurrentHo_ : nCoreUse;
            mCoreUse = mCoreUse > this->singleShapeMInCurrentHo_ ? this->singleShapeMInCurrentHo_ : mCoreUse;
        }
        if (this->tiling_->group > 1) {
            ciCoreUse = nCoreUse / (this->tiling_->hk * this->tiling_->wk);
        }
        uint64_t kCoreTail = this->k_ - (kCnt - 1) * this->blockTiling_->singleCoreK;
        kCoreTail = kCoreTail > this->tiling_->wo ? kCoreTail : this->tiling_->wo;
        uint64_t kCoreUse = ((this->kCoreIndx_ == (kCnt - 1)) && isCompute) ? kCoreTail : this->blockTiling_->singleCoreK;
        this->dw_.SetSingleShape(mCoreUse, nCoreUse, kCoreUse, ciCoreUse, this->singleShapeBatch_);
    }

    __aicore__ inline void CalcIterate(
        uint64_t batchDoutIdx, uint64_t batchdoutCurrentCore, uint32_t groupIdx,
        uint32_t dkIdx, bool isCompute, bool isNoDeter, uint64_t kCnt)
    {
        SetDeterAddCore4StreamK(batchDoutIdx, isNoDeter);
        this->dw_.ctx.l0cPingPongFlag_ = 1;
        uint64_t nCoreTailAlign = Ceil(this->ciCoreTail_, this->dw_.ctx.tiling_->n0) * this->dw_.ctx.tiling_->n0 * this->tiling_->hk * this->tiling_->wk;
        uint64_t maxMIter = Ceil(
            this->mCnt_ > 1 ? this->blockTiling_->singleCoreM : this->mCoreTail_, this->dw_.ctx.tiling_->baseM);
        uint64_t maxNIter = Ceil(this->nCnt_ > 1 ? this->blockTiling_->singleCoreN : nCoreTailAlign, this->dw_.ctx.tiling_->baseN);

        uint8_t barrierTriggerCnt = 0;
        constexpr uint8_t barrierThreshold = 14;
        for (uint64_t i = 0; i < maxMIter; i++) {
            for (uint64_t j = 0; j < maxNIter; j++) {
                bool isCurIter = (i < this->dw_.ctx.mIter_) && (j < this->dw_.ctx.nIter_);
                if ASCEND_IS_AIC {
                    this->CubeWaitVector();
                    if (isCompute && isCurIter) {
                        CalcIterateCube(batchDoutIdx, batchdoutCurrentCore, groupIdx, dkIdx, kCnt);
                    } else if (this->dw_.ctx.tiling_->cl0Pbuffer > 1) {
                        this->dw_.ctx.l0cPingPongFlag_ = !this->dw_.ctx.l0cPingPongFlag_;
                    }
                    if (!isCompute && ((++barrierTriggerCnt) % barrierThreshold == 0)) {
                        PipeBarrier<PIPE_ALL>();
                        barrierTriggerCnt = 0;
                    }

                    this->CubeNotifyVector();
                }
                if ASCEND_IS_AIV {
                    this->ClearWorkspace(this->workspaceGm_[this->offsetCubeWorkSpaceC_]);
                    this->VecNotifyCube();
                    this->dw_.Iterate();
                    this->VecWaitCube();
                    if (isCurIter) {
                        this->dw_.DeterministicReduceKInUb(this->yGm_[this->offsetC_], this->workspaceGm_);
                    }
                    if (this->dw_.ctx.tiling_->cl0Pbuffer > 1) {
                        this->dw_.ctx.l0cPingPongFlag_ = !this->dw_.ctx.l0cPingPongFlag_;
                    }
                }
            }
        }
    }

    __aicore__ inline void CalcStreamK(uint64_t basicBlockIdx)
    {
        if (this->tailCnt_ == 0) { return; }
        uint64_t batchDoutCnt = Ceil(static_cast<uint64_t>(this->tiling_->batch) * this->tiling_->dout, this->blockTiling_->singleCoreBatchDout);
        uint64_t batchDoutIdx = 0;
        uint64_t batchIdx = 0;
        uint64_t doutIdx = 0;
        uint64_t kCnt = Ceil(this->k_, this->blockTiling_->singleCoreK);
        this->kCoreIndx_ = 0;
        deterAddCoreNum_ = kCnt * batchDoutCnt;
        if (this->blockTiling_->streamkType == STREAMK_HWOUT) {
            this->kCoreIndx_ = block_idx % deterAddCoreNum_;
        } else if (this->blockTiling_->streamkType == STREAMK_BATCHDOUT) {
            batchDoutIdx = (block_idx % deterAddCoreNum_) * this->blockTiling_->singleCoreBatchDout;
            batchIdx = batchDoutIdx / this->tiling_->dout;
            doutIdx = batchDoutIdx - batchIdx * this->tiling_->dout;
        }
        uint64_t tailBlockIdx = basicBlockIdx / this->blockTiling_->usedCoreNum * this->blockTiling_->usedCoreNum + basicBlockIdx % this->blockTiling_->usedCoreNum / deterAddCoreNum_;
        uint32_t groupIdx = tailBlockIdx % this->tiling_->realGroup;
        uint32_t dkIdx = (tailBlockIdx / this->tiling_->realGroup) % this->tiling_->dk;
        this->nCoreIndx_ = (tailBlockIdx / this->tiling_->realGroup / this->tiling_->dk) % this->nCnt_;
        this->mCoreIndx_ = (tailBlockIdx) / this->batchDoutNcnt_;
        this->cinCoreIndx_ = this->nCoreIndx_;
        uint64_t batchDoutTail = static_cast<uint64_t>(this->tiling_->batch) * this->tiling_->dout - (batchDoutCnt - 1) * this->blockTiling_->singleCoreBatchDout;
        uint64_t batchdoutCurrentCore = ((batchDoutIdx / this->blockTiling_->singleCoreBatchDout) == (batchDoutCnt - 1)) ? batchDoutTail : this->blockTiling_->singleCoreBatchDout;

        this->singleShapeBatch_ = batchdoutCurrentCore;

        this->CalcOffset(batchIdx, doutIdx, groupIdx, dkIdx);
        this->ReCalDkCinSingleCoreShape(doutIdx, groupIdx, dkIdx);
        bool isCompute = true;
        bool isNoDeter = block_idx >= kCnt * batchDoutCnt * this->tailCnt_;
        if (this->singleShapeNInCurrentHo_ == 0 || this->singleShapeMInCurrentHo_ == 0 || isNoDeter) {
            isCompute = false;
        } else {
            this->dw_.SetOutBackprop(this->dedyGm_[this->offsetA_]);
            this->dw_.SetStartIdx(batchDoutIdx, this->kCoreIndx_ * this->tiling_->singleCoreHo, dkIdx);
            this->dw_.SetFmap(this->xGm_[this->offsetB_]);
        }
        CalcSingleShape(kCnt, isCompute);
        CalcIterate(batchDoutIdx, batchdoutCurrentCore, groupIdx, dkIdx, isCompute, isNoDeter, kCnt);
    }

    __aicore__ inline void ClearWorkspace(const GlobalTensor<float>& workspace)
    {
        event_t eventIdMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);

        int32_t clearSize = this->dw_.ctx.tiling_->baseM * this->dw_.ctx.tiling_->baseN;
        LocalTensor<float> tempBuf = this->dw_.ctx.vecBuf_.template Get<float>();
        Duplicate(tempBuf, 0.0f, clearSize);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = Ceil(clearSize * sizeof(float), ONE_BLOCK_SIZE);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopy(workspace[0], tempBuf, copyParams);
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    }

    __aicore__ inline void CubeNotifyVector()
    {
#ifndef __CCE_KT_TEST__
        CrossCoreSetFlag<SYNC_MODE0, PIPE_FIX>(SYNC_AIC_ONLY_ALL_DET_FLAG);
        CrossCoreWaitFlag(SYNC_AIC_ONLY_ALL_DET_FLAG);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIC_AIV_DET_FLAG);
#endif
    }

    __aicore__ inline void VecWaitCube()
    {
#ifndef __CCE_KT_TEST__
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_AIC_AIV_DET_FLAG);
#endif
    }

    __aicore__ inline void CubeWaitVector()
    {
#ifndef __CCE_KT_TEST__
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_M>(ConvolutionBackpropFunc::SYNC_AIV_AIC_DET_FLAG);
#endif
    }

    static __aicore__ inline void VecNotifyCube()
    {
#ifndef __CCE_KT_TEST__
        static constexpr uint16_t SYNC_AIV_ONLY_ALL_DET_FLAG = 2;
        CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL_DET_FLAG);
        CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL_DET_FLAG);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(ConvolutionBackpropFunc::SYNC_AIV_AIC_DET_FLAG);
#endif
    }
};

template <typename xType, int xFormat, typename dedyType, int dedyFormat, typename yType, int yFormat, bool isSplitKernelHW, bool groupEnlarge>
class Conv3dDwBasicBlockStreamK : public Conv3dDwBasicBlockMNStreamK<xType, xFormat, dedyType, dedyFormat, yType, yFormat, isSplitKernelHW, groupEnlarge> {
public:
    __aicore__ inline void Process()
    {
        if (block_idx >= this->blockTiling_->usedCoreNum) {
            this->dw_.End();
            return;
        }
        this->CalcStreamK(block_idx);
        this->dw_.End();
    }
};
}

#endif