/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_ext2_infer.h
 * \brief
 */

#ifndef BATCH_NORM_GRAD_EXT2_INFER_H
#define BATCH_NORM_GRAD_EXT2_INFER_H

#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "batch_norm_grad_ext2_common.h"
#include "batch_norm_grad_ext2_comp_sum.h"

namespace BatchNormGradExt2 {
using namespace AscendC;

using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;

static constexpr int64_t UB_ADD_BUF = 3 * 1024; // ub间二分累加固定buf

template <typename DY_TYPE, typename WEIGHT_TYPE, int BUFFER_NUM = 1, bool EN_DGAMMA = true, bool EN_DBETA = true>
class BatchNormGradExt2InferDgammaDbetaSplitR0 {
public:
    __aicore__ inline BatchNormGradExt2InferDgammaDbetaSplitR0(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR mean, GM_ADDR var, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace,
                                const BatchNormGradExt2InferTilingData* tilingData)
    {
        epsilon = tilingData->baseTilingData.epsilon;
        r1Dim_ = tilingData->baseTilingData.r1Dim;
        aDim_ = tilingData->baseTilingData.aDim;
        r0Dim_ = tilingData->baseTilingData.r0Dim;
        blockNum_ = tilingData->blockNum;
        /* ub内二分累加相关参数 */
        /* A轴开多核的相关参数 */
        aDimPerCore_ = GetBlockIdx() < tilingData->tailBlockNum ? tilingData->tailBlockDim : tilingData->formerBlockDim;
        gmOffset_ = GetBlockIdx() < tilingData->tailBlockNum ?
                        (GetBlockIdx() * tilingData->tailBlockDim) :
                        (tilingData->tailBlockNum * tilingData->tailBlockDim +
                         (GetBlockIdx() - tilingData->tailBlockNum) * tilingData->formerBlockDim);
        /* ub切r0相关参数，涉及ub间二分累加 */
        ubRDimFactor_ = tilingData->ubRDimFactor;
        ubRDimLoopNum_ = tilingData->ubRDimLoopNum;
        ubRDimTailFactor_ = tilingData->ubRDimTailFactor;
        ubRDimTailFactorAlign_ = tilingData->ubRDimTailFactorAlign;
        ubRDimTailLoopNum_ = tilingData->ubRDimTailLoopNum;
        ubRDimTailTail_ = tilingData->ubRDimTailTail;
        ubRDimTailTailLoopNum_ = tilingData->ubRDimTailTailLoopNum;
        isTailLoop2_ = ubRDimTailTail_ > 0 && ubRDimTailTailLoopNum_ == BatchNormGradExt2::TWO;
        tailLoop_ = ubRDimTailTailLoopNum_ == BatchNormGradExt2::TWO ? ubRDimTailLoopNum_ / BatchNormGradExt2::TWO :
                                                                       ubRDimTailLoopNum_;
        tailLoop_ = ubRDimTailTail_ > 0 ? (tailLoop_ + 1) : tailLoop_;
        sumLoop_ = ubRDimLoopNum_ + tailLoop_;
        tailFactorAlign_ = RoundUpOneBlock(ubRDimTailFactor_ * sizeof(DY_TYPE)) / sizeof(DY_TYPE);

        dyGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dy) + gmOffset_ * r0Dim_);
        xGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(x) + gmOffset_ * r0Dim_);
        meanGm_.SetGlobalBuffer((__gm__ float*)(mean) + gmOffset_);
        varGm_.SetGlobalBuffer((__gm__ float*)(var) + gmOffset_);
        gammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(gamma) + gmOffset_);
        dxGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dx) + gmOffset_ * r0Dim_);
        dgammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dgamma) + gmOffset_);
        dbetaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dbeta) + gmOffset_);

        int64_t dyBufSize = tailFactorAlign_ * BatchNormGradExt2::TWO * sizeof(DY_TYPE);
        int64_t xBufSize = ubRDimTailFactorAlign_ * BatchNormGradExt2::TWO * sizeof(float);
        xBufElemNum_ = xBufSize / sizeof(DY_TYPE);

        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, dyBufSize);
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, xBufSize);
        pipe_->InitBuffer(meanInQue_, BUFFER_NUM, BatchNormGradExt2::ONE_BLK_SIZE);
        pipe_->InitBuffer(varInQue_, BUFFER_NUM, BatchNormGradExt2::ONE_BLK_SIZE);
        pipe_->InitBuffer(dbetaOutQue_, 1, UB_ADD_BUF);
        pipe_->InitBuffer(dgammaOutQue_, 1, UB_ADD_BUF);
        pipe_->InitBuffer(compAccBuf_, BatchNormGradExt2::FOUR * VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= blockNum_) {
            return;
        }
        for (int64_t i = 0; i < aDimPerCore_; i++) {
            int64_t meanOffset = i;
            ProcessPre(meanOffset);
            CalcDbetaAndDgammaPerA(meanOffset);
            CopyOutDbetaAndDgamma(meanOffset);
        }
    }

    __aicore__ inline void ProcessPre(int64_t meanOffset)
    {
        if constexpr (EN_DBETA) {
            dbeta_ = dbetaOutQue_.template AllocTensor<float>();
        }
        if constexpr (EN_DGAMMA) {
            CopyInMeanAndRstd(meanOffset);
            dgamma_ = dgammaOutQue_.template AllocTensor<float>();
            var_ = varInQue_.template DeQue<float>();
            mean_ = meanInQue_.template DeQue<float>();
        }
    }

    __aicore__ inline void ProcessTail(int64_t offset1, int64_t offset2, uint32_t tailLen)
    {
        CopyInDyTwo(offset1, offset2, tailLen);
        LocalTensor<DY_TYPE> dyLocal = dyInQue_.template DeQue<DY_TYPE>();
        // S0 = sum(dy) 也是 dgamma 的输入（dgamma = rstd * (S1 - mean * S0)），
        // (EN_DGAMMA, !EN_DBETA) 实例化同样需要累加；可达配置 (true,true) 成本不变。
        if constexpr (EN_DBETA || EN_DGAMMA) {
            AccumDbeta(dyLocal, ubRDimTailFactor_, tailLen);
        }
        if constexpr (EN_DGAMMA) {
            CopyInXTwo(offset1, offset2, tailLen);
            LocalTensor<DY_TYPE> xLocal = xInQue_.template DeQue<DY_TYPE>();
            AccumDgamma(dyLocal, xLocal, ubRDimTailFactor_, tailLen);
            xInQue_.FreeTensor(xLocal);
        }
        dyInQue_.FreeTensor(dyLocal);
    }

    __aicore__ inline void ProcessHalfMain(int64_t offset1)
    {
        CopyInDyOne(offset1, ubRDimTailFactor_);
        LocalTensor<DY_TYPE> dyLocal = dyInQue_.template DeQue<DY_TYPE>();
        // S0 = sum(dy) 也是 dgamma 的输入（dgamma = rstd * (S1 - mean * S0)），
        // (EN_DGAMMA, !EN_DBETA) 实例化同样需要累加；可达配置 (true,true) 成本不变。
        if constexpr (EN_DBETA || EN_DGAMMA) {
            AccumDbeta(dyLocal, ubRDimTailFactor_, 0);
        }
        if constexpr (EN_DGAMMA) {
            CopyInXOne(offset1, ubRDimTailFactor_);
            LocalTensor<DY_TYPE> xLocal = xInQue_.template DeQue<DY_TYPE>();
            AccumDgamma(dyLocal, xLocal, ubRDimTailFactor_, 0);
            xInQue_.FreeTensor(xLocal);
        }
        dyInQue_.FreeTensor(dyLocal);
    }

    __aicore__ inline void ProcessMain(int64_t offset1)
    {
        CopyInDyOne(offset1, ubRDimFactor_);
        LocalTensor<DY_TYPE> dyLocal = dyInQue_.template DeQue<DY_TYPE>();
        // S0 = sum(dy) 也是 dgamma 的输入（dgamma = rstd * (S1 - mean * S0)），
        // (EN_DGAMMA, !EN_DBETA) 实例化同样需要累加；可达配置 (true,true) 成本不变。
        if constexpr (EN_DBETA || EN_DGAMMA) {
            AccumDbeta(dyLocal, ubRDimFactor_, 0);
        }
        if constexpr (EN_DGAMMA) {
            CopyInXOne(offset1, ubRDimFactor_);
            LocalTensor<DY_TYPE> xLocal = xInQue_.template DeQue<DY_TYPE>();
            AccumDgamma(dyLocal, xLocal, ubRDimFactor_, 0);
            xInQue_.FreeTensor(xLocal);
        }
        dyInQue_.FreeTensor(dyLocal);
    }

    __aicore__ inline void ProcessTailTail(int64_t offset1, int64_t offset2)
    {
        if (ubRDimTailTail_ > 0 && ubRDimTailTailLoopNum_ == 1) {
            ProcessTail(offset1, offset2, ubRDimTailTail_);
        }
        if (isTailLoop2_ && (ubRDimTailTail_ <= ubRDimTailFactor_)) {
            ProcessTail(offset1, offset2, ubRDimTailTail_);
            offset1 += ubRDimTailFactor_;
            ProcessHalfMain(offset1);
        }
        if (isTailLoop2_ && (ubRDimTailTail_ > ubRDimTailFactor_)) {
            ProcessTail(offset1, offset2, ubRDimTailFactor_);
            offset1 += ubRDimTailFactor_;
            offset2 += ubRDimTailFactor_;
            uint32_t tailLen = ubRDimTailTail_ - ubRDimTailFactor_;
            ProcessTail(offset1, offset2, tailLen);
        }
    }

    __aicore__ inline void CalcDbetaAndDgammaPerA(int64_t meanOffset)
    {
        InitCompAcc();
        int64_t offset = meanOffset * r0Dim_; // A R0 里面的偏移
        int64_t tailOffset = ubRDimLoopNum_ * ubRDimFactor_;
        int64_t r1Offset = 0;
        int64_t offset1 = 0;
        int64_t offset2 = 0;
        for (int64_t k = 0; k < r1Dim_; k++) { // 遍历 r1
            r1Offset = k * r0Dim_ * aDim_;
            for (int64_t j = 0; j < ubRDimTailLoopNum_; j++) {
                offset1 = offset + r1Offset + ubRDimTailFactor_ * j;
                offset2 = offset1 + tailOffset;
                ProcessTail(offset1, offset2, ubRDimTailFactor_);
            }

            int64_t tailtailOffset = tailOffset + ubRDimTailLoopNum_ * ubRDimTailFactor_;
            offset1 = offset + r1Offset + ubRDimTailFactor_ * ubRDimTailLoopNum_;
            offset2 = offset + r1Offset + tailtailOffset;
            ProcessTailTail(offset1, offset2);

            for (int64_t j = tailLoop_; j < ubRDimLoopNum_; j++) {
                offset1 = offset + r1Offset + ubRDimFactor_ * j;
                ProcessMain(offset1);
            }
        }
        FinalizeChannel();
    }

    __aicore__ inline __local_mem__ float* CompAccAddr()
    {
        return (__local_mem__ float*)compAccBuf_.Get<float>().GetPhyAddr();
    }

    __aicore__ inline void InitCompAcc()
    {
        __local_mem__ float* acc = CompAccAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> zero;
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(zero, 0.0f, all);
            MicroAPI::DataCopy(acc, zero, all);
            MicroAPI::DataCopy(acc + VL_FP32, zero, all);
            MicroAPI::DataCopy(acc + DIGIT_TWO * VL_FP32, zero, all);
            MicroAPI::DataCopy(acc + DIGIT_THREE * VL_FP32, zero, all);
        }
    }

    // lane-parallel dd accumulation of one dy segment prefix plus its optional tail segment
    __aicore__ inline void AccumDbeta(const LocalTensor<DY_TYPE>& dyLocal, int64_t len0, int64_t len1)
    {
        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal.GetPhyAddr();
        __local_mem__ float* acc = CompAccAddr();
        __VEC_SCOPE__
        {
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            RegTensor<float> laneHi, laneLo;
            MicroAPI::DataCopy(laneHi, acc);
            MicroAPI::DataCopy(laneLo, acc + VL_FP32);
            AccumulateLanes<DY_TYPE>(dyAddr, 0, len0, laneHi, laneLo);
            if (len1 > 0) {
                AccumulateLanes<DY_TYPE>(dyAddr, tailFactorAlign_, len1, laneHi, laneLo);
            }
            MicroAPI::DataCopy(acc, laneHi, all);
            MicroAPI::DataCopy(acc + VL_FP32, laneLo, all);
        }
    }

    __aicore__ inline void AccumDgamma(const LocalTensor<DY_TYPE>& dyLocal, const LocalTensor<DY_TYPE>& xLocal,
                                       int64_t len0, int64_t len1)
    {
        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal.GetPhyAddr();
        __local_mem__ DY_TYPE* xAddr = (__local_mem__ DY_TYPE*)xLocal.GetPhyAddr();
        __local_mem__ float* acc = CompAccAddr() + DIGIT_TWO * VL_FP32;
        __VEC_SCOPE__
        {
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            RegTensor<float> laneHi, laneLo;
            MicroAPI::DataCopy(laneHi, acc);
            MicroAPI::DataCopy(laneLo, acc + VL_FP32);
            AccumulateProdBand<DY_TYPE>(dyAddr, xAddr, 0, len0, laneHi, laneLo);
            if (len1 > 0) {
                AccumulateProdBand<DY_TYPE>(dyAddr, xAddr, tailFactorAlign_, len1, laneHi, laneLo);
            }
            MicroAPI::DataCopy(acc, laneHi, all);
            MicroAPI::DataCopy(acc + VL_FP32, laneLo, all);
        }
    }

    template <typename T>
    __aicore__ inline void AccumulateLanes(const __local_mem__ T* addr, int64_t baseOffset, int64_t len,
                                           RegTensor<float>& laneHi, RegTensor<float>& laneLo)
    {
        RegTensor<float> v;
        uint32_t count = static_cast<uint32_t>(len);
        for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(len); chunk += static_cast<uint16_t>(VL_FP32)) {
            MaskReg mask = MicroAPI::UpdateMask<float>(count);
            LoadOneTensor<T>(addr, v, mask, baseOffset + chunk);
            Comp::CompAdd<T>(laneHi, laneLo, v, mask);
        }
    }

    template <typename T>
    __aicore__ inline void AccumulateProdBand(const __local_mem__ T* dyAddr, const __local_mem__ T* xAddr,
                                              int64_t baseOffset, int64_t len, RegTensor<float>& laneHi,
                                              RegTensor<float>& laneLo)
    {
        RegTensor<float> dy, x, ph, pl;
        uint32_t count = static_cast<uint32_t>(len);
        for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(len); chunk += static_cast<uint16_t>(VL_FP32)) {
            MaskReg mask = MicroAPI::UpdateMask<float>(count);
            LoadOneTensor<T>(dyAddr, dy, mask, baseOffset + chunk);
            LoadOneTensor<T>(xAddr, x, mask, baseOffset + chunk);
            if constexpr (IsSameType<T, float>::value) {
                Comp::CompAddProduct<T>(laneHi, laneLo, x, dy, mask);
            } else {
                MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(ph, x, dy, mask);
                Comp::CompAdd<T>(laneHi, laneLo, ph, mask);
            }
        }
    }

    __aicore__ inline void FinalizeChannel()
    {
        __local_mem__ float* acc = CompAccAddr();
        __local_mem__ float* meanAddr = (__local_mem__ float*)mean_.GetPhyAddr();
        __local_mem__ float* varAddr = (__local_mem__ float*)var_.GetPhyAddr();
        __local_mem__ float* dgammaAddr = (__local_mem__ float*)dgamma_.GetPhyAddr();
        __local_mem__ float* dbetaAddr = (__local_mem__ float*)dbeta_.GetPhyAddr();
        __VEC_SCOPE__
        {
            MaskReg one = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            RegTensor<float> s0Hi, s0Lo, s1Hi, s1Lo, meanReg, varReg, rstdReg, dgFinal, dbFinal;
            MicroAPI::DataCopy(s0Hi, acc);
            MicroAPI::DataCopy(s0Lo, acc + VL_FP32);
            MicroAPI::DataCopy(s1Hi, acc + DIGIT_TWO * VL_FP32);
            MicroAPI::DataCopy(s1Lo, acc + DIGIT_THREE * VL_FP32);
            // R 方向一次遍历的元素总数 = r1Dim * r0Dim；只有前 min(R, VL) 条 lane 收过数据，
            // 其余恒 +0（见 comp_sum.h CompReduceBeginWidth），归约树可直接从对应层起跳。
            const uint32_t laneCount = Comp::CompLaneBound(static_cast<int64_t>(r1Dim_) * r0Dim_);
            Comp::CompReduceLanes(s0Hi, s0Lo, all, laneCount);
            Comp::CompReduceLanes(s1Hi, s1Lo, all, laneCount);
            if constexpr (EN_DGAMMA) {
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(varReg, varAddr);
                Comp::RstdExactF32(varReg, rstdReg, all, epsilon);
                Comp::CompFinalizeDgammaDbeta(s1Hi, s1Lo, s0Hi, s0Lo, meanReg, rstdReg, one, dgFinal, dbFinal);
                StoreOneTensor<float>(dgammaAddr, dgFinal, one, 0);
                if constexpr (EN_DBETA) {
                    StoreOneTensor<float>(dbetaAddr, dbFinal, one, 0);
                }
            } else {
                Comp::CompRound(dbFinal, s0Hi, s0Lo, one);
                if constexpr (EN_DBETA) {
                    StoreOneTensor<float>(dbetaAddr, dbFinal, one, 0);
                }
            }
        }
    }

    __aicore__ inline void CopyInMeanAndRstd(int64_t offset)
    {
        mean_ = meanInQue_.template AllocTensor<float>();
        var_ = varInQue_.template AllocTensor<float>();
        DataCopyPadExtParams<float> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(mean_, meanGm_[offset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(var_, varGm_[offset], copyInParams, dataCopyPadExtParams);
        meanInQue_.EnQue(mean_);
        varInQue_.EnQue(var_);
    }

    template <typename U>
    __aicore__ inline void CopyIn(LocalTensor<U>& localTensor, GlobalTensor<U>& globalTensor, uint32_t ubOffset,
                                  int64_t gmOffset, uint32_t copyLen)
    {
        DataCopyPadExtParams<U> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = copyLen * sizeof(U);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad<U, PaddingMode::Compact>(localTensor[ubOffset], globalTensor[gmOffset], copyInParams,
                                             dataCopyPadExtParams);
    }

    __aicore__ inline void CopyInDyTwo(int64_t offset1, int64_t offset2, uint32_t tailLen)
    {
        LocalTensor<DY_TYPE> dyLocal = dyInQue_.template AllocTensor<DY_TYPE>();
        CopyIn(dyLocal, dyGm_, 0, offset1, ubRDimTailFactor_);
        CopyIn(dyLocal, dyGm_, tailFactorAlign_, offset2, tailLen);
        dyInQue_.EnQue(dyLocal);
    }

    __aicore__ inline void CopyInDyOne(int64_t offset1, uint32_t copyLen)
    {
        LocalTensor<DY_TYPE> dyLocal = dyInQue_.template AllocTensor<DY_TYPE>();
        CopyIn(dyLocal, dyGm_, 0, offset1, copyLen);
        dyInQue_.EnQue(dyLocal);
    }

    __aicore__ inline void CopyInXTwo(int64_t offset1, int64_t offset2, uint32_t tailLen)
    {
        LocalTensor<DY_TYPE> xLocal = xInQue_.template AllocTensor<DY_TYPE>();
        // The two segments must use the same element offsets as the dy buffer (0 and
        // tailFactorAlign_): AccumulateProdBand receives ONE baseOffset and applies it to both the
        // dy and the x address.  Offsetting x by xBufElemNum_/TWO happens to equal tailFactorAlign_
        // only when sizeof(DY_TYPE) == sizeof(float); for fp16 it points at xBufElemNum_*sizeof,
        // i.e. at UB that the copy never wrote (that is what turned L0_024 dscale into -inf).
        CopyIn(xLocal, xGm_, 0, offset1, ubRDimTailFactor_);
        CopyIn(xLocal, xGm_, tailFactorAlign_, offset2, tailLen);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInXOne(int64_t offset1, uint32_t copyLen)
    {
        LocalTensor<DY_TYPE> xLocal = xInQue_.template AllocTensor<DY_TYPE>();
        // Same layout as CopyInXTwo / dy: segment 1 lives at element 0 (see the note above).
        CopyIn(xLocal, xGm_, 0, offset1, copyLen);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CastDbetaAndDgamma()
    {
        __local_mem__ float* dgammaAddr = (__local_mem__ float*)dgamma_.GetPhyAddr();
        __local_mem__ float* dbetaAddr = (__local_mem__ float*)dbeta_.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregMerge = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            if constexpr (EN_DGAMMA) {
                MicroAPI::RegTensor<float> dgammaValue;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(dgammaValue,
                                                                            (__local_mem__ float*)(dgammaAddr));
                StoreOneElement<WEIGHT_TYPE>(dgammaAddr, dgammaValue, pregMerge, 0);
            }
            if constexpr (EN_DBETA) {
                MicroAPI::RegTensor<float> dbetaValue;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(dbetaValue,
                                                                            (__local_mem__ float*)(dbetaAddr));
                StoreOneElement<WEIGHT_TYPE>(dbetaAddr, dbetaValue, pregMerge, 0);
            }
        }
    }

    __aicore__ inline void CopyOutDbetaAndDgamma(int64_t offset)
    {
        if constexpr (EN_DGAMMA) {
            meanInQue_.FreeTensor(mean_);
            varInQue_.FreeTensor(var_);
        }

        if constexpr (IsSameType<WEIGHT_TYPE, half>::value) {
            CastDbetaAndDgamma();
        }

        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = sizeof(WEIGHT_TYPE);
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;

        if constexpr (EN_DBETA) {
            dbetaOutQue_.EnQue(dbeta_);
            LocalTensor<WEIGHT_TYPE> dbetaOut = dbetaOutQue_.template DeQue<WEIGHT_TYPE>();
            DataCopyPad<WEIGHT_TYPE, PaddingMode::Compact>(dbetaGm_[offset], dbetaOut, copyOutParams);
            dbetaOutQue_.FreeTensor(dbetaOut);
        }
        if constexpr (EN_DGAMMA) {
            dgammaOutQue_.EnQue(dgamma_);
            LocalTensor<WEIGHT_TYPE> dgammaOut = dgammaOutQue_.template DeQue<WEIGHT_TYPE>();
            DataCopyPad<WEIGHT_TYPE, PaddingMode::Compact>(dgammaGm_[offset], dgammaOut, copyOutParams);
            dgammaOutQue_.FreeTensor(dgammaOut);
        }
    }

private:
    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> dyInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> xInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> meanInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> varInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dbetaOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dgammaOutQue_;
    TBuf<TPosition::VECCALC> compAccBuf_;

    GlobalTensor<DY_TYPE> dyGm_, xGm_, dxGm_;
    GlobalTensor<WEIGHT_TYPE> gammaGm_, dgammaGm_, dbetaGm_;
    GlobalTensor<float> meanGm_, varGm_;

    LocalTensor<float> mean_;
    LocalTensor<float> var_;
    LocalTensor<float> dgamma_;
    LocalTensor<float> dbeta_;

    int64_t r1Dim_{0};
    int64_t aDim_{0};
    int64_t r0Dim_{0};
    int64_t blockNum_{0};
    int64_t aDimPerCore_{0};
    int64_t gmOffset_{0};
    int64_t ubRDimLoopNum_{0};
    int64_t ubRDimTailTailLoopNum_{0};
    int64_t ubRDimTailLoopNum_{0};
    int64_t tailLoop_{0};
    int64_t sumLoop_{0};
    bool isTailLoop2_{true};
    float epsilon;

    uint32_t ubRDimFactor_{0};
    uint32_t ubRDimTailFactor_{0};
    uint32_t ubRDimTailFactorAlign_{0};
    uint32_t ubRDimTailTail_{0};
    uint32_t xBufElemNum_{0};
    uint32_t tailFactorAlign_{0};
};

template <typename DY_TYPE, typename WEIGHT_TYPE, int BUFFER_NUM = 1, bool EN_DGAMMA = true, bool EN_DBETA = true>
class BatchNormGradExt2InferDgammaDbetaSplitR1 {
public:
    __aicore__ inline BatchNormGradExt2InferDgammaDbetaSplitR1(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(__gm__ uint8_t* dy, __gm__ uint8_t* x, __gm__ uint8_t* mean, __gm__ uint8_t* var,
                                __gm__ uint8_t* gamma, __gm__ uint8_t* dx, __gm__ uint8_t* dgamma,
                                __gm__ uint8_t* dbeta, __gm__ uint8_t* workspace,
                                const BatchNormGradExt2InferTilingData* tilingData)
    {
        r1Dim_ = tilingData->baseTilingData.r1Dim;
        aDim_ = tilingData->baseTilingData.aDim;
        r0Dim_ = tilingData->baseTilingData.r0Dim;
        epsilon = tilingData->baseTilingData.epsilon;
        blockNum_ = tilingData->blockNum;
        rAlign_ = tilingData->ubRDimFactor;

        aTailCoreNum_ = tilingData->tailBlockNum;
        ubRDimLoopNum_ = tilingData->ubRDimLoopNum;

        nFactor_ = tilingData->ubRDimFactor / r0Dim_;
        tailNFactor_ = r1Dim_ % nFactor_ == 0 ? nFactor_ : r1Dim_ % nFactor_;
        ubRDimTailLoopNum_ = CeilDiv(r1Dim_, nFactor_) - ubRDimLoopNum_;

        gmOffset_ = GetBlockIdx() < tilingData->tailBlockNum ?
                        GetBlockIdx() * tilingData->tailBlockDim :
                        tilingData->tailBlockNum * tilingData->tailBlockDim +
                            (GetBlockIdx() - tilingData->tailBlockNum) * tilingData->formerBlockDim;

        aDimLoopNum_ = GetBlockIdx() < tilingData->tailBlockNum ? tilingData->tailBlockDim : tilingData->formerBlockDim;

        dyGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dy) + gmOffset_ * r0Dim_);
        xGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(x) + gmOffset_ * r0Dim_);
        meanGm_.SetGlobalBuffer((__gm__ float*)(mean) + gmOffset_);
        varGm_.SetGlobalBuffer((__gm__ float*)(var) + gmOffset_);
        gammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(gamma) + gmOffset_);
        dgammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dgamma) + gmOffset_);
        dbetaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dbeta) + gmOffset_);

        dyBufSize_ = RoundUpTwoBlock(rAlign_ * sizeof(DY_TYPE));
        xBufSize_ = RoundUpTwoBlock(rAlign_ * sizeof(DY_TYPE));
        xBufElemNum_ = xBufSize_ / sizeof(DY_TYPE);
        halfXBufOffset_ = xBufElemNum_ / DIGIT_TWO;
        meanBufSize_ = ONE_BLK_SIZE;
        meanBufElemNum_ = meanBufSize_ / sizeof(float);
        gammaBufSize_ = ONE_BLK_SIZE;
        gammaBufElemNum_ = gammaBufSize_ / sizeof(WEIGHT_TYPE);

        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, dyBufSize_);
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, xBufSize_);
        pipe_->InitBuffer(meanInQue_, BUFFER_NUM, meanBufSize_);
        pipe_->InitBuffer(varInQue_, BUFFER_NUM, meanBufSize_);
        pipe_->InitBuffer(dbetaOutQue_, BUFFER_NUM, meanBufSize_);
        pipe_->InitBuffer(dgammaOutQue_, BUFFER_NUM, meanBufSize_);
        pipe_->InitBuffer(compAccBuf_, BatchNormGradExt2::FOUR * VL_FP32 * sizeof(float));
    }

    __aicore__ inline void PreProcess(uint64_t ni)
    {
        if constexpr (EN_DGAMMA) {
            dGammaLocal_ = dgammaOutQue_.template AllocTensor<float>();
        }
        if constexpr (EN_DBETA) {
            dBetaLocal_ = dbetaOutQue_.template AllocTensor<float>();
        }
        InitCompAccS1();
        if constexpr (EN_DGAMMA) {
            meanLocal_ = meanInQue_.template AllocTensor<float>();
            PrepareMean(meanLocal_, ni, 1);
            meanInQue_.EnQue(meanLocal_);

            varLocal_ = varInQue_.template AllocTensor<float>();
            PrepareRstd(varLocal_, ni, 1);
            varInQue_.EnQue(varLocal_);

            meanLocal_ = meanInQue_.template DeQue<float>();
            varLocal_ = varInQue_.template DeQue<float>();
        }
    }

    __aicore__ inline void PostProcess(uint64_t ni)
    {
        // PostProcess
        ReSaveDGammaDBeta(dGammaLocal_, dBetaLocal_);

        if constexpr (EN_DBETA) {
            dbetaOutQue_.EnQue(dBetaLocal_);
            LocalTensor<WEIGHT_TYPE> dBetaLocal = dbetaOutQue_.template DeQue<WEIGHT_TYPE>();
            CopyOutDbeta(dBetaLocal, ni, 1);
            dbetaOutQue_.FreeTensor(dBetaLocal);
        }

        if constexpr (EN_DGAMMA) {
            dgammaOutQue_.EnQue(dGammaLocal_);
            LocalTensor<WEIGHT_TYPE> dGammaLocal = dgammaOutQue_.template DeQue<WEIGHT_TYPE>();
            CopyOutDgamma(dGammaLocal, ni, 1);
            dgammaOutQue_.FreeTensor(dGammaLocal);

            meanInQue_.FreeTensor(meanLocal_);
            varInQue_.FreeTensor(varLocal_);
        }
    }

    __aicore__ inline void FinalizeChannelS1()
    {
        __local_mem__ float* acc = CompAccAddrS1();
        __local_mem__ float* meanAddr = (__local_mem__ float*)meanLocal_.GetPhyAddr();
        __local_mem__ float* varAddr = (__local_mem__ float*)varLocal_.GetPhyAddr();
        __local_mem__ float* dgammaAddr = (__local_mem__ float*)dGammaLocal_.GetPhyAddr();
        __local_mem__ float* dbetaAddr = (__local_mem__ float*)dBetaLocal_.GetPhyAddr();
        __VEC_SCOPE__
        {
            MaskReg one = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            RegTensor<float> s0Hi, s0Lo, s1Hi, s1Lo, meanReg, varReg, rstdReg, dgFinal, dbFinal;
            MicroAPI::DataCopy(s0Hi, acc);
            MicroAPI::DataCopy(s0Lo, acc + VL_FP32);
            MicroAPI::DataCopy(s1Hi, acc + DIGIT_TWO * VL_FP32);
            MicroAPI::DataCopy(s1Lo, acc + DIGIT_THREE * VL_FP32);
            // 同 FinalizeChannel：R 方向总元素数 r1Dim * r0Dim，只有前 min(R, VL) 条 lane 非零。
            const uint32_t laneCount = Comp::CompLaneBound(static_cast<int64_t>(r1Dim_) * r0Dim_);
            Comp::CompReduceLanes(s0Hi, s0Lo, all, laneCount);
            if constexpr (EN_DGAMMA) {
                Comp::CompReduceLanes(s1Hi, s1Lo, all, laneCount);
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(varReg, varAddr);
                Comp::RstdExactF32(varReg, rstdReg, all, epsilon);
                Comp::CompFinalizeDgammaDbeta(s1Hi, s1Lo, s0Hi, s0Lo, meanReg, rstdReg, one, dgFinal, dbFinal);
                StoreOneTensor<float>(dgammaAddr, dgFinal, one, 0);
                if constexpr (EN_DBETA) {
                    StoreOneTensor<float>(dbetaAddr, dbFinal, one, 0);
                }
            } else {
                Comp::CompRound(dbFinal, s0Hi, s0Lo, one);
                if constexpr (EN_DBETA) {
                    StoreOneTensor<float>(dbetaAddr, dbFinal, one, 0);
                }
            }
        }
    }

    __aicore__ inline __local_mem__ float* CompAccAddrS1()
    {
        return (__local_mem__ float*)compAccBuf_.Get<float>().GetPhyAddr();
    }

    __aicore__ inline void InitCompAccS1()
    {
        __local_mem__ float* acc = CompAccAddrS1();
        __VEC_SCOPE__
        {
            RegTensor<float> zero;
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(zero, 0.0f, all);
            MicroAPI::DataCopy(acc, zero, all);
            MicroAPI::DataCopy(acc + VL_FP32, zero, all);
            MicroAPI::DataCopy(acc + DIGIT_TWO * VL_FP32, zero, all);
            MicroAPI::DataCopy(acc + DIGIT_THREE * VL_FP32, zero, all);
        }
    }

    template <typename T>
    __aicore__ inline void AccumulateLanesS1(const __local_mem__ T* addr, int64_t baseOffset, int64_t len,
                                             RegTensor<float>& laneHi, RegTensor<float>& laneLo)
    {
        RegTensor<float> v;
        uint32_t count = static_cast<uint32_t>(len);
        for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(len); chunk += static_cast<uint16_t>(VL_FP32)) {
            MaskReg mask = MicroAPI::UpdateMask<float>(count);
            LoadOneTensor<T>(addr, v, mask, baseOffset + chunk);
            Comp::CompAdd<T>(laneHi, laneLo, v, mask);
        }
    }

    template <typename T>
    __aicore__ inline void AccumulateProdBandS1(const __local_mem__ T* dyAddr, const __local_mem__ T* xAddr,
                                                int64_t baseOffset, int64_t len, RegTensor<float>& laneHi,
                                                RegTensor<float>& laneLo)
    {
        RegTensor<float> dy, x, ph, pl;
        uint32_t count = static_cast<uint32_t>(len);
        for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(len); chunk += static_cast<uint16_t>(VL_FP32)) {
            MaskReg mask = MicroAPI::UpdateMask<float>(count);
            LoadOneTensor<T>(dyAddr, dy, mask, baseOffset + chunk);
            LoadOneTensor<T>(xAddr, x, mask, baseOffset + chunk);
            if constexpr (IsSameType<T, float>::value) {
                Comp::CompAddProduct<T>(laneHi, laneLo, x, dy, mask);
            } else {
                MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(ph, x, dy, mask);
                Comp::CompAdd<T>(laneHi, laneLo, ph, mask);
            }
        }
    }

    __aicore__ inline void AccumDbetaS1(const LocalTensor<DY_TYPE>& dyLocal, int64_t baseOffset, int64_t len,
                                        uint64_t unused)
    {
        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal.GetPhyAddr();
        __local_mem__ float* acc = CompAccAddrS1();
        __VEC_SCOPE__
        {
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            RegTensor<float> laneHi, laneLo;
            MicroAPI::DataCopy(laneHi, acc);
            MicroAPI::DataCopy(laneLo, acc + VL_FP32);
            AccumulateLanesS1<DY_TYPE>(dyAddr, baseOffset, len, laneHi, laneLo);
            MicroAPI::DataCopy(acc, laneHi, all);
            MicroAPI::DataCopy(acc + VL_FP32, laneLo, all);
        }
    }

    __aicore__ inline void AccumDgammaS1(const LocalTensor<DY_TYPE>& dyLocal, const LocalTensor<DY_TYPE>& xLocal,
                                         int64_t baseOffset, int64_t len, uint64_t unused)
    {
        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal.GetPhyAddr();
        __local_mem__ DY_TYPE* xAddr = (__local_mem__ DY_TYPE*)xLocal.GetPhyAddr();
        __local_mem__ float* acc = CompAccAddrS1() + DIGIT_TWO * VL_FP32;
        __VEC_SCOPE__
        {
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            RegTensor<float> laneHi, laneLo;
            MicroAPI::DataCopy(laneHi, acc);
            MicroAPI::DataCopy(laneLo, acc + VL_FP32);
            AccumulateProdBandS1<DY_TYPE>(dyAddr, xAddr, baseOffset, len, laneHi, laneLo);
            MicroAPI::DataCopy(acc, laneHi, all);
            MicroAPI::DataCopy(acc + VL_FP32, laneLo, all);
        }
    }

    __aicore__ inline void ProcessMainBlock(uint64_t ni, uint64_t basicBlockIdx, uint64_t r1Factor)
    {
        uint64_t offset = ni * r0Dim_ + basicBlockIdx * nFactor_ * r0Dim_ * aDim_;
        LocalTensor<DY_TYPE> dyLocal = dyInQue_.template AllocTensor<DY_TYPE>();
        PrepareInDy(dyLocal, 0, offset, r1Factor);
        dyInQue_.EnQue(dyLocal);
        dyLocal = dyInQue_.template DeQue<DY_TYPE>();
        // 同上：S0 也是 dgamma 的输入，(EN_DGAMMA, !EN_DBETA) 也必须累加 S0。
        if constexpr (EN_DBETA || EN_DGAMMA) {
            AccumDbetaS1(dyLocal, 0, r1Factor * r0Dim_, 0UL);
        }
        if constexpr (EN_DGAMMA) {
            LocalTensor<DY_TYPE> xLocal = xInQue_.template AllocTensor<DY_TYPE>();
            PrepareInX(xLocal, 0, offset, r1Factor);
            xInQue_.EnQue(xLocal);
            xLocal = xInQue_.template DeQue<DY_TYPE>();
            AccumDgammaS1(dyLocal, xLocal, 0, r1Factor * r0Dim_, 0UL);
            xInQue_.FreeTensor(xLocal);
        }
        dyInQue_.FreeTensor(dyLocal);
    }

    __aicore__ inline void ProcessFoldBlock(uint64_t ni, uint64_t basicBlockIdx, uint64_t r1Factor,
                                            uint64_t r1TailFactor, uint64_t r1TailTailFactor)
    {
        uint64_t offset = ni * r0Dim_ + basicBlockIdx * nFactor_ * r0Dim_ * aDim_;
        LocalTensor<DY_TYPE> dyLocal = dyInQue_.template AllocTensor<DY_TYPE>();
        PrepareInDy(dyLocal, 0, offset, r1Factor);
        uint64_t tailOffset = offset + ubRDimLoopNum_ * nFactor_ * r0Dim_ * aDim_;
        PrepareInDy(dyLocal, halfXBufOffset_, tailOffset, r1TailFactor);
        dyInQue_.EnQue(dyLocal);
        dyLocal = dyInQue_.template DeQue<DY_TYPE>();

        // 同上：S0 也是 dgamma 的输入，(EN_DGAMMA, !EN_DBETA) 也必须累加 S0。
        if constexpr (EN_DBETA || EN_DGAMMA) {
            AccumDbetaS1(dyLocal, 0, r1Factor * r0Dim_, 0UL);
            if (r1TailFactor > 0) {
                AccumDbetaS1(dyLocal, halfXBufOffset_, r1TailFactor * r0Dim_, 0UL);
            }
        }
        if constexpr (EN_DGAMMA) {
            LocalTensor<DY_TYPE> xLocal = xInQue_.template AllocTensor<DY_TYPE>();
            PrepareInX(xLocal, 0, offset, r1Factor);
            PrepareInX(xLocal, halfXBufOffset_, tailOffset, r1TailFactor);
            xInQue_.EnQue(xLocal);
            xLocal = xInQue_.template DeQue<DY_TYPE>();
            AccumDgammaS1(dyLocal, xLocal, 0, r1Factor * r0Dim_, 0UL);
            if (r1TailFactor > 0) {
                AccumDgammaS1(dyLocal, xLocal, halfXBufOffset_, r1TailFactor * r0Dim_, 0UL);
            }
            xInQue_.FreeTensor(xLocal);
        }
        dyInQue_.FreeTensor(dyLocal);

        uint64_t foldOffset = ni * r0Dim_ + basicBlockIdx * nFactor_ * r0Dim_ * aDim_ + r1Factor * r0Dim_ * aDim_;
        dyLocal = dyInQue_.template AllocTensor<DY_TYPE>();
        PrepareInDy(dyLocal, 0, foldOffset, r1Factor);
        uint64_t foldTailOffset = foldOffset + ubRDimLoopNum_ * nFactor_ * r0Dim_ * aDim_;
        if (r1TailTailFactor > 0) {
            PrepareInDy(dyLocal, halfXBufOffset_, foldTailOffset, r1TailTailFactor);
        }
        dyInQue_.EnQue(dyLocal);
        dyLocal = dyInQue_.template DeQue<DY_TYPE>();

        // 同上：S0 也是 dgamma 的输入，(EN_DGAMMA, !EN_DBETA) 也必须累加 S0。
        if constexpr (EN_DBETA || EN_DGAMMA) {
            AccumDbetaS1(dyLocal, 0, r1Factor * r0Dim_, 0UL);
            if (r1TailTailFactor > 0) {
                AccumDbetaS1(dyLocal, halfXBufOffset_, r1TailTailFactor * r0Dim_, 0UL);
            }
        }
        if constexpr (EN_DGAMMA) {
            LocalTensor<DY_TYPE> xLocal = xInQue_.template AllocTensor<DY_TYPE>();
            PrepareInX(xLocal, 0, foldOffset, r1Factor);
            if (r1TailTailFactor > 0) {
                PrepareInX(xLocal, halfXBufOffset_, foldTailOffset, r1TailTailFactor);
            }
            xInQue_.EnQue(xLocal);
            xLocal = xInQue_.template DeQue<DY_TYPE>();
            AccumDgammaS1(dyLocal, xLocal, 0, r1Factor * r0Dim_, 0UL);
            if (r1TailTailFactor > 0) {
                AccumDgammaS1(dyLocal, xLocal, halfXBufOffset_, r1TailTailFactor * r0Dim_, 0UL);
            }
            xInQue_.FreeTensor(xLocal);
        }
        dyInQue_.FreeTensor(dyLocal);
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= blockNum_) {
            return;
        }
        for (uint64_t ni = 0; ni < aDimLoopNum_; ni++) {
            PreProcess(ni);
            for (uint64_t basicBlockIdx = 0; basicBlockIdx < ubRDimTailLoopNum_; basicBlockIdx++) {
                if (basicBlockIdx < ubRDimTailLoopNum_ - 1) {
                    ProcessFoldBlock(ni, basicBlockIdx, nFactor_ / DIGIT_TWO, nFactor_ / DIGIT_TWO,
                                     nFactor_ / DIGIT_TWO);
                } else {
                    uint64_t tailRFactor = nFactor_ / DIGIT_TWO;
                    uint64_t tailTailRFactor = tailNFactor_ - tailRFactor;
                    if (tailNFactor_ < tailRFactor) {
                        tailRFactor = tailNFactor_;
                        tailTailRFactor = 0;
                    }
                    ProcessFoldBlock(ni, basicBlockIdx, nFactor_ / DIGIT_TWO, tailRFactor, tailTailRFactor);
                }
            }
            for (uint64_t basicBlockIdx = ubRDimTailLoopNum_; basicBlockIdx < ubRDimLoopNum_; basicBlockIdx++) {
                ProcessMainBlock(ni, basicBlockIdx, nFactor_);
            }
            FinalizeChannelS1();
            PostProcess(ni);
        }
    }

    __aicore__ inline void PrepareInDy(LocalTensor<DY_TYPE>& dy, uint64_t dstOffset, uint64_t srcOffset,
                                       uint64_t r1Factor)
    {
        CopyInRAR(dy, dyGm_, dstOffset, srcOffset, r1Factor);
    }

    __aicore__ inline void PrepareInX(LocalTensor<DY_TYPE>& x, uint64_t dstOffset, uint64_t srcOffset,
                                      uint64_t r1Factor)
    {
        CopyInRAR(x, xGm_, dstOffset, srcOffset, r1Factor);
    }

    __aicore__ inline void PrepareMean(LocalTensor<float> mean, uint64_t offset, uint64_t a)
    {
        CopyInA(mean, meanGm_, offset, a);
    }

    __aicore__ inline void PrepareRstd(LocalTensor<float>& rstd, uint64_t offset, uint64_t a)
    {
        CopyInA(rstd, varGm_, offset, a);
    }

    __aicore__ inline void PrepareInGamma(LocalTensor<WEIGHT_TYPE>& gamma, uint64_t offset, uint64_t a)
    {
        CopyInA(gamma, gammaGm_, offset, a);
    }

    __aicore__ inline void ReSaveDGammaDBeta(LocalTensor<float>& dgamma, LocalTensor<float>& dbeta)
    {
        if constexpr (IsSameType<WEIGHT_TYPE, half>::value) {
            __local_mem__ float* dgammaAddr = (__local_mem__ float*)dgamma.GetPhyAddr();
            __local_mem__ float* dbetaAddr = (__local_mem__ float*)dbeta.GetPhyAddr();

            __VEC_SCOPE__
            {
                MicroAPI::MaskReg pregMerge = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
                if constexpr (EN_DGAMMA) {
                    MicroAPI::RegTensor<float> dgammaValue;
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(dgammaValue,
                                                                                (__local_mem__ float*)(dgammaAddr));
                    StoreOneElement<WEIGHT_TYPE>(dgammaAddr, dgammaValue, pregMerge, 0);
                }
                if constexpr (EN_DBETA) {
                    MicroAPI::RegTensor<float> dbetaValue;
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(dbetaValue,
                                                                                (__local_mem__ float*)(dbetaAddr));
                    StoreOneElement<WEIGHT_TYPE>(dbetaAddr, dbetaValue, pregMerge, 0);
                }
            }
        }
        return;
    }

    __aicore__ inline void CopyOutDgamma(LocalTensor<WEIGHT_TYPE>& dgamma, uint64_t meanOffset, uint32_t a)
    {
        CopyOutA(dgamma, dgammaGm_, meanOffset, a);
    }

    __aicore__ inline void CopyOutDbeta(LocalTensor<WEIGHT_TYPE>& dbeta, uint64_t meanOffset, uint32_t a)
    {
        CopyOutA(dbeta, dbetaGm_, meanOffset, a);
    }

    __aicore__ inline void CopyInRAR(LocalTensor<DY_TYPE>& localTensor, GlobalTensor<DY_TYPE>& globalTensor,
                                     uint64_t localOffset, uint64_t globalOffset, uint64_t r1Factor)
    {
        // RAR -> AR，R轴通过Compact Mode补pad到block对齐。
        DataCopyPadExtParams<DY_TYPE> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = r1Factor;
        copyInParams.blockLen = r0Dim_ * sizeof(DY_TYPE);
        copyInParams.srcStride = (aDim_ - 1) * r0Dim_ * sizeof(DY_TYPE);
        copyInParams.dstStride = 0;
        DataCopyPad<DY_TYPE, PaddingMode::Compact>(localTensor[localOffset], globalTensor[globalOffset], copyInParams,
                                                   dataCopyPadExtParams);
    }

    template <typename U>
    __aicore__ inline void CopyInA(LocalTensor<U>& localTensor, GlobalTensor<U>& globalTensor, uint64_t offset,
                                   uint64_t a)
    {
        DataCopyPadExtParams<U> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = a * sizeof(U);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad<U, PaddingMode::Compact>(localTensor, globalTensor[offset], copyInParams, dataCopyPadExtParams);
    }

    __aicore__ inline void CopyOutRAR(LocalTensor<DY_TYPE>& localTensor, GlobalTensor<DY_TYPE>& globalTensor,
                                      uint64_t offset, uint64_t r1Factor)
    {
        // RR -> RAR
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = r1Factor;
        copyOutParams.blockLen = r0Dim_ * sizeof(DY_TYPE);
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = (aDim_ - 1) * r0Dim_ * sizeof(DY_TYPE);
        DataCopyPad<DY_TYPE, PaddingMode::Compact>(globalTensor[offset], localTensor, copyOutParams);
    }

    __aicore__ inline void CopyOutA(LocalTensor<WEIGHT_TYPE>& localTensor, GlobalTensor<WEIGHT_TYPE>& globalTensor,
                                    uint64_t offset, uint64_t a)
    {
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = a * sizeof(WEIGHT_TYPE);
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        DataCopyPad<WEIGHT_TYPE, PaddingMode::Compact>(globalTensor[offset], localTensor, copyOutParams);
    }

private:
    TPipe* pipe_ = nullptr;
    TBuf<TPosition::VECCALC> compAccBuf_;
    TQue<QuePosition::VECIN, BUFFER_NUM> dyInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> xInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> meanInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> varInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dbetaOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dgammaOutQue_;

    GlobalTensor<DY_TYPE> dyGm_, xGm_;
    GlobalTensor<WEIGHT_TYPE> gammaGm_, dgammaGm_, dbetaGm_;
    GlobalTensor<float> meanGm_, varGm_;

    uint32_t r1Dim_{0};
    uint32_t aDim_{0};
    uint32_t r0Dim_{0};
    uint32_t rAlign_{0};
    uint32_t aTailCoreNum_{0};
    uint32_t aDimTail_{0};
    uint32_t gmOffset_{0};
    uint32_t aDimLoopNum_{0};
    uint32_t dyBufSize_{0};
    uint32_t xBufSize_{0};
    uint32_t halfXBufOffset_{0};
    uint32_t xBufElemNum_{0};
    uint32_t meanBufSize_{0};
    uint32_t meanBufElemNum_{0};
    uint32_t gammaBufSize_{0};
    uint32_t gammaBufElemNum_{0};
    uint32_t blockNum_{0};
    uint64_t ubRDimLoopNum_{0};
    uint64_t nFactor_{0};
    uint64_t tailNFactor_{0};
    uint64_t ubRDimTailFactor_{0};
    uint64_t ubRDimTailTailFactor_{0};

    uint64_t ubRDimTailLoopNum_{0};

    float epsilon;
    LocalTensor<float> dBetaLocal_;
    LocalTensor<float> dGammaLocal_;
    LocalTensor<float> varLocal_;
    LocalTensor<float> meanLocal_;
    LocalTensor<WEIGHT_TYPE> gammaLocal_;
};

template <typename T1, typename T2>
class BatchNormGradExt2InferDx {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;

    static constexpr uint16_t VECTOR_LENGTH = platform::GetVRegSize();
    static constexpr uint16_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();

public:
    __aicore__ inline BatchNormGradExt2InferDx(TPipe* pipeIn, const BatchNormGradExt2InferDxTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;
        pipe_ = pipeIn;
        epsilon = tilingData_->epsilon;
    }

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR gamma, GM_ADDR runningVar, GM_ADDR dx)
    {
        dyGm_.SetGlobalBuffer((__gm__ T1*)dy);
        gammaGm_.SetGlobalBuffer((__gm__ T2*)gamma);
        runningVarGm_.SetGlobalBuffer((__gm__ T2*)runningVar);
        dxGm_.SetGlobalBuffer((__gm__ T1*)dx);

        pipe_->InitBuffer(gammaQueue_, BUFFER_NUM, tilingData_->tileBlockALen * sizeof(T2));
        pipe_->InitBuffer(runningVarQueue_, BUFFER_NUM, tilingData_->tileBlockALen * sizeof(T2));

        int64_t xShapeLen = tilingData_->tileBlockR0Len * tilingData_->tileBlockALen * tilingData_->tileBlockR1Len;
        pipe_->InitBuffer(dxQueue_, BUFFER_NUM, xShapeLen * sizeof(T1));
        pipe_->InitBuffer(dyQueue_, BUFFER_NUM, xShapeLen * sizeof(T1));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= tilingData_->usedCoreNums) {
            return;
        }

        int64_t beginIdx = blockIdx * tilingData_->tilesPerCore;
        int64_t endIdx = beginIdx + tilingData_->tilesPerCore;
        endIdx = endIdx > tilingData_->totalTiles ? tilingData_->totalTiles : endIdx;

        int64_t paddingANumSizeT1 = tilingData_->tileBlockAPaddingNum * sizeof(T1) / BLOCK_SIZE;

        // pattern is [B0, A, B1]
        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            int64_t curB1Idx = curIdx % tilingData_->r0Outer;
            int64_t curAIdx = (curIdx / tilingData_->r0Outer) / tilingData_->r1Outer;
            int64_t curB0Idx = (curIdx / tilingData_->r0Outer) % tilingData_->r1Outer;

            // ping、pang搬运首次或者tile块沿B轴换列时需要拷贝gamma、invstd
            // curIdx 整数倍(tilingData_->r1Outer * tilingData_->r0Outer) 表示一轮循环, 出现换行
            bool needCopy = (curIdx <= beginIdx + 1) || (curIdx % (tilingData_->r1Outer * tilingData_->r0Outer) <= 1);

            // Tile整尾块
            int64_t curTileB0Len = curB0Idx == (tilingData_->r1Outer - 1) ? tilingData_->tileBlockR1Tail :
                                                                            tilingData_->tileBlockR1Len;
            int64_t curTileALen = curAIdx == (tilingData_->aOuter - 1) ? tilingData_->tileBlockATail :
                                                                         tilingData_->tileBlockALen;
            int64_t curTileB1Len = curB1Idx == (tilingData_->r0Outer - 1) ? tilingData_->tileBlockR0Tail :
                                                                            tilingData_->tileBlockR0Len;

            int64_t ubStrideT1 = curAIdx == (tilingData_->aOuter - 1) ? paddingANumSizeT1 : 0;

            // x、y偏移一致，gamma、runningVar偏移一致
            int64_t weightOffset = curAIdx * tilingData_->tileBlockALen;
            int64_t dyOffset =
                // b0 offset
                curB0Idx * tilingData_->tileBlockR1Len * tilingData_->aDim * tilingData_->r0Dim +
                // a offset
                curAIdx * tilingData_->tileBlockALen * tilingData_->r0Dim +
                // b1 offset
                curB1Idx * tilingData_->tileBlockR0Len;

            CopyInDy(dyOffset, curTileB0Len, curTileALen, curTileB1Len, ubStrideT1);
            CopyInGammaVar(needCopy, weightOffset, curTileALen);
            Compute(curTileB0Len, curTileALen, curTileB1Len);
            CopyOutDx(dyOffset, curTileB0Len, curTileALen, curTileB1Len, ubStrideT1);
        }
    }

private:
    __aicore__ inline void CopyInDy(int64_t dyGmOffset, int64_t curTileB0Len, int64_t curTileALen, int64_t curTileB1Len,
                                    int64_t ubStrideT1)
    {
        LocalTensor<T1> dyLocal = dyQueue_.AllocTensor<T1>();
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = curTileB0Len;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = tilingData_->aDim * tilingData_->r0Dim * sizeof(T1);
        loopParams.loop1DstStride = tilingData_->tileBlockR0Len * tilingData_->tileBlockALen * sizeof(T1);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPadExtParams<T1> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileALen;
        copyInParams.blockLen = curTileB1Len * sizeof(T1);
        copyInParams.srcStride = (tilingData_->r0Dim - curTileB1Len) * sizeof(T1);
        copyInParams.dstStride = (tilingData_->tileBlockR0Len - curTileB1Len) * sizeof(T1) / BLOCK_SIZE;
        DataCopyPad<T1, PaddingMode::Normal>(dyLocal, dyGm_[dyGmOffset], copyInParams, dataCopyPadExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        dyQueue_.EnQue(dyLocal);
    }

    __aicore__ inline void CopyInGammaVar(bool needCopy, int64_t offset, int64_t curTileALen)
    {
        LocalTensor<T2> gammaLocal = gammaQueue_.AllocTensor<T2>();
        LocalTensor<T2> varLocal = runningVarQueue_.AllocTensor<T2>();

        if (needCopy) {
            DataCopyExtParams extParam;
            extParam.blockCount = 1;

            // gamma
            extParam.blockLen = curTileALen * sizeof(T2);
            DataCopyPadExtParams<T2> padExtParam;
            padExtParam.isPad = false;
            DataCopyPad(gammaLocal, gammaGm_[offset], extParam, padExtParam);

            // runningVar
            extParam.blockLen = curTileALen * sizeof(T2);
            DataCopyPadExtParams<T2> padExtParams1;
            padExtParams1.isPad = false;
            DataCopyPad(varLocal, runningVarGm_[offset], extParam, padExtParams1);
        }

        gammaQueue_.EnQue(gammaLocal);
        runningVarQueue_.EnQue(varLocal);
    }

    __aicore__ inline void Compute(int64_t curTileB0Len, int64_t curTileALen, int64_t curTileB1Len)
    {
        LocalTensor<T1> dy = dyQueue_.DeQue<T1>();
        LocalTensor<T2> gamma = gammaQueue_.DeQue<T2>();
        LocalTensor<T2> runningVar = runningVarQueue_.DeQue<T2>();
        LocalTensor<T1> dx = dxQueue_.AllocTensor<T1>();

        __local_mem__ T1* dyLocal = (__local_mem__ T1*)dy.GetPhyAddr();
        __local_mem__ T2* gammaLocal = (__local_mem__ T2*)gamma.GetPhyAddr();
        __local_mem__ T2* varLocal = (__local_mem__ T2*)runningVar.GetPhyAddr();
        __local_mem__ T1* dxLocal = (__local_mem__ T1*)dx.GetPhyAddr();

        VFNormalize(dyLocal, gammaLocal, varLocal, dxLocal, curTileB0Len, curTileALen, curTileB1Len);

        dxQueue_.EnQue(dx);

        dyQueue_.FreeTensor<T1>(dy);
        gammaQueue_.FreeTensor<T2>(gamma);
        runningVarQueue_.FreeTensor<T2>(runningVar);
    }

    __aicore__ inline void VFNormalize(__local_mem__ T1* dyLocal, __local_mem__ T2* gammaLocal,
                                       __local_mem__ T2* varLocal, __local_mem__ T1* dxLocal, uint16_t curTileB0Len,
                                       uint16_t curTileALen, uint16_t curTileB1Len)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> dy;
            RegTensor<float> gamma;
            RegTensor<float> runningVar;
            RegTensor<float> dx;
            RegTensor<float> invstd;

            MaskReg pregMask = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();

            uint16_t loopNum = ops::CeilDiv(curTileB1Len, VL_FP32);
            uint32_t tileBlockALenTmp = static_cast<uint32_t>(tilingData_->tileBlockALen);
            uint32_t tileBlockR0LenTmp = static_cast<uint32_t>(tilingData_->tileBlockR0Len);
            for (uint16_t i = 0; i < curTileALen; i++) {
                // loads runningVar  1->64
                LoadsTensorForDtypeT<T2>(varLocal, runningVar, pregMask, i);
                AscendC::MicroAPI::MaskReg
                    pregRstdAll7 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
                Comp::RstdExactF32(runningVar, invstd, pregRstdAll7, epsilon);

                // load gamma 1->64
                LoadsTensorForDtypeT<T2>(gammaLocal, gamma, pregMask, i);
                for (uint16_t j = 0; j < curTileB0Len; j++) {
                    for (uint16_t k = 0; k < loopNum; k++) {
                        uint32_t dyOffset = (j * tileBlockALenTmp + i) * tileBlockR0LenTmp + k * VL_FP32;

                        // load dy
                        LoadOneTensor<T1>(dyLocal, dy, pregMask, dyOffset);

                        // compute：dx = (dy * scale) * rstd，次序与 golden/torch 对齐。
                        // 原来是 (dy * rstd) * scale：指令数完全相同，只是两次乘法交换，
                        // 但浮点舍入次序不同（L1_380 上旧次序有 736/3748080 个元素各差 1 个
                        // fp16 ULP，交换后该 draw 为 0；另 9 个 draw 不变差）。
                        Mul(dx, dy, gamma, pregMask);
                        Mul(dx, dx, invstd, pregMask);

                        // copy out
                        StoreOneTensor<T1>(dxLocal, dx, pregMask, dyOffset);
                    }
                }
            }
        }
    }

    __aicore__ inline void CopyOutDx(int64_t dxGmOffset, int64_t curTileB0Len, int64_t curTileALen,
                                     int64_t curTileB1Len, int64_t ubStrideT1)
    {
        LocalTensor<T1> dx = dxQueue_.DeQue<T1>();
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = curTileB0Len;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = tilingData_->tileBlockR0Len * tilingData_->tileBlockALen * sizeof(T1);
        loopParams.loop1DstStride = tilingData_->aDim * tilingData_->r0Dim * sizeof(T1);
        SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileALen;
        copyInParams.blockLen = curTileB1Len * sizeof(T1);
        copyInParams.srcStride = (tilingData_->tileBlockR0Len - curTileB1Len) * sizeof(T1) / BLOCK_SIZE;
        copyInParams.dstStride = (tilingData_->r0Dim - curTileB1Len) * sizeof(T1);
        DataCopyPad<T1, PaddingMode::Normal>(dxGm_[dxGmOffset], dx, copyInParams);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        dxQueue_.FreeTensor(dx);
    }

private:
    const BatchNormGradExt2InferDxTilingData* tilingData_;

    TPipe* pipe_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> dyQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> gammaQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> runningVarQueue_;

    TQue<QuePosition::VECOUT, BUFFER_DEPTH> dxQueue_;

    GlobalTensor<T1> dyGm_;
    GlobalTensor<T2> gammaGm_;
    GlobalTensor<T2> runningVarGm_;
    GlobalTensor<T1> dxGm_;

    float epsilon;
};

template <typename T1, typename T2, bool SPLIT_R0>
class BatchNormGradExt2Infer {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;

    static constexpr uint16_t VECTOR_LENGTH = platform::GetVRegSize();
    static constexpr uint16_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();

public:
    __aicore__ inline BatchNormGradExt2Infer(){};

    __aicore__ inline BatchNormGradExt2Infer(TPipe* pipeIn, const BatchNormGradExt2InferTilingData* tilingDataIn)
    {
        pipe_ = pipeIn;
        tilingData_ = tilingDataIn;
        enableDx = tilingData_->enableDx;
        enableDgamma = tilingData_->enableDgamma;
        enableDbeta = tilingData_->enableDbeta;
    }

    __aicore__ inline void Process(GM_ADDR dy, GM_ADDR x, GM_ADDR gamma, GM_ADDR save_mean, GM_ADDR runningVar,
                                   GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR usrWorkspace)
    {
        if (enableDx) {
            BatchNormGradExt2InferDx<T1, T2> opDx(pipe_, &tilingData_->baseTilingData);
            opDx.Init(dy, gamma, runningVar, dx);
            opDx.Process();
            PipeBarrier<PIPE_ALL>();
            pipe_->Reset();
        }
        if constexpr (SPLIT_R0) { // split R0
            if (enableDgamma && enableDbeta) {
                BatchNormGradExt2InferDgammaDbetaSplitR0<T1, T2, BUFFER_NUM, true, true> opDgammaDbeta(pipe_);
                opDgammaDbeta.Init(dy, x, save_mean, runningVar, gamma, dx, dgamma, dbeta, usrWorkspace, tilingData_);
                opDgammaDbeta.Process();
            } else if (enableDgamma && !enableDbeta) {
                BatchNormGradExt2InferDgammaDbetaSplitR0<T1, T2, BUFFER_NUM, true, false> opDgammaDbeta(pipe_);
                opDgammaDbeta.Init(dy, x, save_mean, runningVar, gamma, dx, dgamma, dbeta, usrWorkspace, tilingData_);
                opDgammaDbeta.Process();
            } else if (!enableDgamma && enableDbeta) {
                BatchNormGradExt2InferDgammaDbetaSplitR0<T1, T2, BUFFER_NUM, false, true> opDgammaDbeta(pipe_);
                opDgammaDbeta.Init(dy, x, save_mean, runningVar, gamma, dx, dgamma, dbeta, usrWorkspace, tilingData_);
                opDgammaDbeta.Process();
            }
        } else {
            if (enableDgamma && enableDbeta) {
                BatchNormGradExt2InferDgammaDbetaSplitR1<T1, T2, BUFFER_NUM, true, true> opDgammaDbeta(pipe_);
                opDgammaDbeta.Init(dy, x, save_mean, runningVar, gamma, dx, dgamma, dbeta, usrWorkspace, tilingData_);
                opDgammaDbeta.Process();
            } else if (enableDgamma && !enableDbeta) {
                BatchNormGradExt2InferDgammaDbetaSplitR1<T1, T2, BUFFER_NUM, true, false> opDgammaDbeta(pipe_);
                opDgammaDbeta.Init(dy, x, save_mean, runningVar, gamma, dx, dgamma, dbeta, usrWorkspace, tilingData_);
                opDgammaDbeta.Process();
            } else if (!enableDgamma && enableDbeta) {
                BatchNormGradExt2InferDgammaDbetaSplitR1<T1, T2, BUFFER_NUM, false, true> opDgammaDbeta(pipe_);
                opDgammaDbeta.Init(dy, x, save_mean, runningVar, gamma, dx, dgamma, dbeta, usrWorkspace, tilingData_);
                opDgammaDbeta.Process();
            }
        }
    }

private:
    const BatchNormGradExt2InferTilingData* tilingData_;
    TPipe* pipe_;

    bool enableDx;
    bool enableDgamma;
    bool enableDbeta;
};
} // namespace BatchNormGradExt2

#endif
