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
 * \file add_rms_norm_quant_regbase.h
 * \brief
 */
#ifndef ADD_RMS_NORM_QUANT_REGBASE_H_
#define ADD_RMS_NORM_QUANT_REGBASE_H_

#include "add_rms_norm_quant_regbase_common.h"

// Dispatch macros for ComputeY with runtime bool parameters.
// Each macro expands 3 runtime bools (8 combinations) into compile-time template instantiations.
#define DISPATCH_COMPUTE_Y_Y1_REGBASE(DIV_MODE)                                                   \
    do {                                                                                          \
        if (hasZeroPoints1_ && hasBeta_ && hasResOut_) {                                          \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, true, DIV_MODE, true, false>(  \
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        } else if (hasZeroPoints1_ && hasBeta_ && !hasResOut_) {                                  \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, true, DIV_MODE, false, true>(  \
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        } else if (hasZeroPoints1_ && !hasBeta_ && hasResOut_) {                                  \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, false, DIV_MODE, true, false>( \
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        } else if (hasZeroPoints1_ && !hasBeta_ && !hasResOut_) {                                 \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, false, DIV_MODE, false, true>( \
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        } else if (!hasZeroPoints1_ && hasBeta_ && hasResOut_) {                                  \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, true, DIV_MODE, true, false>( \
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        } else if (!hasZeroPoints1_ && hasBeta_ && !hasResOut_) {                                 \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, true, DIV_MODE, false, true>( \
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        } else if (!hasZeroPoints1_ && !hasBeta_ && hasResOut_) {                                 \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, false, DIV_MODE, true, false>(\
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        } else {                                                                                  \
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, false, DIV_MODE, false, true>(\
                y1Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, \
                mInnerIdx, baseNDtypeAlign_, resOutAddr, xOutFp32Addr, x2Addr);                   \
        }                                                                                         \
    } while (0)

// Dispatch macro for ComputeY Y2 with 4 runtime bools (16 combinations):
// hasScales2_, hasZeroPoints2_, hasBeta_, hasResOut_ (outer split).
// Expands into compile-time template instantiations for each combination.
#define DISPATCH_COMPUTE_Y_Y2_REGBASE(DIV_MODE)                                                   \
    do {                                                                                          \
        if (hasResOut_) {                                                                         \
            if (hasScales2_ && hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, true, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (hasScales2_ && hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, false, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (hasScales2_ && !hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, true, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (hasScales2_ && !hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, false, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, true, true, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, true, false, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && !hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, false, true, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && !hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, false, false, DIV_MODE, false, false>( \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
        } else {                                                                                  \
            if (hasScales2_ && hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, true, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (hasScales2_ && hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, true, false, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (hasScales2_ && !hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, true, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (hasScales2_ && !hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, false, false, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, true, true, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, true, false, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && !hasZeroPoints2_ && hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, false, true, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
            else if (!hasScales2_ && !hasZeroPoints2_ && !hasBeta_) {                                 \
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, false, false, false, DIV_MODE, false, true>(  \
                    y2Local, x1Local, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, \
                    mInnerIdx, baseNDtypeAlign_, nullptr, xOutFp32Addr, x2Addr);                  \
            }                                                                                     \
        }                                                                                         \
    } while (0)

namespace AddRmsNormQuant {

template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS>
class KernelAddRmsNormQuantRegbase {
public:
    __aicore__ inline KernelAddRmsNormQuantRegbase(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zeroPoints1,
        GM_ADDR zeroPoints2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR res_out,
        const AddRmsNormQuantRegbaseTilingData* tilingData)
    {
        numM_ = tilingData->numM;
        numN_ = tilingData->numN;
        baseM_ = tilingData->baseM;
        baseN_ = tilingData->baseN;
        baseNDtypeAlign_ = tilingData->baseNDtypeAlign;
        baseNReduceAlign_ = tilingData->baseNReduceAlign;
        powerSplit_ = tilingData->powerSplit;
        mPerCore_ = tilingData->mPerCore;
        mLastCore_ = tilingData->mLastCore;
        epsilon_ = tilingData->epsilon;
        avgFactor_ = tilingData->avgFactor;
        divMode_ = tilingData->divMode;

        // Read optional input flags from tiling data
        hasBeta_ = (tilingData->hasBeta != 0);
        hasScales2_ = (tilingData->hasScales2 != 0);
        hasZeroPoints1_ = (tilingData->hasZeroPoints1 != 0);
        hasZeroPoints2_ = (tilingData->hasZeroPoints2 != 0);
        hasResOut_ = (tilingData->hasResOut != 0);
        hasY2_ = hasScales2_ || hasZeroPoints2_;

        blockNum_ = GetBlockNum();
        blockIdx_ = GetBlockIdx();
        oriOverflowMode_ = GetOverflowMode<T_Y>();

        CalBlockTail();
        InitBuffer(x1, x2, gamma, scales1, scales2, zeroPoints1, zeroPoints2, beta, y1, y2, x, res_out);
    }

    __aicore__ inline void CalBlockTail()
    {
        mCore_ = blockIdx_ == (blockNum_ - 1) ? mLastCore_ : mPerCore_;
        mCnt_ = CeilDiv(mCore_, baseM_);
        tailM_ = mCore_ - (mCnt_ - 1) * baseM_;

        baseNB8Align_ = CeilAlign(baseN_, B8_BLOCK_NUM);
        uint64_t reduceBufLen = baseNReduceAlign_ / (2 * V_LENGTH);
        reduceBufAlign_ = CeilAlign(reduceBufLen, B32_BLOCK_NUM);
    }

    __aicore__ inline void InitBuffer(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2,
                                      GM_ADDR zeroPoints1, GM_ADDR zeroPoints2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2,
                                      GM_ADDR x, GM_ADDR res_out)
    {
        SetQuantGlobalBuffers<T_X, T_Y, T_SCALES, T_ZEROPOINTS>(
            x1Gm_, x2Gm_, gammaGm_, betaGm_, scales1Gm_, scales2Gm_, zeroPoints1Gm_, zeroPoints2Gm_,
            y1Gm_, y2Gm_, xGm_, resOutGm_, x1, x2, gamma, scales1, scales2, zeroPoints1, zeroPoints2, beta, y1, y2, x, res_out,
            blockIdx_, mPerCore_, mCore_, numN_,
            hasBeta_, hasScales2_, hasZeroPoints1_, hasZeroPoints2_, hasResOut_);
        
        uint64_t ubFactorRstd = CeilAlign(baseM_, B32_BLOCK_NUM);
        InitQuantPipeBuffers<T_X, T_Y, T_SCALES, T_ZEROPOINTS>(
            pipe_, inQueueX1_, inQueueX2_, outQueueX_, inQueueGamma_, inQueueBeta_, inQueueScales1_,
            inQueueScales2_, inQueueZeroPoints1_, inQueueZeroPoints2_, outQueueY1_, outQueueY2_, outQueueResOut_,
            rstdBuf_, xOutFp32Buf_, reduceBuf_, baseNReduceAlign_, baseNDtypeAlign_, baseNB8Align_, numN_, reduceBufAlign_,
            hasBeta_, hasScales2_, hasZeroPoints1_, hasZeroPoints2_, hasResOut_, hasY2_, hasResOut_);
    }

    __aicore__ inline void Process()
    {
        CopyInGamma();
        LocalTensor<T_X> betaLocal;
        if (hasBeta_) {
            CopyInBeta();
            betaLocal = inQueueBeta_.DeQue<T_X>();
        }
        CopyInQuant();
        LocalTensor<T_X> gammaLocal = inQueueGamma_.DeQue<T_X>();
        LocalTensor<T_SCALES> scales1Local = inQueueScales1_.DeQue<T_SCALES>();
        LocalTensor<T_SCALES> scales2Local;
        LocalTensor<T_ZEROPOINTS> zeroPoints1Local, zeroPoints2Local;
        if (hasScales2_) {
            scales2Local = inQueueScales2_.DeQue<T_SCALES>();
        }
        if (hasZeroPoints1_) {
            zeroPoints1Local = inQueueZeroPoints1_.DeQue<T_ZEROPOINTS>();
        }
        if (hasZeroPoints2_) {
            zeroPoints2Local = inQueueZeroPoints2_.DeQue<T_ZEROPOINTS>();
        }
        for (uint64_t mOuterIdx = 0; mOuterIdx < mCnt_; mOuterIdx++) {
            uint64_t realM = mOuterIdx == (mCnt_ - 1) ? tailM_ : baseM_;

            for (uint64_t mInnerIdx = 0; mInnerIdx < realM; mInnerIdx++) {
                uint64_t gmOffset = (mOuterIdx * baseM_ + mInnerIdx) * numN_;

                CopyInX(inQueueX1_, x1Gm_, gmOffset, numN_, 0, baseNDtypeAlign_ - numN_);
                CopyInX(inQueueX2_, x2Gm_, gmOffset, numN_, 0, baseNDtypeAlign_ - numN_);
                Compute(mInnerIdx, gmOffset, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, scales2Local,
                        zeroPoints2Local);
                CopyOutY(y1Gm_, outQueueY1_, gmOffset, numN_);
                if (hasY2_) {
                    CopyOutY(y2Gm_, outQueueY2_, gmOffset, numN_);
                }
                if (hasResOut_) {
                    CopyOutX(resOutGm_, outQueueResOut_, gmOffset, numN_);
                }
            }
        }
        inQueueGamma_.FreeTensor(gammaLocal);
        if (hasBeta_) {
            inQueueBeta_.FreeTensor(betaLocal);
        }
        inQueueScales1_.FreeTensor(scales1Local);
        if (hasScales2_) {
            inQueueScales2_.FreeTensor(scales2Local);
        }
        if (hasZeroPoints1_) {
            inQueueZeroPoints1_.FreeTensor(zeroPoints1Local);
        }
        if (hasZeroPoints2_) {
            inQueueZeroPoints2_.FreeTensor(zeroPoints2Local);
        }
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_X> gammaLocal = inQueueGamma_.AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(gammaLocal, gammaGm_, 1, numN_);
        inQueueGamma_.EnQue(gammaLocal);
    }

    __aicore__ inline void CopyInBeta()
    {
        LocalTensor<T_X> betaLocal = inQueueBeta_.AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(betaLocal, betaGm_, 1, numN_);
        inQueueBeta_.EnQue(betaLocal);
    }

    __aicore__ inline void CopyInQuant()
    {
        LocalTensor<T_SCALES> scales1Local = inQueueScales1_.AllocTensor<T_SCALES>();
        RmsNorm::DataCopyImpl<T_SCALES>(scales1Local, scales1Gm_, 1, numN_);
        inQueueScales1_.EnQue(scales1Local);
        if (hasScales2_) {
            LocalTensor<T_SCALES> scales2Local = inQueueScales2_.AllocTensor<T_SCALES>();
            RmsNorm::DataCopyImpl<T_SCALES>(scales2Local, scales2Gm_, 1, numN_);
            inQueueScales2_.EnQue(scales2Local);
        }
        if (hasZeroPoints1_) {
            LocalTensor<T_ZEROPOINTS> zeroPoints1Local = inQueueZeroPoints1_.AllocTensor<T_ZEROPOINTS>();
            RmsNorm::DataCopyImpl<T_ZEROPOINTS>(zeroPoints1Local, zeroPoints1Gm_, 1, numN_);
            inQueueZeroPoints1_.EnQue(zeroPoints1Local);
        }
        if (hasZeroPoints2_) {
            LocalTensor<T_ZEROPOINTS> zeroPoints2Local = inQueueZeroPoints2_.AllocTensor<T_ZEROPOINTS>();
            RmsNorm::DataCopyImpl<T_ZEROPOINTS>(zeroPoints2Local, zeroPoints2Gm_, 1, numN_);
            inQueueZeroPoints2_.EnQue(zeroPoints2Local);
        }
    }

    __aicore__ inline void Compute(uint64_t mInnerIdx, uint64_t gmOffset, LocalTensor<T_X>& gammaLocal,
                                   LocalTensor<T_X>& betaLocal, LocalTensor<T_SCALES>& scales1Local,
                                   LocalTensor<T_ZEROPOINTS>& zeroPoints1Local, LocalTensor<T_SCALES>& scales2Local,
                                   LocalTensor<T_ZEROPOINTS>& zeroPoints2Local)
    {
        LocalTensor<T_X> x1Local = inQueueX1_.DeQue<T_X>();
        LocalTensor<T_X> x2Local = inQueueX2_.DeQue<T_X>();
        LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        uint64_t dupLen = baseNReduceAlign_ - baseNDtypeAlign_;
        if (dupLen > 0) {
            Duplicate(x1Local[baseNDtypeAlign_], (T_X)0.0, dupLen);
            Duplicate(x2Local[baseNDtypeAlign_], (T_X)0.0, dupLen);
        }
        Duplicate(reduceLocal, (float)0.0, reduceBufAlign_);
        PipeBarrier<PIPE_V>();

        LocalTensor<T_X> xOutLocal = outQueueX_.AllocTensor<T_X>();
        LocalTensor<float> xOutFp32Local;
        if (hasResOut_) {
            xOutFp32Local = xOutFp32Buf_.Get<float>();
            NormCommon::ReduceSumRstd<T_X, true, true, true>(
                rstdLocal, xOutLocal, xOutFp32Local, x1Local, x2Local, reduceLocal, mInnerIdx, baseNReduceAlign_, powerSplit_,
                avgFactor_, epsilon_);
        } else {
            NormCommon::ReduceSumRstd<T_X, true, false, true>(
                rstdLocal, xOutLocal, xOutFp32Local, x1Local, x2Local, reduceLocal, mInnerIdx, baseNReduceAlign_, powerSplit_,
                avgFactor_, epsilon_);
        }
        outQueueX_.EnQue<T_X>(xOutLocal);

        LocalTensor<T_X> resOutLocal;
        __local_mem__ T_X* resOutAddr = nullptr;
        if (hasResOut_) {
            resOutLocal = outQueueResOut_.AllocTensor<T_X>();
            resOutAddr = (__ubuf__ T_X*)resOutLocal.GetPhyAddr();
        }

        LocalTensor<T_Y> y1Local = outQueueY1_.AllocTensor<T_Y>();
        LocalTensor<T_Y> y2Local;
        if (hasY2_) {
            y2Local = outQueueY2_.AllocTensor<T_Y>();
        }

        __local_mem__ float* xOutFp32Addr = nullptr;
        if (hasResOut_) {
            xOutFp32Addr = (__local_mem__ float*)xOutFp32Local.GetPhyAddr();
        }
        __local_mem__ T_X* x2Addr = nullptr;
        if (!hasResOut_) {
            x2Addr = (__local_mem__ T_X*)x2Local.GetPhyAddr();
        }
        // BUG#1 fix: pass x1Local not xOutLocal — on-the-fly path (!hasResOut_) reads xAddr as x1 for sum(x1+x2)
        SetOverflowMode<T_Y>(0);
        if (divMode_) {
            DISPATCH_COMPUTE_Y_Y1_REGBASE(true);
            if (hasY2_) {
                DISPATCH_COMPUTE_Y_Y2_REGBASE(true);
            }
        } else {
            DISPATCH_COMPUTE_Y_Y1_REGBASE(false);
            if (hasY2_) {
                DISPATCH_COMPUTE_Y_Y2_REGBASE(false);
            }
        }
        SetOverflowMode<T_Y>(oriOverflowMode_);
        inQueueX1_.FreeTensor(x1Local);
        inQueueX2_.FreeTensor(x2Local);
        CopyOutX(xGm_, outQueueX_, gmOffset, numN_);

        if (hasResOut_) {
            outQueueResOut_.EnQue<T_X>(resOutLocal);
        }
        outQueueY1_.EnQue<T_Y>(y1Local);
        if (hasY2_) {
            outQueueY2_.EnQue<T_Y>(y2Local);
        }
    }

private:
    TPipe* pipe_ = nullptr;
    // GM Buffer
    GlobalTensor<T_X> x1Gm_;
    GlobalTensor<T_X> x2Gm_;
    GlobalTensor<T_X> gammaGm_;
    GlobalTensor<T_X> betaGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_SCALES> scales1Gm_, scales2Gm_;
    GlobalTensor<T_ZEROPOINTS> zeroPoints1Gm_, zeroPoints2Gm_;
    GlobalTensor<T_Y> y1Gm_;
    GlobalTensor<T_Y> y2Gm_;
    GlobalTensor<T_X> resOutGm_;
    // UB Buffer
    TQue<QuePosition::VECIN, 1> inQueueX1_, inQueueX2_, inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;
    TQue<QuePosition::VECIN, 1> inQueueScales1_, inQueueScales2_, inQueueZeroPoints1_, inQueueZeroPoints2_;
    TQue<QuePosition::VECOUT, 1> outQueueY1_, outQueueY2_, outQueueX_, outQueueResOut_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> xOutFp32Buf_;

    // Tiling data
    uint64_t numN_{0};
    uint64_t numM_{0};
    uint64_t baseM_{0};
    uint64_t baseN_{0};
    uint32_t divMode_{0};
    uint64_t baseNDtypeAlign_{0};
    uint64_t baseNReduceAlign_{0};
    uint64_t reduceBufAlign_{0};
    uint64_t powerSplit_{0};
    uint64_t mPerCore_{0};
    uint64_t mLastCore_{0};
    float epsilon_{0};
    float avgFactor_{0};
    // Platform
    int64_t blockIdx_{0};
    int64_t blockNum_{0};
    // Cal params
    uint64_t mCore_;
    uint64_t mCnt_;
    uint64_t tailM_;
    uint64_t baseNB8Align_;
    int64_t oriOverflowMode_{0};
    // Optional input flags (read from tiling data at runtime)
    bool hasBeta_{false};
    bool hasScales2_{false};
    bool hasZeroPoints1_{false};
    bool hasZeroPoints2_{false};
    bool hasResOut_{false};
    bool hasY2_{false};
};
} // namespace AddRmsNormQuant
#endif // ADD_RMS_NORM_QUANT_REGBASE_H_
