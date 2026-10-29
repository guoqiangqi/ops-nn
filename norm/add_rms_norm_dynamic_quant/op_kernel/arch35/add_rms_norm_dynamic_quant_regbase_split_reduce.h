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
 * \file add_rms_norm_dynamic_quant_regbase_split_reduce.h
 * \brief
 */
#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPILT_REDUCE_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPILT_REDUCE_H_

#include "add_rms_norm_dynamic_quant_regbase_split_reduce_vf.h"

namespace AddRmsNormDynamicQuant {

template <typename T_X, typename T_Y, bool Y3_MODE, bool Y4_MODE>
class KernelAddRmsNormDynamicQuantRegbaseSpiltReduce {
    using T_SMOOTH_SCALE = T_X;
    using yCopyDtype = YCopyDtype<T_Y>;

public:
    __aicore__ inline KernelAddRmsNormDynamicQuantRegbaseSpiltReduce(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooathScale1, GM_ADDR smooathScale2,
                                GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR y3, GM_ADDR y4, GM_ADDR x, GM_ADDR scale1,
                                GM_ADDR scale2, GM_ADDR workspace,
                                const AddRmsNormDynamicQuantRegbaseTilingData* tilingData)
    {
        numM_ = tilingData->numM;
        numN_ = tilingData->numN;
        baseM_ = tilingData->baseM;
        baseN_ = tilingData->baseN;
        baseNDtypeAlign_ = tilingData->baseNDtypeAlign;
        baseNReduceAlign_ = tilingData->baseNReduceAlign;
        powerSplit_ = tilingData->powerSplit;
        powerLoop_ = tilingData->powerLoop;
        mPerCore_ = tilingData->mPerCore;
        mLastCore_ = tilingData->mLastCore;
        epsilon_ = tilingData->epsilon;
        avgFactor_ = tilingData->avgFactor;

        hasSmoothScale1_ = tilingData->hasSmoothScale1;
        hasSmoothScale2_ = tilingData->hasSmoothScale2;
        hasBeta_ = tilingData->hasBeta;
        outQuant1Flag_ = tilingData->outQuant1Flag;
        outQuant2Flag_ = tilingData->outQuant2Flag;

        useQuantCache_ = (outQuant1Flag_ != outQuant2Flag_);
        blockNum_ = GetBlockNum();
        blockIdx_ = GetBlockIdx();
        oriOverflowMode_ = GetOverflowMode<T_Y>();
        // Keep the conversion-heavy beta + smooth path in two short VFs.
        fuseResidual_ = useQuantCache_ && oriOverflowMode_ == 0 &&
                        !(hasBeta_ && (hasSmoothScale1_ || hasSmoothScale2_));

        if (useQuantCache_) {
            quantCacheGm_.SetGlobalBuffer((__gm__ float*)workspace + blockIdx_ * numN_, numN_);
        }
        CalBlockTail();
        InitBuffer(x1, x2, gamma, smooathScale1, smooathScale2, beta, y1, y2, y3, y4, x, scale1, scale2);
    }

    __aicore__ inline void CalBlockTail()
    {
        mCore_ = blockIdx_ == (blockNum_ - 1) ? mLastCore_ : mPerCore_;
        nCnt_ = CeilDiv(numN_, baseN_);
        tailN_ = numN_ - (nCnt_ - 1) * baseN_;

        tailNDtypeAlign_ = CeilAlign(tailN_, BLOCK_SIZE / sizeof(T_X));
        baseNB8Align_ = CeilAlign(baseN_, B8_BLOCK_NUM);
        baseNB32Align_ = CeilAlign(baseN_, B32_BLOCK_NUM);
        uint64_t reduceSumBufLen = baseNReduceAlign_ / (REDUCE_VREG_PER_REPEAT * V_LENGTH);
        reduceSumBufAlign_ = CeilAlign(reduceSumBufLen, B32_BLOCK_NUM);
    }

    __aicore__ inline void InitBuffer(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooathScale1,
                                      GM_ADDR smooathScale2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR y3,
                                      GM_ADDR y4, GM_ADDR x, GM_ADDR scale1, GM_ADDR scale2)
    {
        uint64_t gmOffset = blockIdx_ * mPerCore_ * numN_;
        uint64_t gmLen = mCore_ * numN_;
        uint64_t scalesGmOffset = blockIdx_ * mPerCore_;
        x1Gm_.SetGlobalBuffer((__gm__ T_X*)x1 + gmOffset, gmLen);
        x2Gm_.SetGlobalBuffer((__gm__ T_X*)x2 + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_X*)gamma, numN_);
        if (hasBeta_) {
            betaGm_.SetGlobalBuffer((__gm__ T_X*)beta, numN_);
        }
        uint64_t yGmOffset = gmOffset;
        uint64_t yGmLen = gmLen;
        if constexpr (IsSameType<T_Y, int4b_t>::value) {
            yGmOffset = yGmOffset >> 1;
            yGmLen = yGmLen >> 1;
        }
        if (outQuant1Flag_) {
            y1Gm_.SetGlobalBuffer((__gm__ yCopyDtype*)y1 + yGmOffset, yGmLen);
            scale1Gm_.SetGlobalBuffer((__gm__ float*)scale1 + scalesGmOffset, mCore_);
        }
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + gmOffset, gmLen);
        if (hasSmoothScale1_) {
            smoothScale1Gm_.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smooathScale1, numN_);
        }
        if (hasSmoothScale2_) {
            smoothScale2Gm_.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smooathScale2, numN_);
        }
        if (outQuant2Flag_) {
            y2Gm_.SetGlobalBuffer((__gm__ yCopyDtype*)y2 + yGmOffset, yGmLen);
            scale2Gm_.SetGlobalBuffer((__gm__ float*)scale2 + scalesGmOffset, mCore_);
        }
        if constexpr (Y3_MODE) {
            y3Gm_.SetGlobalBuffer((__gm__ float*)y3 + gmOffset, gmLen);
        }
        if constexpr (Y4_MODE) {
            y4Gm_.SetGlobalBuffer((__gm__ T_X*)y4 + gmOffset, gmLen);
        }

        uint64_t ubFactorQuant = CeilAlign(baseN_, BLOCK_SIZE / sizeof(T_SMOOTH_SCALE));
        uint64_t ubFactorRstd = B32_BLOCK_NUM;
        pipe_->InitBuffer(inQueueInputs_, 1, CONST_FACTOR_2 * baseNReduceAlign_ * sizeof(T_X));
        pipe_->InitBuffer(outQueueX_, 1, baseNReduceAlign_ * sizeof(T_X));
        pipe_->InitBuffer(inQueueGamma_, 1, baseNDtypeAlign_ * sizeof(T_X));
        if (hasBeta_) {
            pipe_->InitBuffer(inQueueBeta_, 1, baseNDtypeAlign_ * sizeof(T_X));
        }
        if (outQuant1Flag_) {
            pipe_->InitBuffer(outQueueY1_, 1, baseNB8Align_ * sizeof(yCopyDtype));
            pipe_->InitBuffer(outQueueScale1_, 1, ubFactorRstd * sizeof(float));
        }
        if (hasSmoothScale1_) {
            pipe_->InitBuffer(inQueueSmoothScale1_, 1, ubFactorQuant * sizeof(T_SMOOTH_SCALE));
        }
        if (hasSmoothScale2_) {
            pipe_->InitBuffer(inQueueSmoothScale2_, 1, ubFactorQuant * sizeof(T_SMOOTH_SCALE));
        }
        if (outQuant2Flag_) {
            pipe_->InitBuffer(outQueueY2_, 1, baseNB8Align_ * sizeof(yCopyDtype));
            pipe_->InitBuffer(outQueueScale2_, 1, ubFactorRstd * sizeof(float));
        }

        pipe_->InitBuffer(xOutTmpBuf_, baseNReduceAlign_ * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, ubFactorRstd * sizeof(float));
        pipe_->InitBuffer(reduceSumBuf_, reduceSumBufAlign_ * sizeof(float));
        pipe_->InitBuffer(level1Buf_, RmsNorm::ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level2Buf_, RmsNorm::ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level3Buf_, RmsNorm::ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(tempBuf_, V_LENGTH * sizeof(float));
        if constexpr (Y3_MODE) {
            pipe_->InitBuffer(outQueueY3_, 1, baseNB32Align_ * sizeof(float));
        }
        if constexpr (Y4_MODE) {
            pipe_->InitBuffer(outQueueY4_, 1, baseNDtypeAlign_ * sizeof(T_X));
        }
    }

    __aicore__ inline void Process()
    {
        uint64_t powerMain = powerSplit_ * powerLoop_;
        uint64_t powerTail = numN_ - powerMain;
        uint64_t powerTailLoop = powerTail / powerSplit_;
        uint64_t powerTailTail = powerTail % powerSplit_;
        uint64_t masterLoop = powerTailTail != 0 ? 1 : 0;
        masterLoop = powerLoop_ - powerTailLoop - masterLoop;
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();

        for (uint64_t mIdx = 0; mIdx < mCore_; mIdx++) {
            uint64_t xGmOffset = mIdx * numN_;

            LocalTensor<float> scale1Local;
            LocalTensor<float> scale2Local;
            if (outQuant1Flag_) {
                scale1Local = outQueueScale1_.AllocTensor<float>();
                Duplicate(scale1Local, 0.0f, B32_BLOCK_NUM);
            }
            if (outQuant2Flag_) {
                scale2Local = outQueueScale2_.AllocTensor<float>();
                Duplicate(scale2Local, 0.0f, B32_BLOCK_NUM);
            }
            // Process rstd & Copy out xOut(x1+x2)
            SubProcessRstd<true>(rstdLocal, 0, xGmOffset, masterLoop, powerTailLoop, powerTailTail, avgFactor_,
                                 epsilon_);
            // Recompute residuals; single-output mode also caches one quantization row.
            SetOverflowMode<T_Y>(0);
            SubProcessQuant<false>(scale1Local, scale2Local, rstdLocal, mIdx);
            // Process scale
            PipeBarrier<PIPE_V>();
            SubProcessScale(scale1Local, scale2Local);
            // Copy out y
            PipeBarrier<PIPE_V>();
            if (useQuantCache_) {
                SubProcessCachedY(outQuant1Flag_ ? scale1Local : scale2Local, mIdx);
            } else {
                SubProcessQuant<true>(scale1Local, scale2Local, rstdLocal, mIdx);
            }
            SetOverflowMode<T_Y>(oriOverflowMode_);
            // Copy out scale
            if (outQuant1Flag_) {
                outQueueScale1_.EnQue<float>(scale1Local);
                CopyOutScale(scale1Gm_, outQueueScale1_, mIdx, 1);
            }
            if (outQuant2Flag_) {
                outQueueScale2_.EnQue<float>(scale2Local);
                CopyOutScale(scale2Gm_, outQueueScale2_, mIdx, 1);
            }
        }
    }

private:
    __aicore__ inline void CopyInInputs(uint64_t gmOffset, uint32_t count, uint32_t rightPadding)
    {
        // One queue event covers both inputs; each half keeps the original aligned capacity.
        auto inputs = inQueueInputs_.AllocTensor<T_X>();
        DataCopyPadExtParams<T_X> padParams{true, 0, static_cast<uint8_t>(rightPadding), static_cast<T_X>(0.0)};
        RmsNorm::DataCopyImpl<T_X>(inputs, x1Gm_[gmOffset], 1, count, 0, 0, padParams);
        RmsNorm::DataCopyImpl<T_X>(inputs[baseNReduceAlign_], x2Gm_[gmOffset], 1, count, 0, 0, padParams);
        inQueueInputs_.EnQue(inputs);
    }

    __aicore__ inline void CopyInGamma(uint64_t gmOffset, uint64_t blockLen)
    {
        LocalTensor<T_X> gammaLocal = inQueueGamma_.AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(gammaLocal, gammaGm_[gmOffset], 1, blockLen);
        inQueueGamma_.EnQue(gammaLocal);
    }

    __aicore__ inline void CopyInQuant(uint64_t gmOffset, uint64_t blockLen)
    {
        if (hasSmoothScale1_) {
            LocalTensor<T_SMOOTH_SCALE> smoothScale1Local = inQueueSmoothScale1_.AllocTensor<T_SMOOTH_SCALE>();
            RmsNorm::DataCopyImpl<T_SMOOTH_SCALE>(smoothScale1Local, smoothScale1Gm_[gmOffset], 1, blockLen);
            inQueueSmoothScale1_.EnQue(smoothScale1Local);
        }
        if (hasSmoothScale2_) {
            LocalTensor<T_SMOOTH_SCALE> smoothScale2Local = inQueueSmoothScale2_.AllocTensor<T_SMOOTH_SCALE>();
            RmsNorm::DataCopyImpl<T_SMOOTH_SCALE>(smoothScale2Local, smoothScale2Gm_[gmOffset], 1, blockLen);
            inQueueSmoothScale2_.EnQue(smoothScale2Local);
        }
    }

    __aicore__ inline void CopyInBeta(uint64_t gmOffset, uint64_t blockLen)
    {
        LocalTensor<T_X> betaLocal = inQueueBeta_.AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(betaLocal, betaGm_[gmOffset], 1, blockLen);
        inQueueBeta_.EnQue(betaLocal);
    }

    /**
     * @brief Copy in xGm_[srcGmOffset:srcGmOffset+count] and reduce to dst[dstOffset].
     */
    __aicore__ inline void ComputeFormerHandle(LocalTensor<float>& dstLocal, uint64_t srcGmOffset, uint64_t dstOffset,
                                               uint32_t count, uint32_t powerSplit)
    {
        LocalTensor<float> xOutTmpLocal = xOutTmpBuf_.Get<float>();
        uint32_t calCount = Aligned((uint64_t)(count * sizeof(T_X)), BLOCK_SIZE) / sizeof(T_X);
        CopyInInputs(srcGmOffset, count, calCount - count);
        LocalTensor<T_X> x1Local = inQueueInputs_.DeQue<T_X>();
        LocalTensor<T_X> x2Local = x1Local[baseNReduceAlign_];

        LocalTensor<float> workLocal = reduceSumBuf_.Get<float>();
        uint32_t calNum = Aligned((uint64_t)(count * sizeof(T_X)), ALIGN_512_FACTOR) / sizeof(T_X);
        uint64_t dupLen = calNum - calCount;
        if (dupLen > 0) {
            Duplicate(x1Local[calCount], (T_X)0.0, dupLen);
            Duplicate(x2Local[calCount], (T_X)0.0, dupLen);
        }

        LocalTensor<T_X> xOutLocal = outQueueX_.AllocTensor<T_X>();
        NormCommon::ReduceSumRstd<T_X, true, false, false>(dstLocal, xOutLocal, xOutTmpLocal, x1Local, x2Local,
                                                           workLocal, dstOffset, calNum, powerSplit);
        outQueueX_.EnQue<T_X>(xOutLocal);
        inQueueInputs_.FreeTensor(x1Local);

        CopyOutX(xGm_, outQueueX_, srcGmOffset, count);
    }

    template <bool IS_RSTD>
    __aicore__ inline void SubProcessRstd(LocalTensor<float> dstLocal, uint64_t position, uint64_t curRow,
                                          uint64_t masterLoop, uint64_t tailLoop, uint64_t tail, float avgFactor = 1.0f,
                                          float epsilon = 0.0f)
    {
        uint64_t offset{curRow};
        uint32_t level1{0};
        uint32_t level2{0};
        uint32_t level3{0};
        LocalTensor<float> level1Local = level1Buf_.Get<float>();
        LocalTensor<float> level2Local = level2Buf_.Get<float>();
        LocalTensor<float> level3Local = level3Buf_.Get<float>();
        LocalTensor<float> tempLocal = tempBuf_.Get<float>();
        Duplicate(level1Local, (float)0.0, RmsNorm::ONCE_VECTOR_SIZE);
        Duplicate(level2Local, (float)0.0, RmsNorm::ONCE_VECTOR_SIZE);
        Duplicate(level3Local, (float)0.0, RmsNorm::ONCE_VECTOR_SIZE);
        // Stage1: Cal TailLoop
        // Use TailBlock as MainBlock and reduce 2 nearby Mainblock twice.
        for (uint32_t repeat = 0; repeat < tailLoop; repeat++) {
            // Tail
            ComputeFormerHandle(tempLocal, offset, 0, powerSplit_, powerSplit_);
            offset += powerSplit_;

            // Main
            ComputeFormerHandle(tempLocal, offset, 1, powerSplit_, powerSplit_);
            offset += powerSplit_;

            RmsNorm::ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
            level1 += 1;
            RmsNorm::ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
        }
        // Stage2: Cal TailTail
        // Use TailBlock as MainBlock and reduce 2 nearby Mainblock twice.
        uint64_t powerSplitHalf = powerSplit_ / CONST_FACTOR_2;
        if (tail > 0 && tail <= powerSplitHalf) {
            // Tail
            ComputeFormerHandle(tempLocal, offset, 0, powerSplitHalf + tail, powerSplitHalf);
            offset += powerSplitHalf + tail;

            // Main
            ComputeFormerHandle(tempLocal, offset, 1, powerSplitHalf, powerSplitHalf);
            offset += powerSplitHalf;

        } else if (tail > powerSplitHalf) {
            // Half Main & Half Tail
            ComputeFormerHandle(tempLocal, offset, 0, powerSplit_, powerSplit_);
            offset += powerSplit_;

            // Other Tail
            ComputeFormerHandle(tempLocal, offset, 1, tail, powerSplitHalf);
            offset += tail;
        }
        if (tail > 0) {
            RmsNorm::ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
            level1 += 1;
            RmsNorm::ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
        }
        // Stage3: Cal MasterLoop
        for (uint32_t repeat = 0; repeat < masterLoop; repeat++) {
            ComputeFormerHandle(level1Local, offset, level1, powerSplit_, powerSplit_);
            offset += powerSplit_;

            level1 += 1;
            RmsNorm::ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
        }
        ComputeMultiLevelRstd<IS_RSTD>(dstLocal, position, level1Local, level2Local, level3Local, level1, level2,
                                       avgFactor, epsilon);
    }

    template <bool FINAL_PASS>
    __aicore__ inline void SubProcessQuant(LocalTensor<float>& scale1Local, LocalTensor<float>& scale2Local,
                                           LocalTensor<float>& rstdLocal, uint64_t mIdx)
    {
        if constexpr (FINAL_PASS) {
            SubProcessQuantImpl<true, false>(scale1Local, scale2Local, rstdLocal, mIdx);
        } else {
            if (fuseResidual_) {
                SubProcessQuantImpl<false, true>(scale1Local, scale2Local, rstdLocal, mIdx);
            } else {
                SubProcessQuantImpl<false, false>(scale1Local, scale2Local, rstdLocal, mIdx);
            }
        }
    }

    template <bool FINAL_PASS, bool FUSE_RESIDUAL>
    __aicore__ inline void SubProcessQuantImpl(LocalTensor<float>& scale1Local, LocalTensor<float>& scale2Local,
                                               LocalTensor<float>& rstdLocal, uint64_t mIdx)
    {
        LocalTensor<float> residual = xOutTmpBuf_.Get<float>();
        for (uint32_t nIdx = 0; nIdx < nCnt_; nIdx++) {
            uint32_t realN = (nIdx == nCnt_ - 1) ? tailN_ : baseN_;
            uint64_t gmOffset = mIdx * numN_ + nIdx * baseN_;
            uint32_t alignedN = CeilAlign<uint32_t>(realN, BLOCK_SIZE / sizeof(T_X));
            CopyInInputs(gmOffset, realN, alignedN - realN);
            CopyInGamma(nIdx * baseN_, realN);
            CopyInQuant(nIdx * baseN_, realN);
            if (hasBeta_) {
                CopyInBeta(nIdx * baseN_, realN);
            }
            LocalTensor<T_X> x1Local = inQueueInputs_.DeQue<T_X>();
            LocalTensor<T_X> x2Local = x1Local[baseNReduceAlign_];

            // Single-output quantization fuses the add and caches its FP32 result.
            // Keep the original overflow mode for the residual before FP8 quantization.
            if constexpr (!FUSE_RESIDUAL) {
                if (oriOverflowMode_ != 0) {
                    PipeBarrier<PIPE_V>();
                    SetOverflowMode<T_Y>(oriOverflowMode_);
                }
                RecomputeSplitResidual(residual, x1Local, x2Local, realN);
                PipeBarrier<PIPE_V>();
                if (oriOverflowMode_ != 0) {
                    SetOverflowMode<T_Y>(0);
                }
                // The quantization VF now reads only residual; allow the next input copy to overlap it.
                inQueueInputs_.FreeTensor(x1Local);
            }

            // Residual recomputation needs no parameters and can overlap their MTE2 copies.
            LocalTensor<T_X> gammaLocal = inQueueGamma_.DeQue<T_X>();
            LocalTensor<T_X> betaLocal, smooth1Local, smooth2Local;
            if (hasBeta_) {
                betaLocal = inQueueBeta_.DeQue<T_X>();
            }
            if (hasSmoothScale1_) {
                smooth1Local = inQueueSmoothScale1_.DeQue<T_X>();
            }
            if (hasSmoothScale2_) {
                smooth2Local = inQueueSmoothScale2_.DeQue<T_X>();
            }

            LocalTensor<yCopyDtype> y1Local, y2Local;
            LocalTensor<float> y3Local;
            LocalTensor<T_X> y4Local;
            if constexpr (FINAL_PASS) {
                if (outQuant1Flag_) {
                    y1Local = outQueueY1_.AllocTensor<yCopyDtype>();
                }
                if (outQuant2Flag_) {
                    y2Local = outQueueY2_.AllocTensor<yCopyDtype>();
                }
            } else {
                if constexpr (Y3_MODE) {
                    y3Local = outQueueY3_.AllocTensor<float>();
                }
                if constexpr (Y4_MODE) {
                    y4Local = outQueueY4_.AllocTensor<T_X>();
                }
            }
            // Fused residuals always use the single-output cache path.
            if constexpr (FUSE_RESIDUAL) {
                DispatchSplitQuant<FINAL_PASS, false, true, true>(
                    residual, rstdLocal, gammaLocal, betaLocal, outQuant1Flag_ ? smooth1Local : smooth2Local,
                    smooth2Local, outQuant1Flag_ ? scale1Local : scale2Local, scale2Local,
                    outQuant1Flag_ ? y1Local : y2Local, y2Local, y3Local, y4Local, realN,
                    outQuant1Flag_ ? hasSmoothScale1_ : hasSmoothScale2_, false, x1Local, x2Local);
            } else if (outQuant1Flag_ && outQuant2Flag_) {
                DispatchSplitQuant<FINAL_PASS, true, false, false>(
                    residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local, scale1Local, scale2Local,
                    y1Local, y2Local, y3Local, y4Local, realN, hasSmoothScale1_, hasSmoothScale2_, x1Local, x2Local);
            } else {
                DispatchSplitQuant<FINAL_PASS, false, true, false>(
                    residual, rstdLocal, gammaLocal, betaLocal, outQuant1Flag_ ? smooth1Local : smooth2Local,
                    smooth2Local, outQuant1Flag_ ? scale1Local : scale2Local, scale2Local,
                    outQuant1Flag_ ? y1Local : y2Local, y2Local, y3Local, y4Local, realN,
                    outQuant1Flag_ ? hasSmoothScale1_ : hasSmoothScale2_, false, x1Local, x2Local);
            }
            if constexpr (FUSE_RESIDUAL) {
                inQueueInputs_.FreeTensor(x1Local);
            }
            if constexpr (!FINAL_PASS) {
                if (useQuantCache_) {
                    auto eventVMTE3 = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_MTE3));
                    auto eventMTE3V = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE3_V));
                    SetFlag<HardEvent::V_MTE3>(eventVMTE3);
                    WaitFlag<HardEvent::V_MTE3>(eventVMTE3);
                    RmsNorm::DataCopyImpl<float>(quantCacheGm_[nIdx * baseN_], residual, 1, realN);
                    SetFlag<HardEvent::MTE3_V>(eventMTE3V);
                    WaitFlag<HardEvent::MTE3_V>(eventMTE3V);
                }
            }
            inQueueGamma_.FreeTensor(gammaLocal);
            if (hasBeta_) {
                inQueueBeta_.FreeTensor(betaLocal);
            }
            if (hasSmoothScale1_) {
                inQueueSmoothScale1_.FreeTensor(smooth1Local);
            }
            if (hasSmoothScale2_) {
                inQueueSmoothScale2_.FreeTensor(smooth2Local);
            }
            if constexpr (FINAL_PASS) {
                uint32_t copyN = realN;
                if constexpr (IsSameType<T_Y, int4b_t>::value) {
                    gmOffset >>= 1;
                    copyN >>= 1;
                }
                if (outQuant1Flag_) {
                    outQueueY1_.EnQue<yCopyDtype>(y1Local);
                    CopyOutY(y1Gm_, outQueueY1_, gmOffset, copyN);
                }
                if (outQuant2Flag_) {
                    outQueueY2_.EnQue<yCopyDtype>(y2Local);
                    CopyOutY(y2Gm_, outQueueY2_, gmOffset, copyN);
                }
            } else {
                if constexpr (Y3_MODE) {
                    outQueueY3_.EnQue<float>(y3Local);
                    CopyOutY<float>(y3Gm_, outQueueY3_, gmOffset, realN);
                }
                if constexpr (Y4_MODE) {
                    outQueueY4_.EnQue<T_X>(y4Local);
                    CopyOutY<T_X>(y4Gm_, outQueueY4_, gmOffset, realN);
                }
            }
        }
    }

    template <bool FINAL_PASS, bool DUAL_OUT, bool CACHE_QUANT, bool FUSED_ADD>
    __aicore__ inline void DispatchSplitQuant(LocalTensor<float>& residual, LocalTensor<float>& rstdLocal,
                                              LocalTensor<T_X>& gammaLocal, LocalTensor<T_X>& betaLocal,
                                              LocalTensor<T_X>& smooth1Local, LocalTensor<T_X>& smooth2Local,
                                              LocalTensor<float>& scale1Local, LocalTensor<float>& scale2Local,
                                              LocalTensor<yCopyDtype>& y1Local, LocalTensor<yCopyDtype>& y2Local,
                                              LocalTensor<float>& y3Local, LocalTensor<T_X>& y4Local, uint32_t realN,
                                              bool hasSmooth1, bool hasSmooth2, LocalTensor<T_X>& x1Local,
                                              LocalTensor<T_X>& x2Local)
    {
        if (hasBeta_ && hasSmooth1 && hasSmooth2) {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, true, true,
                              true>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local, scale1Local,
                                    scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local, x2Local);
        } else if (hasBeta_ && hasSmooth1 && !hasSmooth2) {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, true, true,
                              false>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local,
                                     scale1Local, scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local,
                                     x2Local);
        } else if (hasBeta_ && !hasSmooth1 && hasSmooth2) {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, true, false,
                              true>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local, scale1Local,
                                    scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local, x2Local);
        } else if (hasBeta_ && !hasSmooth1 && !hasSmooth2) {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, true, false,
                              false>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local,
                                     scale1Local, scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local,
                                     x2Local);
        } else if (!hasBeta_ && hasSmooth1 && hasSmooth2) {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, false, true,
                              true>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local, scale1Local,
                                    scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local, x2Local);
        } else if (!hasBeta_ && hasSmooth1 && !hasSmooth2) {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, false, true,
                              false>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local,
                                     scale1Local, scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local,
                                     x2Local);
        } else if (!hasBeta_ && !hasSmooth1 && hasSmooth2) {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, false, false,
                              true>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local, scale1Local,
                                    scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local, x2Local);
        } else {
            ComputeSplitQuant<T_X, T_Y, FINAL_PASS, Y3_MODE, Y4_MODE, DUAL_OUT, CACHE_QUANT, FUSED_ADD, false, false,
                              false>(residual, rstdLocal, gammaLocal, betaLocal, smooth1Local, smooth2Local,
                                     scale1Local, scale2Local, y1Local, y2Local, y3Local, y4Local, realN, x1Local,
                                     x2Local);
        }
    }

    __aicore__ inline void SubProcessCachedY(LocalTensor<float>& scaleLocal, uint64_t mIdx)
    {
        auto residual = xOutTmpBuf_.Get<float>();
        for (uint32_t nIdx = 0; nIdx < nCnt_; nIdx++) {
            uint32_t realN = (nIdx == nCnt_ - 1) ? tailN_ : baseN_;
            auto eventVMTE2 = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_MTE2));
            auto eventMTE2V = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::V_MTE2>(eventVMTE2);
            WaitFlag<HardEvent::V_MTE2>(eventVMTE2);
            RmsNorm::DataCopyImpl<float>(residual, quantCacheGm_[nIdx * baseN_], 1, realN);
            SetFlag<HardEvent::MTE2_V>(eventMTE2V);
            WaitFlag<HardEvent::MTE2_V>(eventMTE2V);
            auto& queue = outQuant1Flag_ ? outQueueY1_ : outQueueY2_;
            auto& gm = outQuant1Flag_ ? y1Gm_ : y2Gm_;
            auto yLocal = queue.template AllocTensor<yCopyDtype>();
            ComputeY<T_Y>(yLocal, scaleLocal, residual, 0, realN);
            queue.template EnQue<yCopyDtype>(yLocal);
            uint64_t gmOffset = mIdx * numN_ + nIdx * baseN_;
            if constexpr (IsSameType<T_Y, int4b_t>::value) {
                gmOffset >>= 1;
                realN >>= 1;
            }
            CopyOutY(gm, queue, gmOffset, realN);
        }
    }

    __aicore__ inline void SubProcessScale(LocalTensor<float>& scale1Local, LocalTensor<float>& scale2Local)
    {
        if (outQuant1Flag_) {
            ComputeScale<T_Y>(scale1Local, 0);
        }
        if (outQuant2Flag_) {
            ComputeScale<T_Y>(scale2Local, 0);
        }
    }

private:
    TPipe* pipe_ = nullptr;
    // GM Buffer
    GlobalTensor<float> quantCacheGm_;
    GlobalTensor<float> scale1Gm_;
    GlobalTensor<float> scale2Gm_;
    GlobalTensor<T_X> x1Gm_;
    GlobalTensor<T_X> x2Gm_;
    GlobalTensor<T_X> gammaGm_;
    GlobalTensor<T_X> betaGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_SMOOTH_SCALE> smoothScale1Gm_;
    GlobalTensor<T_SMOOTH_SCALE> smoothScale2Gm_;
    GlobalTensor<yCopyDtype> y1Gm_;
    GlobalTensor<yCopyDtype> y2Gm_;
    GlobalTensor<float> y3Gm_;
    GlobalTensor<T_X> y4Gm_;

    // UB Buffer
    TQue<QuePosition::VECIN, 1> inQueueInputs_;
    TQue<QuePosition::VECIN, 1> inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;
    TQue<QuePosition::VECIN, 1> inQueueSmoothScale1_;
    TQue<QuePosition::VECIN, 1> inQueueSmoothScale2_;
    TQue<QuePosition::VECOUT, 1> outQueueY1_;
    TQue<QuePosition::VECOUT, 1> outQueueY2_;
    TQue<QuePosition::VECOUT, 1> outQueueY3_;
    TQue<QuePosition::VECOUT, 1> outQueueY4_;
    TQue<QuePosition::VECOUT, 1> outQueueX_;
    TQue<QuePosition::VECOUT, 1> outQueueScale1_;
    TQue<QuePosition::VECOUT, 1> outQueueScale2_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> reduceSumBuf_;
    TBuf<TPosition::VECCALC> level1Buf_;
    TBuf<TPosition::VECCALC> level2Buf_;
    TBuf<TPosition::VECCALC> level3Buf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    TBuf<TPosition::VECCALC> xOutTmpBuf_;

    // Tiling data
    uint64_t numN_{0};
    uint64_t numM_{0};
    uint64_t baseM_{0};
    uint64_t baseN_{0};
    uint64_t baseNDtypeAlign_{0};
    uint64_t tailNDtypeAlign_{0};
    uint64_t baseNReduceAlign_{0};
    uint64_t reduceSumBufAlign_{0};
    uint64_t powerSplit_{0};
    uint64_t powerLoop_{0};
    uint64_t mPerCore_{0};
    uint64_t mLastCore_{0};
    float epsilon_{0};
    float avgFactor_{0};
    bool hasSmoothScale1_{false};
    bool hasSmoothScale2_{false};
    bool hasBeta_{false};
    bool useQuantCache_{false};
    bool fuseResidual_{false};
    uint32_t outQuant1Flag_{1};
    uint32_t outQuant2Flag_{0};
    // Platform
    int64_t blockIdx_{0};
    int64_t blockNum_{0};
    // Cal params
    uint64_t mCore_;
    uint64_t nCnt_;
    uint64_t tailN_;
    uint64_t baseNB8Align_;
    uint64_t baseNB32Align_;
    // Other
    int64_t oriOverflowMode_{0};
};
} // namespace AddRmsNormDynamicQuant
#endif // _ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPILT_REDUCE_H_
