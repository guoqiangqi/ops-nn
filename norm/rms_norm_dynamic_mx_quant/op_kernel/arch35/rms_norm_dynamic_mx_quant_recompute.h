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
 * \file rms_norm_dynamic_mx_quant_recompute.h
 * \brief RmsNormDynamicMxQuant recompute template (TilingKey=20000/30000)
 *
 * 执行流程：
 *   第一遍：按行遍历 x，分块计算 sum(x^2)，ub 内二分归约 + ub 间树形缓存合并
 *   第二步：CalculateRstd -> rstd = 1/sqrt(mean(x^2) + eps)
 *   第三步：重新搬入 x / gamma [/ beta]，计算 norm 结果
 *   第四步：ComputeMxQuantAndOutput -> 动态 MX 量化并输出 y / mxscale [/ rstd]
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_RECOMPUTE_H
#define RMS_NORM_DYNAMIC_MX_QUANT_RECOMPUTE_H

#include "rms_norm_dynamic_mx_quant_common.h"

namespace RmsNormDynamicMxQuantNs {

using namespace AscendC;
using namespace AscendC::MicroAPI;

// 每个 cache slot 占用的 float 个数（对齐到 UB block）
constexpr int64_t RECOMPUTE_CACHE_SLOT_FP32 = UB_BLOCK_SIZE / sizeof(float);

template <typename T_X, typename T_GAMMA, typename T_Y, bool isOptimizeMode = false>
class RmsNormDynamicMxQuantRecompute {
public:
    __aicore__ inline RmsNormDynamicMxQuantRecompute(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mxScale, GM_ADDR rstd,
        const RmsNormDynamicMxQuantRecomputeTilingData* tilingData)
    {
        tilingData_ = tilingData;
        blockIdx_ = GetBlockIdx();

#if (__NPU_ARCH__ == 3510)
        oriOverflowMode_ = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

        // tiling params
        numM_ = tilingData_->numM;
        numN_ = tilingData_->numN;
        baseM_ = tilingData_->baseM;
        baseN_ = tilingData_->baseN;
        mPerCore_ = tilingData_->mPerCore;
        mLastCore_ = tilingData_->mLastCore;
        mTailCores_ = tilingData_->mTailCores;
        nUbLoops_ = tilingData_->nUbLoops;
        binAddQuotient_ = tilingData_->binAddQuotient;
        powerSplit_ = tilingData_->powerSplit;
        mainFoldCount_ = tilingData_->mainFoldCount;
        foldTail_ = tilingData_->foldTail;

        // 当前核处理行数
        int64_t usedTailCores = (blockIdx_ < mTailCores_) ? blockIdx_ : mTailCores_;
        int64_t xBlockRowOffset = blockIdx_ * mPerCore_ + usedTailCores;
        mCurCore_ = (blockIdx_ < mTailCores_) ? (mPerCore_ + 1) : mPerCore_;
        xGmBlockOffset_ = xBlockRowOffset * numN_;
        rstdGmBlockOffset_ = xBlockRowOffset;
        scaleGmBlockOffset_ = xBlockRowOffset * tilingData_->nMxblockNumAlignedTwo;

        // ub 间二分累加结果 cache slot id
        resultCacheId_ = GetCacheId(powerSplit_ - 1);

        // GM 初始化
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, numN_);
        betaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)beta, numN_);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + xGmBlockOffset_, mCurCore_ * numN_);
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd, mCurCore_);
        mxScaleGm_.SetGlobalBuffer(
            (__gm__ uint8_t*)mxScale + scaleGmBlockOffset_, mCurCore_ * tilingData_->nMxblockNumAlignedTwo);

        int64_t yGmBlockOffset = xGmBlockOffset_;
        int64_t yLen = mCurCore_ * numN_;
        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            yGmBlockOffset /= DIGIT_TWO;
            yLen /= DIGIT_TWO;
        }
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + yGmBlockOffset, yLen);

        // ---------- UB buffer 初始化 ----------

        // gamma / beta（分块拷贝，双 buffer）
        int64_t gammaBufSize = ops::CeilAlign(static_cast<int64_t>(baseN_ * sizeof(T_GAMMA)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(gammaInQueue_, DOUBLE_BUFFER, gammaBufSize);
        if (tilingData_->hasInputBeta) {
            pipe_->InitBuffer(betaInQueue_, DOUBLE_BUFFER, gammaBufSize);
        }

        // 第一遍：x 分块搬入（二分累加阶段，双 buffer）
        int64_t xBufSize = ops::CeilAlign(static_cast<int64_t>(baseN_ * sizeof(T_X)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(xInQueue_, DOUBLE_BUFFER, xBufSize);
        pipe_->InitBuffer(xFoldInQueue_, DOUBLE_BUFFER, xBufSize);

        // x 转 fp32 临时 buffer
        int64_t xFp32TmpBufSize = ops::CeilAlign(static_cast<int64_t>(baseN_ * sizeof(float)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(xFp32TmpBuf_, xFp32TmpBufSize);

        // 二分 add 临时 buffer（两个向量寄存器长度的 fp32）
        int64_t binaryAddBufSize =
            ops::CeilAlign(static_cast<int64_t>(VL_FP32 * NUM_TWO * sizeof(float)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(binaryAddBuf_, binaryAddBufSize);

        // ub 间二分 cache buffer：(resultCacheId_ + 1) 个 slot
        int64_t cacheBufSize = ops::CeilAlign(
            static_cast<int64_t>((resultCacheId_ + 1) * RECOMPUTE_CACHE_SLOT_FP32 * sizeof(float)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(cacheBuf_, cacheBufSize);

        // rstd buffer（一个 baseM batch 的行数）
        int64_t rstdBufSize = ops::CeilAlign(static_cast<int64_t>(baseM_ * sizeof(float)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(rstdBuf_, rstdBufSize);

        // rstd 输出 queue（双 buffer，可选）
        if (tilingData_->hasOutputRstd) {
            pipe_->InitBuffer(rstdOutQueue_, DOUBLE_BUFFER, rstdBufSize);
        }

        // 第三步：norm 中间结果（baseN_ 个元素，单行分块）
        int64_t normOutBufSize = ops::CeilAlign(static_cast<int64_t>(baseN_ * sizeof(T_X)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(normOutBuffer_, normOutBufSize);

        // 量化 scale 相关 buffer
        int64_t scaleBufSize =
            ops::CeilAlign(static_cast<int64_t>(tilingData_->nMxblockNumAlignedTwo * sizeof(T_X)), UB_BLOCK_SIZE);
        pipe_->InitBuffer(maxExpBuffer_, scaleBufSize);
        pipe_->InitBuffer(maxhalfScaleBuffer_, scaleBufSize);
        if (tilingData_->needPadScale) {
            pipe_->InitBuffer(scaleOutTmpBuffer_, scaleBufSize);
        }
        pipe_->InitBuffer(scaleOutQueue_, DOUBLE_BUFFER, scaleBufSize);

        // y 输出 buffer（分块大小）
        int64_t yOutBufSize;
        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            yOutBufSize = ops::CeilAlign(static_cast<int64_t>(baseN_ / DIGIT_TWO * sizeof(uint8_t)), UB_BLOCK_SIZE);
        } else {
            yOutBufSize = ops::CeilAlign(static_cast<int64_t>(baseN_ * sizeof(uint8_t)), UB_BLOCK_SIZE);
        }
        pipe_->InitBuffer(yOutQueue_, DOUBLE_BUFFER, yOutBufSize);

        // needPadN 时需要临时 y buffer
        if (tilingData_->needPadN) {
            int64_t yOutTmpBufSize = ops::CeilAlign(static_cast<int64_t>(baseN_ * sizeof(uint8_t)), UB_BLOCK_SIZE);
            pipe_->InitBuffer(yOutTmpBuffer_, yOutTmpBufSize);
        }

        elementAfterReduce_ = Ops::Base::GetVRegSize() / UB_BLOCK_SIZE;
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= static_cast<uint32_t>(tilingData_->usedCoreNum)) {
            return;
        }

        // 按 baseM 分批处理
        int64_t mBatchCnt = ops::CeilDiv(mCurCore_, baseM_);
        for (int64_t batchIdx = 0; batchIdx < mBatchCnt; ++batchIdx) {
            int64_t curM = (batchIdx == mBatchCnt - 1) ? (mCurCore_ - (mBatchCnt - 1) * baseM_) : baseM_;

            // --- 第一遍：逐行计算 sum(x^2) ---
            LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
            for (int64_t rowIdx = 0; rowIdx < curM; ++rowIdx) {
                int64_t rowGmOffset = batchIdx * baseM_ * numN_ + rowIdx * numN_;
                ComputeOneLineXSquareSum(rstdLocal, rowGmOffset, rowIdx);
            }

            // --- 第二步：计算 rstd ---
            CalculateRstd(
                rstdLocal, rstdLocal, static_cast<uint32_t>(curM), tilingData_->avgFactor, tilingData_->epsilon);

            // --- 第三、四步：N轴分块，重新搬入 x，计算 norm + MX quant 输出 ---
            for (int64_t nIdx = 0; nIdx < nUbLoops_; ++nIdx) {
                int64_t curN = (nIdx == nUbLoops_ - 1) ? (numN_ - (nUbLoops_ - 1) * baseN_) : baseN_;
                int64_t nOffset = nIdx * baseN_;

                // 分块拷贝 gamma / beta
                CopyInGammaBeta(nOffset, curN);
                LocalTensor<T_GAMMA> gammaLocal = gammaInQueue_.DeQue<T_GAMMA>();
                LocalTensor<T_GAMMA> betaLocal;
                if (tilingData_->hasInputBeta) {
                    betaLocal = betaInQueue_.DeQue<T_GAMMA>();
                }

                // M轴逐行处理
                for (int64_t rowIdx = 0; rowIdx < curM; ++rowIdx) {
                    int64_t rowGmOffset = batchIdx * baseM_ * numN_ + rowIdx * numN_ + nOffset;
                    ComputeNormAndQuantOneRow(
                        rstdLocal, rowGmOffset, rowIdx, batchIdx, nIdx, gammaLocal, betaLocal, curN, nOffset);
                }

                gammaInQueue_.FreeTensor(gammaLocal);
                if (tilingData_->hasInputBeta) {
                    betaInQueue_.FreeTensor(betaLocal);
                }
            }

            // --- 输出 rstd（可选）---
            if (tilingData_->hasOutputRstd) {
                LocalTensor<float> rstdOutLocal = rstdOutQueue_.AllocTensor<float>();
                DataCopyExtParams copyRstd;
                copyRstd.blockCount = 1;
                copyRstd.blockLen = static_cast<uint32_t>(curM * sizeof(float));
                copyRstd.srcStride = 0;
                copyRstd.dstStride = 0;
                DataCopy(rstdOutLocal, rstdLocal, static_cast<uint32_t>(ops::CeilAlign(curM, UB_BLOCK_SIZE_FP32)));
                rstdOutQueue_.EnQue(rstdOutLocal);
                rstdOutLocal = rstdOutQueue_.DeQue<float>();
                int64_t rstdGmOffset = rstdGmBlockOffset_ + batchIdx * baseM_;
                DataCopyExtParams copyRstdOut;
                copyRstdOut.blockCount = 1;
                copyRstdOut.blockLen = static_cast<uint32_t>(curM * sizeof(float));
                copyRstdOut.srcStride = 0;
                copyRstdOut.dstStride = 0;
                DataCopyPad(rstdGm_[rstdGmOffset], rstdOutLocal, copyRstdOut);
                rstdOutQueue_.FreeTensor(rstdOutLocal);
            }
        }
    }

private:
    // ============================================================
    // 辅助：获取 ub 间二分合并的 cache slot id
    // ============================================================
    __aicore__ inline int64_t GetCacheId(int64_t idx)
    {
        return static_cast<int64_t>(__builtin_popcountll(static_cast<uint64_t>(idx) ^ static_cast<uint64_t>(idx + 1))) -
               1;
    }

    // ============================================================
    // 搬入 gamma / beta（分块拷贝）
    // ============================================================
    __aicore__ inline void CopyInGammaBeta(int64_t offset, int64_t len)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(len * sizeof(T_GAMMA));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T_GAMMA> padParams{false, 0, 0, static_cast<T_GAMMA>(0.0)};

        LocalTensor<T_GAMMA> gammaLocal = gammaInQueue_.AllocTensor<T_GAMMA>();
        DataCopyPad(gammaLocal, gammaGm_[offset], copyParams, padParams);
        gammaInQueue_.EnQue(gammaLocal);

        if (tilingData_->hasInputBeta) {
            LocalTensor<T_GAMMA> betaLocal = betaInQueue_.AllocTensor<T_GAMMA>();
            DataCopyPad(betaLocal, betaGm_[offset], copyParams, padParams);
            betaInQueue_.EnQue(betaLocal);
        }
    }

    // ============================================================
    // 第一遍：计算一行的 sum(x^2)，结果写入 rstdLocal[rowIndex]
    // 采用 ub 间树形二分合并：
    //   对 [0, powerSplit_) 每个块 r：
    //     - 搬入 x[r*baseN_] 这一片
    //     - 若 r < mainFoldCount_：同时搬入 x[(r+powerSplit_)*baseN_]，做平方后两片相加
    //     - 若 r == mainFoldCount_ && foldTail_ > 0：搬入尾部 foldTail_ 个元素做相同操作
    //     - 否则：只对 x[r*baseN_] 平方
    //     - 块内二分归约（CalculateSquareReduceSum）
    //     - UpdateCache 做树形合并
    //   最终从 cache[resultCacheId_] 取出整行 sum(x^2) 写入 rstdLocal[rowIndex]
    // ============================================================
    __aicore__ inline void ComputeOneLineXSquareSum(
        LocalTensor<float>& rstdLocal, int64_t rowGmOffset, int64_t rowIndex)
    {
        LocalTensor<float> cacheLocal = cacheBuf_.Get<float>();
        LocalTensor<float> xFp32Tmp = xFp32TmpBuf_.Get<float>();

        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams xCopyParams;
        xCopyParams.blockCount = 1;
        xCopyParams.srcStride = 0;
        xCopyParams.dstStride = 0;

        for (int64_t r = 0; r < powerSplit_; ++r) {
            int64_t gmOff1 = rowGmOffset + baseN_ * r;
            int64_t gmOff2 = rowGmOffset + baseN_ * (r + powerSplit_);

            // 搬入 x[r*baseN_]
            xCopyParams.blockLen = static_cast<uint32_t>(baseN_ * sizeof(T_X));
            LocalTensor<T_X> xLocal = xInQueue_.AllocTensor<T_X>();
            DataCopyPad(xLocal, xGm_[gmOff1], xCopyParams, padParams);
            xInQueue_.EnQue<T_X>(xLocal);
            xLocal = xInQueue_.DeQue<T_X>();

            if (r < mainFoldCount_) {
                // 完整尾折块
                DataCopyParams xFoldCopy = xCopyParams;
                LocalTensor<T_X> xFoldLocal = xFoldInQueue_.AllocTensor<T_X>();
                DataCopyPad(xFoldLocal, xGm_[gmOff2], xFoldCopy, padParams);
                xFoldInQueue_.EnQue<T_X>(xFoldLocal);
                xFoldLocal = xFoldInQueue_.DeQue<T_X>();
                FoldBlockVF(xLocal, xFoldLocal, xFp32Tmp, static_cast<uint32_t>(baseN_), static_cast<uint32_t>(baseN_));
                xFoldInQueue_.FreeTensor(xFoldLocal);
            } else if (r == mainFoldCount_ && foldTail_ > 0) {
                // 尾部非整块
                DataCopyParams xFoldCopy;
                xFoldCopy.blockCount = 1;
                xFoldCopy.blockLen = static_cast<uint32_t>(foldTail_ * sizeof(T_X));
                xFoldCopy.srcStride = 0;
                xFoldCopy.dstStride = 0;
                LocalTensor<T_X> xFoldLocal = xFoldInQueue_.AllocTensor<T_X>();
                DataCopyPad(xFoldLocal, xGm_[gmOff2], xFoldCopy, padParams);
                xFoldInQueue_.EnQue<T_X>(xFoldLocal);
                xFoldLocal = xFoldInQueue_.DeQue<T_X>();
                FoldBlockVF(
                    xLocal, xFoldLocal, xFp32Tmp, static_cast<uint32_t>(foldTail_), static_cast<uint32_t>(baseN_));
                xFoldInQueue_.FreeTensor(xFoldLocal);
            } else {
                // 无尾折，只对本块平方
                CastAndSquare(xLocal, xFp32Tmp, static_cast<uint32_t>(baseN_));
            }

            // 块内二分归约
            CalculateSquareReduceSum(xFp32Tmp, xFp32Tmp, static_cast<uint32_t>(baseN_));

            // 树形 cache 合并
            int64_t cacheId = GetCacheId(r);
            UpdateCache(cacheLocal, xFp32Tmp, cacheId);

            xInQueue_.FreeTensor(xLocal);
        }

        // 从 cache 取出整行结果写入 rstdLocal[rowIndex]
        __local_mem__ float* dstPtr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* cachePtr =
            (__local_mem__ float*)cacheLocal.GetPhyAddr() + resultCacheId_ * RECOMPUTE_CACHE_SLOT_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> a;
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            DataCopy<float, LoadDist::DIST_NORM>(a, cachePtr);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + rowIndex, a, pregOne);
        }
    }

    // ============================================================
    // 将 x 转 fp32 并平方，结果存入 xFp32Tmp
    // ============================================================
    __aicore__ inline void CastAndSquare(LocalTensor<T_X>& xLocal, LocalTensor<float>& xFp32Tmp, uint32_t count)
    {
        __local_mem__ T_X* xAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ float* dstAddr = (__local_mem__ float*)xFp32Tmp.GetPhyAddr();
        uint16_t loops = static_cast<uint16_t>((count + VL_FP32 - 1) / VL_FP32);
        uint32_t sreg = count;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loops; ++i) {
                pregLoop = UpdateMask<float>(sreg);
                LoadTensorForDtypeT(xAddr, xReg, pregFull, i * VL_FP32);
                Mul(xReg, xReg, xReg, pregLoop);
                DataCopy<float, StoreDist::DIST_NORM_B32>(dstAddr + i * VL_FP32, xReg, pregFull);
            }
        }
    }

    // ============================================================
    // FoldBlockVF：将两块 x 分别平方后相加，结果存入 xFp32Tmp
    //   主块 count 个元素，尾块 tailCount 个元素
    // ============================================================
    __aicore__ inline void FoldBlockVF(
        LocalTensor<T_X>& xLocal, LocalTensor<T_X>& xFoldLocal, LocalTensor<float>& xFp32Tmp, uint32_t tailCount,
        uint32_t count)
    {
        __local_mem__ T_X* xInUb = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_X* xFoldInUb = (__local_mem__ T_X*)xFoldLocal.GetPhyAddr();
        __local_mem__ float* dstBuf = (__local_mem__ float*)xFp32Tmp.GetPhyAddr();

        uint16_t loops = static_cast<uint16_t>((count + VL_FP32 - 1) / VL_FP32);
        uint16_t tailLoops = static_cast<uint16_t>((tailCount + VL_FP32 - 1) / VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, xFoldReg, sumReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;
            uint32_t sregTail = tailCount;

            // 有尾块的部分：x^2 + xFold^2
            for (uint16_t i = 0; i < tailLoops; ++i) {
                pregLoop = UpdateMask<float>(sregTail);
                uint32_t offset = i * VL_FP32;
                LoadTensorForDtypeT(xInUb, xReg, pregFull, offset);
                LoadTensorForDtypeT(xFoldInUb, xFoldReg, pregLoop, offset);
                Mul(xReg, xReg, xReg, pregFull);
                Mul(xFoldReg, xFoldReg, xFoldReg, pregLoop);
                Add(sumReg, xReg, xFoldReg, pregLoop);
                Select(sumReg, sumReg, xReg, pregLoop); // 超出尾块范围用 xReg^2
                DataCopy<float, StoreDist::DIST_NORM_B32>(dstBuf + offset, sumReg, pregFull);
            }
            // 无尾块的部分：只有 x^2
            for (uint16_t i = tailLoops; i < loops; ++i) {
                uint32_t offset = i * VL_FP32;
                LoadTensorForDtypeT(xInUb, xReg, pregFull, offset);
                Mul(xReg, xReg, xReg, pregFull);
                DataCopy<float, StoreDist::DIST_NORM_B32>(dstBuf + offset, xReg, pregFull);
            }
        }
    }

    // ============================================================
    // UpdateCache：树形合并，将 xFp32Tmp 中的局部和累加进 cache[cacheId]
    // ============================================================
    __aicore__ inline void UpdateCache(LocalTensor<float>& cacheLocal, LocalTensor<float>& srcLocal, int64_t cacheId)
    {
        __local_mem__ float* cacheBase = (__local_mem__ float*)cacheLocal.GetPhyAddr();
        __local_mem__ float* cacheSlot = cacheBase + cacheId * RECOMPUTE_CACHE_SLOT_FP32;
        __local_mem__ float* src = (__local_mem__ float*)srcLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> aReg, bReg;
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            DataCopy<float, LoadDist::DIST_NORM>(aReg, src);
            // 把已有的低层 cache 槽全部累加进来
            for (uint16_t j = 0; j < static_cast<uint16_t>(cacheId); ++j) {
                DataCopy<float, LoadDist::DIST_NORM>(bReg, cacheBase + j * RECOMPUTE_CACHE_SLOT_FP32);
                Add(aReg, aReg, bReg, pregOne);
            }
            DataCopy<float, StoreDist::DIST_NORM>(cacheSlot, aReg, pregOne);
        }
    }

    // ============================================================
    // CalculateSquareReduceSum：块内二分归约，将 xFp32Local 归约为一个标量
    // ============================================================
    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<float>& xFp32Local, LocalTensor<float>& xReduceLocal, uint32_t reduceNum)
    {
        LocalTensor<float> binaryAddTmp = binaryAddBuf_.Get<float>();
        __local_mem__ float* xFp32Ptr = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ float* xReducePtr = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        __local_mem__ float* tmpPtr = (__local_mem__ float*)binaryAddTmp.GetPhyAddr();

        if (reduceNum <= VL_FP32) {
            CalculateReduceSumLessThanVL(xFp32Ptr, xReducePtr, reduceNum);
        } else if (reduceNum <= VL_FP32 + VL_FP32) {
            CalculateReduceSumLessThanTwoVL(xFp32Ptr, xReducePtr, reduceNum);
        } else if (reduceNum <= VL_FP32 * VL_FP32 * NUM_TWO) {
            CalculateReduceSumCommon<1>(xFp32Ptr, xReducePtr, tmpPtr, reduceNum);
        } else {
            CalculateReduceSumCommon<2>(xFp32Ptr, xReducePtr, tmpPtr, reduceNum);
        }
    }

    __aicore__ inline void CalculateReduceSumLessThanVL(
        __local_mem__ float* xPtr, __local_mem__ float* dstPtr, uint32_t num)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x, vMean;
            MaskReg pregLoop = UpdateMask<float>(num);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            LoadTensorForDtypeT(xPtr, x, pregLoop, 0u);
            ReduceSum(vMean, x, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, vMean, pregOne);
        }
    }

    __aicore__ inline void CalculateReduceSumLessThanTwoVL(
        __local_mem__ float* xPtr, __local_mem__ float* dstPtr, uint32_t num)
    {
        uint32_t tail = num - VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> x, xFold, sumReg, vMean;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregTail = UpdateMask<float>(tail);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            LoadTensorForDtypeT(xPtr, x, pregFull, 0u);
            LoadTensorForDtypeT(xPtr + VL_FP32, xFold, pregTail, 0u);
            ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregTail);
            Add(sumReg, x, xFold, pregFull);
            ReduceSum(vMean, sumReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, vMean, pregOne);
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateReduceSumCommon(
        __local_mem__ float* xPtr, __local_mem__ float* dstPtr, __local_mem__ float* tmpPtr, uint32_t reduceNum)
    {
        uint32_t baq = static_cast<uint32_t>(binAddQuotient_);
        uint16_t baqLoop = static_cast<uint16_t>((baq + VL_FP32 - 1) / VL_FP32);
        uint32_t lastNum = baq / VL_FP32;
        uint32_t remainder = reduceNum - baq;
        uint16_t remCeil = static_cast<uint16_t>((remainder + VL_FP32 - 1) / VL_FP32);
        uint16_t remFloor = static_cast<uint16_t>(remainder / VL_FP32);

        __VEC_SCOPE__
        {
            RegTensor<float> x, xFold, sumReg, vMean;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;
            uint32_t sregRem = remainder - remFloor * VL_FP32;

            for (uint16_t r = 0; r < remFloor; ++r) {
                uint32_t off = r * VL_FP32;
                LoadTensorForDtypeT(xPtr, x, pregFull, off);
                LoadTensorForDtypeT(xPtr + baq, xFold, pregFull, off);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + r, vMean, pregOne);
            }
            // 余数部分
            for (uint16_t r = 0; r < static_cast<uint16_t>(remCeil - remFloor); ++r) {
                pregLoop = UpdateMask<float>(sregRem);
                LoadTensorForDtypeT(xPtr + remFloor * VL_FP32, x, pregFull, 0u);
                LoadTensorForDtypeT(xPtr + remFloor * VL_FP32 + baq, xFold, pregLoop, 0u);
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLoop);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + remFloor, vMean, pregOne);
            }
            // baq 前半部分单独归约
            for (uint16_t r = 0; r < static_cast<uint16_t>(baqLoop - remCeil); ++r) {
                LoadTensorForDtypeT(xPtr + remCeil * VL_FP32, x, pregFull, 0u);
                ReduceSum(vMean, x, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + remCeil + r, vMean, pregOne);
            }

            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            if constexpr (LAST_LOOP_NUMS == 1) {
                MaskReg pregLast = UpdateMask<float>(lastNum);
                DataCopy<float, LoadDist::DIST_NORM>(x, tmpPtr);
                ReduceSum(vMean, x, pregLast);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, vMean, pregOne);
            } else {
                lastNum -= VL_FP32;
                MaskReg pregLast = UpdateMask<float>(lastNum);
                DataCopy<float, LoadDist::DIST_NORM>(x, tmpPtr);
                DataCopy<float, LoadDist::DIST_NORM>(xFold, tmpPtr + VL_FP32);
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLast);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, vMean, pregOne);
            }
        }
    }

    // ============================================================
    // CalculateRstd：rstd = 1 / sqrt(mean(x^2) + eps)，牛顿迭代精化
    // ============================================================
    __aicore__ inline void CalculateRstd(
        LocalTensor<float>& xReduceLocal, LocalTensor<float>& rstdLocal, uint32_t curRows, float avgFactor,
        float epsilon)
    {
        // 直接复用 common.h 中的 ComputeRstd
        ComputeRstd(xReduceLocal, rstdLocal, static_cast<uint64_t>(curRows), epsilon, avgFactor);
    }

    // ============================================================
    // 第三、四步：单行 norm + MX quant 输出（N轴分块版本）
    //   rowGmOffset: 当前行、当前N分块在GM上的偏移（相对xGm_基址）
    //   rowIdx: 当前行在batch内的行号（用于索引rstdLocal）
    //   batchIdx: 当前M batch号
    //   nIdx: 当前N分块号
    //   gammaLocal/betaLocal: 已拷入UB的当前N分块gamma/beta
    //   curN: 当前N分块实际元素个数
    //   nOffset: 当前N分块在N轴的起始偏移（元素数）
    // ============================================================
    __aicore__ inline void ComputeNormAndQuantOneRow(
        LocalTensor<float>& rstdLocal, int64_t rowGmOffset, int64_t rowIdx, int64_t batchIdx, int64_t nIdx,
        LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal, int64_t curN, int64_t nOffset)
    {
        // 搬入 x（当前N分块，curN个元素）
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams xCopy;
        xCopy.blockCount = 1;
        xCopy.blockLen = static_cast<uint32_t>(curN * sizeof(T_X));
        xCopy.srcStride = 0;
        xCopy.dstStride = 0;

        LocalTensor<T_X> xLocal = xInQueue_.AllocTensor<T_X>();
        DataCopyPad(xLocal, xGm_[rowGmOffset], xCopy, padParams);
        xInQueue_.EnQue<T_X>(xLocal);
        xLocal = xInQueue_.DeQue<T_X>();

        // 判断当前分块是否需要pad（仅最后一个N分块且needPadN时）
        bool isLastN = (nIdx == nUbLoops_ - 1);

        // 计算 norm：y = x * rstd * gamma [+ beta]，结果放入 normOutBuffer_
        LocalTensor<T_X> normOutLocal = normOutBuffer_.Get<T_X>();
        if (tilingData_->needPadN && isLastN) {
            uint32_t padN = static_cast<uint32_t>(
                ops::CeilAlign(static_cast<int64_t>(curN), static_cast<int64_t>(tilingData_->mxBlockSize)) - curN);
            if (tilingData_->hasInputBeta) {
                ComputeYWithPad<true>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal,
                    static_cast<uint32_t>(rowIdx), static_cast<uint32_t>(curN), padN);
            } else {
                ComputeYWithPad<false>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal,
                    static_cast<uint32_t>(rowIdx), static_cast<uint32_t>(curN), padN);
            }
        } else {
            if (tilingData_->hasInputBeta) {
                ComputeY<true>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal,
                    static_cast<uint32_t>(rowIdx), static_cast<uint32_t>(curN));
            } else {
                ComputeY<false>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal,
                    static_cast<uint32_t>(rowIdx), static_cast<uint32_t>(curN));
            }
        }

        xInQueue_.FreeTensor(xLocal);

        // 计算输出地址偏移
        // xOffset用于y输出：行偏移 + N分块偏移（以元素数为单位，从xGm_基址算起）
        int64_t xOffset = xGmBlockOffset_ + rowGmOffset;

        // MX quant 输出
        // scaleOutOffset：当前行的scale输出起始位置（nIdx==0时才计算，整行scale连续输出）
        int64_t scaleOutOffset =
            scaleGmBlockOffset_ + (batchIdx * baseM_ + rowIdx) * tilingData_->nMxblockNumAlignedTwo;

#if (__NPU_ARCH__ == 3510)
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
        if (tilingData_->roundMode == MODE_RINT) {
            ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                normOutLocal, 1, xOffset, scaleOutOffset, nIdx, static_cast<int64_t>(curN));
        } else if (tilingData_->roundMode == MODE_ROUND) {
            ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(
                normOutLocal, 1, xOffset, scaleOutOffset, nIdx, static_cast<int64_t>(curN));
        } else if (tilingData_->roundMode == MODE_FLOOR) {
            ComputeMxQuantAndOutput<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(
                normOutLocal, 1, xOffset, scaleOutOffset, nIdx, static_cast<int64_t>(curN));
        }
#if (__NPU_ARCH__ == 3510)
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode_);
#endif
    }

    // ============================================================
    // ComputeY：y = x * rstd * gamma [+ beta]（N轴分块，无pad，单行）
    // ============================================================
    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeY(
        LocalTensor<T_X>& xLocal, LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal,
        LocalTensor<float>& rstdLocal, LocalTensor<T_X>& yLocal, uint32_t rstdOffset, uint32_t curN)
    {
        __local_mem__ T_X* xAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaAddr;
        if constexpr (hasInputBeta) {
            betaAddr = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();

        uint32_t vl_fp32 = VL_FP32;
        uint16_t nloops = static_cast<uint16_t>(ops::CeilDiv(static_cast<uint64_t>(curN), static_cast<uint64_t>(vl_fp32)));
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> RstdReg;
            RegTensor<float> gammaReg;
            RegTensor<float> betaReg;
            RegTensor<float> yReg;
            MaskReg pregMask;
            uint32_t sreg = curN;
            DataCopy<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdAddr + rstdOffset);
            for (uint16_t j = 0; j < nloops; ++j) {
                pregMask = UpdateMask<float>(sreg);
                uint32_t off = j * vl_fp32;
                LoadTensorForDtypeT(xAddr, xReg, pregMask, off);
                Mul(yReg, xReg, RstdReg, pregMask);
                LoadTensorForDtypeT(gammaAddr, gammaReg, pregMask, off);
                Mul(yReg, yReg, gammaReg, pregMask);
                if constexpr (hasInputBeta) {
                    LoadTensorForDtypeT(betaAddr, betaReg, pregMask, off);
                    Add(yReg, yReg, betaReg, pregMask);
                }
                StoreTensorForDtypeT(yAddr, yReg, pregMask, off);
            }
        }
    }

    // ============================================================
    // ComputeYWithPad：y = x * rstd * gamma [+ beta]（N轴分块，最后分块补0，单行）
    // ============================================================
    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeYWithPad(
        LocalTensor<T_X>& xLocal, LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal,
        LocalTensor<float>& rstdLocal, LocalTensor<T_X>& yLocal, uint32_t rstdOffset, uint32_t curN, uint32_t padN)
    {
        __local_mem__ T_X* xAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaAddr;
        if constexpr (hasInputBeta) {
            betaAddr = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();

        uint32_t vl_fp32 = VL_FP32;
        uint32_t nloops = curN / vl_fp32;
        uint32_t nTail = curN - nloops * vl_fp32;
        uint32_t lastLoopN = nTail + padN;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> RstdReg;
            RegTensor<float> gammaReg;
            RegTensor<float> betaReg;
            RegTensor<float> yReg;

            RegTensor<float> xRegLast;
            RegTensor<float> gammaRegLast;
            RegTensor<float> betaRegLast;
            RegTensor<float> yRegLast;

            MaskReg pregMask;
            MaskReg pregTailMask;
            MaskReg pregLastLoopMask;

            uint32_t sreg = curN;
            uint32_t sregTail = nTail;
            uint32_t sregLastLoop = lastLoopN;

            DataCopy<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdAddr + rstdOffset);
            for (uint16_t j = 0; j < static_cast<uint16_t>(nloops); ++j) {
                pregMask = UpdateMask<float>(sreg);
                uint32_t off = j * vl_fp32;
                LoadTensorForDtypeT(xAddr, xReg, pregMask, off);
                Mul(yReg, xReg, RstdReg, pregMask);
                LoadTensorForDtypeT(gammaAddr, gammaReg, pregMask, off);
                Mul(yReg, yReg, gammaReg, pregMask);
                if constexpr (hasInputBeta) {
                    LoadTensorForDtypeT(betaAddr, betaReg, pregMask, off);
                    Add(yReg, yReg, betaReg, pregMask);
                }
                StoreTensorForDtypeT(yAddr, yReg, pregMask, off);
            }

            pregLastLoopMask = UpdateMask<float>(sregLastLoop);
            pregTailMask = UpdateMask<float>(sregTail);
            uint32_t lastOff = nloops * vl_fp32;
            LoadTensorForDtypeT(xAddr, xRegLast, pregTailMask, lastOff);
            Mul(yRegLast, xRegLast, RstdReg, pregTailMask);
            LoadTensorForDtypeT(gammaAddr, gammaRegLast, pregTailMask, lastOff);
            Mul<float, MaskMergeMode::ZEROING>(yRegLast, yRegLast, gammaRegLast, pregTailMask);
            if constexpr (hasInputBeta) {
                LoadTensorForDtypeT(betaAddr, betaRegLast, pregTailMask, lastOff);
                Add<float, MaskMergeMode::ZEROING>(yRegLast, yRegLast, betaRegLast, pregTailMask);
            }
            StoreTensorForDtypeT(yAddr, yRegLast, pregLastLoopMask, lastOff);
        }
    }

    // ============================================================
    // ComputeMxQuantAndOutput：MX 量化并输出（单行，curM=1，N轴分块版）
    //   nIdx: 当前N分块号（用于计算y/scale输出偏移）
    //   curN: 当前N分块元素数
    // ============================================================
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeMxQuantAndOutput(
        LocalTensor<T_X>& yLocal, int64_t curM, int64_t xOffset, int64_t scaleOutOffset, int64_t nIdx, int64_t curN)
    {
        LocalTensor<uint16_t> scaleOutLocal = scaleOutQueue_.AllocTensor<uint16_t>();
        LocalTensor<int8_t> yOutLocal = yOutQueue_.AllocTensor<int8_t>();

        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            ComputeFp4Mxquant<toBf16RoundMode, roundMode>(yLocal, curM, xOffset, scaleOutLocal, yOutLocal, curN);
        } else {
            ComputeFp8Mxquant<toBf16RoundMode, roundMode>(yLocal, curM, xOffset, scaleOutLocal, yOutLocal, curN);
        }

        yOutQueue_.EnQue(yOutLocal);
        scaleOutQueue_.EnQue(scaleOutLocal);

        CopyOutScaleAndY(xOffset, scaleOutOffset, curM, nIdx, curN);
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeFp4Mxquant(
        LocalTensor<T_X>& yLocal, int64_t curM, int64_t xOffset, LocalTensor<uint16_t>& scaleOutLocal,
        LocalTensor<int8_t>& yOutLocal, int64_t curN)
    {
        // 当前N分块的mxblock数（向上取整）
        int64_t curNMxblockNum = ops::CeilDiv(curN, static_cast<int64_t>(tilingData_->mxBlockSize));
        uint32_t totalScaleInUB = static_cast<uint32_t>(curM * curNMxblockNum);
        uint32_t totalCountInUB = static_cast<uint32_t>(curM * curNMxblockNum * tilingData_->mxBlockSize);
        uint16_t loopNum = static_cast<uint16_t>((totalCountInUB + VL_B16 * DIGIT_TWO - 1) / (VL_B16 * DIGIT_TWO));
        uint16_t loopNumScale = static_cast<uint16_t>((totalScaleInUB + VL_B16 - 1) / VL_B16);

        LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
        LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();
        LocalTensor<uint16_t> padScaleLocal = scaleOutLocal;
        if (tilingData_->needPadScale) {
            padScaleLocal = scaleOutTmpBuffer_.Get<uint16_t>();
        }

        auto srcAddr = reinterpret_cast<__ubuf__ T_X*>(yLocal.GetPhyAddr());
        auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
        auto halfScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());
        auto padScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(padScaleLocal.GetPhyAddr());
        auto scaleOutAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleOutLocal.GetPhyAddr());

        ComputeMaxExpOCP<T_X>(srcAddr, maxExpAddr, totalCountInUB, loopNum);
        ComputeScaleOCP<T_X, T_Y>(maxExpAddr, padScaleAddr, halfScaleAddr, totalScaleInUB, loopNumScale);

        if (tilingData_->needPadScale) {
            auto tmpLocal = reinterpret_cast<__ubuf__ int8_t*>(padScaleLocal.GetPhyAddr());
            auto dstLocal = reinterpret_cast<__ubuf__ int8_t*>(scaleOutLocal.GetPhyAddr());
            PadScaleData(dstLocal, tmpLocal, static_cast<uint32_t>(curM), static_cast<uint32_t>(curNMxblockNum));
            PipeBarrier<PIPE_V>();
        }

        auto outLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(yOutLocal.GetPhyAddr());

        // 最后一个N分块且needPadN时才做DeletePadData
        bool isLastN = (curN < baseN_);
        if (tilingData_->needPadN && isLastN) {
            LocalTensor<int8_t> outBufLocal = yOutTmpBuffer_.Get<int8_t>();
            auto outBufAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufLocal.GetPhyAddr());
            if constexpr (isOptimizeMode) {
                ComputeDataMxfp4Optimize<toBf16RoundMode, roundMode>(
                    srcAddr, halfScaleAddr, outBufAddr, totalCountInUB, loopNum);
            } else {
                ComputeDataMxfp4General<toBf16RoundMode, roundMode>(
                    srcAddr, halfScaleAddr, outBufAddr, totalCountInUB, loopNum);
            }
            uint32_t inputStride = static_cast<uint32_t>(curNMxblockNum * tilingData_->mxBlockSize);
            DeletePadData<T_Y>(
                outLocalAddr, outBufAddr, static_cast<uint32_t>(curM), static_cast<uint32_t>(curN), inputStride);
        } else {
            if constexpr (isOptimizeMode) {
                ComputeDataMxfp4Optimize<toBf16RoundMode, roundMode>(
                    srcAddr, halfScaleAddr, outLocalAddr, totalCountInUB, loopNum);
            } else {
                ComputeDataMxfp4General<toBf16RoundMode, roundMode>(
                    srcAddr, halfScaleAddr, outLocalAddr, totalCountInUB, loopNum);
            }
        }
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeFp8Mxquant(
        LocalTensor<T_X>& yLocal, int64_t curM, int64_t xOffset, LocalTensor<uint16_t>& scaleOutLocal,
        LocalTensor<int8_t>& yOutLocal, int64_t curN)
    {
        // 当前N分块的mxblock数（向上取整）
        int64_t curNMxblockNum = ops::CeilDiv(curN, static_cast<int64_t>(tilingData_->mxBlockSize));
        uint32_t totalScaleInUB = static_cast<uint32_t>(curM * curNMxblockNum);
        uint32_t totalCountInUB = static_cast<uint32_t>(curM * curNMxblockNum * tilingData_->mxBlockSize);
        uint16_t loopNum = static_cast<uint16_t>((totalCountInUB + VL_B16 * DIGIT_TWO - 1) / (VL_B16 * DIGIT_TWO));
        uint16_t loopNumScale = static_cast<uint16_t>((totalScaleInUB + VL_B16 - 1) / VL_B16);
        uint16_t loopNumScale4NV = static_cast<uint16_t>((totalScaleInUB + VL_FP32 - 1) / VL_FP32);

        LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
        LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();
        LocalTensor<uint16_t> padScaleLocal = scaleOutLocal;
        if (tilingData_->needPadScale) {
            padScaleLocal = scaleOutTmpBuffer_.Get<uint16_t>();
        }

        auto srcAddr = reinterpret_cast<__ubuf__ T_X*>(yLocal.GetPhyAddr());
        auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
        auto halfScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());
        auto padScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(padScaleLocal.GetPhyAddr());

        if (tilingData_->scaleAlg == 0) {
            ComputeMaxExpOCP<T_X>(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScaleOCP<T_X, T_Y>(maxExpAddr, padScaleAddr, halfScaleAddr, totalScaleInUB, loopNumScale);
        } else {
            ComputeMaxExpcuBLAS<T_X>(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScalecuBLAS<T_X, T_Y>(maxExpAddr, padScaleAddr, halfScaleAddr, totalScaleInUB, loopNumScale4NV);
        }

        if (tilingData_->needPadScale) {
            auto tmpLocal = reinterpret_cast<__ubuf__ int8_t*>(padScaleLocal.GetPhyAddr());
            auto dstLocal = reinterpret_cast<__ubuf__ int8_t*>(scaleOutLocal.GetPhyAddr());
            PadScaleData(dstLocal, tmpLocal, static_cast<uint32_t>(curM), static_cast<uint32_t>(curNMxblockNum));
            PipeBarrier<PIPE_V>();
        }

        auto outLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(yOutLocal.GetPhyAddr());

        // 最后一个N分块且needPadN时才做DeletePadData
        bool isLastN = (curN < baseN_);
        if (tilingData_->needPadN && isLastN) {
            LocalTensor<int8_t> outBufLocal = yOutTmpBuffer_.Get<int8_t>();
            auto outBufAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufLocal.GetPhyAddr());
            ComputeData<toBf16RoundMode, roundMode, T_X, T_Y>(
                srcAddr, halfScaleAddr, outBufAddr, totalCountInUB, loopNum);
            uint32_t inputStride = static_cast<uint32_t>(curNMxblockNum * tilingData_->mxBlockSize);
            DeletePadData<T_Y>(
                outLocalAddr, outBufAddr, static_cast<uint32_t>(curM), static_cast<uint32_t>(curN), inputStride);
        } else {
            ComputeData<toBf16RoundMode, roundMode, T_X, T_Y>(
                srcAddr, halfScaleAddr, outLocalAddr, totalCountInUB, loopNum);
        }
    }

    // ============================================================
    // CopyOutScaleAndY：将 yOut / mxScale 写回 GM（N轴分块版）
    //   nIdx: 当前N分块号
    //   curN: 当前N分块元素数
    // ============================================================
    __aicore__ inline void CopyOutScaleAndY(
        int64_t xOffset, int64_t scaleOutOffset, int64_t curM, int64_t nIdx, int64_t curN)
    {
        // y 输出：当前行、当前N分块
        LocalTensor<uint8_t> outLocal = yOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutY = {0, 0, 0, 0, 0};
        copyOutY.blockCount = 1;
        copyOutY.blockLen = static_cast<uint32_t>(curM * curN);
        // yOffset：从yGm_基址算起，xOffset已包含行偏移和N分块偏移（xOffset = xGmBlockOffset_ +
        // rowGmOffset，rowGmOffset含nOffset）
        int64_t yOffset = xOffset - xGmBlockOffset_;
        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            yOffset /= NUM_TWO;
            copyOutY.blockLen /= static_cast<uint32_t>(NUM_TWO);
        }
        DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[yOffset], outLocal, copyOutY);
        yOutQueue_.FreeTensor(outLocal);

        // scale 输出：当前N分块对应的mxblock数
        int64_t baseMxblockNum = ops::CeilDiv(baseN_, static_cast<int64_t>(tilingData_->mxBlockSize));
        int64_t curNMxblockNum = ops::CeilDiv(curN, static_cast<int64_t>(tilingData_->mxBlockSize));
        // 最后一个N分块且需要scale pad时，写回长度包含对齐补位（pad0已在UB PadScaleData中完成）
        bool isLastNScale = (curN < baseN_);
        int64_t copyScaleNum = (tilingData_->needPadScale && isLastNScale && (curNMxblockNum % DIGIT_TWO != 0))
            ? (curNMxblockNum + 1)
            : curNMxblockNum;
        LocalTensor<uint8_t> scaleLocal = scaleOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutScale = {0, 0, 0, 0, 0};
        copyOutScale.blockCount = 1;
        copyOutScale.blockLen = static_cast<uint32_t>(curM * copyScaleNum);
        int64_t scaleGmOff = scaleOutOffset - scaleGmBlockOffset_ + nIdx * baseMxblockNum;
        DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm_[scaleGmOff], scaleLocal, copyOutScale);
        scaleOutQueue_.FreeTensor(scaleLocal);
    }

    // ============================================================
    // member variables
    // ============================================================
    TPipe* pipe_{nullptr};
    const RmsNormDynamicMxQuantRecomputeTilingData* tilingData_{nullptr};

    uint32_t blockIdx_{0};
    int64_t numM_{0}, numN_{0}, baseM_{0}, baseN_{0};
    int64_t mPerCore_{0}, mLastCore_{0}, mTailCores_{0}, mCurCore_{0};
    int64_t nUbLoops_{0};
    int64_t binAddQuotient_{0}, powerSplit_{0}, mainFoldCount_{0}, foldTail_{0};
    int64_t resultCacheId_{0};
    int64_t xGmBlockOffset_{0}, rstdGmBlockOffset_{0}, scaleGmBlockOffset_{0};

#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode_{0};
#endif

    // GM
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<T_GAMMA> betaGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;

    // UB queues & buffers
    TQue<QuePosition::VECIN, 1> gammaInQueue_;
    TQue<QuePosition::VECIN, 1> betaInQueue_;
    TQue<QuePosition::VECIN, 2> xInQueue_;
    TQue<QuePosition::VECIN, 2> xFoldInQueue_;
    TQue<QuePosition::VECOUT, 2> yOutQueue_;
    TQue<QuePosition::VECOUT, 2> scaleOutQueue_;
    TQue<QuePosition::VECOUT, 2> rstdOutQueue_;

    TBuf<TPosition::VECCALC> xFp32TmpBuf_;
    TBuf<TPosition::VECCALC> binaryAddBuf_;
    TBuf<TPosition::VECCALC> cacheBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> normOutBuffer_;
    TBuf<TPosition::VECCALC> maxExpBuffer_;
    TBuf<TPosition::VECCALC> maxhalfScaleBuffer_;
    TBuf<TPosition::VECCALC> scaleOutTmpBuffer_;
    TBuf<TPosition::VECCALC> yOutTmpBuffer_;

    uint16_t elementAfterReduce_{0};

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDataMxfp4General(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;

            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP4;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP4;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;
            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            for (uint16_t i = 0; i < loopNum; i++) {
                dataMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce_);

                if constexpr (IsSameType<T_X, half>::value) {
                    if constexpr (roundMode == RoundMode::CAST_RINT) {
                        FP16Convert<T_Y>(vdExp0, vdExp0, dataMask1);
                        FP16Convert<T_Y>(vdExp1, vdExp1, dataMask1);
                    }
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp0BF16, vdExp0BF16, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1BF16, vdExp1BF16, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp0FP4, vdExp0BF16, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp1FP4, vdExp1BF16, dataMask1);
                } else {
                    AscendC::MicroAPI::Mul(
                        vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp0FP4, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp1FP4, vdExp1, dataMask1);
                }

                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
            }
        }
        return;
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDataMxfp4Optimize(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;
            MicroAPI::RegTensor<float> halfScaleForMulFP32;
            MicroAPI::RegTensor<float> vdExp0ZeroFP32;
            MicroAPI::RegTensor<float> vdExp0OneFP32;
            MicroAPI::RegTensor<float> vdExp1ZeroFP32;
            MicroAPI::RegTensor<float> vdExp1OneFP32;
            MicroAPI::RegTensor<bfloat16_t> vdExp0ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp0OneBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp1ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp1OneBF16;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;

            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP4;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP4;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;

            MicroAPI::MaskReg dataMaskB16 = MicroAPI::CreateMask<half>();
            MicroAPI::MaskReg dataMaskB32 = MicroAPI::CreateMask<float>();

            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            static constexpr MicroAPI::CastTrait castTraitF16toFp32Zero = {
                MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
                RoundMode::UNKNOWN};
            static constexpr MicroAPI::CastTrait castTraitF16toFp32One = {
                MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
                RoundMode::UNKNOWN};
            static constexpr MicroAPI::CastTrait castTraitFp32toBF16 = {
                MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, roundMode};
            for (uint16_t i = 0; i < loopNum; i++) {
                dataMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce_);

                if constexpr (IsSameType<T_X, half>::value) {
                    MicroAPI::Cast<float, bfloat16_t, castTraitF16toFp32Zero>(
                        halfScaleForMulFP32, (MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);

                    // vdExp0
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp0ZeroFP32, vdExp0, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32One>(vdExp0OneFP32, vdExp0, dataMaskB16);

                    MicroAPI::Mul(vdExp0ZeroFP32, vdExp0ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                    MicroAPI::Mul(vdExp0OneFP32, vdExp0OneFP32, halfScaleForMulFP32, dataMaskB32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0ZeroFP32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0OneFP32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp0ZeroBF16, vdExp0ZeroFP32, dataMaskB32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp0OneBF16, vdExp0OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp0ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp0ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp0OneBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp0OneBF16);
                    MicroAPI::Interleave(vdExp0ZeroBF16, vdExp0OneBF16, vdExp0ZeroBF16, vdExp0OneBF16);

                    // vdExp1
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp1ZeroFP32, vdExp1, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32One>(vdExp1OneFP32, vdExp1, dataMaskB16);

                    MicroAPI::Mul(vdExp1ZeroFP32, vdExp1ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                    MicroAPI::Mul(vdExp1OneFP32, vdExp1OneFP32, halfScaleForMulFP32, dataMaskB32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1ZeroFP32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1OneFP32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp1ZeroBF16, vdExp1ZeroFP32, dataMaskB32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp1OneBF16, vdExp1OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp1ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp1ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp1OneBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp1OneBF16);
                    MicroAPI::Interleave(vdExp1ZeroBF16, vdExp1OneBF16, vdExp1ZeroBF16, vdExp1OneBF16);

                    AscendC::MicroAPI::Interleave(vdExp0ZeroBF16, vdExp1ZeroBF16, vdExp0ZeroBF16, vdExp1ZeroBF16);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp0FP4, vdExp0ZeroBF16, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp1FP4, vdExp1ZeroBF16, dataMask1);
                } else {
                    AscendC::MicroAPI::Mul(
                        vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp0FP4, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp1FP4, vdExp1, dataMask1);
                }

                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
            }
        }
        return;
    }
};

} // namespace RmsNormDynamicMxQuantNs

#endif // RMS_NORM_DYNAMIC_MX_QUANT_RECOMPUTE_H
