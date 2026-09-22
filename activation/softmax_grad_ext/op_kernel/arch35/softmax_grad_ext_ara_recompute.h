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
 * \file softmax_grad_ext_ara_recompute.h
 * \brief
 */

#ifndef SOFTMAX_GRAD_EXT_ARA_RECOMPUTE_H
#define SOFTMAX_GRAD_EXT_ARA_RECOMPUTE_H

#include "kernel_tiling/kernel_tiling.h"

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "softmax_grad_ext_base.h"

namespace SoftmaxGradExt {
using namespace AscendC;
using namespace AscendC::Reg;

using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;

// ARA 重计算模板：R 过大单 tile 装不下时按 binAddRFactor 分段求 S、逐段重读输出
// 语义：y = (grad * x1 - x1 * sum_R(grad * x1)) * x2
// 段内折叠：每 SCRATCH_ROW_NUM(8) 行 scratch 承载段内 ROWS_PER_SCRATCH(16) 个输入行的寄存器累加，
// 再经 NlastDichotomyAdd 二分折叠为 1 行；跨段按 binAdd* 二分累加结构进 cacheBuffer。
template <typename T>
class SoftmaxGradExtARARecompute : public SoftmaxGradExtBase {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;
    static constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();
    // VF 循环归纳变量要求 uint16_t
    static constexpr uint16_t SCRATCH_ROW_NUM = static_cast<uint16_t>(CONST_EIGHT);              // 8 行折叠 scratch
    static constexpr uint16_t ROWS_PER_SCRATCH = static_cast<uint16_t>(CONST_EIGHT * CONST_TWO); // 每行承载16输入行

public:
    __aicore__ inline SoftmaxGradExtARARecompute(){};

    __aicore__ inline SoftmaxGradExtARARecompute(const SoftmaxGradExtARARecomputeTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;
    }

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, TPipe* pipeIn)
    {
        pipe_ = pipeIn;

        gradGm_.SetGlobalBuffer((__gm__ T*)grad);
        x1Gm_.SetGlobalBuffer((__gm__ T*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ T*)x2);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        int64_t segShapeLen = tilingData_->tileA0Len * tilingData_->binAddRFactor;
        pipe_->InitBuffer(gradQueue_, BUFFER_NUM, segShapeLen * sizeof(T));
        pipe_->InitBuffer(x1Queue_, BUFFER_NUM, segShapeLen * sizeof(T));
        pipe_->InitBuffer(x2Queue_, BUFFER_NUM, segShapeLen * sizeof(T));
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, segShapeLen * sizeof(T));

        pipe_->InitBuffer(xSumBuf_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(cacheBuffer_, tilingData_->binAddCacheBufferCount * tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(tempBuffer_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(reduceSumTempBuffer_, CONST_EIGHT * tilingData_->tileA0Len * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t beginIdx = blockIdx * tilingData_->tilesPerCore;
        int64_t endIdx = beginIdx + tilingData_->tilesPerCore;
        endIdx = endIdx > tilingData_->totalTiles ? tilingData_->totalTiles : endIdx;

        // pattern is [A1, R, A0]
        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            int64_t curA0Idx = curIdx % tilingData_->tileA0Outer;
            int64_t curA1Idx = curIdx / tilingData_->tileA0Outer;

            uint32_t curTileA0Len = curA0Idx == (tilingData_->tileA0Outer - 1) ? tilingData_->tileA0Tail :
                                                                                 tilingData_->tileA0Len;

            int64_t xOffset =
                // a1 offset
                curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len +
                // a0 offset
                curA0Idx * tilingData_->tileA0Len;

            uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);

            // Pass1: 逐段求 S
            CalcReduceSum(curTileA0Len, xOffset, loopA0Num);

            // Pass2: 逐段重读 grad/x1/x2 输出
            for (int64_t idx = 0; idx < tilingData_->binAddRTotalLoop; idx++) {
                int64_t curTileRLen = idx == (tilingData_->binAddRTotalLoop - 1) ? tilingData_->binAddRTail :
                                                                                   tilingData_->binAddRFactor;

                int64_t offset = xOffset + idx * tilingData_->binAddRFactor * tilingData_->totalA0Len;
                CopyInOutput(offset, curTileRLen, curTileA0Len);
                CalcOutput(curTileRLen, curTileA0Len, loopA0Num);
                CopyOutY(offset, curTileRLen, curTileA0Len);
            }
        }
    }

private:
    __aicore__ inline void CalcReduceSum(uint32_t curTileA0Len, int64_t xOffsetStart, uint16_t loopA0Num)
    {
        int64_t xSrcStride = tilingData_->totalA0Len;

        tempTensor_ = tempBuffer_.Get<float>();
        cacheTensor_ = cacheBuffer_.Get<float>();
        reduceSumTempTensor_ = reduceSumTempBuffer_.Get<float>();

        for (int64_t basicBlockIdx = 0; basicBlockIdx < tilingData_->binAddBasicBlockLoop; basicBlockIdx++) {
            ProcessMainBlock(tilingData_->binAddRFactor, curTileA0Len,
                             xOffsetStart + basicBlockIdx * xSrcStride * tilingData_->binAddRFactor, loopA0Num);
            if (basicBlockIdx < tilingData_->binAddMainFoldCount) {
                ProcessFoldBlock(tilingData_->binAddRFactor, curTileA0Len,
                                 xOffsetStart + (basicBlockIdx + tilingData_->binAddBasicBlockLoop) * xSrcStride *
                                                    tilingData_->binAddRFactor,
                                 loopA0Num);
            } else if (basicBlockIdx == tilingData_->binAddMainFoldCount && tilingData_->binAddRTail > 0 &&
                       tilingData_->binAddRTail != tilingData_->binAddRFactor) {
                ProcessFoldBlock(tilingData_->binAddRTail, curTileA0Len,
                                 xOffsetStart + (basicBlockIdx + tilingData_->binAddBasicBlockLoop) * xSrcStride *
                                                    tilingData_->binAddRFactor,
                                 loopA0Num);
            }
            ProcessSummation(basicBlockIdx, curTileA0Len);
        }

        // R 很小（单段以内），不需要做跨段二分累加
        if (tilingData_->binAddBasicBlockLoop == 0) {
            ProcessMainBlock(tilingData_->binAddRTail, curTileA0Len, xOffsetStart, loopA0Num);
            ProcessSummation(0, curTileA0Len);
        }
        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        DataCopy(xSumTensor, cacheTensor_[tilingData_->binAddResultCacheID * tilingData_->tileA0Len],
                 tilingData_->tileA0Len);
    }

    // 段内逐行 mul 折叠进 8 行 scratch（main 段覆盖写，fold 段累加）
    __aicore__ inline void ProcessMainBlock(const int64_t curTileRLen, const uint32_t curTileA0Len,
                                            const int64_t gmOffset, uint16_t loopA0Num)
    {
        CopyInSum(gmOffset, curTileRLen, curTileA0Len);
        LocalTensor<T> gradMain = gradQueue_.DeQue<T>();
        LocalTensor<T> x1Main = x1Queue_.DeQue<T>();
        __ubuf__ T* gradLocal = (__ubuf__ T*)gradMain.GetPhyAddr();
        __ubuf__ T* x1Local = (__ubuf__ T*)x1Main.GetPhyAddr();

        MulFoldToScratch(gradLocal, x1Local, curTileRLen, curTileA0Len, loopA0Num, false);

        gradQueue_.FreeTensor(gradMain);
        x1Queue_.FreeTensor(x1Main);
    }

    // fold 段逐行 mul 累加进 scratch 已有值
    __aicore__ inline void ProcessFoldBlock(const int64_t curTileRLen, const uint32_t curTileA0Len,
                                            const int64_t gmOffset, uint16_t loopA0Num)
    {
        CopyInSum(gmOffset, curTileRLen, curTileA0Len);
        LocalTensor<T> gradFold = gradQueue_.DeQue<T>();
        LocalTensor<T> x1Fold = x1Queue_.DeQue<T>();
        __ubuf__ T* gradLocal = (__ubuf__ T*)gradFold.GetPhyAddr();
        __ubuf__ T* x1Local = (__ubuf__ T*)x1Fold.GetPhyAddr();

        MulFoldToScratch(gradLocal, x1Local, curTileRLen, curTileA0Len, loopA0Num, true);

        gradQueue_.FreeTensor(gradFold);
        x1Queue_.FreeTensor(x1Fold);
    }

    __aicore__ inline void ProcessSummation(const int64_t basicBlockIdx, uint32_t curTileA0Len)
    {
        int64_t cacheID = GetCacheID(basicBlockIdx);
        FoldScratchToTemp(tempTensor_, curTileA0Len);
        UpdateCache(cacheTensor_, tempTensor_, cacheID, tilingData_->tileA0Len, tilingData_->tileA0Len);
    }

    // 将 [curTileRLen, tileA0Len] 的 grad*x1 折叠进 8 行 scratch：
    // scratch 行 g 承载输入行 [g*16, g*16+16)，越界组写 0（覆盖尾段 stale 行）；
    // accumulate=true 时在 scratch 已有值上累加（fold 段）
    __aicore__ inline void MulFoldToScratch(__ubuf__ T* gradLocal, __ubuf__ T* x1Local, int64_t curTileRLen,
                                            uint32_t curTileA0Len, uint16_t loopA0Num, bool accumulate)
    {
        uint32_t tileA0Len = tilingData_->tileA0Len;
        __ubuf__ float* scratchLocal = (__ubuf__ float*)reduceSumTempTensor_.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> gradReg;
            RegTensor<float> x1Reg;
            RegTensor<float> mulReg;
            RegTensor<float> accReg;

            MaskReg pregMask;

            for (uint16_t g = 0; g < SCRATCH_ROW_NUM; g++) {
                // 每行 scratch 承载 ROWS_PER_SCRATCH 个输入行；越界组行数为 0（写 0 覆盖尾段 stale 行）
                uint16_t rowStart = static_cast<uint16_t>(g * ROWS_PER_SCRATCH);
                uint16_t rowCnt = static_cast<uint16_t>(curTileRLen);
                rowCnt = static_cast<uint16_t>(rowCnt > rowStart ? rowCnt - rowStart : 0);
                rowCnt = rowCnt > ROWS_PER_SCRATCH ? ROWS_PER_SCRATCH : rowCnt;
                for (uint16_t k = 0; k < loopA0Num; k++) {
                    uint32_t sreg = curTileA0Len;
                    pregMask = UpdateMask<float>(sreg);
                    uint32_t scratchOffset = g * tileA0Len + k * VL_FP32;
                    if (accumulate) {
                        LoadAlign<float, LoadDist::DIST_NORM>(accReg, scratchLocal + scratchOffset);
                    } else {
                        Duplicate(accReg, 0.0, pregMask);
                    }
                    for (uint16_t i = 0; i < rowCnt; i++) {
                        uint32_t offset = (rowStart + i) * tileA0Len + k * VL_FP32;
                        LoadTensorForDtypeTIn(gradLocal, gradReg, pregMask, offset);
                        LoadTensorForDtypeTIn(x1Local, x1Reg, pregMask, offset);
                        Mul(mulReg, gradReg, x1Reg, pregMask);
                        Add(accReg, accReg, mulReg, pregMask);
                    }
                    StoreAlign(scratchLocal + scratchOffset, accReg, pregMask);
                }
            }
        }
    }

    // 8 行 scratch 二分折叠为 1 行 temp（复用 base.h NlastDichotomyAdd）
    __aicore__ inline void FoldScratchToTemp(const LocalTensor<float>& dstTensor, uint32_t curTileA0Len)
    {
        uint16_t loopTimes = ops::CeilDiv(curTileA0Len, VL_FP32);
        uint32_t stride = tilingData_->tileA0Len;
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* srcA = (__ubuf__ float*)reduceSumTempTensor_.GetPhyAddr();
            __ubuf__ float* srcB = srcA + stride;
            uint32_t count = curTileA0Len;
            RegTensor<float> accReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < loopTimes; ++i) {
                __ubuf__ float* curSrcA = srcA + i * VL_FP32;
                __ubuf__ float* curSrcB = srcB + i * VL_FP32;
                pMask = UpdateMask<float>(count);
                NlastDichotomyAdd<CONST_EIGHT>::LoadAndAccumulate(accReg, curSrcA, curSrcB, pMask, stride);
                StoreAlign((__ubuf__ float*)dst + i * VL_FP32, accReg, pMask);
            }
        }
    }

    // Pass1 段搬入：仅 grad / x1
    __aicore__ inline void CopyInSum(int64_t xGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T);
        copyInParams.srcStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        copyInParams.dstStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T) / BLOCK_SIZE;

        LocalTensor<T> gradLocal = gradQueue_.AllocTensor<T>();
        DataCopyPad<T, PaddingMode::Normal>(gradLocal, gradGm_[xGmOffset], copyInParams, dataCopyPadExtParams);
        gradQueue_.EnQue(gradLocal);

        LocalTensor<T> x1Local = x1Queue_.AllocTensor<T>();
        DataCopyPad<T, PaddingMode::Normal>(x1Local, x1Gm_[xGmOffset], copyInParams, dataCopyPadExtParams);
        x1Queue_.EnQue(x1Local);
    }

    // Pass2 段搬入：grad / x1 / x2（x2 scalar 时 1 点 Duplicate 到段 buffer）
    __aicore__ inline void CopyInOutput(int64_t xGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T);
        copyInParams.srcStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        copyInParams.dstStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T) / BLOCK_SIZE;

        LocalTensor<T> gradLocal = gradQueue_.AllocTensor<T>();
        DataCopyPad<T, PaddingMode::Normal>(gradLocal, gradGm_[xGmOffset], copyInParams, dataCopyPadExtParams);
        gradQueue_.EnQue(gradLocal);

        LocalTensor<T> x1Local = x1Queue_.AllocTensor<T>();
        DataCopyPad<T, PaddingMode::Normal>(x1Local, x1Gm_[xGmOffset], copyInParams, dataCopyPadExtParams);
        x1Queue_.EnQue(x1Local);

        if (tilingData_->x2IsScalar == 1) {
            LocalTensor<T> x2Local = x2Queue_.AllocTensor<T>();
            DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(T)),
                                         static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
            DataCopyPadExtParams<T> padParams{true, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                              static_cast<T>(0.0)};
            DataCopyPad(x2Local, x2Gm_[0], copyParams, padParams);
            x2Queue_.EnQue(x2Local);
            x2Local = x2Queue_.DeQue<T>();
            Duplicate<T>(x2Local, x2Local, tilingData_->tileA0Len * curTileRLen);
            x2Queue_.EnQue(x2Local);
        } else {
            LocalTensor<T> x2Local = x2Queue_.AllocTensor<T>();
            DataCopyPad<T, PaddingMode::Normal>(x2Local, x2Gm_[xGmOffset], copyInParams, dataCopyPadExtParams);
            x2Queue_.EnQue(x2Local);
        }
    }

    __aicore__ inline void CalcOutput(int64_t curTileRLen, uint32_t curTileA0Len, uint16_t loopA0Num)
    {
        LocalTensor<T> grad = gradQueue_.DeQue<T>();
        LocalTensor<T> x1 = x1Queue_.DeQue<T>();
        LocalTensor<T> x2 = x2Queue_.DeQue<T>();
        LocalTensor<T> y = yQueue_.AllocTensor<T>();

        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        __ubuf__ float* xSumLocal = (__ubuf__ float*)xSumTensor.GetPhyAddr();
        __ubuf__ T* gradLocal = (__ubuf__ T*)grad.GetPhyAddr();
        __ubuf__ T* x1Local = (__ubuf__ T*)x1.GetPhyAddr();
        __ubuf__ T* x2Local = (__ubuf__ T*)x2.GetPhyAddr();
        __ubuf__ T* yLocal = (__ubuf__ T*)y.GetPhyAddr();

        uint32_t tileA0Len = tilingData_->tileA0Len;
        uint16_t curTileRLenVl = static_cast<uint16_t>(curTileRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> gradReg;
            RegTensor<float> x1Reg;
            RegTensor<float> x2Reg;
            RegTensor<float> yReg;
            RegTensor<float> sumReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal + k * VL_FP32);
                for (uint16_t i = 0; i < curTileRLenVl; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;

                    LoadTensorForDtypeTIn(gradLocal, gradReg, pregMask, xOffset);
                    LoadTensorForDtypeTIn(x1Local, x1Reg, pregMask, xOffset);
                    LoadTensorForDtypeTIn(x2Local, x2Reg, pregMask, xOffset);

                    // y = (grad * x1 - x1 * S) * x2
                    Mul(yReg, gradReg, x1Reg, pregMask);
                    Mul(x1Reg, x1Reg, sumReg, pregMask);
                    Sub(yReg, yReg, x1Reg, pregMask);
                    Mul(yReg, yReg, x2Reg, pregMask);

                    StoreTensorForDtypeTOut(yLocal, yReg, pregMask, xOffset);
                }
            }
        }

        yQueue_.EnQue(y);
        gradQueue_.FreeTensor<T>(grad);
        x1Queue_.FreeTensor<T>(x1);
        x2Queue_.FreeTensor<T>(x2);
    }

    __aicore__ inline void LoadTensorForDtypeTIn(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
    {
        if constexpr (IsSameType<T, float>::value) {
            LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
        } else { // fp16、bf16
            RegTensor<T> xFp16;
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
            Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
        }
    }

    __aicore__ inline void StoreTensorForDtypeTOut(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg,
                                                   uint32_t offset)
    {
        if constexpr (IsSameType<T, float>::value) {
            StoreAlign<T, StoreDist::DIST_NORM>(dst + offset, src, preg);
        } else {
            RegTensor<T> xFp16;
            Cast<T, float, castTraitFp32ToFp16>(xFp16, src, preg);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
        }
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<T> y = yQueue_.DeQue<T>();
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = curTileRLen;
        copyOutParams.blockLen = curTileA0Len * sizeof(T);
        copyOutParams.srcStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T) / BLOCK_SIZE;
        copyOutParams.dstStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        DataCopyPad<T, PaddingMode::Normal>(yGm_[yGmOffset], y, copyOutParams);
        yQueue_.FreeTensor(y);
    }

private:
    const SoftmaxGradExtARARecomputeTilingData* tilingData_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> gradQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> x1Queue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> x2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;

    TBuf<TPosition::VECCALC> xSumBuf_;
    TBuf<TPosition::VECCALC> cacheBuffer_;
    TBuf<TPosition::VECCALC> tempBuffer_;
    TBuf<TPosition::VECCALC> reduceSumTempBuffer_;

    LocalTensor<float> tempTensor_;
    LocalTensor<float> cacheTensor_;
    LocalTensor<float> reduceSumTempTensor_;

    GlobalTensor<T> gradGm_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;
    GlobalTensor<T> yGm_;
};
} // namespace SoftmaxGradExt

#endif
