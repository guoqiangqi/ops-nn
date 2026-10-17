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
 * \file softmax_grad_ext_ara_full_load.h
 * \brief ara 全载 kernel：参照 softmax_grad arch35 的 SoftmaxGradARA 移植（A1~A10 适配）
 */

#ifndef SOFTMAX_GRAD_EXT_ARA_H
#define SOFTMAX_GRAD_EXT_ARA_H

#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "kernel_operator.h"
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

template <typename T>
class SoftmaxGradExtARA {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;

    static constexpr uint16_t VECTOR_LENGTH = platform::GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();

public:
    __aicore__ inline SoftmaxGradExtARA(){};

    __aicore__ inline SoftmaxGradExtARA(const SoftmaxGradExtARATilingData* tilingDataIn) { tilingData_ = tilingDataIn; }

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, TPipe* pipeIn)
    {
        pipe_ = pipeIn;

        gradGm_.SetGlobalBuffer((__gm__ T*)grad);
        x1Gm_.SetGlobalBuffer((__gm__ T*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ T*)x2);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        int64_t xShapeLen = tilingData_->a1Inner * tilingData_->tileA0Len * tilingData_->totalRLen;
        pipe_->InitBuffer(gradQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(x1Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(x2Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(float));

        pipe_->InitBuffer(xSumBuffer_, tilingData_->tileA0Len * sizeof(float));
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
            int64_t curTileA1Len = curA1Idx == (tilingData_->a1Outer - 1) ? tilingData_->a1Tail : tilingData_->a1Inner;

            int64_t xOffset =
                // a1 offset
                curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len * tilingData_->a1Inner +
                // a0 offset
                curA0Idx * tilingData_->tileA0Len;

            CopyInX(xOffset, curTileA0Len, curTileA1Len);

            LocalTensor<T> gradTensor = gradQueue_.DeQue<T>();
            LocalTensor<T> x1Tensor = x1Queue_.DeQue<T>();
            LocalTensor<T> x2Tensor = x2Queue_.DeQue<T>();

            __ubuf__ T* gradLocal = (__ubuf__ T*)gradTensor.GetPhyAddr();
            __ubuf__ T* x1Local = (__ubuf__ T*)x1Tensor.GetPhyAddr();
            __ubuf__ T* x2Local = (__ubuf__ T*)x2Tensor.GetPhyAddr();

            yMain_ = yQueue_.AllocTensor<float>();

            for (int64_t j = 0; j < curTileA1Len; j++) {
                int64_t offset = j * tilingData_->tileA0Len * tilingData_->totalRLen;
                CalcReduceSum(gradLocal + offset, x1Local + offset, curTileA0Len, offset);
                CalcOutput(gradLocal + offset, x1Local + offset, x2Local + offset, curTileA0Len, offset);
            }

            yQueue_.EnQue(yMain_);

            gradQueue_.FreeTensor(gradTensor);
            x1Queue_.FreeTensor(x1Tensor);
            x2Queue_.FreeTensor(x2Tensor);

            CopyOutY(xOffset, curTileA0Len, curTileA1Len);
        }
    }

private:
    __aicore__ inline void CalcReduceSum(const __ubuf__ T* gradLocal, const __ubuf__ T* x1Local, uint32_t curTileA0Len,
                                         int64_t a0BlockOffset)
    {
        __ubuf__ float* yLocal = (__ubuf__ float*)yMain_.GetPhyAddr() + a0BlockOffset;

        uint32_t tileA0Len = tilingData_->tileA0Len;
        uint16_t curTileRLenVl = static_cast<uint16_t>(tilingData_->totalRLen);
        uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> gradReg;
            RegTensor<float> x1Reg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                for (uint16_t i = 0; i < curTileRLenVl; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT(gradLocal, gradReg, pregMask, xOffset);
                    LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);

                    Mul(gradReg, gradReg, x1Reg, pregMask);
                    StoreAlign(((__ubuf__ float*)yLocal) + xOffset, gradReg, pregMask);
                }
            }
        }

        xSumTensor_ = xSumBuffer_.Get<float>();
        uint32_t srcShape[2] = {uint32_t(tilingData_->totalRLen), uint32_t(tilingData_->tileA0Len)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(xSumTensor_, yMain_[a0BlockOffset], srcShape,
                                                                      false);
    }

    __aicore__ inline void CalcOutput(const __ubuf__ T* gradLocal, const __ubuf__ T* x1Local, const __ubuf__ T* x2Local,
                                      uint32_t curTileA0Len, int64_t a0BlockOffset)
    {
        __ubuf__ T* yLocal = (__ubuf__ T*)yMain_.GetPhyAddr() + a0BlockOffset;
        __ubuf__ float* xSumLocal = (__ubuf__ float*)xSumTensor_.GetPhyAddr();

        uint32_t tileA0Len = tilingData_->tileA0Len;
        uint16_t curTileRLenVl = static_cast<uint16_t>(tilingData_->totalRLen);
        uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);

        __VEC_SCOPE__
        {
            RegTensor<float> gradReg;
            RegTensor<float> x1Reg;
            RegTensor<float> x2Reg;
            RegTensor<float> sumReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal + k * VL_FP32);
                for (uint16_t i = 0; i < curTileRLenVl; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT(gradLocal, gradReg, pregMask, xOffset);
                    LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);
                    LoadTensorForDtypeT(x2Local, x2Reg, pregMask, xOffset);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                    Mul(gradReg, gradReg, x1Reg, pregMask);
                    FusedMulSubDst(gradReg, x1Reg, sumReg, pregMask);
                    Mul(gradReg, gradReg, x2Reg, pregMask);
#else
                    Mul(gradReg, gradReg, x1Reg, pregMask);
                    Neg(x1Reg, x1Reg, pregMask);
                    MulAddDst(gradReg, x1Reg, sumReg, pregMask);
                    Mul(gradReg, gradReg, x2Reg, pregMask);
#endif

                    if constexpr (IsSameType<T, float>::value) {
                        StoreAlign(((__ubuf__ float*)yLocal) + xOffset, gradReg, pregMask);
                    } else { // fp16、bf16
                        RegTensor<T> xFp16;
                        Cast<T, float, castTraitFp32ToFp16>(xFp16, gradReg, pregMask);
                        StoreAlign<T, StoreDist::DIST_PACK_B32>(((__ubuf__ T*)yLocal) + xOffset, xFp16, pregMask);
                    }
                }
            }
        }
    }

    __aicore__ inline void LoadTensorForDtypeT(const __ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg,
                                               uint32_t offset)
    {
        if constexpr (IsSameType<T, float>::value) {
            LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
        } else { // fp16、bf16
            RegTensor<T> xFp16;
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
            Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
        }
    }

    __aicore__ inline void CopyInX(int64_t xGmOffset, uint32_t curTileA0Len, uint32_t curTileA1Len)
    {
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = curTileA1Len;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = tilingData_->totalA0Len * tilingData_->totalRLen * sizeof(T);
        loopParams.loop1DstStride = tilingData_->tileA0Len * tilingData_->totalRLen * sizeof(T);

        DataCopyExtParams params;
        params.blockCount = tilingData_->totalRLen;
        params.blockLen = curTileA0Len * sizeof(T);
        params.srcStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        params.dstStride = (tilingData_->tileA0Len * sizeof(T) - params.blockLen) / BLOCK_SIZE;
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;

        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);

        LocalTensor<T> grad = gradQueue_.AllocTensor<T>();
        DataCopyPad(grad, gradGm_[xGmOffset], params, padParams);
        gradQueue_.EnQue(grad);

        LocalTensor<T> x1 = x1Queue_.AllocTensor<T>();
        DataCopyPad(x1, x1Gm_[xGmOffset], params, padParams);
        x1Queue_.EnQue(x1);
        if (tilingData_->x2IsScalar != 1) {
            LocalTensor<T> x2 = x2Queue_.AllocTensor<T>();
            DataCopyPad(x2, x2Gm_[xGmOffset], params, padParams);
            x2Queue_.EnQue(x2);
        }
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

        if (tilingData_->x2IsScalar == 1) {
            // x2为单点输入：搬1个元素后整块广播（ext ar系列既有模式）
            int64_t xShapeLen = tilingData_->a1Inner * tilingData_->tileA0Len * tilingData_->totalRLen;
            LocalTensor<T> x2InUb = x2Queue_.AllocTensor<T>();
            DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(T)),
                                         static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
            DataCopyPadExtParams<T> x2PadParams{true, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                                static_cast<T>(0.0)};
            DataCopyPad<T>(x2InUb, x2Gm_[0], copyParams, x2PadParams);
            x2Queue_.EnQue(x2InUb);
            x2InUb = x2Queue_.DeQue<T>();
            Duplicate<T>(x2InUb, x2InUb, xShapeLen);
            x2Queue_.EnQue(x2InUb);
        }
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, uint32_t curTileA0Len, uint32_t curTileA1Len)
    {
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = curTileA1Len;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = tilingData_->tileA0Len * tilingData_->totalRLen * sizeof(T);
        loopParams.loop1DstStride = tilingData_->totalA0Len * tilingData_->totalRLen * sizeof(T);

        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = tilingData_->totalRLen;
        copyOutParams.blockLen = curTileA0Len * sizeof(T);
        copyOutParams.srcStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T) / BLOCK_SIZE;
        copyOutParams.dstStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);

        SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
        LocalTensor<T> y = yQueue_.DeQue<T>();
        DataCopyPad<T, PaddingMode::Normal>(yGm_[yGmOffset], y, copyOutParams);
        yQueue_.FreeTensor(y);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }

private:
    const SoftmaxGradExtARATilingData* tilingData_;

    TPipe* pipe_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> gradQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> x1Queue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> x2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;

    GlobalTensor<T> yGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;

    TBuf<TPosition::VECCALC> xSumBuffer_;

    LocalTensor<float> xSumTensor_;

    LocalTensor<float> yMain_;
};
} // namespace SoftmaxGradExt

#endif
