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
 * \file selu_grad.h
 * \brief SeluGrad kernel class.
 *
 * element-wise op. All dtypes are promoted to float on the UB:
 *   deriv = (outputs >= 0) ? scale : (outputs + scale * alpha)
 *   y     = gradients * deriv
 * with scale = 1.0507009873554804934193349852946,
 *      alpha = 1.6732632423543772848170429916717.
 */

#ifndef SELUGRAD_H
#define SELUGRAD_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "selu_grad_tiling_data.h"

namespace NsSeluGrad {

using namespace AscendC;

constexpr float SELU_SCALE = 1.0507009873554804934193349852946f;
constexpr float SELU_SCALE_ALPHA = 1.7580993408473768599402175208123f;  // scale * alpha
constexpr uint64_t VEC_REPEAT_F32 = 64u;  // 256B vector repeat / sizeof(float)

template <typename T>
class SeluGradKernel {
public:
    __aicore__ inline SeluGradKernel(const SeluGradTilingData* tilingData)
        : bufferNum(tilingData->bufferNum),
          epochs(tilingData->epochs),
          tileLength(tilingData->tileLength),
          tailTileLength(tilingData->tailTileLength)
    {
        this->globalOffset = tilingData->coreLength * AscendC::GetBlockIdx();
        this->isLastCore = (AscendC::GetBlockIdx() == tilingData->coreNum - 1u);
        if (this->isLastCore) {
            this->epochs = tilingData->epochsForLastCore;
            this->tailTileLength = tilingData->tailTileLengthForLastCore;
            this->tailElems = tilingData->tailElems;
        }
        // Vector compare/select operate per 256B repeat (64 float). Pad the
        // compute buffers so any count can be rounded up to a whole repeat.
        uint64_t alignedTile = (this->tileLength + VEC_REPEAT_F32 - 1u) & ~(VEC_REPEAT_F32 - 1u);
        this->pipe.InitBuffer(this->inQue0, this->bufferNum, this->tileLength * sizeof(T));
        this->pipe.InitBuffer(this->inQue1, this->bufferNum, this->tileLength * sizeof(T));
        this->pipe.InitBuffer(this->outQue, this->bufferNum, this->tileLength * sizeof(T));
        this->pipe.InitBuffer(this->calcBuf0, alignedTile * sizeof(float));
        this->pipe.InitBuffer(this->calcBuf1, alignedTile * sizeof(float));
        this->pipe.InitBuffer(this->tmpBuf, alignedTile * sizeof(float));
        this->pipe.InitBuffer(this->maskBuf, alignedTile * sizeof(uint8_t));
        this->pipe.InitBuffer(this->halfBuf, alignedTile * sizeof(half));
    }

    __aicore__ inline void Init(GM_ADDR dst, GM_ADDR src0, GM_ADDR src1, GM_ADDR /*workspace*/)
    {
        this->src0Global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src0) + this->globalOffset);
        this->src1Global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src1) + this->globalOffset);
        this->dstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst) + this->globalOffset);
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<float> calc0 = this->calcBuf0.template Get<float>();
        AscendC::LocalTensor<float> calc1 = this->calcBuf1.template Get<float>();

        for (uint64_t i = 0u; i < this->epochs; i++) {
            this->CopyIn(calc0, calc1, i * this->tileLength, this->tileLength);
            this->Compute(calc0, calc1, this->tileLength);
            this->CopyOut(calc0, i * this->tileLength, this->tileLength);
        }

        if (this->tailTileLength || (this->isLastCore && this->tailElems)) {
            if (this->isLastCore && this->tailElems) {
                this->tailTileLength =
                    (this->tailTileLength + this->tailElems + ELEM_PER_BLOCK - 1u) & ~(ELEM_PER_BLOCK - 1u);
            }
            this->CopyIn(calc0, calc1, this->epochs * this->tileLength, this->tailTileLength);
            this->Compute(calc0, calc1, this->tailTileLength);
            this->CopyOut(calc0, this->epochs * this->tileLength, this->tailTileLength);
        }
    }

private:
    __aicore__ inline void CopyIn(
        const AscendC::LocalTensor<float>& calc0, const AscendC::LocalTensor<float>& calc1, uint64_t offset,
        uint64_t length)
    {
        AscendC::LocalTensor<T> src0Local = this->inQue0.template AllocTensor<T>();
        AscendC::DataCopy<T>(src0Local, this->src0Global[offset], length);
        this->inQue0.template EnQue<T>(src0Local);
        src0Local = this->inQue0.template DeQue<T>();

        AscendC::LocalTensor<T> src1Local = this->inQue1.template AllocTensor<T>();
        AscendC::DataCopy<T>(src1Local, this->src1Global[offset], length);
        this->inQue1.template EnQue<T>(src1Local);
        src1Local = this->inQue1.template DeQue<T>();

        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopy<float>(calc0, src0Local.template ReinterpretCast<float>(), length);
            AscendC::DataCopy<float>(calc1, src1Local.template ReinterpretCast<float>(), length);
        } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            // int8 / uint8 -> half -> float（AICORE 无 int8<->float 直转指令）
            AscendC::LocalTensor<half> htmp = this->halfBuf.template Get<half>();
            AscendC::Cast<half, T>(htmp, src0Local, AscendC::RoundMode::CAST_NONE, length);
            AscendC::Cast<float, half>(calc0, htmp, AscendC::RoundMode::CAST_NONE, length);
            AscendC::Cast<half, T>(htmp, src1Local, AscendC::RoundMode::CAST_NONE, length);
            AscendC::Cast<float, half>(calc1, htmp, AscendC::RoundMode::CAST_NONE, length);
        } else {
            // float16 / bfloat16 / int32 -> float
            AscendC::Cast<float, T>(calc0, src0Local, AscendC::RoundMode::CAST_NONE, length);
            AscendC::Cast<float, T>(calc1, src1Local, AscendC::RoundMode::CAST_NONE, length);
        }
        this->inQue0.template FreeTensor<T>(src0Local);
        this->inQue1.template FreeTensor<T>(src1Local);
    }

    // calc0 = gradients, calc1 = outputs (both float). Result written to calc0.
    __aicore__ inline void Compute(
        const AscendC::LocalTensor<float>& calc0, const AscendC::LocalTensor<float>& calc1, const uint64_t length)
    {
        AscendC::LocalTensor<float> tmp = this->tmpBuf.template Get<float>();
        AscendC::LocalTensor<uint8_t> mask = this->maskBuf.template Get<uint8_t>();

        // Round the vector-compare/select count up to a whole 256B repeat so the
        // tail elements of a partial repeat get a valid mask; the extra lanes are
        // UB scratch and are never copied back to GM.
        uint64_t clen = (length + VEC_REPEAT_F32 - 1u) & ~(VEC_REPEAT_F32 - 1u);
        // mask = (outputs >= 0)
        AscendC::CompareScalar(mask, calc1, 0.0f, AscendC::CMPMODE::GE, clen);
        // tmp = outputs + scale * alpha  (derivative branch for outputs < 0)
        AscendC::Adds<float>(tmp, calc1, SELU_SCALE_ALPHA, clen);
        // calc1 = scale  (derivative branch for outputs >= 0)
        AscendC::Duplicate<float>(calc1, SELU_SCALE, clen);
        // deriv = mask ? scale : (outputs + scale*alpha)  -> tmp
        AscendC::Select<float, uint8_t>(
            tmp, mask, calc1, tmp, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, clen);
        // y = gradients * deriv
        AscendC::Mul<float>(calc0, calc0, tmp, length);
    }

    __aicore__ inline void CopyOut(const AscendC::LocalTensor<float>& calc0, uint64_t offset, uint64_t length)
    {
        AscendC::LocalTensor<T> dstLocal = this->outQue.template AllocTensor<T>();
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopy<float>(dstLocal.template ReinterpretCast<float>(), calc0, length);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            AscendC::Cast<int32_t, float>(dstLocal, calc0, AscendC::RoundMode::CAST_ROUND, length);
        } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            // float -> half -> int8/uint8（round 到最近整数）
            AscendC::LocalTensor<half> htmp = this->halfBuf.template Get<half>();
            AscendC::Cast<half, float>(htmp, calc0, AscendC::RoundMode::CAST_RINT, length);
            AscendC::Cast<T, half>(dstLocal, htmp, AscendC::RoundMode::CAST_ROUND, length);
        } else {
#if __CCE_AICORE__ == 200
            AscendC::Cast<T, float>(dstLocal, calc0, AscendC::RoundMode::CAST_NONE, length);
#else
            AscendC::Cast<T, float>(dstLocal, calc0, AscendC::RoundMode::CAST_RINT, length);
#endif
        }
        this->outQue.template EnQue<T>(dstLocal);
        dstLocal = this->outQue.template DeQue<T>();
        AscendC::DataCopy<T>(this->dstGlobal[offset], dstLocal, length);
        this->outQue.template FreeTensor<T>(dstLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQue0;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQue1;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf0;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> maskBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> halfBuf;

    AscendC::GlobalTensor<T> src0Global;
    AscendC::GlobalTensor<T> src1Global;
    AscendC::GlobalTensor<T> dstGlobal;

    bool isLastCore = false;
    uint64_t tailElems = 0u;
    uint64_t bufferNum = 1u;
    uint64_t epochs = 0u;
    uint64_t globalOffset = 0u;
    uint64_t tileLength = 0u;
    uint64_t tailTileLength = 0u;
    constexpr static uint64_t ELEM_PER_BLOCK = 32u / sizeof(T);
};

template <typename T>
__aicore__ inline void Run(GM_ADDR gradients, GM_ADDR outputs, GM_ADDR y, GM_ADDR workspace,
                           const SeluGradTilingData* tilingData)
{
    SeluGradKernel<T> op(tilingData);
    op.Init(y, gradients, outputs, workspace);
    op.Process();
}

} // namespace NsSeluGrad

#endif
