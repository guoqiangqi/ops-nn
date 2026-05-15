/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file average_pooling_grad.h
 * \brief AveragePoolingGrad Kernel — 逐行扩展算法
 *
 * 公式: dx[n,c,h,w] = dy[n,c,h_out,w_out] / (kH*kW)
 *   其中 h = h_out*kH + i (i ∈ [0,kH)), w = w_out*kW + j (j ∈ [0,kW))
 *
 * 每核处理 totalRows/N 行, 每行: CopyIn → Muls → Duplicate(W扩展) → CopyOut(kH次)
 */
#ifndef AVERAGE_POOLING_GRAD_H
#define AVERAGE_POOLING_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "average_pooling_grad_tiling_data.h"
#include "average_pooling_grad_tiling_key.h"

namespace NsAveragePoolingGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template<typename T>
class AveragePoolingGrad {
public:
    __aicore__ inline AveragePoolingGrad() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR dx, const AveragePoolingGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRow(uint64_t dyBase, uint64_t dxBase);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> dyQue;
    TBuf<QuePosition::VECCALC> expandedBuf;
    TBuf<QuePosition::VECCALC> castTmpBuf;

    GlobalTensor<T> dyGm;
    GlobalTensor<T> dxGm;

    uint64_t totalRows;
    uint64_t H_out, W_out;
    uint64_t H, W;
    uint64_t C;
    uint64_t kH, kW;
    float invKernelArea;

    uint64_t rowStart;
    uint64_t rowCount;
};

template<typename T>
__aicore__ inline void AveragePoolingGrad<T>::Init(
    GM_ADDR dy, GM_ADDR dx,
    const AveragePoolingGradTilingData* tilingData)
{
    this->totalRows = tilingData->totalRows;
    this->H_out = tilingData->H_out;
    this->W_out = tilingData->W_out;
    this->H = tilingData->H;
    this->W = tilingData->W;
    this->C = tilingData->C;
    this->kH = tilingData->kH;
    this->kW = tilingData->kW;
    this->invKernelArea = tilingData->invKernelArea;

    uint64_t blockNum = static_cast<uint64_t>(AscendC::GetBlockNum());
    uint64_t blockIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
    uint64_t rowsPerCore = (this->totalRows + blockNum - 1) / blockNum;

    this->rowStart = blockIdx * rowsPerCore;
    this->rowCount = (this->rowStart + rowsPerCore > this->totalRows)
                     ? (this->totalRows - this->rowStart)
                     : rowsPerCore;

    uint64_t dyTotalLen = this->totalRows * this->W_out;
    uint64_t dxTotalLen = (this->totalRows / this->H_out) * this->H * this->W;

    dyGm.SetGlobalBuffer((__gm__ T*)dy, dyTotalLen);
    dxGm.SetGlobalBuffer((__gm__ T*)dx, dxTotalLen);

    pipe.InitBuffer(dyQue, BUFFER_NUM, this->W_out * sizeof(T));
    pipe.InitBuffer(expandedBuf, this->W * sizeof(T));

    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        pipe.InitBuffer(castTmpBuf, this->W * sizeof(float));
    }
}

template<typename T>
__aicore__ inline void AveragePoolingGrad<T>::Process()
{
    for (uint64_t r = this->rowStart; r < this->rowStart + this->rowCount; ++r) {
        uint64_t n = r / (this->C * this->H_out);
        uint64_t rem = r % (this->C * this->H_out);
        uint64_t c = rem / this->H_out;
        uint64_t h_out = rem % this->H_out;

        uint64_t dyBase = ((n * this->C + c) * this->H_out + h_out) * this->W_out;
        uint64_t dxBase = ((n * this->C + c) * this->H + h_out * this->kH) * this->W;

        ProcessRow(dyBase, dxBase);
    }
}

template<typename T>
__aicore__ inline void AveragePoolingGrad<T>::ProcessRow(uint64_t dyBase, uint64_t dxBase)
{
    // CopyIn: 读一行 dy
    LocalTensor<T> dyRow = dyQue.AllocTensor<T>();
    {
        const uint32_t copyBytes = static_cast<uint32_t>(this->W_out * sizeof(T));
        DataCopyExtParams copyParams = {1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad(dyRow, dyGm[dyBase], copyParams, padParams);
    }
    dyQue.EnQue(dyRow);

    dyRow = dyQue.DeQue<T>();
    LocalTensor<T> expandedRow = expandedBuf.AllocTensor<T>();

    // Compute: scale + 水平扩展 (Duplicate)
    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        LocalTensor<float> dyFloat = castTmpBuf.AllocTensor<float>();

        Cast(dyFloat, dyRow, RoundMode::CAST_NONE, this->W_out);

        for (uint64_t i = this->W_out; i > 0; --i) {
            uint64_t idx = i - 1;
            float val = dyFloat.GetValue(idx) * this->invKernelArea;
            for (uint64_t j = 0; j < this->kW; ++j) {
                dyFloat.SetValue(idx * this->kW + j, val);
            }
        }

        Cast(expandedRow, dyFloat, RoundMode::CAST_RINT, this->W);
        castTmpBuf.FreeTensor(dyFloat);
    } else {
        Muls(dyRow, dyRow, static_cast<T>(this->invKernelArea), this->W_out);

        for (uint64_t i = this->W_out; i > 0; --i) {
            uint64_t idx = i - 1;
            T val = dyRow.GetValue(idx);
            for (uint64_t j = 0; j < this->kW; ++j) {
                expandedRow.SetValue(idx * this->kW + j, val);
            }
        }
    }

    dyQue.FreeTensor(dyRow);

    // CopyOut: 垂直扩散 expandedRow 到 dx 的 kH 行
    {
        const uint32_t copyBytes = static_cast<uint32_t>(this->W * sizeof(T));
        DataCopyExtParams copyParams = {1, copyBytes, 0, 0, 0};
        for (uint64_t j = 0; j < this->kH; ++j) {
            DataCopyPad(dxGm[dxBase + j * this->W], expandedRow, copyParams);
        }
    }

    expandedBuf.FreeTensor(expandedRow);
}

} // namespace NsAveragePoolingGrad
#endif // AVERAGE_POOLING_GRAD_H
