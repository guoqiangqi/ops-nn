/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#ifndef CONV_ROT_QUANT_H
#define CONV_ROT_QUANT_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"

namespace ConvRotQuantOpt {
using namespace AscendC;
using namespace matmul;

constexpr int64_t BASE_M = 64; 
constexpr uint32_t BUFFER_NUM = 2;

using aType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using bType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using cType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using MatmulImplType = matmul::MatmulImpl<aType, bType, cType>;

struct InitParams {
    GM_ADDR x;
    GM_ADDR rot;
    GM_ADDR y;
    GM_ADDR scale;
    GM_ADDR workspace;
    TPipe *pipe;
    ConvRotQuantTilingData *tilingData;
};

constexpr uint32_t SYNC_MODE = 0x2;
constexpr uint32_t SYNC_C2V_0 = 0x1;

template <typename xDtype, typename yDtype>
class ConvRotQuant {
public:
    __aicore__ inline ConvRotQuant(MatmulImplType &mm) : mm_(mm) {}

    __aicore__ inline void Init(const InitParams &params);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CubeProcessRows(int64_t mStart, int64_t mSize);

    GlobalTensor<xDtype> xGm_;
    GlobalTensor<xDtype> rotGm_;
    GlobalTensor<yDtype> yGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> workspaceGm_;

    TQue<QuePosition::VECIN, BUFFER_NUM> mmOutQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;
    TBuf<TPosition::VECCALC> tmpBuff_;

    int64_t M_;
    int64_t N_;
    int64_t K_;
    int64_t numBlocks_;
    int64_t virtualM_;
    int64_t coreNum_;
    int64_t rowsPerCore_;


    TPipe *pipe_;
    uint32_t coreIdx_;

    MatmulImplType &mm_;

};

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::Init(const InitParams &params)
{
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xDtype *>(params.x));
    rotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xDtype *>(params.rot));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ yDtype *>(params.y));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.scale));
    workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.workspace));

    M_ = params.tilingData->M;
    N_ = params.tilingData->N;
    K_ = params.tilingData->K;
    numBlocks_ = params.tilingData->numBlocks;
    virtualM_ = params.tilingData->virtualM;
    coreNum_ = params.tilingData->coreNum;
    rowsPerCore_ = params.tilingData->rowsPerCore;

    pipe_ = params.pipe;
    coreIdx_ = GetBlockIdx();

    if ASCEND_IS_AIC {

    }

    if ASCEND_IS_AIV {
        // AIV core不需要做matmul计算
        return;
    }

    SyncAll();
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::CubeProcessRows(
    int64_t mStart, int64_t mSize)
{
    if (mSize <= 0) return;

    // 计算偏移量
    uint64_t offset = static_cast<uint64_t>(mStart) * static_cast<uint64_t>(N_);

    // 设置matmul的输入输出形状
    // 注意：这里mSize是当前core需要处理的实际行数
    uint64_t totalVirtualRows = mSize * virtualM_;
    mm_.SetOrgShape(totalVirtualRows, K_, K_);
    mm_.SetSingleShape(totalVirtualRows, K_, K_);
    mm_.SetTensorA(xGm_[offset]);
    mm_.SetTensorB(rotGm_[0]);
    while (mm_.Iterate()) {
        mm_.GetTensorC(workspaceGm_[offset], 0, true);
    }
    mm_.End();
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::Process()
{
    int64_t totalBlocks = (M_ + BASE_M - 1) / BASE_M;

    for (int64_t blockIdx = 0; blockIdx < totalBlocks; blockIdx++) {
        int64_t blockStart = blockIdx * BASE_M;
        int64_t remainingRows = M_ - blockStart;
        int64_t currentBlockSize = (BASE_M < remainingRows) ? BASE_M : remainingRows;

        // 计算每个core在这个block中需要处理的起始行
        int64_t mStart = blockStart + coreIdx_ * rowsPerCore_;
        int64_t blockEnd = blockStart + currentBlockSize;

        int64_t mSize;
        if (mStart >= blockEnd) {
            mSize = 0;
        } else {
            int64_t currCoreEnd = mStart + rowsPerCore_;
            if (currCoreEnd > blockEnd) {
                mSize = blockEnd - mStart;
            } else {
                mSize = rowsPerCore_;
            }
        }

        if ASCEND_IS_AIC {
            if (mSize > 0) {
                CubeProcessRows(mStart, mSize);
            }
            SyncAll();
            // 同步AIV核
            CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_C2V_0);
        }

        if ASCEND_IS_AIV {
            // AIV核需要等待AIC核完成matmul计算
            CrossCoreWaitFlag(SYNC_C2V_0);
            return;
        }
    }
}

} // namespace ConvRotQuantOpt

#endif // CONV_ROT_QUANT_H