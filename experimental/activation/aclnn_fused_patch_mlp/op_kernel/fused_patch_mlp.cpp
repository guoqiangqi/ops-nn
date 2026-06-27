/* -------------------------------------------------------------------------
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ------------------------------------------------------------------------- */

#include "kernel_operator.h"

using namespace AscendC;

class KernelFusedPatchMlp {
public:
    __aicore__ inline void Init(GM_ADDR xGM, GM_ADDR wGM, GM_ADDR bGM, GM_ADDR yGM, GM_ADDR /*workspace*/,
                                GM_ADDR tilingGM)
    {
        GET_TILING_DATA(td, tilingGM);
        N_ = td.totalN;
        inFeat_ = td.inFeatures;
        hidden_ = td.hiddenSize;
        nLayers_ = td.numLayers;
        tileM_ = td.tileM;
        tileK_ = td.tileK;

        // ★ 修复: 防御性检查，防止无效输入导致未定义行为
        if (nLayers_ == 0 || N_ == 0) {
            N_ = 0;
            myRows_ = 0;
            return;
        }

        uint32_t bid = GetBlockIdx();
        uint32_t bDim = GetBlockNum();

        // ★ 修复: 防止 bDim 为 0 导致除零
        if (bDim == 0) {
            bDim = 1;
        }

        uint32_t rowsPer = (N_ + bDim - 1) / bDim;
        rowStart_ = bid * rowsPer;
        uint32_t rowEnd = rowStart_ + rowsPer;
        if (rowEnd > N_)
            rowEnd = N_;
        myRows_ = (rowEnd > rowStart_) ? rowEnd - rowStart_ : 0u;

        uint32_t totW = inFeat_ * hidden_;
        for (uint32_t l = 1; l < nLayers_; l++)
            totW += hidden_ * hidden_;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xGM), N_ * inFeat_);
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wGM), totW);
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bGM), nLayers_ * hidden_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yGM), N_ * hidden_);

        uint32_t maxIn = (inFeat_ > hidden_) ? inFeat_ : hidden_;
        pipe_.InitBuffer(inBuf_, tileM_ * maxIn * sizeof(half));
        pipe_.InitBuffer(outBuf_, tileM_ * hidden_ * sizeof(half));
        pipe_.InitBuffer(wBuf_, tileK_ * hidden_ * sizeof(half));
        pipe_.InitBuffer(bBuf_, hidden_ * sizeof(half));
        pipe_.InitBuffer(tmpBuf_, hidden_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // ★ 修复: 如果 N_==0 或 myRows_==0 或 nLayers_==0，直接返回
        if (N_ == 0 || myRows_ == 0 || nLayers_ == 0)
            return;

        for (uint32_t mOff = 0; mOff < myRows_; mOff += tileM_) {
            uint32_t curM = (mOff + tileM_ <= myRows_) ? tileM_ : myRows_ - mOff;
            ProcessTile(mOff, curM);
        }
    }

private:
    __aicore__ inline void ProcessTile(uint32_t mOff, uint32_t curM)
    {
        // ★ 修复: 额外的防御性检查
        if (nLayers_ == 0 || curM == 0)
            return;

        LocalTensor<half> inL = inBuf_.Get<half>();
        DataCopy(inL, xGm_[(rowStart_ + mOff) * inFeat_], curM * inFeat_);
        pipe_barrier(PIPE_ALL);

        uint32_t wOff = 0, bOff = 0, curInDim = inFeat_;

        for (uint32_t layer = 0; layer < nLayers_; layer++) {
            ComputeLinear(curM, curInDim, wOff, bOff);
            if (layer < nLayers_ - 1) {
                ComputeGELU(curM);
                Muls(inBuf_.Get<half>(), outBuf_.Get<half>(), static_cast<half>(1.0f), curM * hidden_);
            }
            wOff += curInDim * hidden_;
            bOff += hidden_;
            curInDim = hidden_;
        }

        pipe_barrier(PIPE_ALL);
        DataCopy(yGm_[(rowStart_ + mOff) * hidden_], outBuf_.Get<half>(), curM * hidden_);
    }

    // out[curM, hidden] = in[curM, curIn] @ W^T[curIn, hidden] + b
    __aicore__ inline void ComputeLinear(uint32_t curM, uint32_t curIn, uint32_t wOff, uint32_t bOff)
    {
        LocalTensor<half> in = inBuf_.Get<half>();
        LocalTensor<half> out = outBuf_.Get<half>();
        LocalTensor<half> b = bBuf_.Get<half>();
        LocalTensor<half> w = wBuf_.Get<half>();
        LocalTensor<half> tmp = tmpBuf_.Get<half>();

        DataCopy(b, bGm_[bOff], hidden_);
        pipe_barrier(PIPE_ALL);

        for (uint32_t i = 0; i < curM; i++)
            Muls(out[i * hidden_], b, static_cast<half>(1.0f), hidden_);

        for (uint32_t kOff = 0; kOff < curIn; kOff += tileK_) {
            uint32_t kLen = (kOff + tileK_ <= curIn) ? tileK_ : curIn - kOff;
            DataCopy(w, wGm_[wOff + kOff * hidden_], kLen * hidden_);
            pipe_barrier(PIPE_ALL);

            for (uint32_t k = 0; k < kLen; k++) {
                for (uint32_t i = 0; i < curM; i++) {
                    half scalar = in.GetValue(i * curIn + kOff + k);
                    Muls(tmp, w[k * hidden_], scalar, hidden_);
                    Add(out[i * hidden_], out[i * hidden_], tmp, hidden_);
                }
            }
        }
    }

    // GELU(x) = 0.5 * x * (1 + tanh(0.79788456 * (x + 0.044715 * x^3)))
    __aicore__ inline void ComputeGELU(uint32_t curM)
    {
        LocalTensor<half> out = outBuf_.Get<half>();
        LocalTensor<half> tmp = tmpBuf_.Get<half>();

        for (uint32_t i = 0; i < curM; i++) {
            LocalTensor<half> row = out[i * hidden_];
            Mul(tmp, row, row, hidden_);
            Mul(tmp, tmp, row, hidden_);
            Muls(tmp, tmp, static_cast<half>(0.044715f), hidden_);
            Add(tmp, row, tmp, hidden_);
            Muls(tmp, tmp, static_cast<half>(0.79788456f), hidden_);
            Tanh(tmp, tmp, hidden_);
            Adds(tmp, tmp, static_cast<half>(1.0f), hidden_);
            Mul(tmp, row, tmp, hidden_);
            Muls(row, tmp, static_cast<half>(0.5f), hidden_);
        }
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> inBuf_, outBuf_, wBuf_, bBuf_, tmpBuf_;
    GlobalTensor<half> xGm_, wGm_, bGm_, yGm_;
    uint32_t N_, inFeat_, hidden_, nLayers_, tileM_, tileK_;
    uint32_t rowStart_, myRows_;
};

extern "C" __global__ __aicore__ void fused_patch_mlp(GM_ADDR x, GM_ADDR weights, GM_ADDR biases, GM_ADDR y,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    KernelFusedPatchMlp op;
    op.Init(x, weights, biases, y, workspace, tiling);
    op.Process();
}
