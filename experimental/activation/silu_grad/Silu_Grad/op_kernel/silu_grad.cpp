/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file silu_grad.cpp
 */
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// 输入dy和x必须是相同类型
static_assert(std::is_same_v<DTYPE_DY, DTYPE_X>, "Inputs dy and x must be the same dtype.");
// 输入类型必须是float16、float32或bfloat16
static_assert(std::is_same_v<DTYPE_DY, half> || std::is_same_v<DTYPE_DY, float> || std::is_same_v<DTYPE_DY, bfloat16_t>, 
              "Input dtype must be float16, float32 or bfloat16");

// 定义输出类型与输入相同
using DTYPE_DX = DTYPE_DY;

class KernelSiluGrad {
public:
    __aicore__ inline KernelSiluGrad() {}
    
    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR dx,
                                uint32_t totalLength, uint32_t ALIGN_NUM,
                                uint32_t tileDataNum, uint32_t block_size,
                                uint32_t aivNum, uint32_t core_size,
                                uint32_t core_remain,
                                uint32_t ubDataNumber, uint32_t sizeofdatatype)
    {
        uint32_t blockIdx = GetBlockIdx();
        if (blockIdx < aivNum - 1) {
            this->blockLength = core_size;
        } else {
            this->blockLength = core_size + core_remain;
        }
        
        this->blockLength = this->blockLength + 
            (this->blockLength % ALIGN_NUM ? ALIGN_NUM - this->blockLength % ALIGN_NUM : 0);
        
        this->tileDataNum = tileDataNum;
        this->tileNum = (this->blockLength + this->tileDataNum - 1) / this->tileDataNum;
        this->block_size = block_size;

        auto startPointer = core_size * blockIdx;

        dyGm.SetGlobalBuffer((__gm__ DTYPE_DY*)dy + startPointer, this->blockLength);
        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + startPointer, this->blockLength);
        dxGm.SetGlobalBuffer((__gm__ DTYPE_DX*)dx + startPointer, this->blockLength);

        pipe.InitBuffer(inQueueDY, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_DY));
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueDX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_DX));
        
        pipe.InitBuffer(negXBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(expNegXBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(onePlusExpBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(sigmoidXBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(oneMinusSigmoidBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(xMulOneMinusBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(onePlusXMulBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(sigmoidMulBuf, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(constBuf, this->tileDataNum * sizeof(float));


        if constexpr (!std::is_same_v<DTYPE_DY, float>) {
            pipe.InitBuffer(castDYBuf, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(castXBuf, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(castDXBuf, this->tileDataNum * sizeof(float));
        }

        uint32_t expectedBufNum = 3 + 9 + (std::is_same_v<DTYPE_DY, float> ? 0 : 3);
        ASSERT(ubDataNumber == expectedBufNum * 2 && "UB buffer number mismatch");
    }

    __aicore__ inline void Process() {
        int32_t loopCount = this->tileNum;
        for (int32_t i = 0; i < loopCount - 1; i++) {
            CopyIn(i, this->tileDataNum);
            Compute(i, this->tileDataNum);
            CopyOut(i, this->tileDataNum);
        }
        uint32_t lastLength = this->blockLength - this->tileDataNum * (loopCount - 1);
        if (lastLength > 0) {
            CopyIn(loopCount - 1, lastLength);
            Compute(loopCount - 1, lastLength);
            CopyOut(loopCount - 1, lastLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t length) {
        LocalTensor<DTYPE_DY> dyLocal = inQueueDY.AllocTensor<DTYPE_DY>();
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();

        DataCopy(dyLocal, dyGm[progress * this->tileDataNum], length);
        DataCopy(xLocal, xGm[progress * this->tileDataNum], length);

        inQueueDY.EnQue(dyLocal);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline LocalTensor<float> PreDeQueCastDY(uint32_t length) {
        if constexpr (std::is_same_v<DTYPE_DY, float>) {
            return inQueueDY.DeQue<float>();
        } else {
            LocalTensor<float> dyCalc = castDYBuf.Get<float>();
            LocalTensor<DTYPE_DY> dyRaw = inQueueDY.DeQue<DTYPE_DY>();
            Cast(dyCalc, dyRaw, RoundMode::CAST_NONE, length);
            inQueueDY.FreeTensor(dyRaw);
            return dyCalc;
        }
    }

    __aicore__ inline LocalTensor<float> PreDeQueCastX(uint32_t length) {
        if constexpr (std::is_same_v<DTYPE_X, float>) {
            return inQueueX.DeQue<float>();
        } else {
            LocalTensor<float> xCalc = castXBuf.Get<float>();
            LocalTensor<DTYPE_X> xRaw = inQueueX.DeQue<DTYPE_X>();
            Cast(xCalc, xRaw, RoundMode::CAST_NONE, length);
            inQueueX.FreeTensor(xRaw);
            return xCalc;
        }
    }

    __aicore__ inline LocalTensor<float> PreAllocateDX() {
        if constexpr (std::is_same_v<DTYPE_DX, float>) {
            return outQueueDX.AllocTensor<float>();
        } else {
            return castDXBuf.Get<float>();
        }
    }

    __aicore__ inline void PostReleaseCastEnQue(LocalTensor<float>& dxCalc, uint32_t length) {
        if constexpr (std::is_same_v<DTYPE_DX, float>) {
            outQueueDX.EnQue(dxCalc);
        } else {
            LocalTensor<DTYPE_DX> dxLocal = outQueueDX.AllocTensor<DTYPE_DX>();
            Cast(dxLocal, dxCalc, RoundMode::CAST_ROUND, length);
            outQueueDX.EnQue(dxLocal);
        }
    }

    __aicore__ inline void Compute(int32_t progress, uint32_t length) {
        // 获取输入
        LocalTensor<float> dyLocal = PreDeQueCastDY(length);
        LocalTensor<float> xLocal = PreDeQueCastX(length);
        LocalTensor<float> dxLocal = PreAllocateDX();

        // 获取中间计算缓冲区
        LocalTensor<float> negX = negXBuf.Get<float>();
        LocalTensor<float> expNegX = expNegXBuf.Get<float>();
        LocalTensor<float> onePlusExp = onePlusExpBuf.Get<float>();
        LocalTensor<float> sigmoidX = sigmoidXBuf.Get<float>();
        LocalTensor<float> oneMinusSigmoid = oneMinusSigmoidBuf.Get<float>();
        LocalTensor<float> xMulOneMinus = xMulOneMinusBuf.Get<float>();
        LocalTensor<float> onePlusXMul = onePlusXMulBuf.Get<float>();
        LocalTensor<float> sigmoidMul = sigmoidMulBuf.Get<float>();
        LocalTensor<float> constBuf = this->constBuf.Get<float>();

        const float one = 1.0f;
        const float negOne = -1.0f;

        // 步骤1: 计算 -x
        Duplicate(constBuf, negOne, length);
        Mul(negX, xLocal, constBuf, length);

        // 步骤2: 计算 exp(-x)
        Exp(expNegX, negX, length);

        // 步骤3: 计算 1 + exp(-x)
        Duplicate(constBuf, one, length);
        Add(onePlusExp, constBuf, expNegX, length);

        // 步骤4: 计算 sigmoid(x) = 1 / (1 + exp(-x))
        Duplicate(constBuf, one, length);
        Div(sigmoidX, constBuf, onePlusExp, length);

        // 步骤5: 计算 1 - sigmoid(x)
        Duplicate(constBuf, one, length);
        Sub(oneMinusSigmoid, constBuf, sigmoidX, length);

        // 步骤6: 计算 x * (1 - sigmoid(x))
        Mul(xMulOneMinus, xLocal, oneMinusSigmoid, length);

        // 步骤7: 计算 1 + x * (1 - sigmoid(x))
        Duplicate(constBuf, one, length);
        Add(onePlusXMul, constBuf, xMulOneMinus, length);

        // 步骤8: 计算 sigmoid(x) * (1 + x * (1 - sigmoid(x)))
        Mul(sigmoidMul, sigmoidX, onePlusXMul, length);

        // 步骤9: 计算 dx = dy * sigmoidMul
        Mul(dxLocal, dyLocal, sigmoidMul, length);

        // 后处理
        PostReleaseCastEnQue(dxLocal, length);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t length) {
        LocalTensor<DTYPE_DX> dxLocal = outQueueDX.DeQue<DTYPE_DX>();
        DataCopy(dxGm[progress * this->tileDataNum], dxLocal, length);
        outQueueDX.FreeTensor(dxLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDY;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueDX;
    
    // 中间计算缓冲区 - 9个
    TBuf<QuePosition::VECCALC> negXBuf;
    TBuf<QuePosition::VECCALC> expNegXBuf;
    TBuf<QuePosition::VECCALC> onePlusExpBuf;
    TBuf<QuePosition::VECCALC> sigmoidXBuf;
    TBuf<QuePosition::VECCALC> oneMinusSigmoidBuf;
    TBuf<QuePosition::VECCALC> xMulOneMinusBuf;
    TBuf<QuePosition::VECCALC> onePlusXMulBuf;
    TBuf<QuePosition::VECCALC> sigmoidMulBuf;
    TBuf<QuePosition::VECCALC> constBuf;
    
    // 类型转换缓冲区 - 3个
    TBuf<QuePosition::VECCALC> castDYBuf;
    TBuf<QuePosition::VECCALC> castXBuf;
    TBuf<QuePosition::VECCALC> castDXBuf;

    // 全局张量
    GlobalTensor<DTYPE_DY> dyGm;
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_DX> dxGm;

    // 参数
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t block_size;
};

extern "C" __global__ __aicore__ void silu_grad(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, 
                                                GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelSiluGrad op;
    
    op.Init(dy, x, dx, 
            tiling_data.totalLength, 
            tiling_data.ALIGN_NUM, 
            tiling_data.tileDataNum,
            tiling_data.block_size,
            tiling_data.aivNum, 
            tiling_data.core_size, 
            tiling_data.core_remain,
            tiling_data.ubDataNumber,
            tiling_data.sizeofdatatype);
    op.Process();
}