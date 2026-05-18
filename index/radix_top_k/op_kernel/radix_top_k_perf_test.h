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
 * \file radix_top_k.h
 * \brief Radix TopK kernel implementation
 */

#include "kernel_operator.h"
#include "radix_top_k_struct.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"

namespace RadixTopK {
using namespace AscendC;

static const uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
static const uint32_t REPEAT_SIZE = 256;
static const uint32_t BYTE_SIZE = 8;
static const uint32_t TWO_BIT = 2;
static const uint32_t NUM_VALUE_2BIT = 4;
static const uint32_t INT32_NUM_PER_REPEAT = 64;
static const int32_t XOR_OP_VALUE = 0x80000000;
static const int16_t XOR_OP_VALUE_16 = 0x8000;
static const uint32_t HALF_SAFE_MAX = 2048;
static const uint32_t BUFFER_NUM = 1;

template <typename T, bool largest>
class RadixTopKLarge {
public:
    __aicore__ inline RadixTopKLarge(TPipe &tpipe, const RadixTopKTilingData &tilingData) : tpipe_(tpipe), tiling_(tilingData){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace)
    {
        InitParams();
        this->xGm_.SetGlobalBuffer((__gm__ T*)x);
        this->valueGm_.SetGlobalBuffer((__gm__ T*)values);
        this->indexGm_.SetGlobalBuffer((__gm__ int32_t*)indices);
        // Workspace
        this->globalHistGm_.SetGlobalBuffer((__gm__ int32_t*)workspace);
        // 每个核内等于边界值的元素数的累计和（包括前序核）
        this->boundaryBinCumSumGm_.SetGlobalBuffer((__gm__ int32_t*)workspace + 4 * 48);
        this->coreTopKGm_.SetGlobalBuffer((__gm__ int32_t*)workspace + 4 * 48 + coreNum_);
        InitBuffers();
    }

    __aicore__ inline void InitParams()
    {
        blockIdx_ = GetBlockIdx();
        xAlign_ = BLOCK_SIZE / sizeof(T);
        coreNum_ = tiling_.coreNum;
        formerCoreNum_ = tiling_.formerCoreNum;
        formerTileNum_ = tiling_.formerTileNum;
        tailTileNum_ = tiling_.tailTileNum;
        formerTileLen_ = tiling_.formerTileLen;
        tailTileLen_ = blockIdx_ != coreNum_ - 1 ? formerTileLen_ : tiling_.tailTileLen;
        batch_ = tiling_.batch;
        sortLen_ = tiling_.sortLen;
        tileNum_ = blockIdx_ < formerCoreNum_ ? formerTileNum_ : tailTileNum_;
        tileLen_ = formerTileLen_;
        tileNumAlign_ = ops::CeilAlign(tileNum_, BLOCK_SIZE / sizeof(int32_t));
        round_ = sizeof(T) == TWO_BIT ? 8 : 16;
        kValue_ = tiling_.kValue;
        // topkTiling_ = tiling_.topkTiling;
    }

    __aicore__ inline void InitBuffers()
    {
        // TODO:ALIGN
        tpipe_.InitBuffer(xQue_, BUFFER_NUM, tileLen_ * sizeof(float));
        tpipe_.InitBuffer(tileTopKBuf_, tileNumAlign_ * sizeof(int32_t));
        uint32_t tileHistSize = NUM_VALUE_2BIT * tileNumAlign_ * sizeof(int32_t);
        uint32_t cmpMaskSize = tileLen_ * sizeof(uint8_t) / BYTE_SIZE;
        uint32_t tempBufSize = AscendC::Std::max(tileHistSize, cmpMaskSize);
        tpipe_.InitBuffer(tempBuf_, tempBufSize);

        tpipe_.InitBuffer(globalHistQue_, 1, NUM_VALUE_2BIT * sizeof(int32_t));
        tpipe_.InitBuffer(outValueQue_, BUFFER_NUM, tileLen_ * sizeof(float));
        tpipe_.InitBuffer(outIndexQue_, BUFFER_NUM, tileLen_ * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<int32_t> outIndexLocal = outIndexQue_.AllocTensor<int32_t>();
        uint32_t dataNum = 14336;
        uint32_t repeatTimes = dataNum / 2048;
        uint32_t remain = dataNum % 2048;
        // 方案A
        CreateVecIndex(outIndexLocal, 0, 2048);
        for (int i = 1; i < repeatTimes; i++) {
            Adds(outIndexLocal[2048 * i], outIndexLocal, 2048 * i, 2048);
        }
        Adds(outIndexLocal[dataNum - remain], outIndexLocal, dataNum - remain, remain);
        // 方案B
        CreateVecIndex(outIndexLocal, 0, dataNum);
        outIndexQue_.FreeTensor(outIndexLocal);
    }

private:
    TPipe& tpipe_;
    // tilingData
    const RadixTopKTilingData &tiling_;

    // 核内参数
    uint64_t blockIdx_;
    uint64_t xAlign_;
    uint64_t tileLen_;
    uint64_t tileNum_;
    uint64_t formerCoreNum_;
    uint64_t formerTileNum_;
    uint64_t tailTileNum_;
    uint64_t formerTileLen_;
    uint64_t tailTileLen_;
    uint64_t tileNumAlign_;
    uint64_t round_;
    int32_t involvedMask_;
    int16_t involvedMask16_;
    int32_t andMask_;
    int16_t andMask16_;
    int32_t boundaryBin;
    int32_t boundaryBinPrev;
    int32_t globalHistBoundaryNum_;
    TopkTiling topkTiling_;

    // 全局参数
    int32_t coreNum_;
    uint64_t totalTileNum_;
    uint64_t batch_;
    uint64_t sortLen_;
    uint64_t kValue_;
    uint64_t totalDefinitelyInTopK_;
    uint64_t remainK_;

    TQue<QuePosition::VECIN, 1> xQue_;
    TQue<QuePosition::VECOUT, 1> outValueQue_; // 输出value
    TQue<QuePosition::VECOUT, 1> outIndexQue_; // 输出index
    TQue<QuePosition::VECOUT, 1> tileHistQue_; // bin-major
    TQue<QuePosition::VECOUT, 1> globalHistQue_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> valueGm_;
    GlobalTensor<int32_t> indexGm_;
    GlobalTensor<int32_t> tileHistGm_;
    GlobalTensor<int32_t> globalHistGm_;
    GlobalTensor<int32_t> boundaryBinCumSumGm_;
    GlobalTensor<int32_t> coreTopKGm_;

    TBuf<TPosition::VECCALC> tileTopKBuf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    TBuf<TPosition::VECCALC> bitCountMapBuf_;
};
} // namespace RadixTopK
