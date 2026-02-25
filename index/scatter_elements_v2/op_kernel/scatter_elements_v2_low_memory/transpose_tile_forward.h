/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file transpose_tile_forward.h
 * \brief 完成var/indices/updates向workspace的转置，并在转置过程中进行cast操作
 *      T: float U: float
 *      T: int32_t U: int32_t
 *      T: half U: float
 *      T: bf16 U: float
 *      T: uint8 U: half
 *      T: int8 U: half
 *      T: bool U: half
 *      T: int64 U: int32
 */

#ifndef TRANSPOSE_TILE_FORWARD_H
#define TRANSPOSE_TILE_FORWARD_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;
constexpr uint32_t CACHE_CAPACITY = 16384;
constexpr uint32_t BYTE_ALIGNMENT = 32;
constexpr uint32_t BASE_TILE_SIZE = 128;

template <typename T, typename U, const uint32_t MODE>
class TransposeTileForward {
public:
    __aicore__ inline TransposeTileForward() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<U>& dstGm, LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        // 分配ub空间
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<U>(); // 在有需要时原地cast
        this->dstUbLocal = this->allUbLocal[CACHE_CAPACITY * sizeof(U)].template ReinterpretCast<U>();
        this->gatherIndices = this->allUbLocal[CACHE_CAPACITY * sizeof(U) + CACHE_CAPACITY * sizeof(U)].template ReinterpretCast<uint32_t>();
    }
    
    __aicore__ inline void SetShape(uint32_t rows, uint32_t cols, uint32_t tileCols) {
        this->rows = rows;
        this->cols = cols;
        this->tileCols = tileCols;
    }

    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }
    
private:
    // cpu等待vector计算单元完成计算
    __aicore__ inline void PIPE_V_S() {
        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);
    }
    // cpu等待MTE2搬运单元完成搬运
    __aicore__ inline void PIPE_MTE2_S() {
        event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    }
    // cpu等待MTE3搬运单元完成搬运
    __aicore__ inline void PIPE_MTE3_S() {
        event_t eventIDMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
        WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
    }
private:
    GlobalTensor<T> srcGm;
    GlobalTensor<U> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t rows; // 原始矩阵的行数
    uint32_t cols; // 原始矩阵的列数
    uint32_t tileCols; // 本块要转置的列数（本块要转置的行数就是rows）
    uint32_t coreNums;
    
    LocalTensor<U> srcUbLocal;
    LocalTensor<U> dstUbLocal;
    LocalTensor<uint32_t> gatherIndices;
};
}

# endif