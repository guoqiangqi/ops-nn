/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gru_grad_tiling_def.h
 * \brief gru_grad kernel 测试用 tiling 数据结构, 字段顺序需与 op_host/gru_grad_tiling.h
 *        中 GruGradTilingData 完全一致 (GET_TILING_DATA 通过 memcpy 还原)。
 */
#ifndef TEST_GRU_GRAD_TILING_DEF_H_
#define TEST_GRU_GRAD_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"

struct GruGradTilingDataTest {
    int64_t ubSize = 0;
    // RNN 输入维度
    int64_t timeStep = 0;
    int64_t batch = 0;
    int64_t inputSize = 0;
    int64_t hiddenSize = 0;
    int64_t isBias = 0;
    int64_t isSeqLength = 0;

    // vector 分块参数
    int64_t singleCoreM = 0;
    int64_t singleCoreMTail = 0;
    int64_t singleCoreN = 0;
    int64_t singleCoreNTail = 0;
    int64_t baseN = 0;
    int64_t baseM = 0;
    int64_t mCnt = 0;
    int64_t nCnt = 0;

    // reduce 分块参数
    int64_t singleCoreReduceN = 0;
    int64_t singleCoreReduceNTail = 0;
    int64_t baseReduceN = 0;
    int64_t nReduceCnt = 0;
    int64_t maxReduceNumOnce = 0;
    int64_t reduceBlockSize = 0;

    // RNN 属性
    int64_t direction = 0;

    // split/concat 参数
    int64_t inputSizeAligned = 0;
    int64_t hiddenSizeAligned = 0;
    int64_t oneLineAligned = 0;

    CutBatchTiling dxhInputTiling;
    CutBatchTiling dxhHiddenTiling;
    CutBatchTiling xhInputTiling;
    CutBatchTiling xhHiddenTiling;

    // matmul 参数 (顺序与 GruGradTilingData 一致)
    TCubeTiling dwIhMMParam;
    TCubeTiling dwHhMMParam;
    TCubeTiling dgateMMParam;
    TCubeTiling dxMMParam;
};

inline void InitGruGradTilingDataTest(uint8_t* tiling, GruGradTilingDataTest* data)
{
    memcpy(data, tiling, sizeof(GruGradTilingDataTest));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    GruGradTilingDataTest tiling_data;           \
    InitGruGradTilingDataTest(tiling_arg, &tiling_data)
#endif  // TEST_GRU_GRAD_TILING_DEF_H_
