/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_reduce_grad_tiling_data.h
 * \brief InTrainingReduceGrad tiling data 结构体（host/kernel 共享 POD）
 *
 * 字段语义：
 *   totalRows  : N*C 总行数（每行对应一个 (n,c) 的 H*W 区块）
 *   rowSize    : 每行长度 H*W
 *   baseRows   : 基础每核行数；前 pivot 个核多分一行
 *   pivot      : totalRows % usedCoreNum
 *   tileSize   : H*W 内层 tile 元素数（受 UB 与 SIMD 最小拍约束）
 *   innerLoops : ceil(rowSize / tileSize)
 *   nUsed      : 实际占用 core 数（== SetBlockDim 入参）
 *   invHW      : Host 预先算出的 1.0f / rowSize（AIV 标量管线无法把 u32 cast 成 float）
 */

#ifndef _IN_TRAINING_REDUCE_GRAD_TILING_DATA_H_
#define _IN_TRAINING_REDUCE_GRAD_TILING_DATA_H_

#include <cstdint>

struct InTrainingReduceGradTilingData {
    uint32_t totalRows  = 0U;
    uint32_t rowSize    = 0U;
    uint32_t baseRows   = 0U;
    uint32_t pivot      = 0U;
    uint32_t tileSize   = 0U;
    uint32_t innerLoops = 0U;
    uint32_t nUsed      = 0U;
    float    invHW      = 0.0f;
    uint32_t reserved   = 0U;
};

#endif  // _IN_TRAINING_REDUCE_GRAD_TILING_DATA_H_
