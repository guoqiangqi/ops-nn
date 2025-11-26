/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softplus_backward_tiling_data.h
 * \brief tiling data struct
 */


 #ifndef SOFTPLUS_BACKWARD_TILING_KERNEL_H
#define SOFTPLUS_BACKWARD_TILING_KERNEL_H
#include <cstdint>

// Kernel端纯结构体：与Host端TilingData字段一一对应，但不依赖任何Host头文件
struct SoftplusBackwardTilingData  {
    uint32_t smallCoreDataNum;
    uint32_t bigCoreDataNum;
    uint32_t finalBigTileNum;
    uint32_t finalSmallTileNum;
    uint32_t tileDataNum;
    uint32_t smallTailDataNum;
    uint32_t bigTailDataNum;
    uint32_t tailBlockNum;
    uint32_t bigprocessDataNum_computes;
    uint32_t smallprocessDataNum_computes;
    uint32_t tailbigprocessDataNum_computes;
    uint32_t tailsmallprocessDataNum_computes;
    uint32_t dataType;       // 0=float16, 1=float32, 2=bfloat16
    uint32_t typeLength;
    float beta;
    float threshold;
};

#endif // SOFTPLUS_BACKWARD_TILING_KERNEL_H