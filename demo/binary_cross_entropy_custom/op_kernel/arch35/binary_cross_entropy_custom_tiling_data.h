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
 * \file binary_cross_entropy_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __BINARY_CROSS_ENTROPY_CUSTOM_TILLING_DATA_H__
#define __BINARY_CROSS_ENTROPY_CUSTOM_TILLING_DATA_H__

struct BinaryCrossEntropyCustomTilingData {
    uint32_t usedCoreNum;       // Number of cores used
    uint32_t elementsPerCore;   // Elements per core
    uint32_t tileSize;          // Tile size (2048, 32-byte aligned)
    uint32_t innerLoops;        // Full tile loop count
    uint32_t tailSize;          // Tail elements (may be unaligned)
    uint32_t totalElements;     // Total element count
    uint32_t vecLen;            // Vector length (256 / sizeof(float) = 64)
    uint32_t reductionMode;     // Reduction mode: 0=mean, 1=sum
    uint32_t hasWeight;         // Whether weight is provided: 0=no, 1=yes
};
#endif
