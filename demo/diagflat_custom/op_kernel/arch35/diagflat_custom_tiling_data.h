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
 * \file diagflat_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __DIAGFLAT_CUSTOM_TILLING_DATA_H__
#define __DIAGFLAT_CUSTOM_TILLING_DATA_H__

#include <cstdint>

struct DiagflatCustomTilingData {
    uint32_t inputSize;      // 输入元素个数
    uint32_t outputSize;     // 输出矩阵维度 (N+|offset|)
    int32_t offset;          // 对角线偏移
    uint32_t rowsPerCore;    // 每个core处理的行数
    uint32_t tileLength;     // 输入加载的tile大小
    uint32_t blockDim;       // 使用的核数
};
#endif
