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
 * \file mse_loss_one_core_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __MSE_LOSS_ONE_CORE_CUSTOM_TILLING_DATA_H__
#define __MSE_LOSS_ONE_CORE_CUSTOM_TILLING_DATA_H__

#include <cstdint>

struct MseLossOneCoreCustomTilingData {
    uint32_t totalElems;    // 总元素数量
    uint32_t tileSize;      // Tile大小
    uint32_t numTiles;      // Tile数量
    uint32_t tailSize;      // 最后一个tile的元素数
    uint32_t vecLen;        // 向量寄存器长度(256/4=64)
    uint32_t reductionMode; // 0: mean, 1: sum, 2: none
};
#endif
