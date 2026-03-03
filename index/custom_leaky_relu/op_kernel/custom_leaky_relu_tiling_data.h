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
 * \file custom_leaky_relu_tiling_data.h
 * \brief tiling data struct - Leaky ReLU算子的tiling数据结构定义
 * \details 包含每个核处理元素数、tile大小、内循环次数和alpha参数
 */

#ifndef __CUSTOM_LEAKY_RELU_TILLING_DATA_H__
#define __CUSTOM_LEAKY_RELU_TILLING_DATA_H__

/**
 * \struct CustomLeakyReluTilingData
 * \brief Leaky ReLU算子的tiling数据结构
 * 
 * 该结构体在Host端计算，传递到Device端kernel使用
 * - elementsPerCore: 每个AI Core需要处理的元素总数
 * - tileSize: 每次迭代处理的tile大小（32字节对齐）
 * - innerLoops: 完整tile的循环次数
 * - tailSize: 最后一个tile的元素数（处理非对齐情况）
 * - alpha: Leaky ReLU的负斜率参数
 */
struct CustomLeakyReluTilingData {
    uint32_t elementsPerCore;  // 每个核处理的元素数量
    uint32_t tileSize;         // Tile大小（建议2048，32字节对齐）
    uint32_t innerLoops;       // 完整tile的循环次数
    uint32_t tailSize;         // 最后一个tile的元素数（可能非对齐）
    float alpha;               // Leaky ReLU负斜率参数
};

#endif
