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
 * \file quantize_tiling_data.h
 * \brief Quantize算子Tiling数据结构定义
 */

#ifndef __QUANTIZE_TILING_DATA_H__
#define __QUANTIZE_TILING_DATA_H__

#include <stdint.h>

struct QuantizeTilingData {
    int64_t totalLength;       // 输入数据总元素数
    int64_t tileNum;           // Tile总数
    int64_t tileDataNum;       // 每个Tile的数据元素数
    int64_t coreNum;           // 使用的AI Core数量
    int64_t numEachCore;       // 每个Core处理的基础数据量
    int64_t lastCoreNum;       // 最后一个Core处理的余数数据量
    bool hasZeroPoints;        // 是否存在zero_points输入
    int32_t dtype;             // 输出数据类型编码（0:int8, 1:uint8, 2:int32）
    int32_t inputDtype;        // 输入数据类型编码（0:fp16, 1:fp32, 2:bf16）
    bool isPerTensor;          // 是否per-tensor模式
    int32_t minIntValue;       // 输出最小值（int8:-128, uint8:0, int32:-2147483648）
    int32_t maxIntValue;       // 输出最大值（int8:127, uint8:255, int32:2147483647）
    int32_t axis;              // 量化维度（per-channel模式）
    int64_t channelSize;       // 通道数（scales/zp元素数）
    int64_t channelStride;     // 通道stride（沿axis维度的stride）
    int64_t innerSize;         // 内部元素数（每个通道内的元素数）
};

#endif
