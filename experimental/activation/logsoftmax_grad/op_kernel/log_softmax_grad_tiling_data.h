/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_tiling_data.h
 * \brief tiling data struct for LogSoftmaxGrad
 */

#ifndef LOG_SOFTMAX_GRAD_TILING_DATA_H_
#define LOG_SOFTMAX_GRAD_TILING_DATA_H_

#include <cstdint>

/**
 * 与 Ascend C Kernel 对齐的 tiling 数据
 * 对应 Kernel<T>::Init(...) 里用到的：
 *   outerSize_ / axisSize_ / innerSize_ / totalElems_
 *   coreNum_   / tileSize_
 */
struct LogSoftmaxGradTilingData {
    int64_t outerSize;    // 轴之前的元素数之积
    int64_t axisSize;     // 在 axis 上的长度
    int64_t innerSize;    // 轴之后的元素数之积
    int64_t totalElems;   // outerSize * axisSize * innerSize

    int64_t tileSize;     // 每次在 axis 上处理的元素数（可由 tiling 决策）
    int64_t needCoreNum;  // 实际参与计算的 AICore 数（tiling 决策）
};

#endif  // LOG_SOFTMAX_GRAD_TILING_DATA_H_
