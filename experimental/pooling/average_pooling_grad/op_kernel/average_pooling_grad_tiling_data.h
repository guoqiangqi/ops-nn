/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file average_pooling_grad_tiling_data.h
 * \brief tiling data struct — 按 H_out 行切分, 每核处理整数行
 */

#ifndef _AVERAGE_POOLING_GRAD_TILING_DATA_H_
#define _AVERAGE_POOLING_GRAD_TILING_DATA_H_

struct AveragePoolingGradTilingData {
    uint64_t totalRows = 0;    // N * C * H_out, 每核自行计算 rowStart = blockIdx * rowsPerCore

    uint64_t H_out = 0;        // dy 空间高度
    uint64_t W_out = 0;        // dy 空间宽度
    uint64_t H = 0;            // dx 空间高度
    uint64_t W = 0;            // dx 空间宽度
    uint64_t C = 0;            // 通道数
    uint64_t kH = 0;           // 池化核高度
    uint64_t kW = 0;           // 池化核宽度
    float invKernelArea = 1.0f; // 1.0 / (kH * kW)
};
#endif
