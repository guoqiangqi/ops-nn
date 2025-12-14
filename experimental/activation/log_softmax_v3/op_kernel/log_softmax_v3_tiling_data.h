/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v3_tiling_data.h
 * \brief LogSoftmaxV3 tiling data struct definition for kernel side
 */


#ifndef LOG_SOFTMAX_V3_TILING_DATA_H
#define LOG_SOFTMAX_V3_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// ✅ 用宏定义，保证和 host 侧 BEGIN_TILING_DATA_DEF 完全一致的布局/对齐
BEGIN_TILING_DATA_DEF(LogSoftmaxV3TilingData)
  TILING_DATA_FIELD_DEF(int64_t, totalSize);
  TILING_DATA_FIELD_DEF(int64_t, outerSize);
  TILING_DATA_FIELD_DEF(int64_t, axisSize);
  TILING_DATA_FIELD_DEF(int64_t, innerSize);
  TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
  TILING_DATA_FIELD_DEF(int32_t, axis);
END_TILING_DATA_DEF;

// struct LogSoftmaxV3TilingData {
//     int64_t  totalSize;
//     int64_t  outerSize;
//     int64_t  axisSize;
//     int64_t  innerSize;
//     uint32_t needCoreNum;
//     int32_t  axis;
// };

#endif // LOG_SOFTMAX_V3_TILING_DATA_H