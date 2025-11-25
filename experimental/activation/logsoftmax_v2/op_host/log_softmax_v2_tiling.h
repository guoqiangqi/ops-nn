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

#ifndef LOGSOFTMAX_V2_TILING_DEF_H
#define LOGSOFTMAX_V2_TILING_DEF_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

/*!
 * \file log_softmax_v2_tiling.h
 * \brief LogSoftmaxV2 tiling data definition
 */

namespace optiling {

struct LogSoftmaxV2CompileInfo {};

BEGIN_TILING_DATA_DEF(LogSoftmaxV2TilingData)
    // 整个 tensor 元素个数
    TILING_DATA_FIELD_DEF(int64_t, totalSize);
    // axis 之前各维的乘积
    TILING_DATA_FIELD_DEF(int64_t, outerSize);
    // axis 这一维的长度
    TILING_DATA_FIELD_DEF(int64_t, axisSize);
    // axis 之后各维的乘积
    TILING_DATA_FIELD_DEF(int64_t, innerSize);
    // 启动多少个 aicore
    TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
    // 归一化后的 axis（>=0）
    TILING_DATA_FIELD_DEF(int32_t, axis);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LogSoftmaxV2, LogSoftmaxV2TilingData)

}  // namespace optiling

#endif  // LOGSOFTMAX_V2_TILING_DEF_H
