/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file mul_example_tiling_data.h
 * \brief MulExample 算子的 TilingData 结构定义
 */

#ifndef _MUL_EXAMPLE_TILING_DATA_H_
#define _MUL_EXAMPLE_TILING_DATA_H_

#include <cstdint>

struct MulExampleTilingData {
    int64_t totalNum = 0;    // 待处理的总元素个数
    int64_t blockFactor = 0; // 每个 AI Core 处理的元素个数
    int64_t ubFactor = 0;    // 每次 UB 内处理的元素个数
};
#endif
