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
 * \file size_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __SIZE_CUSTOM_TILLING_DATA_H__
#define __SIZE_CUSTOM_TILLING_DATA_H__

#include <cstdint>

struct SizeCustomTilingData {
    uint32_t inputNdim;        // 输入tensor的维度数
    int64_t inputDims[8];      // 输入tensor各维度的大小（最多支持8维）
    uint32_t tileSize;         // tile大小
    uint32_t innerLoops;       // 内层循环次数
    uint32_t elementsPerCore;  // 每个核处理的元素数
};
#endif
