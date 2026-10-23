/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file l2_cache_transfer_tiling_data.h
 * \brief L2CacheTransfer TilingData 结构体定义
 *
 * 字段说明：
 *   totalNum    - addr/len 张量元素个数（搬运条目数）
 *   blockFactor - 多核切分，每个 AI Core 处理的条目数
 *   ubFactor    - UB 切分，单次搬运的 uint64 元素数
 *   action      - 0: addr -> L2, 1: L2 -> addr
 *   maxLen      - 单条目搬运长度上限（len > maxLen 时取 maxLen）
 */

#ifndef _L2_CACHE_TRANSFER_TILING_DATA_H_
#define _L2_CACHE_TRANSFER_TILING_DATA_H_

#include <cstdint>

struct L2CacheTransferTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    int64_t action = 0;
    int64_t maxLen = 0;
};

#endif // _L2_CACHE_TRANSFER_TILING_DATA_H_
