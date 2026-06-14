/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// ApplyFtrl 模板穿刺 - Tiling 常量 + 结构体（kernel 和 host 共用）
// TilingKey: (FLOAT16, PAD_TAIL=0, HAS_L1=0)  —— HAS_L1=0 快路验证
// 纯 C/C++，不含 __aicore__ / __gm__ 关键字。
// ============================================================================

#pragma once

#include <cstdint>

// 单核内单次 UB 迭代处理的目标元素数上限（chunk ≤ 2048，对齐 DESIGN §3.3）。
constexpr int64_t TILE_ELEM_NUM_TARGET = 2048;
constexpr uint32_t DOUBLE_BUFFER = 2;

// Tiling 数据结构（对齐 DESIGN §3.2 ApplyFtrlTilingData）。
struct ApplyFtrlTilingData {
    int64_t totalElements;  // var/accum/linear/grad 元素总数（四者 shape 一致）
    int64_t blockFactor;    // 每核处理元素数（向上对齐 ubBlockSize，避免跨核踩写）
    int64_t ubFactor;       // 每次 UB 迭代处理元素数
};
