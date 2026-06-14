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
// ApplyFtrl 模板穿刺 (apply_ftrl_fp16_empty) —— Tiling 常量 + 结构体
// kernel 和 host 共用。仅含纯 C/C++ 语法。
//
// 对齐详细设计 DESIGN.md §3.2:
//   struct ApplyFtrlTilingData { int64 totalElements; int64 blockFactor; int64 ubFactor; }
// 空 Tensor 短路 (DESIGN §3.3 步骤4): totalElements==0 -> blockFactor=ubFactor=0, blockDim=1。
// ============================================================================

#pragma once

#include <cstdint>

// 内部计算 dtype 恒为 fp32 -> Compare/Select 的 count 须 256B 对齐 = 256/4 = 64 元素 (DESIGN §3.3 MED-2)。
constexpr int64_t kCmpAlignElem = 64;       // 256B / sizeof(float)
// 单次 UB 迭代目标元素数 (DESIGN §3.3 TILE_ELEM_NUM_TARGET = 2048 = 32 * 64)。穿刺规模极小，仍按设计上限封顶。
constexpr int64_t kTileElemNumTarget = 2048;
constexpr int32_t kDoubleBuffer = 2;

// Tiling 数据结构 —— 向核函数传递的运行时参数 (DESIGN §3.2)。
struct ApplyFtrlTilingData {
    int64_t totalElements = 0;   // var/accum/linear/grad 元素总数 (四者 shape 一致)
    int64_t blockFactor = 0;     // 每核处理元素数 (向上对齐 ubBlockSize)
    int64_t ubFactor = 0;        // 每次 UB 迭代处理元素数
};
