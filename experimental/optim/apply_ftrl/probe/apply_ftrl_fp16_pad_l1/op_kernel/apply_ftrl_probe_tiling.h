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
// ApplyFtrl 模板穿刺（迭代一 / 穿刺1）：TilingKey (FLOAT16, PAD_TAIL=1, HAS_L1=1)
//
// Tiling 常量 + 结构体（纯 C/C++，kernel 与 host 共用）。
// 不含 __aicore__ / __gm__ 等 ASC 关键字。
// ============================================================================
#pragma once

#include <cstdint>

// 内部计算 dtype 恒为 fp32 -> Compare/CompareScalar/Select 的 count 须 256B 对齐
// （API 文档 CompareScalar.md：「count 个元素所占空间 256 字节对齐」）。
// 256B / sizeof(float) = 64 元素。kernel 内 Compute/Compare/Select 的 count 取此粒度。
constexpr int64_t kCmpAlignElemFp32 = 64;

// GM<->UB DMA 对齐粒度（按 fp16，32B / sizeof(half) = 16 元素）。
// DataCopyPad rightPadding 只能补到单个 32B block（<=15 元素），不能跨多个 32B block；
// 故 DMA 尾块只补到 32B，[32B 对齐, 256B 对齐) 的缺口由 kernel 内 Duplicate 安全填充。
constexpr int64_t kUbBlockSizeFp16 = 16;

// 单核内 UB chunk 元素数（256B 对齐；穿刺取小值留足 UB headroom）。
constexpr int64_t kUbFactorProbe = 512;

// Tiling 数据结构 - 向核函数传递的运行时参数（对齐 DESIGN §3.2 ApplyFtrlTilingData）。
struct ApplyFtrlProbeTilingData {
    int64_t totalElements = 0;  // var/accum/linear/grad 元素总数（四者 shape 一致）
    int64_t blockFactor = 0;    // 每核处理元素数（向上对齐 ubBlockSize，避免跨核踩写）
    int64_t ubFactor = 0;       // 每次 UB 迭代处理元素数（256B 对齐）
};
