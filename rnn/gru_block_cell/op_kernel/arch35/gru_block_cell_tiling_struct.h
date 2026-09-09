/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// gru_block_cell_package/op_kernel/arch35/gru_block_cell_tiling_struct.h
// =============================================================================
//
// ROLE: TilingData 汇总结构体（DESIGN.md §7 登记原文落地）。
//   GRU 单步 cell（无时间循环字段）：host 侧 TilingFunc
//   （op_host/arch35/gru_block_cell_tiling_arch35.cpp）填写，device 侧 kernel
//   （op_kernel/arch35/gru_block_cell.cpp 经 GET_TILING_DATA_WITH_STRUCT）读取，两侧同一布局。
//
//   本结构体为全局唯一 TilingData（fp32-only 单分支 tilingKey=0，
//   Branch-0 直接使用，见 DESIGN-BRANCH-0.md §1）。
//
// 字段量纲（与 host impl 注释一致）：
//   - batchSize/inputSize/hiddenSize、GemmPassTiling.m/n/k/validN/singleCoreM/mTail、
//     rowsPerCore/rowsTail、planeElems/ruBarElems/cBarElems、
//     wRuL1Elems/wCL1Elems/btRuElems/btCElems —— 均为「元素个数」（fp32 元素数）
//   - usedCoreNum / coreNumUsed —— 「核数」
//   - tilingKey —— 分支 key（恒 0）
//
// 字段与 DESIGN.md §7「TilingData 汇总结构体」逐字段一致，不增不删
// （含 kernel 侧不消费的登记性字段——设计契约 ABI，勿增删）。
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : GruBlockCell   — 结构体名前缀
//   snake_case   : gru_block_cell  — 文件名
//   UPPER_SNAKE  : GRU_BLOCK_CELL  — （本文件未直接使用）
// =============================================================================

#pragma once

#include <cstdint>

constexpr int64_t MAX_GEMM_PASSES = 2; // GEMM①(门控) + GEMM②(候选)，步内串行

// 维度上界（无符号回绕防线，host TilingFunc 与 kernel 入口双侧共用）：
//   kernel Layout 以 uint32_t 承载 B/I/H（int64_t→uint32_t 窄化在 ≥2^32 时按
//   mod 2^32 回绕，产生静默数值错误——I 回绕使 split-K 切片区间全错，B 回绕使
//   多数核 blockBase 早退、输出行不写）。取 INT32_MAX（= DESIGN.md §2.4 声明的
//   B 上界 2^31−1；I/H 声明域 [1,65535] 亦被覆盖），同时保证 K=I+H 的
//   uint32_t 加法不溢出。超界输入由 host gate 干净拒绝（GRAPH_FAILED）。
constexpr int64_t GRU_BLOCK_CELL_MAX_DIM = 2147483647LL;

struct GemmPassTiling {
    int64_t m;           // 本核 batch 行 tile（行块 M）
    int64_t n;           // 输出列宽（pass0: 2H, pass1: H；含 pad 至 16 对齐的 paddedN）
    int64_t k;           // 收缩维（两 pass 同为 I+H）
    int64_t validN;      // 有效列宽（去 pad；CopyOut 截断用）
    int64_t singleCoreM; // M 方向单核 tile
    int64_t mTail;       // M 尾块
};

struct GruBlockCellTilingData {
    int64_t tilingKey = 0;   // fp32-only：恒 0
    int64_t usedCoreNum = 0; // arch35: 1 AIC : 2 AIV，按 batch 行分核（§9）

    // 输入维度（单步）
    int64_t batchSize = 0;  // B
    int64_t inputSize = 0;  // I
    int64_t hiddenSize = 0; // H

    // 两次 GEMM（步内串行：pass1 依赖 pass0 输出 r）
    GemmPassTiling gemm[MAX_GEMM_PASSES];

    // 多核切分（batch 行切，块间无依赖 → 无跨核栅栏）
    int64_t rowsPerCore = 0; // 每核主行数（对齐到 16 的 M 分形）
    int64_t rowsTail = 0;    // 尾核行数
    int64_t coreNumUsed = 0;

    // UB 预算（per-AIV 行工作集，§9.4 反推）
    int64_t planeElems = 0; // 单 AIV 行块 × H 的元素数（per-plane 分配单位）
    int64_t ruBarElems = 0; // [rows, 2H] fp32 drain tile
    int64_t cBarElems = 0;  // [rows, H] fp32 drain tile

    // L1 常驻（权重 + bias 表；两个 pass 的 B 与 BT 常驻整个 kernel）
    int64_t wRuL1Elems = 0;
    int64_t wCL1Elems = 0;
    int64_t btRuElems = 0; // fp32 bias 表（BT 位）
    int64_t btCElems = 0;
};
