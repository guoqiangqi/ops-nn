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
 * \file reduce_log_sum_tiling_data.h
 * \brief ReduceLogSum tiling data struct（normal + empty 共用 layout）
 *
 * 字段语义严格对应 reduce-normal-pattern-design.md §四：
 *   - pattern 描述：axisNum, axisShape[9], axisStride[9]
 *   - 多核切分（fused A loop 大小核均衡）
 *   - UB 切分（aSplit / rSplit、双字段 valid vs padded）
 *   - 外层 R loop 扁平化
 *   - UB buffer 字节数
 *
 * empty 模板复用同一份 layout（参 §12.3.4）：
 *   usedCoreNum=0 → EMPTY_A；usedCoreNum>0 → EMPTY_R；
 *   axisShape[0] 借作 aTotal、其余 axisShape/Stride 字段填 0、kernel 不读
 */

#ifndef REDUCE_LOG_SUM_TILING_DATA_H
#define REDUCE_LOG_SUM_TILING_DATA_H

#include <cstdint>

constexpr int32_t REDUCE_LOG_SUM_MAX_AXIS = 9; // pattern §1.2 上限：ARARARARA = 9 轴

struct ReduceLogSumTilingData {
    // ─── pattern 描述 ───
    int32_t axisNum = 0;                               // 2~9（normal）；empty 不读
    int32_t reserved0 = 0;                             // 对齐占位，避免 int32 + int64 数组的 padding 歧义
    int64_t axisShape[REDUCE_LOG_SUM_MAX_AXIS] = {0};  // 合轴后每根轴的 size；empty 模板 axisShape[0] = aTotal
    int64_t axisStride[REDUCE_LOG_SUM_MAX_AXIS] = {0}; // 每根轴的 GM stride（element 单位）；empty 不读

    // ─── 多核切分（fused aLoop 大小核均衡，§6.2） ───
    int64_t aLoopCntTotal = 0;   // = outerAProd × aSplitChunkCnt（empty 视 outerAProd=1，filled by host，kernel 不读）
    int64_t aSplitChunkCnt = 0;  // = CeilDiv(axisShape[aSplit], aUbFactor)（empty 同 aLoopCntTotal，kernel 不读）
    int64_t aBigCoreLoopCnt = 0; // 前 aBigCoreCnt 个核处理的块数（normal 与 empty 同）
    int64_t aSmallCoreLoopCnt = 0; // 其余核处理的块数
    int32_t aBigCoreCnt = 0;       // 大核个数
    int32_t usedCoreNum = 0;       // 实际使用核数；empty_A 时 = 0（kernel 入口早退）

    // ─── UB 切分（§5.1 / §5.2） ───
    int32_t aSplitAxisIdx = 0;   // UB 内被切分的 A 轴下标；empty 不读
    int32_t rSplitAxisIdx = 0;   // UB 内被切分的 R 轴下标；empty 不读
    int64_t aUbFactor = 0;       // valid（A 维实际 reduce 元素数）；empty 用作 chunk 大小
    int64_t aUbFactorAlign = 0;  // padded（UB 行 stride，可能 > aUbFactor）
    int64_t rUbFactor = 0;       // valid
    int64_t rUbFactorAlign = 0;  // padded
    int64_t innerAProd = 0;      // actual = ∏ axisShape[i > aSplit, A 类型]
    int64_t innerAProdAlign = 0; // padded（仅 tail A 时 LastA 走 CeilAlign）
    int64_t innerRProd = 0;      // actual
    int64_t innerRProdAlign = 0; // padded

    // ─── 外层 R loop 扁平化（§7.2） ───
    int64_t rLoopCntTotal = 0; // = ∏(外层 R) × CeilDiv(axisShape[rSplit], rUbFactor)；empty 不读

    // ─── UB buffer 字节数（§5.0.4） ───
    int64_t preReduceUbSize = 0;  // 单路 preIn buffer 字节
    int64_t postReduceUbSize = 0; // 单路 outBuf / postIn 字节
    int64_t tmpBufUbSize = 0;     // 单份 tmpBuf 字节；empty + N_tmp=0 时 = 0
    int64_t cacheBufUbSize = 0;   // = 16 KB（normal）；empty = 0
};

#endif // REDUCE_LOG_SUM_TILING_DATA_H
