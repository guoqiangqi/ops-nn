/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_kernel/arch35/in_training_update_grad_gamma_beta_tiling_data.h
 * =============================================================================
 * ROLE: Shared TilingData structure definitions for INTrainingUpdateGradGammaBeta
 *       on arch35 (Ascend 950).  Included by BOTH the host tiling function
 *       (op/op_host/arch35/in_training_update_grad_gamma_beta_tiling_arch35.cpp)
 *       and the device kernel entry (op/op_kernel/in_training_update_grad_gamma_beta_apt.cpp).
 *
 * 实现口径: tiling data 结构 1 — reduction 范式双 struct 布局：
 * 注：注释中的 N.N 编号为各文件内部分段/流程编号（对应代码分段注释与函数名），不指向任何仓外文档。
 *   - 1.1 Generic struct `INTrainingUpdateGradGammaBetaTilingData`
 *     (Base / Group 模板共用；字段逐条对应 tiling data 结构 1.1，不增不删)
 *   - 1.2 Empty struct `INTrainingUpdateGradGammaBetaEmptyTilingData`
 *     (Empty 模板独立 7 字段布局，不复用 Generic struct)
 *   - `MAX_PATTERN_RANK = 3` 无前缀直接定义于本文件（tiling data 结构 1：
 *     归约轴固定 dim0 → rseg=1 → 合轴后最坏 A 结尾 2×rseg+1 = 3）
 *
 * Tuple Reduce 范式: 两路归约（res_gamma→pd_gamma /
 * res_beta→pd_beta）共用同一份 TilingData（同一实例，Process(processIdx) 循环
 * 复用），禁止 ×2；N_REDUCES=2 为算子级编译期常量，不进 TilingData。
 *
 * Memory layout note: both structs are trivially copyable (no pointers, no
 * virtual methods) so they can be serialised into the raw tiling-data buffer
 * passed from host to device.  Field order/types MUST stay identical to
 * tiling data 结构 1 (the TilingUT pins this exact binary layout).
 *
 * Operator name variants:
 *   - Operator type: INTrainingUpdateGradGammaBeta   (package-wide op type and struct prefix)
 *   - snake_case:   in_training_update_grad_gamma_beta
 *   - UPPER_SNAKE:  IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
 * =============================================================================
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DATA_H
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DATA_H

#include <cstdint>

// 合轴后 pattern 最大轴数（tiling data 结构 1 推导：归约轴固定 dim0 → rseg=1，
// 合轴四步后 A 起头严格交替，最坏以 A 结尾达 2×rseg+1 = 3；本算子实际 pattern
// 域 AR(axisNum=2, tail-R) / ARA(axisNum=3, tail-A)）
constexpr int32_t MAX_PATTERN_RANK = 3;

// INTrainingUpdateGradGammaBeta TilingData —— 套用 reduction 范式
// ReduceGenericTilingData 通用布局（tiling data 结构 1.1，Base / Group 共用）。
// 无算子自定义字段：纯 sum 无后处理系数；Tuple Reduce 双路共用本 struct
// （同一实例，Process(processIdx) 循环复用，不乘 2）。
// 字段单位：切分量为「元素数」；coreNum 类字段为「核数」；
// preBufSize / postBufSize / cacheBufUbSize 为「字节」。
struct INTrainingUpdateGradGammaBetaTilingData {
    // ─── pattern 描述（合轴四步产出；axisType 不存：i 偶→A、i 奇→R，A 起头严格交替）───
    int32_t axisNum; // 2~MAX_PATTERN_RANK；本算子恒 ∈ {2, 3}（偶数→tail-R，奇数→tail-A）
    int64_t axisShape[MAX_PATTERN_RANK];  // 合轴后每根轴 size
    int64_t axisStride[MAX_PATTERN_RANK]; // 每根轴 GM stride（按 element 计）

    // ─── 多核切分（外层 A loop 扁平为线性计数，按 coreNum 均匀分核）───
    int64_t aLoopCntTotal;   // ∏(outer A 整根) × aSplitChunkCnt
    int64_t aSplitChunkCnt;  // CeilDiv(axisShape[aSplitIdx], aUbFactor)
    int64_t aBigCoreLoopCnt; // 大核处理的块数（= aSmallCoreLoopCnt + (aBigCoreCnt > 0 ? 1 : 0)）
    int64_t aSmallCoreLoopCnt; // 小核处理的块数（= aLoopCntTotal / coreNum，floor；== 0 等价仅前 aBigCoreCnt 核工作）
    int32_t aBigCoreCnt; // 大核个数（= aLoopCntTotal % coreNum）
    int32_t usedCoreNum; // 实际使用核数

    // ─── UB 切分 ───
    int32_t aSplitIdx; // UB 内被切分的 A 轴下标
    int32_t rSplitIdx; // UB 内被切分的 R 轴下标
    int64_t aUbFactor; // valid：A 维实际元素数（可能非 block 对齐，UB 行 stride 由 postBufSize 兜底）；无 padded
                       // 版（tiling data 结构 3）
    int64_t rUbFactor; // valid：R 维实际元素数
    int64_t rUbFactorAlign; // padded：UB 行 stride（tail-R 且 UB 切尾轴且尾轴全载且非对齐时 > rUbFactor，其余相等）
    int64_t innerAProdAlign; // padded：含最内 burst-tail A 的 CeilAlign
    int64_t innerRProdAlign; // padded：含最内 burst-tail R 的 CeilAlign

    // ─── 外层 R loop 扁平化 ───
    int64_t rLoopCntTotal; // ∏(外层 R 轴 size) × CeilDiv(axisShape[rSplitIdx], rUbFactor)

    // ─── UB buffer 字节数 ───
    int64_t preBufSize;     // pre 阶段单份 buffer 大小（含 R 维，按 maxDtypeSize），blocksize 对齐
    int64_t postBufSize;    // post 阶段单份 buffer 大小（不含 R 维，按 maxDtypeSize），blocksize 对齐
    int64_t cacheBufUbSize; // 固定 16 × 1024（16KB），二分缓存树专用

    // ─── group 模板 ───
    int64_t rGroupCnt; // Phase 1 分组数 = Phase 2 workspace R 维大小（base 不读）
};

// INTrainingUpdateGradGammaBeta 空 tensor TilingData —— 范式
// ReduceEmptyTilingData 独立 7 字段布局（tiling data 结构 1.2），不复用
// Base/Group struct（范式产出校验 #3）；EMPTY_A / EMPTY_R 共用，
// kernel 内按 usedCoreNum 区分（0 → EMPTY_A 全核早退）。
struct INTrainingUpdateGradGammaBetaEmptyTilingData {
    // ─── 多核切分 ───
    int32_t usedCoreNum; // EMPTY_A: 0（所有核早退）；EMPTY_R: 按 aTotal 切分算出的核数
    int64_t aTotal;      // ∏(所有 A 轴 size)，EMPTY_A 不读
    int64_t aUbFactor; // 单 chunk a 元素数（4 约束取 min：4KB 下界 / 优先多核 / UB 上限 / aTotal 兜底）
    int32_t aBigCoreCnt;       // 大核个数
    int64_t aBigCoreLoopCnt;   // 每大核 chunk 数
    int64_t aSmallCoreLoopCnt; // 每小核 chunk 数

    // ─── UB buffer ───
    int64_t postBufSize; // post 阶段单份 buffer 字节数（封顶 64KB）
};

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DATA_H
