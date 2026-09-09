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
 * thnn_fused_gru_cell_package/op_kernel/arch35/thnn_fused_gru_cell_tiling_struct.h
 * =============================================================================
 * Role: Shared TilingData structure definition for the ThnnFusedGruCell operator
 *        on arch35 (Ascend 950), transcribed from
 *        docs/thnn_fused_gru_cell/DESIGN.md §7「TilingData 汇总结构体」(§7.1).
 *        Included by BOTH host tiling code and device kernel code; host TilingFunc
 *        fills it and it is streamed to device as raw bytes
 *        (`GET_TILING_DATA_WITH_STRUCT` retrieves it on kernel side).
 *
 * Design anchors (DESIGN.md):
 *   - §7.1  TilingData C++ 结构体定义（本文件逐字段一致，不增不删）
 *   - §6.1  TilingKey 模板划分：TilingData 按 RANK 模板化，本算子仅实例化
 *           RANK=4 档（tilingKey=0）；RANK_8 为设计性空位
 *   - §7.3  范式特有约束：trivially copyable（仅 int64_t 字段与定长数组、
 *           无指针 / 虚函数）；空 Tensor 不经 TilingData（Host 侧短路）
 *
 * Field units (统一约定，与 host impl 注释一致):
 *   - split.aI / aITail、maxBroShape、inputShapes、outputShapes —— 元素数
 *   - split.aO、multicore.totalTiles / tilesMain —— 个数（tile 数）
 *   - multicore.numCores / coresTail —— 核数
 *   - perBufBytes —— 字节数；inputStrides / outputStrides —— 元素数（GM stride）
 *   - biasFlags —— 在位位图（bit0=input_bias、bit1=hidden_bias）
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

// ThnnFusedGruCell TilingData — 按 RANK 模板化（仅实例化 RANK=4 档，§6.1）
#pragma once
#include <cstdint>

// === 算子特定常量 ===
constexpr int64_t MAX_INPUT_SLOTS = 5;  // 输入张量数：input_gates / hidden_gates / hx /
                                        //   input_bias(可选) / hidden_bias(可选)，槽位固定 0–4
constexpr int64_t MAX_OUTPUT_SLOTS = 2; // 输出张量数：hy(槽 0) / storage(槽 1)
// 物理存活节点 P（= TBuf 槽位数；perBufBytes = (UB 可用 / PHYS_NODES) & ~31）
constexpr int64_t PHYS_NODES = 5; // §9.2 P 结论表（三 dtype 峰值一致）；跨节约束：= §10 Kernel 类 kPhysNodes = §11
                                  // 内存管理 buffer 数（§9.14）

struct SplitResult {
    int64_t axis;   // UB 切分轴（maxBroShape 坐标系内）
    int64_t aI;     // 内轴 tile 大小（元素数）
    int64_t aO;     // 外轴 tile 数
    int64_t aITail; // 末块大小（元素数）
};

struct MultiCoreResult {
    int64_t numCores;   // 参与计算的核数
    int64_t totalTiles; // tile 总数
    int64_t tilesMain;  // 每核主 tile 数
    int64_t coresTail;  // 多处理一个 tile 的核数
};

template <int64_t RANK>
struct ThnnFusedGruCellTilingData {
    SplitResult split;         // UB 切分结果（来源：FindSplitAxis，§9）
    MultiCoreResult multicore; // 多核切分结果（来源：MultiCoreSplit，§9）
    int64_t rank;              // 实际有效 rank（PadAndSqueeze 后；本算子恒 ≤ 2，左补 1 至 RANK）
    int64_t perBufBytes; // 单 buffer 字节数 = (UB 可用 / PHYS_NODES) & ~31（来源：§9 P 结论表，逐 dtype）
    int64_t maxBroShape[RANK]; // 门控计算元素空间 (B, H)（H = input_gates.shape[1] / 3），
                               //   左补 1 至 RANK；UB / 多核切分坐标系（§7.3 约束 1）
    int64_t numInputs;         // 在位输入数 = 3 + popcount(biasFlags)（必选 3 + 在位 bias 数）
    int64_t numOutputs;        // 输出数 = 2（hy / storage）
    int64_t biasFlags; // 可选 bias 在位位图：bit0 = input_bias（槽 3）、bit1 = hidden_bias（槽 4）；
                       //   空指针 = 0（缺省 ≡ 全零，§2.1）——本算子扩展字段（§7.3 约束 2）
    int64_t inputShapes[MAX_INPUT_SLOTS][RANK];  // 各在位输入实际 shape（左补 1）：
                                                 //   gates (B,3H)、hx (B,H)、bias (1,3H)
    int64_t inputStrides[MAX_INPUT_SLOTS][RANK]; // (B,H) 元素空间 GM stride（元素）：
                                                 //   gates=(3H,1)、hx=(H,1)、bias=(0,1)（batch 维 0 = 随路广播轴）
    int64_t outputShapes[MAX_OUTPUT_SLOTS][RANK];  // hy (B,H)、storage (B,5H)
    int64_t outputStrides[MAX_OUTPUT_SLOTS][RANK]; // (B,H) 元素空间 GM stride（元素）：
                                                   //   hy=(H,1)、storage=(5H,1)（五段列偏移由 Init 推导）
};
