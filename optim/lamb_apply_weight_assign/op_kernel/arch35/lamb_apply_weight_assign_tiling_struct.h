/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// LambApplyWeightAssign — TilingData POD 唯一真值源（op_kernel 侧）
//
// 【真值源说明】（trap-020）
//   POD 真值源放在 op_kernel/arch35/（kernel 侧编译时只把 op_kernel/ 拷贝到
//   build/.../ascendc/lamb_apply_weight_assign/）。
//
//   host 侧 op_host/arch35/lamb_apply_weight_assign_tiling_arch35.h 通过相对路径
//   #include 本文件复用同一份 POD 与共享常量（SplitResult / MultiCoreResult 等）。
//
// 算子规格（与 design/01-semantics.md / 02-physical.md / 03-budget.md / 04-tiling.md 对齐）：
//   - N_IN  = 5（update / input_param + 3 scalar：w_norm / g_norm / inputlr）
//   - N_OUT = 1（out_param）
//   - P_fp32 = 2（Phase 3 §2 锁定）
//   - P_fp16 = 4（Phase 3 §3 锁定）
//   - per_buf_bytes  = 125824 B（fp32） / 62912 B（fp16）
//   - per_buf_elems_safe = 31424 (fp32) / 15680 (fp16)
//
// 设计要点：
//   1) POD struct + template<int64_t kRank> 模板分档（kRank=4 / kRank=8）
//   2) kRank=4 覆盖实际 rank 1..4；kRank=8 覆盖 5..8（H12 两份独立类型）
//   3) 5 input、1 output 各保留独立 shape[kRank] + strides[kRank]
//   4) 3 路 scalar 的 stride 全 0（在 Tiling 侧 PrecomputeInputStrides 预算）

#ifndef LAMB_APPLY_WEIGHT_ASSIGN_OP_KERNEL_TILING_STRUCT_H_
#define LAMB_APPLY_WEIGHT_ASSIGN_OP_KERNEL_TILING_STRUCT_H_

#include <cstdint>

namespace lamb_apply_weight_assign_ns {

// ============================================================
// 算子配置常量（H13 命名常量化，禁魔数）
// ============================================================

// N_IN=5 / N_OUT=1（design/01 §0 / §1）
constexpr int kMaxInputSlots  = 5;
constexpr int kMaxOutputSlots = 1;

// 物理存活节点（Phase 2 §A.5 / Phase 3 §2/§3）—— F 类 slot 数
constexpr int kPhysNodesFp32 = 2;
constexpr int kPhysNodesFp16 = 4;

// S 类 broadcast slot 数（NDDMA replicate + VF 中间张量）
// 【Phase 7D Cast in-place 修复（trap-022）】
//   fp16 路径 4 处 Cast 原 dst/src 共享同 TBuf（src half 2B vs dst float 4B 不同字节视图，
//   命中 trap-022 反例）。修复：NUM_S_FP16 7→9，新增 2 个 S 槽供 fp16 Cast 独立 dst 使用，
//   总 P=13；per_buf_bytes_fp16 由 22784 调整为 19200（floor((253952-2048)/13/256)*256）。
constexpr int kNumSFp32 = 7;
constexpr int kNumSFp16 = 9;

// VF MicroAPI 64-元素对齐（trap-021 / H16）
constexpr int kVfOneRepeatElemsFp32 = 64;

// 模板分档常量（Phase 4 §6，编译宏单点真值）
#ifndef LAMB_APPLY_WEIGHT_ASSIGN_RANK_4
#define LAMB_APPLY_WEIGHT_ASSIGN_RANK_4 4
#endif
#ifndef LAMB_APPLY_WEIGHT_ASSIGN_RANK_8
#define LAMB_APPLY_WEIGHT_ASSIGN_RANK_8 8
#endif

// ============================================================
// 子结构（FindSplitAxis / MultiCoreSplit 产物 POD）
//   - SplitResult：FindSplitAxis 产物（Phase 4 §3）
//   - MultiCoreResult：MultiCoreSplit 产物（Phase 4 §4）
// 字段顺序：host/device 一致（POD layout 必须一致；trap-020）
// ============================================================
struct SplitResult {
    int64_t axis;       // 切分轴下标（0..rank-1）
    int64_t a_i;        // UB 内一段在切分轴上的长度（主段）
    int64_t a_o;        // UB 外在切分轴上的循环数 = ceil(d_k / a_i)
    int64_t a_i_tail;   // 最后一段实际长度；整除时 = a_i
};

struct MultiCoreResult {
    int64_t num_cores;     // 实际使用核数（≤ max_cores=56）
    int64_t total_tiles;   // 外层迭代总 tile 数 = outer_prod × a_o
    int64_t tiles_main;    // 每核基础 tile 数 = total_tiles / num_cores
    int64_t cores_tail;    // 前 cores_tail 个核多拿 1 tile
};

// ============================================================
// TilingData POD（template<int64_t kRank> 分档）
// ============================================================
//
// 字段顺序（host/device 必须一致）：
//   1) 标量元信息（8 × int64）
//   2) SplitResult（4 × int64）
//   3) MultiCoreResult（4 × int64）
//   4) max_bro_shape[kRank]
//   5) input_shapes  [kMaxInputSlots ][kRank]
//   6) input_strides [kMaxInputSlots ][kRank]
//   7) output_shapes [kMaxOutputSlots][kRank]
//   8) output_strides[kMaxOutputSlots][kRank]
//
// 大小：8 + 4 + 4 + kRank + 5 × kRank × 2 + 1 × kRank × 2 = 16 + 13 × kRank int64
//   kRank=4 -> 16 + 52  = 68  int64 = 544 B  （与 Phase 4 §5.3 一致）
//   kRank=8 -> 16 + 104 = 120 int64 = 960 B  （与 Phase 4 §5.3 一致）
template <int64_t kRank>
struct LambApplyWeightAssignTilingData {
    static_assert(kRank == LAMB_APPLY_WEIGHT_ASSIGN_RANK_4 ||
                  kRank == LAMB_APPLY_WEIGHT_ASSIGN_RANK_8,
                  "LambApplyWeightAssignTilingData only supports kRank=4 or kRank=8");

    // §5.2 单值字段（8 个）
    int64_t rank;               // 实际 rank（1..kRank），未用维度补 1
    int64_t per_buf_bytes;      // 125824 (fp32) / 62912 (fp16)
    int64_t per_buf_elems;      // 31424 (fp32) / 15680 (fp16)；safe 口径
    int64_t phys_nodes;         // 2 (fp32) / 4 (fp16)
    int64_t total_elems;        // Π_d max_bro_shape[d]
    int64_t num_main_loop;      // = multicore.tiles_main
    int64_t num_tail;           // = split.a_i_tail
    int64_t split_axis;         // 冗余镜像 = split.axis

    // §3/§4 产物
    SplitResult     split;
    MultiCoreResult multicore;

    // §5.2 broadcast 上界
    int64_t max_bro_shape[kRank];

    // §7 每入参 / 每出参的归一化 shape 与 stride（广播轴 stride=0）
    int64_t input_shapes  [kMaxInputSlots ][kRank];
    int64_t input_strides [kMaxInputSlots ][kRank];
    int64_t output_shapes [kMaxOutputSlots][kRank];
    int64_t output_strides[kMaxOutputSlots][kRank];
};

// 显式实例化用别名
using LambApplyWeightAssignTilingData4 =
    LambApplyWeightAssignTilingData<LAMB_APPLY_WEIGHT_ASSIGN_RANK_4>;
using LambApplyWeightAssignTilingData8 =
    LambApplyWeightAssignTilingData<LAMB_APPLY_WEIGHT_ASSIGN_RANK_8>;

}  // namespace lamb_apply_weight_assign_ns

// ============================================================
// 全局作用域 alias（apt.cpp / kernel.h 直接用，H13 禁魔数 + trap-013 避宏内 <> 解析）
// ============================================================
using lamb_apply_weight_assign_ns::kMaxInputSlots;
using lamb_apply_weight_assign_ns::kMaxOutputSlots;
using lamb_apply_weight_assign_ns::kPhysNodesFp32;
using lamb_apply_weight_assign_ns::kPhysNodesFp16;
using lamb_apply_weight_assign_ns::kNumSFp32;
using lamb_apply_weight_assign_ns::kNumSFp16;
using lamb_apply_weight_assign_ns::kVfOneRepeatElemsFp32;
using lamb_apply_weight_assign_ns::SplitResult;
using lamb_apply_weight_assign_ns::MultiCoreResult;

// TilingData 模板别名
template <int64_t kRank>
using LambApplyWeightAssignTilingData =
    lamb_apply_weight_assign_ns::LambApplyWeightAssignTilingData<kRank>;

// 显式分档别名
using LambApplyWeightAssignTilingData4 =
    lamb_apply_weight_assign_ns::LambApplyWeightAssignTilingData4;
using LambApplyWeightAssignTilingData8 =
    lamb_apply_weight_assign_ns::LambApplyWeightAssignTilingData8;

#endif  // LAMB_APPLY_WEIGHT_ASSIGN_OP_KERNEL_TILING_STRUCT_H_
