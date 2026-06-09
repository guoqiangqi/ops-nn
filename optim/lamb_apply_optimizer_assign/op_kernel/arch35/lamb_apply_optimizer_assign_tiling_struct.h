/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// LambApplyOptimizerAssign — TilingData POD 唯一真值源（op_kernel 侧）
//
// 【真值源说明】（trap-020）
//   POD 真值源放在 op_kernel/arch35/（kernel 侧编译时只把 op_kernel/ 拷贝到
//   build/.../ascendc/lamb_apply_optimizer_assign/）。
//
//   host 侧 op_host/arch35/lamb_apply_optimizer_assign_tiling_arch35.h 通过相对路径
//   #include 本文件复用同一份 POD 与共享常量（SplitResult / MultiCoreResult 等）。
//
// 算子规格（与 design/01-semantics.md / 02-physical.md / 03-budget.md / 04-tiling.md 对齐）：
//   - N_IN  = 12（grad / inputv / inputm / input_param + 8 scalar：beta_1, beta_2,
//                 one_minus_beta_1, one_minus_beta_2, epsilon, steps,
//                 do_use_weight, weight_decay_rate）
//   - N_OUT = 3 （update, v_out, m_out）
//   - P_fp32 = 4（Phase 2 §A.3 / Phase 3 §2 锁定）
//   - P_fp16 = 6（Phase 2 §A.4 / Phase 3 §3 锁定）
//   - per_buf_bytes  = 62848 B（fp32）/ 41888 B（fp16）  ← Phase 3 §5.2 修正后口径
//   - per_buf_elems  = 15680 (fp32 safe) / 10432 (fp16 safe)
//
// 设计要点：
//   1) POD struct + template<int64_t kRank> 模板分档（kRank=4 / kRank=8）
//   2) kRank=4 覆盖实际 rank 1..4；kRank=8 覆盖 5..8（H12 两份独立类型）
//   3) 12 input、3 output 各保留独立 shape[kRank] + strides[kRank]
//   4) 8 路 scalar 的 stride 全 0（在 Tiling 侧 PrecomputeInputStrides 预算）
//      Kernel 主循环不重算 stride（H4）

#ifndef LAMB_APPLY_OPTIMIZER_ASSIGN_OP_KERNEL_TILING_STRUCT_H_
#define LAMB_APPLY_OPTIMIZER_ASSIGN_OP_KERNEL_TILING_STRUCT_H_

#include <cstdint>

namespace lamb_apply_optimizer_assign_ns {

// ============================================================
// 算子配置常量（H13 命名常量化，禁魔数；本文件为单点真值，
// host 侧 op_host/arch35/<op>_tiling_arch35.h include 复用）
// ============================================================

// N_IN=12 / N_OUT=3（design/01 §0 / §1）
constexpr int kMaxInputSlots  = 12;
constexpr int kMaxOutputSlots = 3;

// 物理存活节点（Phase 2 §A.5 / Phase 3 §2/§3）
//
// 【Phase 8 trap-022 修复】fp16 路径新增独立 Cast dst 槽（参考 lamb_apply_weight_assign）：
//   - NUM_F_CASTIN  = 4：4 路主张量 fp32 Cast dst 独立 TBuf（dst≠src，禁 in-place）
//   - NUM_S_CASTIN  = 8：8 路 scalar fp32 Cast dst 独立 TBuf
//   - NUM_F_CASTOUT = 3：3 路 output half Cast dst 独立 TBuf（也可时序复用减为 1，
//                        当前保守取 3 路并行）
//
// 总槽数（fp16）：
//   F slot: 4 (half src) + 4 (fp32 castin) + 3 (half castout) = 11
//   S slot: 8 (half src) + 8 (fp32 castin)                    = 16
//   P_total_fp16 = 11 + 16 = 27
//
// fp32 路径无 Cast，保持 4 F + 8 S = 12 槽。
constexpr int kPhysNodesFp32 = 4;
constexpr int kPhysNodesFp16 = 6;   // 历史保留（仍为 F slot 主路径数，fp16 真实总 F slot = NUM_F_FP16_TOTAL）

// 【Phase 8 trap-022 修复】fp16 独立 Cast dst 槽数量
constexpr int kNumFCastinFp16  = 4;   // 4 路主张量 fp32 Cast dst（grad/inputv/inputm/input_param）
constexpr int kNumSCastinFp16  = 8;   // 8 路 scalar fp32 Cast dst
constexpr int kNumFCastoutFp16 = 3;   // 3 路 output half Cast dst（update/v_out/m_out）

// fp16 路径 F/S 总槽数（kernel 端 TBuf 数组大小依据）
constexpr int kNumFFp16Total = 4 /*main half*/ + kNumFCastinFp16 + kNumFCastoutFp16;  // = 11
constexpr int kNumSFp16Total = 8 /*main half*/ + kNumSCastinFp16;                     // = 16

// P_total（fp16）= 11 F + 16 S = 27（per_buf_bytes 计算用）
constexpr int kPTotalFp16 = kNumFFp16Total + kNumSFp16Total;                          // = 27

// VF MicroAPI 64-元素对齐（trap-021 / H16）
constexpr int kVfOneRepeatElemsFp32 = 64;

// 模板分档常量（Phase 4 §6.1，编译宏单点真值）
#ifndef LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_4
#define LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_4 4
#endif
#ifndef LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_8
#define LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_8 8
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
    int64_t cores_tail;    // 前 cores_tail 个核多拿 1 tile；其余拿 tiles_main 个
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
// 大小：8 + 4 + 4 + kRank + 12 × kRank × 2 + 3 × kRank × 2 = 16 + 31 × kRank int64
//   kRank=4 -> 16 + 124 = 140 int64 = 1120 B（与 Phase 4 §5.3 一致）
//   kRank=8 -> 16 + 248 = 264 int64 = 2112 B（与 Phase 4 §5.3 一致）
template <int64_t kRank>
struct LambApplyOptimizerAssignTilingData {
    static_assert(kRank == LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_4 ||
                  kRank == LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_8,
                  "LambApplyOptimizerAssignTilingData only supports kRank=4 or kRank=8");

    // §5.2 单值字段（8 个）
    int64_t rank;               // 实际 rank（1..kRank），未用维度补 1
    int64_t per_buf_bytes;      // 62848 (fp32) / 41888 (fp16)；UB 单 slot 字节量
    int64_t per_buf_elems;      // 15680 (fp32) / 10432 (fp16)；safe 口径（trap-021）
    int64_t phys_nodes;         // 4 (fp32) / 6 (fp16)
    int64_t total_elems;        // Π_d max_bro_shape[d]
    int64_t num_main_loop;      // = multicore.tiles_main（H6 host OP_LOGI 使用）
    int64_t num_tail;           // = split.a_i_tail（同上）
    int64_t split_axis;         // 冗余镜像 = split.axis（kernel 主循环单字段读取）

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
using LambApplyOptimizerAssignTilingData4 =
    LambApplyOptimizerAssignTilingData<LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_4>;
using LambApplyOptimizerAssignTilingData8 =
    LambApplyOptimizerAssignTilingData<LAMB_APPLY_OPTIMIZER_ASSIGN_RANK_8>;

}  // namespace lamb_apply_optimizer_assign_ns

// ============================================================
// 全局作用域 alias（apt.cpp / kernel.h 直接用，H13 禁魔数 + trap-013 避宏内 <> 解析）
// ============================================================
using lamb_apply_optimizer_assign_ns::kMaxInputSlots;
using lamb_apply_optimizer_assign_ns::kMaxOutputSlots;
using lamb_apply_optimizer_assign_ns::kPhysNodesFp32;
using lamb_apply_optimizer_assign_ns::kPhysNodesFp16;
using lamb_apply_optimizer_assign_ns::kNumFCastinFp16;
using lamb_apply_optimizer_assign_ns::kNumSCastinFp16;
using lamb_apply_optimizer_assign_ns::kNumFCastoutFp16;
using lamb_apply_optimizer_assign_ns::kNumFFp16Total;
using lamb_apply_optimizer_assign_ns::kNumSFp16Total;
using lamb_apply_optimizer_assign_ns::kPTotalFp16;
using lamb_apply_optimizer_assign_ns::kVfOneRepeatElemsFp32;
using lamb_apply_optimizer_assign_ns::SplitResult;
using lamb_apply_optimizer_assign_ns::MultiCoreResult;

// TilingData 模板别名（C++14+ template using）
template <int64_t kRank>
using LambApplyOptimizerAssignTilingData =
    lamb_apply_optimizer_assign_ns::LambApplyOptimizerAssignTilingData<kRank>;

// 显式分档别名（apt.cpp GET_TILING_DATA_WITH_STRUCT 用，trap-013 避宏内 <> 解析）
using LambApplyOptimizerAssignTilingData4 =
    lamb_apply_optimizer_assign_ns::LambApplyOptimizerAssignTilingData4;
using LambApplyOptimizerAssignTilingData8 =
    lamb_apply_optimizer_assign_ns::LambApplyOptimizerAssignTilingData8;

#endif  // LAMB_APPLY_OPTIMIZER_ASSIGN_OP_KERNEL_TILING_STRUCT_H_
