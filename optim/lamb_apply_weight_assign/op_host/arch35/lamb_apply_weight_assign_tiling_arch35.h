/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file lamb_apply_weight_assign_tiling_arch35.h
 * \brief LambApplyWeightAssign Tiling 入口类声明（arch35 / Ascend950）
 *
 * 设计要点（references/06-framework-integration.md §4/§5）：
 *  - tiling 无状态自由函数（PadAndSqueeze / FindSplitAxis / MultiCoreSplit /
 *    Precompute*Strides 等）声明已内联于本文件（对齐上库 math/abs 布局，消除独立 tiling/）
 *  - TilingData POD 单点真值：op_kernel/arch35/lamb_apply_weight_assign_tiling_struct.h
 *    （trap-020 device 端在线编译打包仅扫 op_kernel/）
 *  - RANK 模板分档：effective_rank ≤ 4 → mapped=4；5..8 → mapped=8（H12）
 *  - dtype 分支：fp32 → P=2, per_buf_bytes=125824, per_buf_elems_safe=31424
 *                fp16 → P=4, per_buf_bytes= 62912, per_buf_elems_safe=15680
 *    （Phase 3 §2/§3 锁定；FindSplitAxis 第二参用 per_buf_elems_safe，trap-021 / H16）
 *
 * 命名约束：
 *  - 注册名 = LambApplyWeightAssign（驼峰；与 OP_ADD / IMPL_OP_INFERSHAPE / struct.h ASCENDC_TPL_ARGS_DECL 一致）
 *  - namespace 后缀 = _ns（lamb_apply_weight_assign_ns，trap-018）
 */
#ifndef OPS_MATH_EXAMPLES_LAMB_APPLY_WEIGHT_ASSIGN_TILING_ARCH35_H
#define OPS_MATH_EXAMPLES_LAMB_APPLY_WEIGHT_ASSIGN_TILING_ARCH35_H

#include <cstdint>
#include <vector>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

// op_kernel 侧 TilingData POD（trap-020 真值源；提供 SplitResult / MultiCoreResult /
// kMaxInputSlots / kPhysNodes* / kVfOneRepeatElemsFp32 等共享常量与子结构）
#include "../../op_kernel/arch35/lamb_apply_weight_assign_tiling_struct.h"
// op_kernel 侧 TilingKey 模板参数声明（GET_TPL_TILING_KEY 宏来源）
#include "../../op_kernel/arch35/lamb_apply_weight_assign_struct.h"

// ============================================================
// Tiling 无状态自由函数声明（原 tiling/lamb_apply_weight_assign_tiling.h 内联）
//
// 算子：LambApplyWeightAssign（5 输入 / 1 输出 LAMB weight assign broadcast 算子）
//   - 5 input：update / input_param（2 路 F 主张量）+ w_norm / g_norm / inputlr（3 路 scalar (1,)）
//   - 1 output：out_param（与 max_bro_shape 同形）
//
// 所有函数：
//   - 无状态、纯函数式（不读全局变量、不调用 CANN runtime）
//   - 入参 const-ref + 出参指针；返回 bool 表示成功（除 Calc*Offset/TransferCount 返回 int64_t）
//   - 对入参做边界检查，越界返回 false / 0
//
// 命名空间：lamb_apply_weight_assign_ns（trap-018，禁与 op_name 同名）
// POD 真值源：op_kernel/arch35/lamb_apply_weight_assign_tiling_struct.h（上方已 include）
// ============================================================
namespace lamb_apply_weight_assign_ns {

// ------------------------------------------------------------
// 算子常量（design/04-tiling.md §5.1）—— host 侧专用补充常量
// ------------------------------------------------------------
constexpr int64_t kMaxRankSupported       = 8;   // R ≤ 8（H8）
constexpr int64_t kRankBucket4            = 4;   // RANK=4 档
constexpr int64_t kRankBucket8            = 8;   // RANK=8 档
constexpr int64_t kMaxCoresDefault        = 56;  // ascend950 max_cores

// 计算 per_buf_elems_safe 的辅助 POD（Phase 3 产出，仅 host 端 tiling 期使用）
struct PerBufInfo {
    int64_t phys_nodes;        // P = 2 (fp32) / 4 (fp16)
    int64_t per_buf_bytes;     // UB 每槽 bytes（32B 对齐 + slack ≥ 64B）
    int64_t per_buf_elems_safe;// floor(per_buf_bytes / sizeof(fp32) / 64) * 64
};

// design/03-budget.md 中的硬件常量（Ascend950PR / arch35）
constexpr int64_t kUbSizeBytes      = 253952;  // 248 KB / core
constexpr int64_t kStackReserved    = 512;     // §1.1
constexpr int64_t kSReservedBytes   = 1792;    // 7 × 256
constexpr int64_t kUbAvailMainBytes = kUbSizeBytes - kStackReserved - kSReservedBytes;  // 251648
constexpr int64_t kSizeofFp32       = 4;
constexpr int64_t kAlignBytes32     = 32;

// dtype 枚举（与 design/04 §11 / §12 Step 3 对齐；bf16 → 拒收）
enum class DtypePath : int {
    kFp32 = 0,
    kFp16 = 1,
    kInvalid = -1,  // bf16 / 其他
};

// ------------------------------------------------------------
// §3-budget ComputePerBufElems（design/03-budget §2/§3）
// ------------------------------------------------------------
//
// 公式（design/03 §2.1 + §3.2）：
//   P = 2 (fp32) / 4 (fp16)
//   per_buf_bytes = floor( ub_avail / (P × 1) / 32 ) × 32
//   per_buf_elems_raw  = per_buf_bytes / sizeof(fp32)         // 永远按 fp32 口径
//   per_buf_elems_safe = floor( per_buf_elems_raw / 64 ) × 64  // trap-021
bool ComputePerBufElems(DtypePath dtype,
                        int64_t ub_avail_main_bytes,
                        PerBufInfo* out);

// ------------------------------------------------------------
// §2 PadAndSqueeze (design/04-tiling.md §2)
// ------------------------------------------------------------
//
// 失败条件：
//   - input_shapes.size() != kMaxInputSlots / output_shapes.size() != kMaxOutputSlots
//   - 任一轴上某入参 dim != 1 且 != max(该轴 dim)，即不兼容 broadcast
//   - rank > kMaxRankSupported（=8）→ FAIL（H8 / design/04 §2.1.4 GRAPH_FAILED）
bool PadAndSqueeze(
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    std::vector<int64_t>* max_bro_shape,
    std::vector<std::vector<int64_t>>* normal_input_shapes,
    std::vector<std::vector<int64_t>>* normal_output_shapes);

// ------------------------------------------------------------
// §7 PrecomputeInputStrides / PrecomputeOutputStrides
// ------------------------------------------------------------
//
// 单入参视角：对 normal_input_shape 计算行主序 stride，dim==1 的轴 stride=0（广播）。
bool PrecomputeInputStrides(const std::vector<int64_t>& normal_input_shape,
                            std::vector<int64_t>* strides);

bool PrecomputeOutputStrides(const std::vector<int64_t>& normal_output_shape,
                             std::vector<int64_t>* strides);

// ------------------------------------------------------------
// §3 FindSplitAxis (design/04-tiling.md §3) — trap-021: 用 per_buf_elems_safe
// ------------------------------------------------------------
bool FindSplitAxis(const std::vector<int64_t>& max_bro_shape,
                   int64_t per_buf_elems_safe,
                   SplitResult* out);

// ------------------------------------------------------------
// §4 MultiCoreSplit (design/04-tiling.md §4)
// ------------------------------------------------------------
bool MultiCoreSplit(const std::vector<int64_t>& max_bro_shape,
                    const SplitResult& split,
                    int64_t max_cores,
                    MultiCoreResult* out);

// ------------------------------------------------------------
// §5.1 FlatToEffectiveCoord (Kernel 侧主用，UT 也用)
// ------------------------------------------------------------
//
// 把 UB 外轴 flatten 索引 flat ∈ [0, total_tiles) 反解为 eff_coord[rank]。a_o 为最内维。
bool FlatToEffectiveCoord(int64_t flat,
                          const std::vector<int64_t>& max_bro_shape,
                          int64_t split_axis,
                          int64_t a_i,
                          int64_t a_o,
                          std::vector<int64_t>* eff_coord);

// ------------------------------------------------------------
// §5.2 CalcInputOffset / CalcOutputOffset（返回 element 偏移，不乘 dtype_size）
// ------------------------------------------------------------
int64_t CalcInputOffset(const std::vector<int64_t>& eff_coord,
                        const std::vector<int64_t>& input_strides,
                        int64_t dtype_size);

int64_t CalcOutputOffset(const std::vector<int64_t>& eff_coord,
                         const std::vector<int64_t>& output_strides,
                         int64_t dtype_size);

// ------------------------------------------------------------
// §5.3 CalcInputTransferCount / CalcOutputTransferCount
// ------------------------------------------------------------
//
// 切分轴 broadcast (normal_shape[split_axis]==1) → 只搬 1 份；NDDMA 在 UB 内展开。
int64_t CalcInputTransferCount(const std::vector<int64_t>& normal_input_shape,
                               int64_t split_axis,
                               int64_t a_i_seg);

int64_t CalcOutputTransferCount(const std::vector<int64_t>& normal_output_shape,
                                int64_t split_axis,
                                int64_t a_i_seg);

}  // namespace lamb_apply_weight_assign_ns

namespace optiling {

// 平台编译信息
struct LambApplyWeightAssignCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize  = 0;
};

class LambApplyWeightAssignTiling {
public:
    explicit LambApplyWeightAssignTiling(gert::TilingContext* ctx) : ctx_(ctx) {}

    // 总入口（platform 信息由 caller 解析后传入）
    ge::graphStatus RunTilingWith(uint64_t ub_size, uint64_t core_num);

private:
    ge::graphStatus CheckDtype();
    ge::graphStatus GetShapeInfo();
    template <int64_t kRank>
    ge::graphStatus DoTilingAndSet();

    gert::TilingContext* ctx_ = nullptr;

    // 形状归一化中间产物（PadAndSqueeze 输出）
    std::vector<std::vector<int64_t>> input_shapes_;
    std::vector<std::vector<int64_t>> output_shapes_;
    std::vector<int64_t>              max_bro_shape_;
    std::vector<std::vector<int64_t>> normal_input_shapes_;
    std::vector<std::vector<int64_t>> normal_output_shapes_;

    int64_t      effective_rank_      = 0;
    int64_t      mapped_rank_         = 0;   // ∈ {4, 8}
    int64_t      ub_size_             = 0;   // bytes
    int64_t      max_cores_           = 0;
    int64_t      dtype_size_          = 0;   // fp32=4, fp16=2
    int64_t      phys_nodes_          = 0;   // P=2 (fp32) / P=4 (fp16)
    int64_t      per_buf_bytes_       = 0;   // 125824 (fp32) / 62912 (fp16)
    int64_t      per_buf_elems_       = 0;   // raw 口径，永远 fp32 视图：per_buf_bytes / 4
    int64_t      per_buf_elems_safe_  = 0;   // floor(per_buf_elems / 64) * 64（H16 trap-021）
    ge::DataType input_dtype_         = ge::DT_UNDEFINED;
};

}  // namespace optiling

#endif  // OPS_MATH_EXAMPLES_LAMB_APPLY_WEIGHT_ASSIGN_TILING_ARCH35_H
