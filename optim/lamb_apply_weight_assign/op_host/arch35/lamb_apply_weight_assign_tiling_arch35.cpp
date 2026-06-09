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
 * \file lamb_apply_weight_assign_tiling_arch35.cpp
 * \brief LambApplyWeightAssign Tiling 入口（arch35 / Ascend950）
 *
 * 三段流水（references/06-framework-integration.md §4）：
 *   CheckDtype  —— 校验 5 路 input 同 dtype ∈ {fp32, fp16}
 *   GetShapeInfo —— 读 5 input + 1 output shape & dtype，调 PadAndSqueeze 归一化
 *   DoTilingAndSet<R> —— 调 FindSplitAxis / MultiCoreSplit / Precompute*Strides，
 *                         填充 LambApplyWeightAssignTilingData<R>
 *   SetTilingKey(GET_TPL_TILING_KEY(RANK)) + SetBlockDim(num_cores) + Workspace
 *
 * tiling 无状态自由函数实现已内联于本文件（PadAndSqueeze / FindSplitAxis /
 * MultiCoreSplit / Precompute*Strides 等，命名空间 lamb_apply_weight_assign_ns），
 * 对齐上库 math/abs 布局，消除独立 tiling/ 文件夹。
 *
 * 关键 dtype 分支（design/03-budget §2/§3 + tiling_struct.h 顶部注释锁定）：
 *   fp32 路径：P=2, per_buf_bytes=125824, per_buf_elems_raw=31456, per_buf_elems_safe=31424
 *   fp16 路径：P=4, per_buf_bytes= 62912, per_buf_elems_raw=15728, per_buf_elems_safe=15680
 *   均 per_buf_elems = per_buf_bytes / 4（fp32 视图，§3 不变量）
 *   per_buf_elems_safe = floor(per_buf_elems / 64) * 64（trap-021 / H16）
 *
 * OP_LOGI 最小集（H6 / dev-addenda §6）：
 *   - 标量元信息 rank / dtype / phys_nodes / per_buf_bytes / per_buf_elems_safe
 *   - split (axis / a_i / a_o / a_i_tail)
 *   - multicore (num_cores / total_tiles / tiles_main / cores_tail)
 *   - 6 路 stride（5 input + 1 output）全打
 *
 * Workspace（trap-023）：末尾设 GetWorkspaceSizes(1) + workspaces[0] = 16 MB
 *   （Lamb 无 workspace 计算需求，全在 TBuf；但元数据必须设置；按用户 Phase 6 prompt：16 MB 兜底）
 */

#include "lamb_apply_weight_assign_tiling_arch35.h"

#include <algorithm>
#include <sstream>
#include <string>

#include "log/log.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace ge;
using namespace lamb_apply_weight_assign_ns;  // tiling 自由函数与常量都在该 namespace

// ============================================================
// Tiling 无状态自由函数实现（原 tiling/lamb_apply_weight_assign_tiling.cpp 内联）
//
// 算法依据：design/04-tiling.md + references/04-tiling-design.md §2/§3/§4/§5
// 命名空间：lamb_apply_weight_assign_ns（逐字保留，未改算法）
// ============================================================
namespace lamb_apply_weight_assign_ns {

namespace {

// 计算 rank 长度（references/04 §2.1 取 max rank）
int64_t ComputeMaxRank(const std::vector<std::vector<int64_t>>& shapes) {
    int64_t r = 0;
    for (const auto& s : shapes) {
        if (static_cast<int64_t>(s.size()) > r) {
            r = static_cast<int64_t>(s.size());
        }
    }
    return r;
}

// 在 shape 前面补 1 直至 max_rank（references/04 §2.2 第 1 步）
std::vector<int64_t> PadShape(const std::vector<int64_t>& shape, int64_t max_rank) {
    std::vector<int64_t> out(max_rank, 1);
    int64_t offset = max_rank - static_cast<int64_t>(shape.size());
    for (int64_t i = 0; i < static_cast<int64_t>(shape.size()); ++i) {
        out[offset + i] = shape[i];
    }
    return out;
}

}  // namespace

// ------------------------------------------------------------
// §2 PadAndSqueeze
// ------------------------------------------------------------
bool PadAndSqueeze(
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    std::vector<int64_t>* max_bro_shape,
    std::vector<std::vector<int64_t>>* normal_input_shapes,
    std::vector<std::vector<int64_t>>* normal_output_shapes) {

    if (max_bro_shape == nullptr || normal_input_shapes == nullptr ||
        normal_output_shapes == nullptr) {
        return false;
    }

    const int64_t n_in  = static_cast<int64_t>(input_shapes.size());
    const int64_t n_out = static_cast<int64_t>(output_shapes.size());

    // 5 input / 1 output 个数校验
    if (n_in != kMaxInputSlots || n_out != kMaxOutputSlots) {
        return false;
    }

    // 1) 求 max_rank
    int64_t max_rank_in  = ComputeMaxRank(input_shapes);
    int64_t max_rank_out = ComputeMaxRank(output_shapes);
    int64_t max_rank     = std::max(max_rank_in, max_rank_out);

    // H8：rank 上界
    if (max_rank > kMaxRankSupported) {
        return false;
    }

    // 全标量退化
    if (max_rank == 0) {
        *max_bro_shape = std::vector<int64_t>{1};
        normal_input_shapes->assign(n_in, std::vector<int64_t>{1});
        normal_output_shapes->assign(n_out, std::vector<int64_t>{1});
        return true;
    }

    // 2) 补 rank
    std::vector<std::vector<int64_t>> padded_in(n_in);
    std::vector<std::vector<int64_t>> padded_out(n_out);
    for (int64_t i = 0; i < n_in; ++i) {
        padded_in[i] = PadShape(input_shapes[i], max_rank);
    }
    for (int64_t j = 0; j < n_out; ++j) {
        padded_out[j] = PadShape(output_shapes[j], max_rank);
    }

    // 3) 逐轴取 max + broadcast 兼容性校验
    std::vector<int64_t> bro_full(max_rank, 1);
    for (int64_t d = 0; d < max_rank; ++d) {
        int64_t m = 1;
        for (int64_t i = 0; i < n_in; ++i)  m = std::max(m, padded_in[i][d]);
        for (int64_t j = 0; j < n_out; ++j) m = std::max(m, padded_out[j][d]);
        bro_full[d] = m;
        for (int64_t i = 0; i < n_in; ++i) {
            if (padded_in[i][d] != 1 && padded_in[i][d] != m) return false;
        }
        for (int64_t j = 0; j < n_out; ++j) {
            if (padded_out[j][d] != 1 && padded_out[j][d] != m) return false;
        }
    }

    // 4) 去 1 轴：所有 input + output 在该轴都 == 1 → squeeze
    std::vector<bool> keep(max_rank, true);
    for (int64_t d = 0; d < max_rank; ++d) {
        bool all_ones = true;
        for (int64_t i = 0; i < n_in && all_ones; ++i) {
            if (padded_in[i][d] != 1) all_ones = false;
        }
        for (int64_t j = 0; j < n_out && all_ones; ++j) {
            if (padded_out[j][d] != 1) all_ones = false;
        }
        if (all_ones) keep[d] = false;
    }

    std::vector<int64_t> bro_squeezed;
    for (int64_t d = 0; d < max_rank; ++d) {
        if (keep[d]) bro_squeezed.push_back(bro_full[d]);
    }
    if (bro_squeezed.empty()) {
        bro_squeezed.push_back(1);
    }
    *max_bro_shape = bro_squeezed;

    // 5) 写回 normal_*_shapes
    auto SqueezeOne = [&](const std::vector<int64_t>& padded) {
        std::vector<int64_t> out;
        out.reserve(bro_squeezed.size());
        for (int64_t d = 0; d < max_rank; ++d) {
            if (keep[d]) out.push_back(padded[d]);
        }
        if (out.empty()) out.push_back(1);
        return out;
    };

    normal_input_shapes->resize(n_in);
    for (int64_t i = 0; i < n_in; ++i) {
        (*normal_input_shapes)[i] = SqueezeOne(padded_in[i]);
    }
    normal_output_shapes->resize(n_out);
    for (int64_t j = 0; j < n_out; ++j) {
        (*normal_output_shapes)[j] = SqueezeOne(padded_out[j]);
    }

    return true;
}

// ------------------------------------------------------------
// §7 PrecomputeInputStrides / PrecomputeOutputStrides
// ------------------------------------------------------------
static bool PrecomputeStridesImpl(const std::vector<int64_t>& normal_shape,
                                  std::vector<int64_t>* strides) {
    if (strides == nullptr) return false;
    const int64_t rank = static_cast<int64_t>(normal_shape.size());
    if (rank == 0) return false;
    strides->assign(rank, 0);

    // 行主序：strides[d] = Π_{j>d} normal_shape[j]，dim==1 时强制 0（广播轴）
    int64_t acc = 1;
    for (int64_t d = rank - 1; d >= 0; --d) {
        if (normal_shape[d] == 1) {
            (*strides)[d] = 0;  // 广播轴
        } else {
            (*strides)[d] = acc;
        }
        acc *= normal_shape[d];
    }
    return true;
}

bool PrecomputeInputStrides(const std::vector<int64_t>& normal_input_shape,
                            std::vector<int64_t>* strides) {
    return PrecomputeStridesImpl(normal_input_shape, strides);
}

// ------------------------------------------------------------
// §3-budget ComputePerBufElems
// ------------------------------------------------------------
bool ComputePerBufElems(DtypePath dtype,
                        int64_t ub_avail_main_bytes,
                        PerBufInfo* out) {
    if (out == nullptr) return false;
    if (ub_avail_main_bytes < 32) return false;
    int64_t P = 0;
    switch (dtype) {
        case DtypePath::kFp32: P = kPhysNodesFp32; break;
        case DtypePath::kFp16: P = kPhysNodesFp16; break;
        default:               return false;  // bf16 / other → 拒收
    }
    // per_buf_bytes = floor( ub_avail / (P × 1) / 32 ) × 32
    int64_t denom = P * kAlignBytes32;
    if (denom < 1) return false;
    int64_t per_buf_bytes = (ub_avail_main_bytes / denom) * kAlignBytes32;
    if (per_buf_bytes <= 0) return false;
    // per_buf_elems_raw 永远按 sizeof(fp32) 口径
    int64_t per_buf_elems_raw = per_buf_bytes / kSizeofFp32;
    int64_t per_buf_elems_safe = (per_buf_elems_raw / kVfOneRepeatElemsFp32) * kVfOneRepeatElemsFp32;
    if (per_buf_elems_safe < kVfOneRepeatElemsFp32) return false;
    out->phys_nodes         = P;
    out->per_buf_bytes      = per_buf_bytes;
    out->per_buf_elems_safe = per_buf_elems_safe;
    return true;
}

bool PrecomputeOutputStrides(const std::vector<int64_t>& normal_output_shape,
                             std::vector<int64_t>* strides) {
    return PrecomputeStridesImpl(normal_output_shape, strides);
}

// ------------------------------------------------------------
// §3 FindSplitAxis  (trap-021: 入参用 per_buf_elems_safe)
// ------------------------------------------------------------
bool FindSplitAxis(const std::vector<int64_t>& max_bro_shape,
                   int64_t per_buf_elems_safe,
                   SplitResult* out) {
    if (out == nullptr) return false;
    if (per_buf_elems_safe < 1) return false;
    const int64_t rank = static_cast<int64_t>(max_bro_shape.size());
    if (rank == 0) return false;
    for (int64_t d = 0; d < rank; ++d) {
        if (max_bro_shape[d] < 1) return false;
    }

    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; --k) {
        int64_t d_k = max_bro_shape[k];
        if (d_k * inner > per_buf_elems_safe) {
            int64_t a_i = per_buf_elems_safe / inner;
            if (a_i < 1) a_i = 1;  // 末尾轴自身就超限的兜底
            int64_t a_o = (d_k + a_i - 1) / a_i;
            int64_t a_i_tail = d_k % a_i;
            if (a_i_tail == 0) a_i_tail = a_i;
            out->axis     = k;
            out->a_i      = a_i;
            out->a_o      = a_o;
            out->a_i_tail = a_i_tail;
            return true;
        }
        inner *= d_k;
    }

    // 走到底也没超 → 全量装得下
    out->axis     = 0;
    out->a_i      = max_bro_shape[0];
    out->a_o      = 1;
    out->a_i_tail = max_bro_shape[0];
    return true;
}

// ------------------------------------------------------------
// §4 MultiCoreSplit
// ------------------------------------------------------------
bool MultiCoreSplit(const std::vector<int64_t>& max_bro_shape,
                    const SplitResult& split,
                    int64_t max_cores,
                    MultiCoreResult* out) {
    if (out == nullptr) return false;
    if (max_cores < 1) return false;
    const int64_t rank = static_cast<int64_t>(max_bro_shape.size());
    if (split.axis < 0 || split.axis >= rank) return false;
    if (split.a_o < 1) return false;

    int64_t outer_prod = 1;
    for (int64_t j = 0; j < split.axis; ++j) {
        if (max_bro_shape[j] < 1) return false;
        outer_prod *= max_bro_shape[j];
    }
    int64_t total_tiles = outer_prod * split.a_o;
    if (total_tiles < 1) return false;

    // design/04 §4.1 三态决策
    if (total_tiles <= 1) {
        out->num_cores   = 1;
        out->total_tiles = 1;
        out->tiles_main  = 1;
        out->cores_tail  = 0;
        return true;
    }

    int64_t num_cores  = std::max<int64_t>(1, std::min(total_tiles, max_cores));
    int64_t tiles_main = total_tiles / num_cores;
    int64_t cores_tail = total_tiles % num_cores;

    out->num_cores   = num_cores;
    out->total_tiles = total_tiles;
    out->tiles_main  = tiles_main;
    out->cores_tail  = cores_tail;
    return true;
}

// ------------------------------------------------------------
// §5.1 FlatToEffectiveCoord
// ------------------------------------------------------------
bool FlatToEffectiveCoord(int64_t flat,
                          const std::vector<int64_t>& max_bro_shape,
                          int64_t split_axis,
                          int64_t a_i,
                          int64_t a_o,
                          std::vector<int64_t>* eff_coord) {
    if (eff_coord == nullptr) return false;
    const int64_t rank = static_cast<int64_t>(max_bro_shape.size());
    if (rank == 0) return false;
    if (split_axis < 0 || split_axis >= rank) return false;
    if (a_o < 1 || a_i < 1) return false;
    if (flat < 0) return false;

    eff_coord->assign(rank, 0);

    int64_t a_o_off = flat % a_o;
    int64_t outer   = flat / a_o;
    for (int64_t d = split_axis - 1; d >= 0; --d) {
        int64_t dim = max_bro_shape[d];
        if (dim < 1) return false;
        (*eff_coord)[d] = outer % dim;
        outer /= dim;
    }
    (*eff_coord)[split_axis] = a_o_off * a_i;
    for (int64_t d = split_axis + 1; d < rank; ++d) {
        (*eff_coord)[d] = 0;
    }
    return true;
}

// ------------------------------------------------------------
// §5.2 CalcInputOffset / CalcOutputOffset
// ------------------------------------------------------------
int64_t CalcInputOffset(const std::vector<int64_t>& eff_coord,
                        const std::vector<int64_t>& input_strides,
                        int64_t /*dtype_size*/) {
    int64_t off = 0;
    const int64_t rank = static_cast<int64_t>(eff_coord.size());
    const int64_t r2 = std::min(rank, static_cast<int64_t>(input_strides.size()));
    for (int64_t d = 0; d < r2; ++d) {
        off += eff_coord[d] * input_strides[d];
    }
    return off;
}

int64_t CalcOutputOffset(const std::vector<int64_t>& eff_coord,
                         const std::vector<int64_t>& output_strides,
                         int64_t /*dtype_size*/) {
    int64_t off = 0;
    const int64_t rank = static_cast<int64_t>(eff_coord.size());
    const int64_t r2 = std::min(rank, static_cast<int64_t>(output_strides.size()));
    for (int64_t d = 0; d < r2; ++d) {
        off += eff_coord[d] * output_strides[d];
    }
    return off;
}

// ------------------------------------------------------------
// §5.3 CalcInputTransferCount / CalcOutputTransferCount
// ------------------------------------------------------------
static int64_t CalcTransferCountImpl(const std::vector<int64_t>& normal_shape,
                                     int64_t split_axis,
                                     int64_t a_i_seg) {
    const int64_t rank = static_cast<int64_t>(normal_shape.size());
    if (rank == 0 || split_axis < 0 || split_axis >= rank) return 0;
    if (a_i_seg < 1) return 0;
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner = 1;
    for (int64_t d = split_axis + 1; d < rank; ++d) {
        inner *= normal_shape[d];
    }
    return split_elems * inner;
}

int64_t CalcInputTransferCount(const std::vector<int64_t>& normal_input_shape,
                               int64_t split_axis,
                               int64_t a_i_seg) {
    return CalcTransferCountImpl(normal_input_shape, split_axis, a_i_seg);
}

int64_t CalcOutputTransferCount(const std::vector<int64_t>& normal_output_shape,
                                int64_t split_axis,
                                int64_t a_i_seg) {
    return CalcTransferCountImpl(normal_output_shape, split_axis, a_i_seg);
}

}  // namespace lamb_apply_weight_assign_ns

namespace optiling {

// ============================================================
// dtype 路径配置（design/03-budget §2/§3 + sibling lamb_apply_optimizer_assign §3）
// ============================================================
//
// 【Phase 7C runtime fix（507035 MTE write OOB 根因）】
//   原 design §3 §5.1 写 "S slot 256 B × 7"，但 kernel.h Init 实际把 S slot 也按
//   per_buf_bytes 分配（与 sibling 一致；S 槽走 NDDMA replicate 后需容纳
//   per_buf_elems 个元素的 broadcast 结果，256 B 不够）。
//   原 tiling 公式按 P (=NUM_F) 算 per_buf_bytes：
//     fp32: 251648 / 2 / 32 * 32 = 125824 B/slot × 9 slot = 1,132,416 B ≫ UB
//   导致 9 块 slot 累积 4.5 × UB 溢出 → InitBuffer 后续 slot 物理地址越界 →
//   NDDMA / VF write 触发 MTE write OOB（aclError 507035 / errcode 263/82）。
//
//   修正：per_buf_bytes 必须按 总 slot 数 = NUM_F + NUM_S 划分 UB（与 sibling 一致）。
//
//   实测 NPU runtime 报 minStackSize=4368 + shareMemSize=8192（aivec kernel ELF header），
//   kernel 进入 Process 前已占用一部分 UB。同时 NDDMA MultiCopyParams 控制字、
//   ScopedAddr、kernel 局部 int32_t 累加器需额外 stack 预留。
//   sibling lamb_apply_optimizer_assign 用 2048 B 安全预留（253952-2048=251904），
//   实测可跑通；本算子沿用相同口径，并把总 slot 数从 2 改为 P_total=NUM_F+NUM_S。
//
//   fp32: NUM_F=2, NUM_S=7, P_total=9
//     per_buf_bytes_fp32 = floor((253952 - 2048) / 9 / 256) * 256 = 27904 B
//     per_buf_elems_raw  = 27904 / 4 = 6976
//     per_buf_elems_safe = floor(6976 / 64) * 64 = 6976（64 对齐天然命中）
//
//   fp16: NUM_F=4, NUM_S=9, P_total=13  【Cast in-place 修复：S 槽 +2，专供 fp16 Cast dst】
//     per_buf_bytes_fp16 = floor((253952 - 2048) / 13 / 256) * 256 = 19200 B
//     per_buf_elems_raw  = 19200 / 4 = 4800
//     per_buf_elems_safe = floor(4800 / 64) * 64 = 4800
//
//   per_buf_elems 永远 fp32 视图 = per_buf_bytes / 4
//   per_buf_elems_safe = floor(per_buf_elems / 64) * 64（H16 / trap-021）
//   double check: 9  × 27904 = 251136 ≤ 251904 ✓ (slack 768B)
//                13 × 19200 = 249600 ≤ 251904 ✓ (slack 2304B)
//
// 【Phase 7D Cast in-place 修复（trap-022）】
//   fp16 路径 4 处 Cast 原 dst/src 共享同 buf_S_/buf_F_ TBuf（src half 2B 与 dst float 4B
//   不同字节视图），命中 trap-022 反例 "Cast 同 buf in-place（src/dst 字节量不同，硬件不支持）"。
//   NPU 实跑：fp16 通过率仅 33.3%（20/60），fp32 98.4%（不经过 Cast）。
//   修复：NUM_S_FP16 7→9，新增 2 个 S 槽：1 个用于输入 Cast dst（与原 S5/S6 备用合计 3 路），
//   1 个用于输出 Cast dst。所有 Cast dst/src 改用不同 buf_S_/buf_F_ TBuf。
static constexpr int64_t kPerBufBytesFp32 = 27904;
static constexpr int64_t kPerBufBytesFp16 = 19200;
static constexpr int64_t kPerBufElemsRawFp32  = kPerBufBytesFp32 / 4;  // 6976
static constexpr int64_t kPerBufElemsRawFp16  = kPerBufBytesFp16 / 4;  // 4800
// per_buf_elems_safe 由 host tiling 动态计算（避免与 kVfOneRepeatElemsFp32 双源）

// Workspace 兜底（用户 prompt Phase 6 trap-023 要求 16 MB）
static constexpr size_t kLambWaWorkspaceBytes = 16ULL * 1024 * 1024;

// Arr2String helper：把 int64 数组打成 "[a, b, c]" 形式（OP_LOGI 友好）
static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream os;
    os << "[";
    for (int64_t i = 0; i < n; ++i) {
        if (i > 0) os << ", ";
        os << arr[i];
    }
    os << "]";
    return os.str();
}

// ============================================================
// CheckDtype: 限定 dtype ∈ {fp32, fp16}（与 OpDef 一致）+ 5 路 input 同 dtype
// ============================================================
ge::graphStatus LambApplyWeightAssignTiling::CheckDtype()
{
    auto x0_desc = ctx_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, x0_desc);
    auto x0_dtype = x0_desc->GetDataType();

    if (x0_dtype != ge::DT_FLOAT && x0_dtype != ge::DT_FLOAT16) {
        OP_LOGE(ctx_, "LambApplyWeightAssign: unsupported dtype %d (only fp32/fp16)",
                (int)x0_dtype);
        return ge::GRAPH_FAILED;
    }

    // 5 路 input 必须同 dtype
    for (int64_t i = 1; i < kMaxInputSlots; ++i) {
        auto desc_i = ctx_->GetInputDesc(static_cast<size_t>(i));
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, desc_i);
        auto dt_i = desc_i->GetDataType();
        OP_CHECK_IF(dt_i != x0_dtype,
                    OP_LOGE(ctx_,
                            "LambApplyWeightAssign: input%ld dtype mismatch (=%d, expect=%d)",
                            (long)i, (int)dt_i, (int)x0_dtype),
                    return ge::GRAPH_FAILED);
    }

    input_dtype_ = x0_dtype;
    if (x0_dtype == ge::DT_FLOAT) {
        dtype_size_         = 4;
        phys_nodes_         = kPhysNodesFp32;
        per_buf_bytes_      = kPerBufBytesFp32;
        per_buf_elems_      = kPerBufElemsRawFp32;
    } else {
        // fp16
        dtype_size_         = 2;
        phys_nodes_         = kPhysNodesFp16;
        per_buf_bytes_      = kPerBufBytesFp16;
        per_buf_elems_      = kPerBufElemsRawFp16;
    }
    // H16 / trap-021：FindSplitAxis 必须用 per_buf_elems_safe = floor(/64)*64
    per_buf_elems_safe_ =
        (per_buf_elems_ / kVfOneRepeatElemsFp32) * kVfOneRepeatElemsFp32;

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// GetShapeInfo: 读 5 input + 1 output shape，归一化（PadAndSqueeze）
// ============================================================
ge::graphStatus LambApplyWeightAssignTiling::GetShapeInfo()
{
    auto load_shape = [](const gert::Shape& s, std::vector<int64_t>& out) {
        out.clear();
        size_t n = s.GetDimNum();
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) out.push_back(s.GetDim(i));
    };

    input_shapes_.assign(kMaxInputSlots, std::vector<int64_t>());
    output_shapes_.assign(kMaxOutputSlots, std::vector<int64_t>());

    for (int64_t i = 0; i < kMaxInputSlots; ++i) {
        auto sp = ctx_->GetInputShape(static_cast<size_t>(i));
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, sp);
        load_shape(sp->GetStorageShape(), input_shapes_[i]);
    }
    for (int64_t j = 0; j < kMaxOutputSlots; ++j) {
        auto sp = ctx_->GetOutputShape(static_cast<size_t>(j));
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, sp);
        load_shape(sp->GetStorageShape(), output_shapes_[j]);
    }

    bool ok = PadAndSqueeze(input_shapes_, output_shapes_,
                            &max_bro_shape_, &normal_input_shapes_, &normal_output_shapes_);
    OP_CHECK_IF(!ok, OP_LOGE(ctx_, "LambApplyWeightAssign: PadAndSqueeze failed"),
                return ge::GRAPH_FAILED);

    effective_rank_ = static_cast<int64_t>(max_bro_shape_.size());

    OP_CHECK_IF(effective_rank_ == 0,
                OP_LOGE(ctx_, "LambApplyWeightAssign: effective rank=0"),
                return ge::GRAPH_FAILED);
    for (int64_t d = 0; d < effective_rank_; ++d) {
        OP_CHECK_IF(max_bro_shape_[d] <= 0,
                    OP_LOGE(ctx_,
                            "LambApplyWeightAssign: empty/negative dim at %ld (=%ld)",
                            (long)d, (long)max_bro_shape_[d]),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(effective_rank_ > kMaxRankSupported,
                OP_LOGE(ctx_,
                        "LambApplyWeightAssign: rank=%ld > %ld not supported",
                        (long)effective_rank_, (long)kMaxRankSupported),
                return ge::GRAPH_FAILED);

    mapped_rank_ = (effective_rank_ <= kRankBucket4) ? kRankBucket4 : kRankBucket8;
    return ge::GRAPH_SUCCESS;
}

// ============================================================
// DoTilingAndSet<R>: 填充 LambApplyWeightAssignTilingData<R> + Set*
// ============================================================
template <int64_t kRank>
ge::graphStatus LambApplyWeightAssignTiling::DoTilingAndSet()
{
    using TilingDataT =
        lamb_apply_weight_assign_ns::LambApplyWeightAssignTilingData<kRank>;
    auto* tiling = ctx_->GetTilingData<TilingDataT>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

    // 清零（POD 内含裸数组，避免遗留脏数据）
    for (int64_t d = 0; d < kRank; ++d) {
        tiling->max_bro_shape[d] = 1;
        for (int64_t i = 0; i < kMaxInputSlots; ++i) {
            tiling->input_shapes[i][d]  = 1;
            tiling->input_strides[i][d] = 0;
        }
        for (int64_t i = 0; i < kMaxOutputSlots; ++i) {
            tiling->output_shapes[i][d]  = 1;
            tiling->output_strides[i][d] = 0;
        }
    }

    // ---- 标量元信息（Phase 3 §2/§3 + Phase 4 §5.2 锁定）----
    tiling->rank          = effective_rank_;
    tiling->per_buf_bytes = per_buf_bytes_;
    tiling->per_buf_elems = per_buf_elems_safe_;  // 注意：暴露 safe 口径给 kernel
    tiling->phys_nodes    = phys_nodes_;

    // total_elems = Π_d max_bro_shape[d]（按 effective shape 计算）
    int64_t total_elems = 1;
    for (int64_t d = 0; d < effective_rank_; ++d) total_elems *= max_bro_shape_[d];
    tiling->total_elems = total_elems;

    // 把 effective shape 右对齐到 kRank 数组（左侧补 1）
    const int64_t delta = kRank - effective_rank_;
    for (int64_t d = 0; d < effective_rank_; ++d) {
        tiling->max_bro_shape[d + delta] = max_bro_shape_[d];
        for (int64_t i = 0; i < kMaxInputSlots; ++i) {
            tiling->input_shapes[i][d + delta] = normal_input_shapes_[i][d];
        }
        for (int64_t j = 0; j < kMaxOutputSlots; ++j) {
            tiling->output_shapes[j][d + delta] = normal_output_shapes_[j][d];
        }
    }

    // ---- FindSplitAxis（H16 / trap-021：用 per_buf_elems_safe）----
    SplitResult split{};
    bool ok = FindSplitAxis(max_bro_shape_, per_buf_elems_safe_, &split);
    OP_CHECK_IF(!ok,
                OP_LOGE(ctx_, "LambApplyWeightAssign: FindSplitAxis failed"),
                return ge::GRAPH_FAILED);

    // ---- MultiCoreSplit ----
    MultiCoreResult mc{};
    ok = MultiCoreSplit(max_bro_shape_, split, max_cores_, &mc);
    OP_CHECK_IF(!ok,
                OP_LOGE(ctx_, "LambApplyWeightAssign: MultiCoreSplit failed"),
                return ge::GRAPH_FAILED);

    // 切分轴下标在「kRank 右对齐数组」里要 + delta
    tiling->split.axis     = split.axis + delta;
    tiling->split.a_i      = split.a_i;
    tiling->split.a_o      = split.a_o;
    tiling->split.a_i_tail = split.a_i_tail;
    tiling->multicore      = mc;

    // 冗余镜像字段（kernel 主循环单字段读取）
    tiling->split_axis      = tiling->split.axis;
    tiling->num_main_loop   = mc.tiles_main;
    tiling->num_tail        = split.a_i_tail;

    // ---- stride 预计算（host 算好，Kernel 主循环零重算，H4）----
    for (int64_t i = 0; i < kMaxInputSlots; ++i) {
        std::vector<int64_t> s;
        ok = PrecomputeInputStrides(normal_input_shapes_[i], &s);
        OP_CHECK_IF(!ok,
                    OP_LOGE(ctx_,
                            "LambApplyWeightAssign: PrecomputeInputStrides[%ld] failed",
                            (long)i),
                    return ge::GRAPH_FAILED);
        for (int64_t d = 0; d < effective_rank_; ++d) {
            tiling->input_strides[i][d + delta] = s[d];
        }
    }
    for (int64_t j = 0; j < kMaxOutputSlots; ++j) {
        std::vector<int64_t> s;
        ok = PrecomputeOutputStrides(normal_output_shapes_[j], &s);
        OP_CHECK_IF(!ok,
                    OP_LOGE(ctx_,
                            "LambApplyWeightAssign: PrecomputeOutputStrides[%ld] failed",
                            (long)j),
                    return ge::GRAPH_FAILED);
        for (int64_t d = 0; d < effective_rank_; ++d) {
            tiling->output_strides[j][d + delta] = s[d];
        }
    }

    // ---- SetTilingKey + SetBlockDim ----
    uint64_t tiling_key = GET_TPL_TILING_KEY(static_cast<uint8_t>(kRank));
    ctx_->SetTilingKey(tiling_key);
    ctx_->SetBlockDim(static_cast<uint32_t>(mc.num_cores));

    // ============================================================
    // OP_LOGI 详尽日志（H6 / dev-addenda §6）
    // ============================================================
    OP_LOGI("LambApplyWeightAssignTiling",
            "meta: rank=%ld mapped=%ld dtype=%d P=%ld per_buf_bytes=%ld "
            "per_buf_elems_safe=%ld tiling_key=%lu ub=%ld cores=%ld total_elems=%ld",
            (long)effective_rank_, (long)kRank, (int)input_dtype_,
            (long)phys_nodes_, (long)per_buf_bytes_, (long)per_buf_elems_safe_,
            (unsigned long)tiling_key, (long)ub_size_, (long)max_cores_,
            (long)total_elems);
    OP_LOGI("LambApplyWeightAssignTiling",
            "split axis=%ld a_i=%ld a_o=%ld a_i_tail=%ld",
            (long)tiling->split.axis, (long)tiling->split.a_i,
            (long)tiling->split.a_o, (long)tiling->split.a_i_tail);
    OP_LOGI("LambApplyWeightAssignTiling",
            "multicore num_cores=%ld total_tiles=%ld tiles_main=%ld cores_tail=%ld",
            (long)mc.num_cores, (long)mc.total_tiles,
            (long)mc.tiles_main, (long)mc.cores_tail);
    OP_LOGI("LambApplyWeightAssignTiling",
            "max_bro_shape=%s",
            Arr2String(tiling->max_bro_shape, kRank).c_str());

    // 5 路 input stride 全打
    for (int64_t i = 0; i < kMaxInputSlots; ++i) {
        OP_LOGI("LambApplyWeightAssignTiling",
                "input[%ld] shape=%s strides=%s",
                (long)i,
                Arr2String(tiling->input_shapes[i], kRank).c_str(),
                Arr2String(tiling->input_strides[i], kRank).c_str());
    }
    // 1 路 output stride 全打
    for (int64_t j = 0; j < kMaxOutputSlots; ++j) {
        OP_LOGI("LambApplyWeightAssignTiling",
                "output[%ld] shape=%s strides=%s",
                (long)j,
                Arr2String(tiling->output_shapes[j], kRank).c_str(),
                Arr2String(tiling->output_strides[j], kRank).c_str());
    }

    // ============================================================
    // ⚠️ trap-023 强制：TilingFunc 末尾必须 GetWorkspaceSizes(1)
    //     workspaces[0] = 16 MB（用户 Phase 6 prompt 兜底；本算子 UB 整链无 ws 计算）
    // ============================================================
    size_t* ws = ctx_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, ws);
    ws[0] = kLambWaWorkspaceBytes;

    return ge::GRAPH_SUCCESS;
}

// 显式实例化两档
template ge::graphStatus LambApplyWeightAssignTiling::DoTilingAndSet<4>();
template ge::graphStatus LambApplyWeightAssignTiling::DoTilingAndSet<8>();

// ============================================================
// RunTilingWith: 总入口
// ============================================================
ge::graphStatus LambApplyWeightAssignTiling::RunTilingWith(
    uint64_t ub_size, uint64_t core_num)
{
    ub_size_   = static_cast<int64_t>(ub_size);
    max_cores_ = static_cast<int64_t>(core_num);

    OP_CHECK_IF(ub_size_ <= 0,
                OP_LOGE(ctx_, "LambApplyWeightAssign: invalid ub_size=%ld", (long)ub_size_),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(max_cores_ <= 0,
                OP_LOGE(ctx_, "LambApplyWeightAssign: invalid max_cores=%ld",
                        (long)max_cores_),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS,
                OP_LOGE(ctx_, "LambApplyWeightAssign: CheckDtype failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetShapeInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE(ctx_, "LambApplyWeightAssign: GetShapeInfo failed"),
                return ge::GRAPH_FAILED);

    if (mapped_rank_ == kRankBucket4) {
        return DoTilingAndSet<4>();
    } else {
        return DoTilingAndSet<8>();
    }
}

// ============================================================
// TilingPrepareForLambApplyWeightAssign: 解析 platform info
// ============================================================
static ge::graphStatus TilingPrepareForLambApplyWeightAssign(
    gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<LambApplyWeightAssignCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,
                                   compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

// ============================================================
// TilingForLambApplyWeightAssign: gert 入口
//   兜底：CANN 9.0.0-beta.2 aclnn 单算子路径下 compileInfo 可能为 nullptr,
//   直接从 platformInfo 现取 coreNum/ubSize（与 add_example 一致）
// ============================================================
static ge::graphStatus TilingForLambApplyWeightAssign(gert::TilingContext* context)
{
    OP_LOGI("LambApplyWeightAssignTiling", "Begin TilingForLambApplyWeightAssign");
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    uint64_t ubSize  = 0;
    int64_t  coreNum = 0;

    auto* compileInfo =
        reinterpret_cast<const LambApplyWeightAssignCompileInfo*>(context->GetCompileInfo());
    if (compileInfo != nullptr && compileInfo->coreNum > 0 && compileInfo->ubSize > 0) {
        coreNum = compileInfo->coreNum;
        ubSize  = compileInfo->ubSize;
    } else {
        OP_LOGI("LambApplyWeightAssignTiling",
                "compileInfo unavailable; querying platform on the fly");
        fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
        OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        OP_CHECK_IF(coreNum == 0,
                    OP_LOGE(context, "LambApplyWeightAssign: coreNum is 0"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(ubSize == 0,
                    OP_LOGE(context, "LambApplyWeightAssign: ubSize is 0"),
                    return ge::GRAPH_FAILED);
    }

    LambApplyWeightAssignTiling tiling(context);
    return tiling.RunTilingWith(ubSize, coreNum);
}

IMPL_OP_OPTILING(LambApplyWeightAssign)
    .Tiling(TilingForLambApplyWeightAssign)
    .TilingParse<LambApplyWeightAssignCompileInfo>(
        TilingPrepareForLambApplyWeightAssign);

}  // namespace optiling
