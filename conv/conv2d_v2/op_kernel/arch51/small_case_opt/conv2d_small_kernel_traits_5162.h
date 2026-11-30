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
 * Smallkernel 5162 (arch51) traits：5162 侧自建 dtype traits、缓冲常量与事件编号。
 *
 * 隔离原则：不修改 arch35/small_case_opt 的任何文件；直接 include 其指令无关层
 * （spatial / block_ctx / common / tile_ops 的中性工具），指令相关部分由本目录的
 * *_5162.h 提供。5162 与 35 系的模板实例互不影响（SEL 按编译单元注册）。
 *
 * 硬件口径（与 host tiling 固定值一致）：
 *   L1 = 512KB（A1/B1 共享，bias L1 位于 B1 位置）；L0B = 16KB；L0C = 256KB；
 *   L0A 无实体（ConvFix 直读 A1）；fp16/int8 输入的 L0C 累加类型为 int32
 *   （conv_config.h GetDstType 的 5162 分支），尾块 ConvFix 直接产出 OutputT。
 *   ConvFix FMatrix total_w/total_h 受 16bit 寄存器限制（<=65535）。
 */
#ifndef CONV2D_SMALL_KERNEL_TRAITS_5162_H
#define CONV2D_SMALL_KERNEL_TRAITS_5162_H

#include "kernel_operator.h"
#include "../../arch35/small_case_opt/conv2d_small_kernel_common.h"
#include "../../arch35/small_case_opt/conv2d_small_kernel_block_ctx.h"
#include "../../arch35/small_case_opt/spatial/spatial_scheme.h"
#include "../../arch35/small_case_opt/spatial/hw_scheme.h"
#include "../../arch35/small_case_opt/conv2d_small_kernel_tile_ops.h"

namespace small_conv_5162 {

using namespace AscendC;
using namespace conv;

// ---- 缓冲常量（取 conv_util.h 的 5162 分支值；不直接引用 ASC_L0A/B/C_SIZE 等 CANN 宏，
//      其在 ascend5162 工具链下的取值未验证） ----
constexpr uint32_t L1C_SIZE_5162 = 262144;      // L0C 256KB
constexpr uint32_t L1C_HALF_SIZE_5162 = 131072; // L0C 半区（l1ResPingPongFlag 交替）
constexpr uint32_t L1B_SIZE_5162 = 16384;       // L0B 16KB（B2 单缓冲预算）
constexpr uint32_t L1_SIZE_5162 = 524288;       // L1 512KB（统一池 = L0C 256KB + L1 512KB）
constexpr uint32_t L1C_HALF_ELEMS = L1C_HALF_SIZE_5162 / sizeof(int32_t);
constexpr uint32_t BT_ALIGN_5162 = 64; // BT 64B 对齐（conv_util.h BT_SIZE）

// ---- 事件 ID 全局规划（黄区 v2 定论：物理 flag 空间全局共享，跨管线对复用 id
//      也会撞——不同管的 Set 异步触发，Wait 不区分 Set 来源，谁先到谁被消费。
//      因此每个活跃事件独占一个 id，相邻对也绝不共享。
//      id 上限 8（0-7），事件数超限时靠合并装载屏障压缩）----
//
// 事件清单（两模板单次调用只活一个，id 空间按模板复用无冲突）：
//   id 0: L0B_FREE        (M→MTE1, 带状态)   ConvFix 后 Set → 下个 K 步前 Wait（跨 tile 连续）
//   id 1: BL0_DONE        (MTE1→M, 相邻对)   K 步内 BL0 装载确认，绝不 arm/drain
//   id 2: BT_REUSE        (M→MTE1, 相邻对)   tile 头 BT 覆写前 M 管排空
//   id 3: M_FIX           (M→FIX, 相邻对)    tile 尾 CopyOut 前 M 管排空
//   id 4: FIX_M           (FIX→M, 带状态)    CopyOut 后 Set → 下个 tile 入口 Wait
//   id 5: L1_LOAD_DONE    (MTE2→MTE1, 相邻对) batch 头 GM→L1 合并装载屏障
//         （bias/weight/A1 多个 DataCopy 连续入 MTE2 队列后一次 Set——MTE2 按序
//           执行，flag 触发即证明队列中全部拷贝完成）
//   id 6: BL1_SLICE_FREE  (MTE1→MTE2, 带状态, weight_partload) KBlk 尾释放 B1 → 下个 KBlk 头 Wait
//   id 7: BL1_SLICE_READY (MTE2→MTE1, 相邻对, weight_partload) B1 切片装载确认
//   full_load 合计 6 个（0-5），weight_partload 合计 8 个（0-7 恰满）
//
// K 步环: Wait<L0B_FREE>(0) -> BL0 -> Set+Wait<BL0_DONE>(1) -> ConvFix -> Set<L0B_FREE>(0)
// 入口只 arm L0B_FREE(0)（+WP 的 BL1_SLICE_FREE(6)）；出口只 drain L0B_FREE(0)
// （+WP 的 BL1_SLICE_FREE(6)）+ FIX_M(4)。
constexpr event_t EVT5162_L0B_FREE = static_cast<event_t>(0);
constexpr event_t EVT5162_BL0_DONE = static_cast<event_t>(1);
constexpr event_t EVT5162_BT_REUSE = static_cast<event_t>(2);
constexpr event_t EVT5162_M_FIX = static_cast<event_t>(3);
constexpr event_t EVT5162_FIX_M = static_cast<event_t>(4);
constexpr event_t EVT5162_L1_LOAD_DONE = static_cast<event_t>(5);
constexpr event_t EVT5162_BL1_SLICE_FREE = static_cast<event_t>(6);
constexpr event_t EVT5162_BL1_SLICE_READY = static_cast<event_t>(7);

// ---- 5162 traits：L0cT 与 conv_config.h GetDstType 对齐（fp16/int8 -> int32）。
//      BlockCtx 只要求 Traits 提供 FmapT/WeightT/BiasT/OutputT/Output1T/L0cT 与
//      GK0/GK0Fmap/L0C_ELEMS/AL0_BUF_ELEMS/BL0_BUF_ELEMS 接口。 ----
template <typename FmapT_, typename WeightT_, typename BiasT_, typename OutputT_, typename Output1T_>
struct SmallTraits5162 {
    using FmapType = FmapT_;
    using WeightType = WeightT_;
    using BiasType = BiasT_;
    using OutputType = OutputT_;
    using Output1Type = Output1T_;
    using ScaleType = uint64_t;
    using ReluWeightType = float;
    using L0cT = typename conv::GetDstType<FmapT_>::Type; // 5162: fp16 -> int32（含 5162 分支）

    static constexpr uint32_t GK0 = static_cast<uint32_t>(C0_SIZE) / sizeof(WeightT_);
    static constexpr uint32_t GK0Fmap = static_cast<uint32_t>(C0_SIZE) / sizeof(FmapT_);
    static constexpr uint32_t L0C_ELEMS = L1C_SIZE_5162 / sizeof(L0cT);
    // 5162 无 L0A 实体：AL0_BUF_ELEMS 仅为满足 BlockCtx 接口的占位（本目录代码不使用）
    static constexpr uint32_t AL0_BUF_ELEMS = L1C_HALF_ELEMS;
    static constexpr uint32_t BL0_BUF_ELEMS = L1B_SIZE_5162 / sizeof(WeightT_);
};

} // namespace small_conv_5162

#endif // CONV2D_SMALL_KERNEL_TRAITS_5162_H
