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

// ---- 事件 ID 全局规划（所有管线对共享一个物理 flag 空间，id 全局唯一）----
//
// 带状态事件（Set 后跨时间等 Wait 消费，必须独占 id）：
//   id 0: L0B_FREE  (M→MTE1)   Set 在 ConvFix 后 → Wait 在下个 K 步前（跨 tile 连续）
//   id 3: BL1_SLICE (MTE1↔MTE2) Set 在 K-block 尾 → Wait 在下个 K-block 头（weight_partload）
//   id 4: FIX_M     (FIX→M)    Set 在 CopyOut → Wait 在下个 tile 入口
//
// 相邻对事件（Set+Wait 同一代码块内原子完成，不跨时间）：
//   id 1: BL0_DONE  (MTE1→M)   BL0 装载确认（K 步内 Set→Wait，无需入口 arm / 出口 drain）
//   id 2: BT_REUSE  (M→MTE1)   BT 装载屏障；与 M_FIX 共享（BT 在 tile 头、M_FIX 在 tile 尾，不重叠）
//   id 5: BL1_DONE   (MTE2→MTE1) GM→B1 装载屏障
//   id 6: BIAS_L1    (MTE2→MTE1) bias 装载屏障
//   id 7: AL1_DONE   (MTE2→M)  GM→A1 装载屏障；与 L1_REUSE 共享（不同时段不重叠）
//
// M↔MTE1 两个方向必须用不同 id（Wait 不区分 Set 来源——黄区实测确认）：
//   L0B_FREE(id=0): M→MTE1 —— Set 在 ConvFix 后，Wait 在 BL0 装载前
//   BL0_DONE(id=1):  MTE1→M —— Set 在 BL0 装载后，Wait 在 ConvFix 前
// K 步环: Wait<L0B_FREE>(0) -> BL0 -> Set+Wait<BL0_DONE>(1) -> ConvFix -> Set<L0B_FREE>(0)
// 入口只 arm L0B_FREE(0)；出口只 drain L0B_FREE(0)。
// BL0_DONE(1) 是 K 步内相邻对，绝不 arm/drain——入口 arm 会让首个 K 步的 Set<MTE1_M>(1) 变 double-set。
constexpr event_t EVT5162_L0B_FREE = static_cast<event_t>(0);
constexpr event_t EVT5162_BL0_DONE = static_cast<event_t>(1);
constexpr event_t EVT5162_BT_REUSE = static_cast<event_t>(2);
// M_FIX 与 BT_REUSE 共享 id=2：都是 Set+Wait 相邻对（M_FIX 在 tile 尾 drain M 管、
// BT_REUSE 在 tile 头 drain M 管），时间窗不重叠
constexpr event_t EVT5162_M_FIX = static_cast<event_t>(2);
constexpr event_t EVT5162_BL1_SLICE_DONE = static_cast<event_t>(3);
constexpr event_t EVT5162_FIX_M = static_cast<event_t>(4);
constexpr event_t EVT5162_BL1_DONE = static_cast<event_t>(5);
constexpr event_t EVT5162_BIAS_L1_DONE = static_cast<event_t>(6);
constexpr event_t EVT5162_AL1_DONE = static_cast<event_t>(7);
// L1_REUSE 与 AL1_DONE 共享 id=7：都是 Set+Wait 相邻对（AL1 在 batch 头、L1_REUSE 在
// batch≥2 重载前），时间窗不重叠
constexpr event_t EVT5162_L1_REUSE = static_cast<event_t>(7);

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
