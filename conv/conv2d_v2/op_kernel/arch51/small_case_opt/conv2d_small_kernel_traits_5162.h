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
constexpr uint32_t BT_ALIGN_5162 = 64;         // BT 64B 对齐（conv_util.h BT_SIZE）
constexpr uint32_t BT_BYTES_5162 = 1024;       // BT 物理容量 1KB（5162 规格）
constexpr uint32_t PPB_BYTES_5162 = 2048;      // ppbuf(FB) 物理容量 2KB（5162 规格）
constexpr uint32_t PPB_HALF_BYTES_5162 = 1024; // PPB 均分两半：scale(PRE_QUANT) / relu(PRE_RELU) 各 1KB

// ---- 事件（黄区 v1.3 实测定论：M<->MTE1 管线对的物理 flag 不按 (方向, id) 二元
//      寻址——同一 id 在两个方向上是同一个物理 flag，方向只决定 Set 排进哪条管的
//      指令流。因此 M<->MTE1 对上的事件必须像 legacy 一样用同一个 id 构成严格
//      Set->Wait 交替环（L0_SYBC_DB_CLOSE 模式），跨 id 反而会撞车） ----
// M<->MTE1 环（id=0，两个方向共用，镜像 legacy ReduceKCloseL0PingPongFor5162）：
//   Wait<M_MTE1>(0) -> BL0 装载 -> Set<MTE1_M>(0) -> Wait<MTE1_M>(0) -> ConvFix
//   -> Set<M_MTE1>(0)（被下一 K 步/tile 的 Wait 消费，跨 tile 连续）
// BT 拷贝挂在环上：tile 起点先 Wait(0)（排空 M 管，前序 ConvFix 读完 BT）再拷贝，
//   拷贝与 BL0 装载同在 MTE1 管排队，由 K 步内 Set/Wait<MTE1_M>(0) 屏障一并覆盖。
// M<->MTE1 环（id=0，两方向共用）：K 步 BL0 装载/ConvFix 交替。
// K 步: Wait<M_MTE1>(0) -> BL0 -> Set+Wait<MTE1_M>(0) -> ConvFix -> Set<M_MTE1>(0)
// M<->MTE1 两个方向必须用不同 id（同一物理 flag 被双向使用时，Wait 不区分 Set 来源，
// M 侧 Wait 会抢先消费 MTE1 侧的 Set 状态——黄区实测确认）：
//   L0B_FREE(id=0): M→MTE1 方向——Set 在 ConvFix 后（"L0B 空闲"），Wait 在 BL0 装载前
//   BL0_DONE(id=1): MTE1→M 方向——Set 在 BL0 装载后（"BL0 就绪"），Wait 在 ConvFix 前
//   BT_REUSE(id=2): M→MTE1 方向——Set+Wait 相邻对（排空 M 管后覆写 BT）
// K 步环: Wait<L0B_FREE>(0) -> BL0 -> Set+Wait<BL0_DONE>(1) -> ConvFix -> Set<L0B_FREE>(0)
// 入口 arm 两个方向各 Set 一次；出口 drain 两个方向各 Wait 一次。
// BT 同步恢复独立屏障: Set+Wait<BT_REUSE>(2)（相邻对，排空 M 管后覆写 BT）；
//   BT 拷贝就绪性由 K 步内 Set+Wait<BL0_DONE>(1) 覆盖（同在 MTE1 管排队）。
constexpr event_t EVT5162_L0B_FREE = static_cast<event_t>(0);
constexpr event_t EVT5162_BL0_DONE = static_cast<event_t>(1);
constexpr event_t EVT5162_BT_REUSE = static_cast<event_t>(2);
// M_FIX / FIX_M（M↔FIX 对）: 固定 id，Set/Wait 相邻或跨 tile 配对
constexpr event_t EVT5162_M_FIX = static_cast<event_t>(3);
constexpr event_t EVT5162_FIX_M = static_cast<event_t>(4);
// MTE2_MTE1: 5 = B1（权重/bias L1）装载完成
constexpr event_t EVT5162_BL1_DONE = static_cast<event_t>(5);
// MTE2_MTE1: 6 = bias L1 装载完成
constexpr event_t EVT5162_BIAS_L1_DONE = static_cast<event_t>(6);
// MTE2_M: 7 = A1 窗口装载完成
constexpr event_t EVT5162_AL1_DONE = static_cast<event_t>(7);
// weight_partload BL1_SLICE_DONE（MTE1↔MTE2 对，独立管线对可与 M↔FIX 的 id 复用；
// 如果跨管线对也共享，改用 BL1_SLICE_DONE 独占 id 并从 M↔FIX 挪位）
constexpr event_t EVT5162_BL1_SLICE_DONE = static_cast<event_t>(3);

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
