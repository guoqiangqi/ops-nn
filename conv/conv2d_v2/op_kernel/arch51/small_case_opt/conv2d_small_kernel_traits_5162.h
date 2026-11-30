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

// ---- 事件协议（黄区 v4：相邻对协议——所有事件都是 Set+Wait 相邻对：
//      Set 挂"被依赖管"的指令队列尾部（随该管按序执行），Wait 紧跟其后由
//      依赖方立即消费。配对 1:1 原子，无环、无入口 arm、无出口 drain、
//      无跨迭代/tile/KBlk 的 flag 状态——不存在提前消费或 double-set 的时序窗口。
//      id 空间全局共享且每事件独占（v2 定论），上限 8 = QUE_MAX_EVENT）----
//
// 依赖语义（Set 挂的管 = 被排空的管 = 依赖完成点）：
//   id 0: L0B_FREE        (M→MTE1)  K 步头：排空 M 管（上一个 ConvFix 读完 L0B）后装载 BL0
//   id 1: BL0_DONE        (MTE1→M)  BL0 装载完成，ConvFix 可读 L0B
//   id 2: BT_REUSE        (M→MTE1)  tile 头：排空 M 管（上一个 tile 的 ConvFix 读完 BT）后拷 BT
//   id 3: M_FIX           (M→FIX)   tile 尾：排空 M 管（ConvFix 写完 L0C）后 CopyOut
//   id 4: FIX_M           (FIX→M)   tile 头/出口：排空 FIX 管（上一个 CopyOut 读完 L0C）
//   id 5: L1_LOAD_DONE    (MTE2→MTE1) batch 头：bias/weight/A1 连续入 MTE2 队列后一次确认
//   id 6: BL1_SLICE_FREE  (MTE1→MTE2, weight_partload) KBlk 头：排空 MTE1 管（上一个
//         KBlk 的 BL0 读完 B1）后装载新切片
//   id 7: BL1_SLICE_READY (MTE2→MTE1, weight_partload) B1 切片装载完成确认
//   full_load 用 0-5，weight_partload 用 0-7 恰满
//
// v3 环协议废弃（黄区实测）：K 尾 Set(0) 与下个 K 头 Wait(0) 之间隔一整个迭代，
// 无硬件强制先后——多个 ConvFix 子步在飞时 MTE1 提前消费旧 flag，随后 double-set。
// 同理废弃：FIX_M 尾部 Set/下 tile 头 Wait、BL1_SLICE 尾部释放 Set/下 KBlk 头 Wait、
// 所有入口 arm 与出口 drain。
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
