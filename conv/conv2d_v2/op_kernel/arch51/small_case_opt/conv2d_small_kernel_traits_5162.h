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

// ---- 同步协议（黄区 v5：PipeBarrier 同管屏障，零事件 flag）----
// 5162 跨管 flag 机制实测不可靠（黄区 v3/v4 实测）：
//   - flag 空间全局共享且按 id 寻址（不区分方向/管线对），上限 8（QUE_MAX_EVENT）；
//   - 环协议（v3，Set 在 K 尾、Wait 在下个 K 头）与相邻对协议（v4，Set 紧跟 Wait）
//     均 double-set——Set<M_MTE1> 挂 M 管、Wait 挂 MTE1 管，两管异步执行，
//     Wait 消费不及时时 M 管已发出下一个 Set。
// v5 起全部同步改用标量阻塞的整管排空屏障 PipeBarrier<PIPE_x>()（35 系 small
// kernel common 的 LoadChannelWiseL1FullLoad 已有同款先例）：
//   batch 头   PipeBarrier<PIPE_MTE2>    GM->L1 装载全部完成
//   tile 头    PipeBarrier<PIPE_FIX>     上一个 CopyOut 读完 L0C
//   tile 头    PipeBarrier<PIPE_M>       上一个 ConvFix 读完 BT（hasBias，拷 BT 前）
//   KBlk 头    PipeBarrier<PIPE_MTE1>    上一个 KBlk 的 BL0 读完 B1（weight_partload）
//   切片后     PipeBarrier<PIPE_MTE2>    切片装载完成（weight_partload）
//   K 步头     PipeBarrier<PIPE_M>       上一个 ConvFix 读完 L0B
//   BL0 后     PipeBarrier<PIPE_MTE1>    BL0 装载完成
//   CopyOut 前 PipeBarrier<PIPE_M>       ConvFix 写完 L0C
//   出口       PipeBarrier<PIPE_FIX>     最终 CopyOut 完成后才允许内核结束
// 保守但无竞态；perf 分支再以实测验证过的同步原语替换热点屏障。
//
// ---- L0C 半区乒乓门控（黄区 v6 恢复，M↔FIX 相邻对 flag；其余同步维持 PipeBarrier）----
// v5 弃 flag 后黄区实测（[1,256,14,14]@[1024,256,1,1]，64 个 16ch tile）：
// 前 12 tile 乱码、中 8 tile 错配、后 44 tile 干净整体 +32——fixpipe 稳定滞后
// 2 个 tile 执行，读到被后续 ConvFix 覆写的 L0C 半区（gold C -> out C+32），
// 证明 PipeBarrier 不做跨管阻塞。恢复 v4 已验证的 M↔FIX 门控对
// （v4 时代 full_load 带此门控精度正确；double-set 报错仅出现在 M→MTE1
//  方向的 0/2 号事件，M↔FIX 对从无报错）：
//   id 3: M_FIX (M→FIX)  CopyOut 前：Set 挂 M 管队列（尾块 ConvFix 之后，
//         M 排空才触发），Wait FIX 管驻留——本 tile 的 fixpipe 物理排在 Wait
//         之后，ConvFix 没写完半区读不到
//   id 4: FIX_M (FIX→M)  tile 头：Set 挂 FIX 管队列（上一个 CopyOut 之后），
//         Wait M 管驻留——本 tile 的 ConvFix 物理排在 Wait 之后，上一个 tile
//         没读完半区不能覆写
// 两对互锁：M 过 wait(4) 的前提是 FIX 已执行 Set(4)（其位于 fixpipe 之后），
// 此时 FIX 已消费 wait(3)——同 id 严格交替，无 double-set 窗口。
constexpr event_t EVT5162_M_FIX = static_cast<event_t>(3);
constexpr event_t EVT5162_FIX_M = static_cast<event_t>(4);
// ---- L0C 半区 lag-2 环（v16，full_load；镜像 legacy MMadTools::Mad /
// CopyOutToolsHWMode 的 l1ResPingPongFlag 协议）----
// 原 tile 头 lag-1 FIX_M 相邻对强制 ConvFix(T) 等上一个 CopyOut 完全结束，
// 破坏 L0C 双半区乒乓（conv10 实测 9w cycle 全为 cube 空闲）。改为：
//   Wait 在 ConvFix 前——等"读同一半区"的上上步 CopyOut 完成（skip 首 2 步，
//   legacy flag>1 同款）；Set 在 CopyOut 后挂 FIX 管队列（fixpipe 读完触发）。
// fixpipe(T-1) 与 ConvFix(T)（写另一半）重叠执行。
// id 6 与 WP 的 BL1_SLICE_FREE 编号复用——两模板经 SEL 分派互斥，不共存。
constexpr event_t EVT5162_FIX_M_RING0 = static_cast<event_t>(4); // half 0 环
constexpr event_t EVT5162_FIX_M_RING1 = static_cast<event_t>(6); // half 1 环
//
// ---- 装载链门控（黄区 v7 恢复——MTE2→M 跨管依赖经链式驻留 Wait 成立）----
// v6 实测（[1,256,14,14]@[1024,256,1,1]）：bias/no-bias 单 K 均出现前段 tile
// 的 L0C 整片大数/饱和——A1/B1 切片/BT/BL0 装载仍是 PipeBarrier（实测不跨管
// 阻塞），早期 tile 的 ConvFix 在数据落 L1 前执行。v7 起全部恢复 v4 相邻对
// （v6 的 M↔FIX 对保留），cube 等 fmap 的硬件链：
//   M 管队列 [Wait<BL0_DONE(1)> → ConvFix]
//     ← MTE1 队列 [Wait<L1_LOAD_DONE(5)> → BT 拷贝 → BL0 → Set(1)]
//       ← MTE2 队列 [bias/weight/A1(切片) 拷贝 → Set(5)]
// ConvFix 物理不可能先于 MTE2 装载完成执行；v4 时代 full_load 带全链精度正确，
// 当年 WP 失败已定位为数据 bug（aOff/pre-quant/循环），非门控。
// ---- L0B 奇偶环（v9，{0,1} 对按 l1ResPp 奇偶复用，消除 M↔MTE1 快管 double-set）----
// 黄区 v7 实测：M→MTE1 / MTE1→M 方向的相邻对在 tile 边界必 double-set（M/MTE1
// 均为快管，M 管的下一个 Set 抢在 MTE1 消费上一个 Wait 之前发出）；只有 M↔FIX
// 因 FIX 是慢管、Wait 及时消费才安全。v9 将 L0B 环改为奇偶跨迭代协议：
//   K 步 i（pp = l1ResPp）: doneId = pp&1, prevId = (pp+1)&1
//   MTE1 队列: Wait<FREE(prevId)> → BL0_i → Set<DONE(doneId)>
//   M  管队列: Wait<DONE(doneId)> → ConvFix_i → Set<FREE(doneId)> [pp++]
// 相邻 K 步 Set 落不同 id（奇偶交替），同 id 的 Set 间隔两步有 Wait 消费——
// double-set 结构性不可能。入口 arm 一次 Set<M_MTE1>(1)；出口 drain 消费最后
// 一步的 FREE Set。此方案同时是 P1（L0B pingpong）的前置：奇偶环建立后 BL0
// 目标地址改 bl0Buf[pp&1] 即实现真乒乓，无需加 id。
//
// 链式传递保证 ConvFix 等 MTE2 装载：
//   M 队列 [Wait<DONE(ringId)> → ConvFix] ← MTE1 [BL0 → Set<DONE(ringId)>]
//     ← MTE1 [Wait<L1_LOAD_DONE(5)> → BT/BL0] ← MTE2 [loads → Set(5)]
//
//   id 2: （已释放，v8）原 BT_REUSE——BT 双缓冲 pingpong 零门控。
//   id 5: L1_LOAD_DONE    (MTE2→MTE1) batch 头：Set 挂 MTE2 队列（bias/weight/
//         A1 拷贝后），Wait MTE1 驻留——BT/切片/BL0 排在 Wait 后
//   id 6: BL1_SLICE_FREE  (MTE1→MTE2, weight_partload) KBlk 头：Set 挂 MTE1
//         队列（上一个 KBlk 的 BL0 后），Wait MTE2 驻留——B1 没读完不能覆写
//   id 7: BL1_SLICE_READY(MTE2→MTE1, weight_partload) 切片后：Set 挂 MTE2
//         队列（切片拷贝后），Wait MTE1 驻留——切片没落 B1 读不到
// ---- 事件分配（v10）----
//   id 0,1: L0B_FREE 奇偶对（M→MTE1，跨迭代——消除相邻步 double-set）
//   id 2:   BL0_DONE（MTE1→M，相邻对）——v9 曾与 FREE 共用奇偶 id，两方向交替写
//           同一 flag 时相对时序不可控，DONE Wait 误消费 FREE Set 致 ConvFix
//           与 BL0 错配（黄区实测）；v10 拆开，DONE 回归固定 id
//   id 3:   M_FIX（M→FIX，相邻对）
//   id 4:   FIX_M（FIX→M，相邻对）
//   id 5:   L1_LOAD_DONE（MTE2→MTE1，相邻对）
//   id 6:   BL1_SLICE_FREE（MTE1→MTE2，WP）
//   id 7:   BL1_SLICE_READY（MTE2→MTE1，WP）
constexpr event_t EVT5162_L0B_FREE = static_cast<event_t>(0);
constexpr event_t EVT5162_BL0_DONE = static_cast<event_t>(2);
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
