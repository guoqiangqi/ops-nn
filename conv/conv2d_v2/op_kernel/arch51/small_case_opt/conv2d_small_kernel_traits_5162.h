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
