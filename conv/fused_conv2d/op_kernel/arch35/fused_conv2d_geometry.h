/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_conv2d_geometry.h
 * \brief dtype 分派 + 片上地址表 —— MC62 (5102)
 *
 * -------------------------------------------------------------------------
 * 这个文件现在管什么、不管什么
 * -------------------------------------------------------------------------
 * **形状不在这里。** 上一版这里有 CI / HI / WI / COUT1 / HB / 分块表 / L1 地址表
 * 一大堆 constexpr，一个二进制只服务一个 shape。现在它们全部搬到
 * ../fused_conv2d_shape.h，由 host 的 tiling 和 kernel 在运行期用同一个
 * DeriveWithHb() 算出来。
 *
 * 留在这里的只有三样，它们都和形状无关：
 *   1. dtype 分派 —— 两条通路（fp16 定点 / int8 量化）在编译期选类型
 *   2. 片上地址表 —— L0A/L0B/L0C/BT 的字节偏移，这些是缓冲划分，不随形状变
 *   3. 事件 ID 和几个穿刺开关
 *
 * -------------------------------------------------------------------------
 * THE OPERATOR
 * -------------------------------------------------------------------------
 *     x        [N, Ci, Hi, Wi]           NCHW 字节序
 *     filter1  [C1*kh*kw, Cout1/16, 16, C0]   FRACTAL_Z of [Cout1, Ci, kh, kw]
 *     bias1    [Cout1]                   可选
 *     filter2  [MidC1*kh*kw, Cout2/16, 16, C0] FRACTAL_Z of [Cout2, Cout1, kh, kw]
 *     bias2    [Cout2]                   可选
 *     y        [N, Cout2, Ho2, Wo2]      NCHW 字节序
 *
 *     x --conv1--> int32 --量化/反量化 + 可选 ReLU--> mid（留在 L1）
 *       --conv2--> int32 --量化/反量化 + 可选 ReLU--> y
 *
 * 两个 bias 都经 BT（C2）表在第一条 mmad 之前进 L0C，也就是加在**累加器的量纲**
 * 上。于是两个卷积的收尾形状完全一样：
 *
 *     acc = bias + filter (*) in        int32，精确
 *     out = relu(quant(acc * scale))    fixpipe 随路做量化和 ReLU
 *
 * 结果是**输出侧一点向量都不用**：conv2 的 fixpipe 直接把 L0C 换算成目的 dtype、
 * 顺带 ReLU、并按 CO2Layout::COLUMN_MAJOR 写成 [通道, 位置] —— 那就是 NCHW ——
 * 一步到 GM。整个算子是纯 cube 的。
 *
 * -------------------------------------------------------------------------
 * 融合点的布局恒等式（改任何一边都要同时改另一边）
 * -------------------------------------------------------------------------
 * conv1 的 fixpipe 把 mid 写成 NZ：
 *     off(m, n) = (n / C0) * align16(dst_M) * C0 + m * C0 + (n % C0)
 * conv2 的 img2col 把 mid 当一张平铺的 NC1HWC0 图读：
 *     off(c1, ih, iw, c0) = c1 * (l1H * l1W) * C0 + (ih * l1W + iw) * C0 + c0
 * 两者是同一批字节，当且仅当
 *     align16(dst_M) == l1H * wo1        且   dst_M = l1H * wo1
 * 也就是 conv1 写 NZ 时的 strip 跨距必须等于 midReal * wo1。
 *
 * 上一版靠「midReal * wo1 是 16 的整数倍」来保证 —— 因为 fixpipe 的跨距写死成
 * align16(dst_M)，两者只有在 dst_M 已经对齐时才相等。代价是共用头里那个 gran1，
 * 以及由它带来的一整类拒绝（wo1 = 1788、ho1 = 3 那种形状直接无解）。
 *
 * 现在 conv1 的 fixpipe 把 nzStride 显式传成 midM，跨距和 l1H*l1W 直接就是同一个
 * 数，不需要它对齐。依据是 tests/ut/op_kernel 里那两条对齐探针：fixpipe 的
 * mSize / strip 跨距、img2col 的 mStartPt / mExtension 都**不要求** 16 对齐。
 * （CPU 仿真的结论；3510 上 CANN 有对应的断言而 5102 没有，真机还要再确认一次。）
 *
 * -------------------------------------------------------------------------
 * 为什么只有 5102
 * -------------------------------------------------------------------------
 * MC62CM12AA.ini 说 cube_vector_combine=fuse，kernel_macros.h 把 5102 归到
 * ASCEND_IS_AICORE constexpr(true)：cube 和 vector 是同一个核跑同一个程序，共享
 * L1/L0/UB。而且 dav-510r2 的 mad() 只有 int32 目的地 —— 浮点累加器不存在，所以
 * fp16 那条通路走的是 f162s32 定点（靠 fixShiftVal 定标），不是浮点累加。
 */

#ifndef FUSED_CONV2D_GEOMETRY_H
#define FUSED_CONV2D_GEOMETRY_H

// MC62 / 5102 only. 下面每个尺寸都是 5102 的片上容量，dtype 集合也是 5102 cube 的。
// 编到别的部件上这些常量照样能编、并且悄悄是错的，所以直接拒。
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
#error "fused_conv2d is MC62-only: this header requires __NPU_ARCH__ == 5102 (device arch dav-510r2). Build with --soc=mc62."
#endif

#include <cstdint>

// host 和 device 共用的运行期几何。**凡是两边都要知道的数只能从那里算**，
// 这里不许再推一份 —— 见该文件顶部那段事故记录。
#include "../fused_conv2d_shape.h"

namespace FusedConv2d {

namespace S = FusedConv2dShape;

// ---------------------------------------------------------------------------
// dtypes of the pipeline.
//
// dtype 由构建按 binary.json 里的组合定义成**类型名**（conv2d_v2.cpp:104 就是
// 这个写法）。可选输入缺省时对应的宏根本不定义，所以要判 defined 而不是判值。
// 缺省回落到 fp16，这样单独编这个头（比如 UT 的搬运探针）不用额外传宏。
// ---------------------------------------------------------------------------
#ifndef DTYPE_X
#define DTYPE_X half
#endif
#ifndef DTYPE_FILTER1
#define DTYPE_FILTER1 DTYPE_X
#endif
#ifndef DTYPE_FILTER2
#define DTYPE_FILTER2 DTYPE_FILTER1
#endif
#ifndef DTYPE_Y
#define DTYPE_Y DTYPE_X
#endif

// 自带的两个小 traits。**不要**改用 AscendC 的 IsSameType 或 Std::conditional：
// 设备端（ccec）有它们，而 kernel UT 用的是普通 g++，那边看不到 —— device 编过
// 而 UT 编不过，白跑一轮。这两个没有任何依赖，两个编译器都成立。
namespace geom_detail {
template <typename A, typename B> struct SameT { static constexpr bool value = false; };
template <typename A> struct SameT<A, A> { static constexpr bool value = true; };
template <bool C, typename T, typename F> struct Choose { using type = T; };
template <typename T, typename F> struct Choose<false, T, F> { using type = F; };
} // namespace geom_detail

// ---------------------------------------------------------------------------
// 一条通路的全部 dtype 决策，打包成一个模板参数。
//
// 上一版这些是 namespace 作用域的 using，于是**一个编译单元只能有一条通路**。
// 出包时那是对的（binary.json 每个 dtype 组合各出一个二进制），但 UT 就麻烦了：
// 想在同一个 UT 里既跑 int8 的数值又跑 fp16 的搬运，只能靠 CMake 编两个二进制。
// 改成模板之后 kernel 本体一份，各通路按需实例化，UT 一个进程即可覆盖全部组合。
//
// 出包侧没有任何变化：fused_conv2d.cpp 用 DefaultCfg 实例化，而 DefaultCfg 就是
// 构建按 binary.json 定义的 DTYPE_X / DTYPE_FILTER1 / DTYPE_FILTER2 / DTYPE_Y。
// ---------------------------------------------------------------------------
template <typename X_, typename W_, typename Mid_, typename Y_>
struct Cfg {
    using XT = X_;          // GM 输入，NCHW
    using FmT = X_;         // L1 里的 fmap，NC1HWC0（MTE2 的 Dn2Nz 直接排好）
    using WtT = W_;         // 两层权重，FRACTAL_Z，GM->L1 原样拷
    using MidT = Mid_;      // 融合的中间结果，留在 L1
    using OutT = Y_;        // GM 输出，NCHW
    using AccT = int32_t;   // L0C —— 5102 的 cube 只有整型累加器

    static constexpr bool INPUT_IS_FP16 = geom_detail::SameT<X_, half>::value;
    static constexpr bool WEIGHT_IS_FP16 = geom_detail::SameT<W_, half>::value;
    static constexpr bool MID_IS_FP16 = geom_detail::SameT<Mid_, half>::value;
    // Only the all-fp16 path accepts half bias.  A16W8 uses an int32 bias that
    // is already expressed in the accumulator's fixed-point domain.
    static constexpr bool BIAS_IS_FP16 = INPUT_IS_FP16 && WEIGHT_IS_FP16 && MID_IS_FP16;
    using BiasT = typename geom_detail::Choose<BIAS_IS_FP16, half, int32_t>::type;

    static constexpr int ELEM_BYTES = (int)sizeof(X_); // legacy name: x/fmap bytes
    static constexpr int WEIGHT_ELEM_BYTES = (int)sizeof(W_);
    static constexpr int MID_ELEM_BYTES = (int)sizeof(Mid_);
    static constexpr int BIAS_ELEM_BYTES = (int)sizeof(BiasT);
    static constexpr int C0 = 32 / ELEM_BYTES;
    static constexpr int WEIGHT_C0 = 32 / WEIGHT_ELEM_BYTES;
    static constexpr int MID_C0 = 32 / MID_ELEM_BYTES;
    static constexpr int L0A1_SLOT_ELEMS = S::L0A_SLOT_BYTES / ELEM_BYTES;
    static constexpr int L0A2_SLOT_ELEMS = S::L0A_SLOT_BYTES / MID_ELEM_BYTES;
    static constexpr int L0B_ELEMS = S::L0B_BYTES / WEIGHT_ELEM_BYTES;

    // 出口 dtype 由 **Y** 决定，和入口分开。四条合法组合：
    //   Cfg<half,half,half,half>       fp16 定点
    //   Cfg<int8,int8,int8,int8>       int8 量化
    //   Cfg<int8,int8,int8,half>       int8 进 / fp16 出
    //   Cfg<half,int8,int8,half>       A16W8 + per-channel int8 mid / fp16 y
    //
    // fp16 出口的依据：dav_m510 的 fixpipe 把 DEQF16 / VDEQF16 硬断言成
    // SrcT = int32_t、DstT = half（kernel_operator_fixpipe_impl.h:573），而
    // CANN 自己的 conv 在 GetQuantPreInt32 里对 OutputT == half 给的正是这两个
    // （conv/common/op_kernel/arch35/conv_instr_impl.h:309）。也就是说
    // 「int8 乘累加出 int32，再反量化成 fp16」是硬件本来就有的一条出口。
    static constexpr bool OUT_IS_FP16 = geom_detail::SameT<Y_, half>::value;
    static constexpr bool IS_A16W8 = INPUT_IS_FP16 && !WEIGHT_IS_FP16;
    static constexpr bool NEEDS_Q1_TABLE = !MID_IS_FP16;
    static constexpr bool NEEDS_Q2_TABLE = !OUT_IS_FP16;
    // conv2 is int8 whenever MidT is int8; fp16 output then requires VDEQF16.
    static constexpr bool NEEDS_DEQ_TABLE = OUT_IS_FP16 && !MID_IS_FP16;
    static constexpr bool CONV1_USES_FIX_SHIFT = INPUT_IS_FP16;
    static constexpr bool CONV2_USES_FIX_SHIFT = MID_IS_FP16;

    static_assert(INPUT_IS_FP16 || geom_detail::SameT<X_, int8_t>::value,
        "入口只有两种：fp16 定点，或 int8 量化");
    static_assert(WEIGHT_IS_FP16 || geom_detail::SameT<W_, int8_t>::value,
        "权重只有两种：fp16 或 int8");
    static_assert(MID_IS_FP16 || geom_detail::SameT<Mid_, int8_t>::value,
        "中间结果只有两种：fp16 或 int8");
    static_assert(OUT_IS_FP16 || geom_detail::SameT<Y_, int8_t>::value,
        "出口只有两种：fp16 或 int8");
    static_assert(geom_detail::SameT<W_, Mid_>::value,
        "filter2 dtype must match the fused mid dtype");
    static_assert(!(MID_IS_FP16 && !OUT_IS_FP16), "fp16 conv2 input / int8 output is not implemented");
};

using CfgF16 = Cfg<half, half, half, half>;
using CfgS8 = Cfg<int8_t, int8_t, int8_t, int8_t>;
// int8 进 / fp16 出：conv1 和 conv2 都是 int8 乘累加，conv2 的出口 per-channel
// 反量化成 fp16。mid 仍然是 int8（L1 占用和 CfgS8 完全一样），多出来的只有一张
// cout2 x uint64 的表。
using CfgS8F16 = Cfg<int8_t, int8_t, int8_t, half>;
// A16W8: fp16 fmap, int8 filters, per-channel VREQ8 int8 mid, VDEQF16 output.
using CfgF16S8F16 = Cfg<half, int8_t, int8_t, half>;
using DefaultCfg = Cfg<DTYPE_X, DTYPE_FILTER1, DTYPE_FILTER2, DTYPE_Y>;

// 旧名保留成 DefaultCfg 的别名 —— 搬运探针和别的调用点不用改。
using XT = DefaultCfg::XT;
using FmT = DefaultCfg::FmT;
using WtT = DefaultCfg::WtT;
using MidT = DefaultCfg::MidT;
using OutT = DefaultCfg::OutT;
using AccT = DefaultCfg::AccT;
using BiasT = DefaultCfg::BiasT;
using Bias1T = BiasT;
using Bias2T = BiasT;
constexpr bool IS_FP16 = DefaultCfg::MID_IS_FP16;
constexpr int ELEM_BYTES = DefaultCfg::ELEM_BYTES;

// ---------------------------------------------------------------------------
// 定点通路的配置量。fixedShiftValue 决定 fp16 操作数转成定点后二进制小数点的
// 位置 —— 这是 fp16 定点通路的层级二进制小数点，由算子属性传入；
// 它不是 int8 量化通路的 quant_scale。
// 范围 [0, 58]（A16W16），见 conv/common/op_kernel/arch35/conv_util.h:153。
//
// 三个消费者，方向不一样，写反了只是数值不对、不报任何错：
//   mmad       fixShiftVal = fsv         （原值，进 cube）   conv2d_small_kernel.h:354
//   L1 -> BT   fixShiftVal = 58 - fsv    （补值，bias 摆到同一个小数点上）    :937
//   fixpipe    fixShiftVal = 58 - fsv    （补值，出 cube 还原）              :1111
//
// 这三个方向对应的数值语义（已确证）：**累加器 = 真值 * 2^(58 - fsv)**。
// 依据是 DEQF16 模式下 fixpipe 把 deqScalar 整个丢掉，只按 shift 现搭一个 float：
//   dav_m510/kernel_operator_fixpipe_impl.h:77 SetDeqScalarDepOnMode
//     uint64_t newExponent = (127 - shiftVal) & 0xFF;
// 指数 127-F 的 float 就是 2^-F，F 就是传进来的 58 - fsv。
// 也就是说 fsv 越大定标越小 —— 和「shift 越大精度越高」的直觉正好相反。
// ---------------------------------------------------------------------------
using S::FIX_SHIFT_LEN_A16W16;

// ---------------------------------------------------------------------------
// 片上地址表。**只有这一部分仍然是编译期的** —— 它是缓冲划分，不随形状变。
// 每个缓冲的实际用量由运行期的 Geometry 决定，tiling 保证不越界。
// ---------------------------------------------------------------------------
// 真机 L1 是 1 MB；CPU 仿真把它截在 512 KB（kernel_utils_mode_cpu.h:283）。
// kernel 自己不用这个数 —— L1 预算由 host 的 tiling 向平台查了之后决定 band 高度，
// 这里留着只是给调试打印和 UT 参考。
#ifndef FC2D_L1_KB
#define FC2D_L1_KB 1024
#endif
constexpr int L1_BYTES = FC2D_L1_KB * 1024;
constexpr int L0A_BYTES = S::L0A_BYTES;
constexpr int L0B_BYTES = S::L0B_BYTES;
constexpr int L0C_BYTES = S::L0C_BYTES;
constexpr int BT_BYTES = S::BT_BYTES;

constexpr int L0A_SLOT_BYTES = S::L0A_SLOT_BYTES;      // 32,768，双缓冲
constexpr int L0A_SLOT_ELEMS = DefaultCfg::L0A1_SLOT_ELEMS;
constexpr int L0A_S0_ADDR = 0;
constexpr int L0A_S1_ADDR = L0A_S0_ADDR + L0A_SLOT_BYTES;
constexpr int L0B_ADDR = 0;
constexpr int L0B_ELEMS = DefaultCfg::L0B_ELEMS;
constexpr int L0C_ADDR = 0;
constexpr int L0C_ELEMS = S::L0C_ELEMS;
// BT（C2）偏置表，两个槽：槽 0 是 bias1、槽 1 是 bias2。两个卷积各在自己第一条
// mmad 之前从对应的槽把 bias 灌进 L0C。目的类型恒为 int32（见 impl.h 的说明），
// 所以一个槽 512 个 entry = 2,048 字节，两个槽正好占满 4 KB。
constexpr int BT_SLOT_ELEMS = S::BT_SLOT_ELEMS;
constexpr int BT_S0_ADDR = 0;
constexpr int BT_S1_ADDR = BT_S0_ADDR + S::BT_SLOT1_BYTE_OFF;

static_assert(L0A_S1_ADDR + L0A_SLOT_BYTES <= L0A_BYTES, "L0A 两个槽越界");
static_assert(BT_S1_ADDR + BT_SLOT_ELEMS * 4 <= BT_BYTES, "BT 两个槽越界");

// ---------------------------------------------------------------------------
// 每条 mmad 后的 PipeBarrier<PIPE_M>。真机实测去掉后更快，保留开关是因为它是个
// 同步改动，CPU 仿真验不出来。
// ---------------------------------------------------------------------------
#ifndef FC2D_MBARRIER
#define FC2D_MBARRIER 0
#endif

// ---------------------------------------------------------------------------
// 写死事件 ID（FC2D_FIXED_EVID = 1）。默认 0：真机上写死之后 CUBE 读 L0A 报多
// bit ECC，因为 AscendC 框架自己也会 AllocEventID，写死的号可能和它撞。
// ---------------------------------------------------------------------------
#ifndef FC2D_FIXED_EVID
#define FC2D_FIXED_EVID 0
#endif

constexpr int EVID_L1FREE0 = 0, EVID_L1FREE1 = 1, EVID_MTE2LAUNCH = 2, EVID_WFREE_A = 3,
              EVID_WFREE_B = 4;
constexpr int EVID_L1READY0 = 0, EVID_L1READY1_A = 1, EVID_L1READY1_B = 2, EVID_L1READYW2 = 3,
              EVID_WREADY_A = 4, EVID_WREADY_B = 5;
// L0B 从 geom13 起也是双缓冲（SEvent -> DEvent），所以各多占一个 ID。
constexpr int EVID_L0FREE0 = 0, EVID_L0BFREE = 1, EVID_L0FREE1_A = 2, EVID_L0FREE1_B = 3,
              EVID_L0BFREE_B = 4;
constexpr int EVID_L0READY0 = 0, EVID_L0BREADY = 1, EVID_L0READY1_A = 2, EVID_L0READY1_B = 3,
              EVID_L0BREADY_B = 4;
// fixFree / fixReady 各两个 ID —— L0C 双缓冲的两个槽各一个信用。
// l0cStride == 0（单缓冲）时 kernel 在开头永久扣住一个 fixFree 信用，可用信用
// 收回 1 个，指令流和双缓冲之前逐字相同。
constexpr int EVID_FIXFREE = 0, EVID_FIXFREE_B = 1, EVID_FIXREADY = 0, EVID_FIXREADY_B = 1;
constexpr int EVID_MIDFREE = 0, EVID_MIDREADY = 0;
// **每个 pipe 对有 8 个事件 ID，不是 4 个。**
//   AscendC/kernel_macros.h:99-104 —— __NPU_ARCH__ == 5102 明确列在
//   QUE_MAX_EVENT = 8 那一支里（2002/2201/3002/3102/3510/5102/3003/3113），
//   只有不在这张表里的架构才是 4。
//   AllocEventID（kernel_tpipe_impl.h:497-510）从每个 HardEvent 自己的占用位图里
//   取第一个空位，断言的上界就是 QUE_MAX_EVENT。
//
// 这里原来写 4，是我建这张表时按「保守起见」定的，**不是硬件限制**。它的直接后果
// 是 MTE2->MTE1 这一类看起来已经占满（L1READY0/L1READY1_A/B/L1READYW2 = 0..3），
// 于是「把搬运切成多段流水」这类改动看起来无路可走 —— 而实际上还有 4 个空号。
//
// 注意默认配置（FC2D_FIXED_EVID = 0）下这张表根本不生效：SEvent/DEvent 走的是
// AllocEventID，号由框架发。这张表是 FC2D_FIXED_EVID = 1 那条探针路径的号源，
// 以及「这个 kernel 一共要几个号」的账本 —— 下面的 static_assert 就是在对这个账。
constexpr int EVID_MAX_PER_KIND = 8;

static_assert(EVID_L1FREE0 != EVID_L1FREE1 && EVID_L1FREE0 != EVID_MTE2LAUNCH &&
                  EVID_L1FREE1 != EVID_MTE2LAUNCH && EVID_WFREE_A != EVID_WFREE_B &&
                  EVID_WFREE_A > EVID_MTE2LAUNCH && EVID_WFREE_B > EVID_MTE2LAUNCH,
              "MTE1_MTE2 事件重号");
static_assert(EVID_L1READY0 != EVID_L1READY1_A && EVID_L1READY0 != EVID_L1READY1_B &&
                  EVID_L1READY0 != EVID_L1READYW2 && EVID_L1READY1_A != EVID_L1READY1_B &&
                  EVID_L1READY1_A != EVID_L1READYW2 && EVID_L1READY1_B != EVID_L1READYW2 &&
                  EVID_WREADY_A != EVID_WREADY_B && EVID_WREADY_A > EVID_L1READYW2 &&
                  EVID_WREADY_B > EVID_L1READYW2,
              "MTE2_MTE1 事件重号");
static_assert(EVID_L0BFREE != EVID_L0FREE1_A && EVID_L0BFREE != EVID_L0FREE1_B &&
                  EVID_L0FREE1_A != EVID_L0FREE1_B && EVID_L0BFREE_B != EVID_L0BFREE &&
                  EVID_L0BFREE_B != EVID_L0FREE1_A && EVID_L0BFREE_B != EVID_L0FREE1_B &&
                  EVID_L0BFREE_B < EVID_MAX_PER_KIND,
              "M_MTE1 事件重号");
static_assert(EVID_L0BREADY != EVID_L0READY1_A && EVID_L0BREADY != EVID_L0READY1_B &&
                  EVID_L0READY1_A != EVID_L0READY1_B && EVID_L0BREADY_B != EVID_L0BREADY &&
                  EVID_L0BREADY_B != EVID_L0READY1_A && EVID_L0BREADY_B != EVID_L0READY1_B &&
                  EVID_L0BREADY_B < EVID_MAX_PER_KIND,
              "MTE1_M 事件重号");
static_assert(EVID_FIXFREE != EVID_FIXFREE_B, "FIX_M 事件重号");
static_assert(EVID_FIXREADY != EVID_FIXREADY_B, "M_FIX 事件重号");
static_assert(EVID_FIXFREE_B < EVID_MAX_PER_KIND && EVID_FIXREADY_B < EVID_MAX_PER_KIND,
              "fixpipe 事件 ID 超出单类可用数");

static_assert(EVID_L1FREE1 < EVID_MAX_PER_KIND && EVID_L1READYW2 < EVID_MAX_PER_KIND &&
                  EVID_L0FREE1_B < EVID_MAX_PER_KIND && EVID_L0READY1_B < EVID_MAX_PER_KIND &&
                  EVID_WFREE_B < EVID_MAX_PER_KIND && EVID_WREADY_B < EVID_MAX_PER_KIND,
              "事件 ID 超出单类可用数");

// ---------------------------------------------------------------------------
// mac 拆半探针。0 = 正常；1 = conv1 跑两遍；2 = conv2 跑两遍。
// ---------------------------------------------------------------------------
#ifndef FC2D_PROBE
#define FC2D_PROBE 0
#endif
constexpr int REP1 = (FC2D_PROBE == 1) ? 2 : 1;
constexpr int REP2 = (FC2D_PROBE == 2) ? 2 : 1;

} // namespace FusedConv2d

#endif // FUSED_CONV2D_GEOMETRY_H
