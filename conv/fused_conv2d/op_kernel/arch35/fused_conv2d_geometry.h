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
 * \brief compile-time geometry of the fused conv1+conv2 operator -- MC62 (5102)
 *
 * Every constant here is load-bearing and the set is jointly constrained; do
 * not change one in isolation. The host tiling in
 * op_host/op_tiling/fused_conv2d_tiling.cpp checks the incoming shape against
 * these values and refuses anything else, so a mismatch is a clean error at
 * tiling time rather than wrong numbers at run time.
 *
 * -------------------------------------------------------------------------
 * THE OPERATOR
 * -------------------------------------------------------------------------
 *     x        [1, 32, 288, 112]  fp16   NCHW
 *     scale_x  [1]                fp32   q = round_half_even(x * scale_x)
 *     filter1  [9, 4, 16, 32]     int8   FRACTAL_Z of [64, 32, 3, 3]
 *     bias1    [64]               int32  seeded into L0C through the BT table
 *     scale1   [64]               uint64 VREQ8 per-channel requant table
 *     filter2  [18, 6, 16, 32]    int8   FRACTAL_Z of [96, 64, 3, 3]
 *     scale2   [96]               uint64 VDEQF16 per-channel dequant table
 *     bias2    [96]               int32  seeded into L0C through the BT table
 *     y        [1, 96, 144, 56]   fp16   NCHW
 *
 *     x --quant--> int8 --conv1 3x3 s1 p1--> int32 --requant+ReLU--> mid int8
 *       --conv2 3x3 s2 p1--> int32 --dequant--> fp16 --+bias2--> --ReLU--> y
 *
 * 两个 bias 都是 int32，都经 BT（C2）表在第一条 mmad 之前进 L0C，也就是加在
 * **累加器的量纲**上。于是两个卷积的收尾形状完全一样:
 *
 *     acc = bias + filter (*) in        int32，精确
 *     out = relu(quant(acc * scale))    fixpipe 随路做量化和 ReLU
 *
 * 结果是**输出侧一点向量都不用**:conv2 的 fixpipe 直接把 L0C 反量化成 fp16、
 * 顺带 ReLU、并按 CO2Layout::COLUMN_MAJOR 写成 [通道, 位置] —— 那就是 NCHW ——
 * 一步到 GM。两个卷积因此是纯 cube 的，唯一的向量工作是输入量化。
 *
 * -------------------------------------------------------------------------
 * WHY THIS IS ONE KERNEL AND NOT TWO
 * -------------------------------------------------------------------------
 * MC62CM12AA.ini says `cube_vector_combine=fuse` and kernel_macros.h puts 5102
 * under `ASCEND_IS_AICORE constexpr(true)`: cube and vector are the same core
 * running the same program, sharing L1/L0/UB. So the quantisation (vector), the
 * two convolutions (cube) and the bias+ReLU epilogue (vector) all live in one
 * kernel with no cross-core sync and no GM round trip. The paths that make it
 * work, all present in dav_m510:
 *
 *     copy_gm_to_ubuf      GM -> UB     the fp16 input
 *     copy_ubuf_to_cbuf    UB -> L1     the quantised int8 feature map
 *     copy_matrix_cc_to_ub L0C -> UB    conv2's dequantised fp16, via Fixpipe
 *                                       with FixpipeConfig::isToUB (5102 only)
 *     copy_ubuf_to_gm      UB -> GM     the final fp16
 *
 * -------------------------------------------------------------------------
 * THE TWO TRANSPOSES, AND WHY THEY ARE IN fp16
 * -------------------------------------------------------------------------
 * x is NCHW but img2col wants NC1HWC0; y is produced by the fixpipe as
 * [positions, channels] but must go out NCHW. Both are
 * AscendC's `Transpose` with TRANSPOSE_NCHW2NHWC / TRANSPOSE_NHWC2NCHW, which
 * dav_m510 implements for 16-bit and 8-bit element types.
 *
 * They are done in fp16, not int8, and that is a HARD constraint rather than a
 * preference: the implementation computes
 *     imageBlockNum = H * W * sizeof(T) / 32
 * as an integer, so H*W*sizeof(T) must be a multiple of 32. A segment of `r`
 * rows has H*W = r*112, and r*112*2/32 = r*7 is always whole for fp16 while
 * r*112/32 = r*3.5 is only whole for even r in int8. The conv1 M sub-blocks
 * below are {5,8,8,8,8}, whose staging segments are 6/7 and 8 rows -- 7 is odd,
 * so an int8 transpose would silently truncate that segment. Quantise AFTER the
 * transpose, not before.
 *
 * -------------------------------------------------------------------------
 * THE JOINT CONSTRAINTS. Do not change one constant in isolation.
 * -------------------------------------------------------------------------
 *
 * (1) K granularity. The int8 cube's [DtypeMKN] entry in MC62CM12AA.ini is
 *     DT_INT8 = 16, 32, 16, i.e. M0 = 16, K0 = 32, N0 = 16. Every TILE_K must
 *     be a multiple of 32.
 *
 * (2) The fusion-point layout identity. conv1's fixpipe writes 'mid' as NZ:
 *         off(m, n) = (n / C0) * align16(dst_M) * C0 + m * C0 + (n % C0)
 *     conv2's img2col reads 'mid' as a flat NC1HWC0 image:
 *         off(c1, ih, iw, c0) = c1 * (Hi * Wi) * C0 + (ih * Wi + iw) * C0 + c0
 *     These are the same bytes iff align16(M1) == MID_ROWS * WO1. Wo1 = 112 is
 *     itself a multiple of 16, so the identity holds for every MID_ROWS.
 *
 * (3) FRACTAL_Z is already the layout L0B wants. A conv weight in FRACTAL_Z is
 *         [Cin1*KH*KW][Cout1][16][C0]  ->  kf*align16(Cout)*C0 + cout*C0 + cin0
 *     and that is byte-for-byte the NZ block this kernel used to build with an
 *     ND2NZ copy from a [Cout, K] blob. So the weights are copied GM -> L1
 *     verbatim -- no format conversion anywhere.
 *
 * (4) Two independent caps on an M sub-block, binding on opposite convs:
 *         L0A slot   align16(M_tile) * TILE_K  <= 32,768 bytes
 *         L0C        align16(M_tile) * COUT    <= 65,536 int32
 *     conv1 (Cout 64, K 288) is L0A-bound; conv2 (Cout 96, K 576) is L0C-bound.
 *         conv1  5 x 9 = 45 mmads  (floor M1*K1/32768 = 36.4)
 *         conv2  3 x 6 = 18 mmads  (floor M2*K2/32768 = 17.7)
 *
 * (5) UB. 253,952 B total, and the two vector phases never overlap in time
 *     (the feature map is quantised during conv1; the epilogue runs after
 *     conv2), so they share one address range. See the UB table below.
 */

#ifndef FUSED_CONV2D_GEOMETRY_H
#define FUSED_CONV2D_GEOMETRY_H

// MC62 / 5102 only. Every size below is a 5102 on-chip capacity (L1 512 KB,
// L0A/L0B 64 KB, L0C 256 KB, UB 248 KB) and the dtype set is the 5102 cube's
// int8 -> int32 one. Compiled for another part these constants would still
// build and would be quietly wrong, so refuse instead.
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
#error "fused_conv2d is MC62-only: this header requires __NPU_ARCH__ == 5102 (device arch dav-510r2). Build with --soc=mc62."
#endif

#include <cstdint>

// host 和 device 共用的形状常量。**凡是两边都要知道的数只能写在那里**，
// 这里不许再写一份 —— 见该文件顶部那段事故记录。
#include "../fused_conv2d_shape.h"

namespace FusedConv2d {

namespace geom_detail {
__aicore__ constexpr int Ceil16(int x)
{
    return (x + 15) / 16 * 16;
}

// M 方向的分块表。手写表在 HB 一变就全废（上一版就是按 HB=18 手写的 5 张表），
// 所以这里改成从 MID_ROWS / HB 直接推：
//   maxRows  一块最多几行 —— 由 L0A 一槽和 L0C 共同定，见下面两个常量
//   gran     行数粒度 —— conv1 是 1，conv2 必须是 2（Wo2=56，两行才凑够 16 对齐）
// 均分，余数摊给靠前的块。HB=6 得 conv1 {7,6} / conv2 {6}；HB=18 得
// conv1 {8,8,7,7,7} / conv2 {6,6,6}（正好是上一版手写的那张）。
constexpr int MAX_M_TILES = 16;
struct TileTable {
    int n;
    int rows[MAX_M_TILES];
    int row0[MAX_M_TILES];
};
__aicore__ constexpr TileTable MakeTiles(int total, int maxRows, int gran)
{
    const int units = total / gran;
    const int maxUnits = maxRows / gran;
    const int n = (units + maxUnits - 1) / maxUnits;
    const int base = units / n;
    const int extra = units % n;
    TileTable t{};
    t.n = n;
    int acc = 0;
    for (int i = 0; i < n; ++i) {
        t.rows[i] = (base + (i < extra ? 1 : 0)) * gran;
        t.row0[i] = acc;
        acc += t.rows[i];
    }
    return t;
}

} // namespace geom_detail

// ---------------------------------------------------------------------------
// dtypes of the pipeline.
// ---------------------------------------------------------------------------

// dtype 由构建按 binary.json 里的组合定义成**类型名**（conv2d_v2.cpp:104 就是
// 这个写法）。可选输入缺省时对应的宏根本不定义，所以要判 defined 而不是判值。
// 缺省回落到 fp16，这样单独编这个头（比如 UT 的搬运探针）不用额外传宏。
#ifndef DTYPE_X
#define DTYPE_X half
#endif
#ifndef DTYPE_FILTER1
#define DTYPE_FILTER1 DTYPE_X
#endif
#ifndef DTYPE_Y
#define DTYPE_Y DTYPE_X
#endif

using XT = DTYPE_X;          // GM 输入，NCHW
using FmT = XT;              // L1 里的 fmap，NC1HWC0（MTE2 的 Dn2Nz 直接排好）
using WtT = DTYPE_FILTER1;   // 权重，FRACTAL_Z，GM->L1 原样拷
using AccT = int32_t;        // L0C —— 5102 的 cube 只有整型累加器
using MidT = XT;             // 融合的中间结果，留在 L1，和输入同宽
using OutT = DTYPE_Y;        // GM 输出，NCHW

// 自带的两个小 traits。**不要**改用 AscendC 的 IsSameType 或 Std::conditional：
// 设备端（ccec）有它们，而 kernel UT 用的是普通 g++，那边看不到 —— device 编过
// 而 UT 编不过，白跑一轮。这两个没有任何依赖，两个编译器都成立。
namespace geom_detail {
template <typename A, typename B> struct SameT { static constexpr bool value = false; };
template <typename A> struct SameT<A, A> { static constexpr bool value = true; };
template <bool C, typename T, typename F> struct Choose { using type = T; };
template <typename T, typename F> struct Choose<false, T, F> { using type = F; };
} // namespace geom_detail

// 两条通路只在三处分岔：bias 的宽度、mmad 的定标、出口的量化模式。
constexpr bool IS_FP16 = geom_detail::SameT<XT, half>::value;
static_assert(IS_FP16 || geom_detail::SameT<XT, int8_t>::value,
    "只支持两条通路：全 fp16 定点，或全 int8 量化");
static_assert(geom_detail::SameT<WtT, XT>::value, "权重和输入必须同类型");

// bias：fp16 通路是 half（经 BT 时由 MTE1 转成 int32），int8 通路本来就是 int32。
using BiasT = typename geom_detail::Choose<IS_FP16, half, int32_t>::type;
using Bias1T = BiasT;  // 保留旧名，减少调用点改动
using Bias2T = BiasT;
// int8 通路的逐通道重量化表（VREQ8 / VDEQF16 的打包项）。fp16 通路不用。
using ScaleT = uint64_t;

// ---------------------------------------------------------------------------
// 定点通路的配置量。fixedShiftValue 决定 fp16 操作数转成定点后二进制小数点的
// 位置 —— 一个以 2 为底的 per-tensor 缩放，按每层数值范围标定，由算子属性传入。
// 范围 [0, 58]（A16W16；权重 int8 时是 [0,29]），见 ops-nn
// conv/common/op_kernel/arch35/conv_util.h:153。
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
//     uint64_t newScalar   = (floatOne & ~mask) | (newExponent << shift);
// 指数 127-F 的 float 就是 2^-F，F 就是传进来的 58 - fsv。
// 也就是说 fsv 越大定标越小 —— 和「shift 越大精度越高」的直觉正好相反。
//
// fixpipe 的 deqScalar 不另给 scale：定点场景 conv2d_v2 用常量
// FLOAT_ONE_FIXED_POINT(:1160)，缩放完全由 shift 完成。所以上一版的
// scale_x / scale1 / scale2 三个输入这一版全部删除。
// ---------------------------------------------------------------------------
// FIX_SHIFT_LEN_A16W16 在 fused_conv2d_shape.h 里（host 的 tiling 也要用它做
// 范围校验），下面用 using 引进来，这里不再定义第二份。

// ---------------------------------------------------------------------------
// 形状常量全部来自 fused_conv2d_shape.h（host 侧的 tiling 用的是同一份）。
// 这里只把它们引进当前命名空间，不重新定义。
using FusedConv2dShape::CI;
using FusedConv2dShape::HI;
using FusedConv2dShape::WI;
using FusedConv2dShape::COUT1;
using FusedConv2dShape::STRIDE1;
using FusedConv2dShape::HO1;
using FusedConv2dShape::WO1;
using FusedConv2dShape::COUT2;
using FusedConv2dShape::STRIDE2;
using FusedConv2dShape::HO2;
using FusedConv2dShape::WO2;
using FusedConv2dShape::KH;
using FusedConv2dShape::KW;
using FusedConv2dShape::PAD;
using FusedConv2dShape::FIX_SHIFT_LEN_A16W16;

// 共用头不能引用 half（它要被 host 编译器编），所以 C0 在那边是写死的
// 32/ELEM_BYTES。这条断言把它和本文件真正的 dtype 钉在一起：换 dtype 忘了改
// 共用头，这里就编不过。
// 随 dtype 变的那一套，从共用头的 Fmt<> 取 —— host 的 tiling 用同一套公式按运行时
// dtype 校验 filter 的 shape 和 L1 占用，两边不可能分家。
using FMT = FusedConv2dShape::Fmt<(int)sizeof(FmT)>;
constexpr int C0 = FMT::C0;
constexpr int C1 = FMT::C1;
constexpr int MID_C1 = FMT::MID_C1;
constexpr int K1 = FMT::K1;  // 288，两条通路相同
constexpr int K2 = FMT::K2;  // 576，两条通路相同
static_assert(C0 == 32 / (int)sizeof(FmT), "C0 和 FmT 的实际宽度对不上");

// ---------------------------------------------------------------------------
// The band schedule.
//
// HB conv2 output rows per chunk. conv2 is stride 2, so its 3x3 window over a
// band of HB rows spans MID_ROWS = 2*HB + 1 conv1 rows; conv1 is stride 1, so
// producing those needs one extra x row above and below: XROWS = MID_ROWS + 2.
//
// HB 现在是 6（NCHUNK = 24，每核 3 个 chunk），定义在 fused_conv2d_shape.h。
// 上一版是 18 / 每核 1 个，那时 chunk 边界的 PipeBarrier<PIPE_ALL> 能整个消失；
// 全 fp16 之后 L1 装不下那么大的 band（1 MB 那一档上板报 MTE 异常，见 FC2D_L1_KB
// 那段），所以退回 6，边界屏障回来了 —— 每核 3 个 chunk，付 2 次。
//
// The seam arithmetic is clean at stride 2. The window start is
// aRaw = 2*HB*chunk - 1, and aRaw + MID_ROWS = 2*HB*(chunk+1) <= HO1 with
// equality on the last chunk. So conv2's window never runs off the bottom:
// padBottom is identically 0, only chunk 0 clips at the top, and conv2's
// img2col mStartPt is identically 0. conv1 is the one that clips at the
// bottom, so it carries a runtime padB1 and a runtime row count xRows.
// ---------------------------------------------------------------------------
// L1 = 1 MB。**这一版按 1 MB 排，HB = 18。**
//
// 之前默认是 512 KB，理由是「1 MB 那一档上板报 MTE 异常」。那个归因是错的，
// 记在这里免得再走一遍：
//
//   当时 8 个核全部在同一条 GM->L1 上报 MTE 指令异常（error code 179），故障 PC
//   经 addr2line 落在 dav_m510/kernel_operator_data_copy_impl.h:154（fp16 的
//   copy_gm_to_cbuf_align_v2），按行号表分组出事的是前缀里第一条这样的搬运。
//   1 MB 几何下 w1/w2/b1/b2 的 L1 地址是 809,984 / 846,848 / 957,440 / 957,952，
//   全部越过 512 KB，而 fm 和 mid 都在 512 KB 以内 —— 停在第一条越界的搬运上。
//   相关性是真的，我据此断定「可用 L1 只有 512 KB」，并把 CPU 仿真的 512 KB 上限
//   （kernel_utils_mode_cpu.h:283）当成佐证。
//
//   后来确认硬件 L1 确实是 1 MB（platform_config 的 l1_size=1048576 是对的），
//   那个断定不成立。**当年那次 MTE 的真正原因至今没有定论。** 已知它不可能是
//   cmatrixSource 那个 bug（那条只影响 mmad，不影响 MTE）。剩下的可能：HB=18 那条
//   路上另有问题，或者运行时给这个 kernel 的 L1 配额不是整片。
//
//   这一版加了一道防线：host 的 tiling 会向平台查 L1 实际大小
//   （PlatformAscendC::GetCoreMemSize(CoreMemType::L1, ...)）并和
//   FusedConv2dShape::L1_USED_BYTES 比，装不下就在 tiling 阶段拒掉。所以如果平台
//   报的是 512 KB，这次会得到一条明确的错误信息，而不是又一次 MTE 异常。
//
// 两档的对比（HB 必须整除 HO2=144，NCHUNK 最好整除 8 核）：
//   1024/18: L1 958,464 (91.4%)  conv1 {8,8,7,7,7}  126 mmad/核  32,256 拍  <- 默认
//    512/6 : L1 442,368 (84.4%)  conv1 {7,6}        144 mmad/核  33,264 拍  <- UT 用
//
// UT 仍然编 512/6：CPU 仿真把 L1 截在 512 KB，1 MB 的几何在仿真里连 mid 那个
// LocalTensor 都建不出来（CreateTensor 直接 abort）。两档走的是同一条管道 ——
// 同一个 Dn2Nz、同一张 L1 地址表、同一条同步链、同一个 fixpipe 寻址 —— 只是 band
// 高度和分块表不同，而分块表是从 MID_ROWS 自动推的（MakeTiles）。所以搬运探针
// 在 512/6 上验出的结论对 1024/18 同样成立；**但 1 MB 那一档的 L1 地址表本身
// 只由下面的 static_assert 保证，其余只能上板验。**
#ifndef FC2D_L1_KB
#define FC2D_L1_KB 1024
#endif
// HB 和 NCHUNK 也在共用头里（tiling 要按同一个数发 chunkTotal / chunksPerCore）。
using FusedConv2dShape::HB;
using FusedConv2dShape::NCHUNK;
constexpr int MID_ROWS = STRIDE2 * (HB - 1) + KH;    // 13
constexpr int XROWS = STRIDE1 * (MID_ROWS - 1) + KH; // 15

// 整块 mid 的 M —— 用于 L1 尺寸和 fixpipe 的 dstStride。Wo1 = 112 = 7*16，所以
// 它天然 16 对齐，MID_ROWS 是奇数也无所谓。
constexpr int M1 = MID_ROWS * WO1; // 1456

// ---------------------------------------------------------------------------
// conv1 的 M 子块 —— {5, 8, 8, 8, 8}。
//
// 上限本来是 9 行（L0A: align16(M)*32 <= 32,768 给到 M <= 1024 = 9 行）。压到 8
// 行是被上面「转置必须在 fp16 上做」那条反推出来的:每段灌的 x 行数 = 相邻两个
// CONV1_FM_ROWS 之差,取 9 行子块会让某一段变成 9 行,UB 的 A 相位就要 161 KB,
// 加上转置的 tmp 装不下。8 行让 A 相位落到 143,360 B。
//
// 首块只有 5 行:conv1 一旦开工,剩下的 fm 就能在后台边算边灌,串行前缀从整窗
// 136 KB 缩到 7 行 25 KB。子块数固定 5,所以 mmad 数(45)与怎么分无关。
// ---------------------------------------------------------------------------
// L0A 一槽 32,768 B，fp16 下 align16(M)*TILE_K1*2 <= 32,768。TILE_K1 = 16（一个
// C0 fractal）时 M <= 1024 = 9 行。MID_ROWS = 13 分成 {7, 6}：两块都在限内，
// load3d 条数 = 2 * 18 = 36，等于 M1*K1*2/32768 = 25.6 向上取整后的实际下界档位
// （分成 {9,4} 或用 TILE_K1=32 配 4 行块都是 36 条，换不出更少）。取 {7,6} 是因为
// 块数少 -> fixpipe 和收尾少一轮。
//
// 上一版那套 CONV1_FM_ROWS / FM_SEG_ROWS_MAX 分段灌 x 的机制没了：Dn2Nz 一条指令
// 把整个 band 排进 L1，不需要边算边灌。
// 一块最多几行，两个上限取小：
//   L0A 一槽   align16(rows*WO1) * TILE_K1 * 2 <= 32,768  -> rows <= 9
//   共享 L0C   align16(rows*WO1) * COUT1  * 4 <= 262,144  -> rows <= 9
constexpr int MID_TILE_ROWS_MAX = 9;
constexpr geom_detail::TileTable CONV1_TILES = geom_detail::MakeTiles(MID_ROWS, MID_TILE_ROWS_MAX, 1);
constexpr int CONV1_M_TILES = CONV1_TILES.n;              // HB=6 -> 2
constexpr int M1T_MAX = MID_TILE_ROWS_MAX * WO1;          // 1008，L0A/L0C 按上限分配
constexpr const int* CONV1_TILE_ROWS = CONV1_TILES.rows;  // HB=6 -> {7, 6}
constexpr const int* CONV1_TILE_ROW0 = CONV1_TILES.row0;  //         {0, 7}

// ---------------------------------------------------------------------------
// conv2 的 M 子块 —— 3 块 x 6 行。不是可选项:整条 band 的 L0C 要
// align16(1008)*96 = 96,768 个 int32 = 387 KB，L0C 只有 256 KB。
// M_tile <= 65,536/96 = 682 个 M，Wo2 = 56 且 mStartPt 要 16 对齐 -> 行数必须
// 是偶数 -> 最多 12 行。取 6 行是为了配 TILE_K2 = 96：align16(336)*96 = 32,256，
// 把 L0A 槽填到 98%，mmad 数落到 3*6 = 18，正好是 M2*K2/32768 = 17.7 的下界。
// ---------------------------------------------------------------------------
// HB = 6 之后整条 band 的 M2 只有 336，L0A 一槽装得下（336*48*2 = 32,256），
// L0C 也装得下（336*96*4 = 129,024 <= 262,144），所以 conv2 退化成一块。
constexpr int M2 = HB * WO2; // 336
// L0A 一槽 align16(rows*WO2) * TILE_K2 * 2 <= 32,768 -> rows <= 6；行数必须成对
// （Wo2 = 56，两行 = 112 = 7*16 才让 mStartPt 16 对齐）。
constexpr int CONV2_TILE_ROWS_MAX = 6;
constexpr geom_detail::TileTable CONV2_TILES = geom_detail::MakeTiles(HB, CONV2_TILE_ROWS_MAX, 2);
constexpr int CONV2_M_TILES = CONV2_TILES.n;              // HB=6 -> 1，rows {6}
constexpr const int* CONV2_TILE_ROWS = CONV2_TILES.rows;
constexpr const int* CONV2_TILE_ROW0 = CONV2_TILES.row0;
constexpr int M2T_MAX = CONV2_TILE_ROWS_MAX * WO2; // 336



// ---------------------------------------------------------------------------
// 每条 mmad 后的 PipeBarrier<PIPE_M>。真机实测去掉后更快，保留开关是因为它是个
// 同步改动，CPU 仿真验不出来。
// ---------------------------------------------------------------------------
#ifndef FC2D_MBARRIER
#define FC2D_MBARRIER 0
#endif

// ---------------------------------------------------------------------------
// K tiling。C1 = 1，所以 CIN_BLOCKS 只能是 1。K1 = 288 = 9 个 C0 fractal，
// TILE_K1 的合法取值只有 32 / 96 / 288；取 32 是因为 img2col 的 load3d 条数
// = M 子块数 x (K/32)，只由 M 子块数决定，而 TILE_K1 越小一块能装的 M 越大。
// TILE_K2 = 96 的理由见 CONV2_TILE_ROWS 那段。
// ---------------------------------------------------------------------------
constexpr int CIN_BLOCKS = 1;
constexpr int STRIPS_PER_BLOCK = C1 / CIN_BLOCKS; // 2
constexpr int KBLK = K1 / CIN_BLOCKS;             // 288
constexpr int TILE_K1 = C0;                       // 16，一个 C0 fractal 一条 load3d
constexpr int TILE_K2 = 3 * C0;                   // 48
constexpr int TILES_PER_BLOCK = KBLK / TILE_K1;   // 18
constexpr int TILES1 = K1 / TILE_K1;              // 18
constexpr int TILES2 = K2 / TILE_K2;              // 12

// fp16 的 w2 整套是 96*576*2 = 110,592 B，装不进 64 KB 的 L0B（上一版 int8 时
// 55,296 B 是装得下的）。所以 conv2 的 L0B 按 K 切两半，每半 96*288*2 = 55,296 B，
// 中间重灌一次。w1 是 64*288*2 = 36,864 B，仍然一次装完。
// conv2 的整套权重装不装得进 L0B，取决于 dtype：
//   fp16  96*576*2 = 110,592 B > 64 KB  -> 按 K 折两半，每个 M 子块重灌两次
//   int8  96*576*1 =  55,296 B <= 64 KB -> 一次装下，不用折
// 折半的代价是每 chunk 多出 (M 子块数 - 1) * 55,296 B 的 MTE1。
// L0B_BYTES 在下面才定义（这里还在分块表那一段），所以先用硬件常量，
// 等它定义了再 static_assert 钉住两者一致。
constexpr int L0B_BANK_BYTES = 64 * 1024;
constexpr int L0B2_FULL_BYTES = geom_detail::Ceil16(COUT2) * K2 * (int)sizeof(WtT);
constexpr int L0B2_CHUNKS = (L0B2_FULL_BYTES > L0B_BANK_BYTES) ? 2 : 1;
constexpr int L0B2_CHUNK_K = K2 / L0B2_CHUNKS;          // 288
constexpr int TILES2_PER_CHUNK = L0B2_CHUNK_K / TILE_K2; // 6

constexpr int PLANE_IN = HI * WI; // 32,256 —— NCHW 里一个通道平面
constexpr int A_LAST = HO1 - MID_ROWS; // 251

// ---------------------------------------------------------------------------
// 5102 on-chip capacities. L1 is the CPU simulation's 512 KB, not the part's
// 1 MB (kernel_utils_mode_cpu.h:283 caps 3510||5102 at 1024*512); sizing to
// 512 KB keeps the UT and the board on the same geometry.
// ---------------------------------------------------------------------------
constexpr int L1_BYTES = FC2D_L1_KB * 1024;
constexpr int L0A_BYTES = 64 * 1024;
constexpr int L0B_BYTES = 64 * 1024;
static_assert(L0B_BYTES == L0B_BANK_BYTES, "L0B2_CHUNKS 是用 L0B_BANK_BYTES 推的，两者必须相等");
constexpr int L0C_BYTES = 256 * 1024;
constexpr int BT_BYTES = 4 * 1024;
constexpr int UB_BYTES = 253952;

constexpr int L0A_SLOT_BYTES = L0A_BYTES / 2; // 32,768, double buffered

constexpr int L0A1_BYTES = geom_detail::Ceil16(M1T_MAX) * TILE_K1 * (int)sizeof(FmT); // 784*16*2 = 25,088
constexpr int L0A2_BYTES = geom_detail::Ceil16(M2T_MAX) * TILE_K2 * (int)sizeof(FmT); // 336*48*2 = 32,256

// 整套权重常驻 L0B：一个 band 里 conv1 阶段装 w1、conv2 阶段装 w2，各一次。
// 两套加起来 73,728 B 装不下 64 KB，所以是换，不是并存。
constexpr int L0B1_BYTES = geom_detail::Ceil16(COUT1) * K1 * (int)sizeof(WtT); // 64*288*2 = 36,864
constexpr int L0B2_BYTES = geom_detail::Ceil16(COUT2) * L0B2_CHUNK_K * (int)sizeof(WtT); // 96*288*2 = 55,296
constexpr int L0B_FULL_BYTES = L0B1_BYTES > L0B2_BYTES ? L0B1_BYTES : L0B2_BYTES;

constexpr int L0A_SLOT_ELEMS = L0A_SLOT_BYTES / (int)sizeof(FmT); // 16,384
constexpr int L0B_FULL_ELEMS = L0B_FULL_BYTES / (int)sizeof(WtT); // 27,648

// 一块共享 L0C：conv1 的 M 子块用它的前缀，conv2 用它的前缀，两者在时间上互不
// 重叠，由 fixFree / fixReady 守。
constexpr int L0C1_ELEMS = geom_detail::Ceil16(M1T_MAX) * COUT1; // 784*64 = 50,176
constexpr int L0C2_ELEMS = geom_detail::Ceil16(M2T_MAX) * COUT2; // 336*96 = 32,256
constexpr int L0C_SHARED_ELEMS = L0C1_ELEMS > L0C2_ELEMS ? L0C1_ELEMS : L0C2_ELEMS;
constexpr int L0C_USED_BYTES = L0C_SHARED_ELEMS * (int)sizeof(AccT); // 200,704

// BT（C2）偏置表，两个槽:槽 0 是 bias1、槽 1 是 bias2。两个卷积各在自己第一条
// mmad 之前从对应的槽把 bias 灌进 L0C。
constexpr int BT_SLOT_ELEMS = 512;

// ---------------------------------------------------------------------------
// L1 residents. 只有 bias1 进 L1（再由 MTE1 送进 BT 表）；bias2 是 fp16，直接
// 进 UB，不经过 L1。
//   fm   136.5 KB      mid  259.0 KB
//   w1    18.0 KB      w2    54.0 KB
//   s1     0.5 KB      s2     0.75 KB      b1  0.25 KB
//   total 469.0 KB of 512 KB
// ---------------------------------------------------------------------------
constexpr int FM_L1_ELEMS = XROWS * WI * CI; // 107,520 B
constexpr int MID_L1_ELEMS = M1 * COUT1;     // 186,368 B
constexpr int W1_L1_ELEMS = COUT1 * K1;      //  36,864 B
constexpr int W2_L1_ELEMS = COUT2 * K2;      // 110,592 B
constexpr int B1_L1_ELEMS = COUT1;           //     128 B (fp16)
constexpr int B2_L1_ELEMS = COUT2;           //     192 B (fp16)
// 两个 bias 段各补齐到 512，保住后面段的 512 对齐（上一版就是漏了这一步被
// static_assert 抓出来的）。
constexpr int B_L1_PAD = 512;

constexpr int FM_L1_ADDR = 0;
constexpr int MID_L1_ADDR = FM_L1_ADDR + FM_L1_ELEMS * (int)sizeof(FmT);
constexpr int W1_L1_ADDR = MID_L1_ADDR + MID_L1_ELEMS * (int)sizeof(MidT);
constexpr int W2_L1_ADDR = W1_L1_ADDR + W1_L1_ELEMS * (int)sizeof(WtT);
constexpr int B1_L1_ADDR = W2_L1_ADDR + W2_L1_ELEMS * (int)sizeof(WtT);
constexpr int B2_L1_ADDR = B1_L1_ADDR + B_L1_PAD;
constexpr int L1_END_ADDR = B2_L1_ADDR + B_L1_PAD; // 442,368

constexpr int L0A_S0_ADDR = 0;
constexpr int L0A_S1_ADDR = L0A_S0_ADDR + L0A_SLOT_BYTES;
constexpr int L0B_ADDR = 0;
constexpr int L0C_ADDR = 0;
constexpr int BT_S0_ADDR = 0;
constexpr int BT_S1_ADDR = BT_S0_ADDR + 2048; // 字节偏移，保持和上一版一致的槽间距

// ---------------------------------------------------------------------------
// UB：不用。
//
// 上一版的输入量化链（GM->UB 转置->Muls->Cast->L1）整条删掉了。fp16 直接进
// cube，NCHW->NC1HWC0 的重排由 MTE2 的 Dn2Nz 在 GM->L1 的路上做掉
// (dav_m510/kernel_operator_data_copy_impl.h:338 copy_gm_to_cbuf_multi_dn2nz)：
//   dValue  = CI            d 轴 = 通道，srcDValue = HI*WI 是通道平面跨度
//   nValue  = xRows*WI      通道内连续的位置数
//   dstNzC0Stride = xRows*WI  C1 strip 之间的目的跨度（元素）
// 出来正好是 [C1][xRows*WI][C0] = NC1HWC0，和 img2col 要的一致。
// 参数语义照的是 conv3d_backprop_input_v2 的 CalcLoadToA1Dn2NzParams。
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 写死事件 ID（FC2D_FIXED_EVID = 1）。默认 0：真机上写死之后 CUBE 读 L0A 报多
// bit ECC，因为 AscendC 框架自己也会 AllocEventID，写死的号可能和它撞。
// ---------------------------------------------------------------------------
#ifndef FC2D_FIXED_EVID
#define FC2D_FIXED_EVID 0
#endif

constexpr int EVID_L1FREE0 = 0, EVID_L1FREE1 = 1;
constexpr int EVID_L1READY0 = 0, EVID_L1READY0B = 1, EVID_L1READY1 = 2;
constexpr int EVID_L0FREE0 = 0, EVID_L0BFREE = 1, EVID_L0FREE1_A = 2, EVID_L0FREE1_B = 3;
constexpr int EVID_L0READY0 = 0, EVID_L0BREADY = 1, EVID_L0READY1_A = 2, EVID_L0READY1_B = 3;
constexpr int EVID_FIXFREE = 0, EVID_FIXREADY = 0;
constexpr int EVID_MIDFREE = 0, EVID_MIDREADY = 0;
constexpr int EVID_MAX_PER_KIND = 4;

constexpr int L1_USED_BYTES = FM_L1_ELEMS * (int)sizeof(FmT) + MID_L1_ELEMS * (int)sizeof(MidT) +
                              W1_L1_ELEMS * (int)sizeof(WtT) + W2_L1_ELEMS * (int)sizeof(WtT) +
                              2 * B_L1_PAD;
// host 的 tiling 拿共用头那份去和平台报的 L1 大小对；两份必须永远相等，否则
// tiling 放行的几何和 kernel 实际排的地址就是两回事。
// 和共用头**同一 dtype** 的那一份比。FusedConv2dShape::L1_USED_BYTES 是 fp16 的
// 别名，int8 构建下当然不等 —— 要比的是 L1UsedBytes(sizeof(FmT))。
static_assert(L1_USED_BYTES == FusedConv2dShape::L1UsedBytes((int)sizeof(FmT)),
    "geometry vs shared-header L1 footprint disagree: "
    "the host-side check would no longer guard the kernel address table");

// ---------------------------------------------------------------------------
// mac 拆半探针。0 = 正常；1 = conv1 跑两遍；2 = conv2 跑两遍。
// ---------------------------------------------------------------------------
#ifndef FC2D_PROBE
#define FC2D_PROBE 0
#endif
constexpr int REP1 = (FC2D_PROBE == 1) ? 2 : 1;
constexpr int REP2 = (FC2D_PROBE == 2) ? 2 : 1;

constexpr int MMAD_M0 = 16;
constexpr int MMAD_K0 = C0; // fp16 -> 16。[DtypeMKN] 里 Default=16,16,16，int8 才是 16,32,16
constexpr int MMAD_N0 = 16;

// conv1 的 fixpipe 写 mid 时的 dstStride，单位是元素。必须等于 conv2 img2col
// 眼里的 strip 间距 Hi*Wi*C0，否则 strip 0 对、后面的 strip 全部错位。
constexpr int MID_FIX_DST_STRIDE = geom_detail::Ceil16(M1) * C0; // 132,608

// GM 侧的元素数，UT 用来对账。x 和 y 都是 NCHW。
constexpr int X_GM_ELEMS = CI * HI * WI;             // 1,032,192 half
constexpr int W1_GM_ELEMS = COUT1 * K1;             //    18,432 int8 (FRACTAL_Z)
constexpr int W2_GM_ELEMS = COUT2 * K2;             //    55,296 int8 (FRACTAL_Z)
constexpr int S1_GM_ELEMS = COUT1;                  //        64 uint64
constexpr int S2_GM_ELEMS = COUT2;                  //        96 uint64
constexpr int B1_GM_ELEMS = COUT1;                  //        64 int32
constexpr int B2_GM_ELEMS = COUT2;                  //        96 half
constexpr int QSCALE_GM_ELEMS = 1;                  //         1 float
constexpr int Y_GM_ELEMS = COUT2 * HO2 * WO2;       //   774,144 half

// ---------------------------------------------------------------------------
// 兜底检查。
// ---------------------------------------------------------------------------
static_assert(C0 == 32 / (int)sizeof(FmT), "C0 must be 32 bytes' worth of feature-map elements");
static_assert(CI % C0 == 0, "Cin must be a whole number of C0s");
// 这里原本写死 C1 == 2（"fp16 下 Cin=32 是两条 strip"）。真正的约束不是 C1 的
// 具体值，而是 **Dn2Nz 写 strip 的间距和 img2col 读 strip 的间距必须一致**：
//   Dn2Nz    dstNzC0Stride = positions = xRows*WI   -> strip 间距 xRows*WI*C0
//   img2col  l1H = xRows, l1W = WI                  -> strip 间距 xRows*WI*C0
// 这是构造上成立的，与 C1 无关。搬运探针也实测过 C1=2（conv1）和 C1=4（conv2）
// 都对得上（test_fused_conv2d_movement.cpp）。int8 通路的 C1 = 1，更简单。
static_assert(C1 >= 1 && CI == C1 * C0, "C1 和 Cin/C0 对不上");
static_assert(COUT1 % C0 == 0, "the fused intermediate's Cin must be a whole number of C0s");

// ---- shape self-consistency ----
static_assert(HO1 == (HI + 2 * PAD - KH) / STRIDE1 + 1, "Ho1 disagrees with Hi/stride1/pad");
static_assert(WO1 == (WI + 2 * PAD - KW) / STRIDE1 + 1, "Wo1 disagrees with Wi/stride1/pad");
static_assert(HO2 == (HO1 + 2 * PAD - KH) / STRIDE2 + 1, "Ho2 disagrees with Ho1/stride2/pad");
static_assert(WO2 == (WO1 + 2 * PAD - KW) / STRIDE2 + 1, "Wo2 disagrees with Wo1/stride2/pad");

// ---- K tiling ----
static_assert(C1 % CIN_BLOCKS == 0 && K1 % CIN_BLOCKS == 0, "CIN_BLOCKS must divide C1 and K1");
static_assert(KBLK == STRIPS_PER_BLOCK * KH * KW * C0, "a cin block's K range must be its strips' K range");
static_assert(TILE_K1 % MMAD_K0 == 0 && TILE_K2 % MMAD_K0 == 0, "TILE_K 必须是 cube K0 的整数倍");
static_assert(KBLK % TILE_K1 == 0 && K2 % TILE_K2 == 0, "TILE_K must tile K exactly");

// ---- M tiling ----
// Wo1 = 112 = 7*16, so rows * WO1 is 16-aligned for ANY row count.
static_assert(WO1 % MMAD_M0 == 0, "Wo1 must be 16-aligned or conv1's M sub-blocks need even row counts");
static_assert(M1 % MMAD_M0 == 0 && M1T_MAX % MMAD_M0 == 0, "conv1's M must be 16-aligned");
// 分块表是算出来的，所以断言写成对任意块数都成立的形式 —— 换 HB 不用改这里。
static_assert(CONV1_M_TILES >= 1 && CONV1_M_TILES <= geom_detail::MAX_M_TILES, "conv1 块数越界");
static_assert(CONV1_TILES.row0[CONV1_M_TILES - 1] + CONV1_TILES.rows[CONV1_M_TILES - 1] == MID_ROWS,
              "conv1 的子块必须正好铺满 MID_ROWS");
static_assert(CONV1_TILES.rows[0] <= MID_TILE_ROWS_MAX, "conv1 首块超了 L0A/L0C 的行数上限");

static_assert(M2 % MMAD_M0 == 0, "M2 必须 16 对齐");
static_assert(CONV2_M_TILES >= 1 && CONV2_M_TILES <= geom_detail::MAX_M_TILES, "conv2 块数越界");
static_assert(CONV2_TILES.row0[CONV2_M_TILES - 1] + CONV2_TILES.rows[CONV2_M_TILES - 1] == HB,
              "conv2 的子块必须正好铺满 HB");
static_assert(CONV2_TILES.rows[0] <= CONV2_TILE_ROWS_MAX, "conv2 首块超了 L0A 的行数上限");
static_assert(CONV2_TILES.rows[0] % 2 == 0, "conv2 的行数必须成对，否则 mStartPt 不是 16 的倍数");

static_assert(HB % 2 == 0, "HB must be even so that HB*Wo2 is 16-aligned");
static_assert(HO2 % HB == 0, "HB must divide Ho2 so no chunk is ragged");
static_assert(COUT1 % MMAD_N0 == 0 && COUT2 % MMAD_N0 == 0, "Cout must be 16-aligned");
static_assert(COUT1 % 16 == 0, "the L0C->L1 NZ fixpipe requires nSize % 16 == 0");

// ---- the fusion point ----
static_assert(MID_FIX_DST_STRIDE == MID_ROWS * WO1 * C0,
              "L0C->L1 dstStride (align16(M1)*C0 elements) must equal conv2's Hi*Wi*C0, or channel "
              "strip 0 is correct and every later strip is displaced");
static_assert(MID_L1_ELEMS == MID_C1 * MID_ROWS * WO1 * C0, "the mid L1 buffer must be exactly MID_C1 NC1HWC0 strips");

// ---- on-chip capacities ----
static_assert(L0A1_BYTES <= L0A_SLOT_BYTES && L0A2_BYTES <= L0A_SLOT_BYTES, "an L0A tile does not fit a DBuff slot");
static_assert(L0A_SLOT_BYTES * 2 <= L0A_BYTES, "L0A DBuff exceeds the bank");
static_assert(L0B_FULL_BYTES <= L0B_BYTES, "整套权重放不进 L0B");
static_assert(L0C_USED_BYTES <= L0C_BYTES, "共享的 L0C 缓冲装不下最大的那个 M 子块");
static_assert(L0C1_ELEMS <= L0C_SHARED_ELEMS && L0C2_ELEMS <= L0C_SHARED_ELEMS,
              "两个卷积的子块都必须能放进共享 L0C 的前缀");
static_assert(L1_USED_BYTES <= L1_BYTES, "L1 residents exceed the bank");
static_assert(COUT1 <= BT_SLOT_ELEMS, "bias1 放不进一个 BT 槽");
static_assert(BT_S1_ADDR + BT_SLOT_ELEMS * (int)sizeof(Bias1T) <= BT_BYTES, "BT 两个槽越界");
static_assert(COUT2 <= BT_SLOT_ELEMS, "bias2 放不进一个 BT 槽");

// ---- 手工管地址之后的兜底：不重叠、不越界、对齐 ----
static_assert(L1_END_ADDR == L1_USED_BYTES, "L1 地址表首尾相接，不能有洞也不能重叠");
static_assert(FM_L1_ADDR < MID_L1_ADDR && MID_L1_ADDR < W1_L1_ADDR && W1_L1_ADDR < W2_L1_ADDR &&
                  W2_L1_ADDR < B1_L1_ADDR && B1_L1_ADDR < B2_L1_ADDR,
              "L1 地址必须严格递增");
static_assert(B1_L1_ADDR % 32 == 0 && B2_L1_ADDR % 32 == 0, "bias 地址必须 32 对齐");
static_assert(FM_L1_ADDR % 512 == 0 && MID_L1_ADDR % 512 == 0 && W1_L1_ADDR % 512 == 0 &&
                  W2_L1_ADDR % 512 == 0 && B1_L1_ADDR % 512 == 0 && B2_L1_ADDR % 512 == 0,
              "L1 的每一段都必须 512 对齐 —— fixpipe 的 L1->FB 取数要求");
static_assert(B1_L1_ELEMS * (int)sizeof(BiasT) <= B_L1_PAD && B2_L1_ELEMS * (int)sizeof(BiasT) <= B_L1_PAD,
              "bias 段的补齐量不够装下 bias 本身");
static_assert(L1_END_ADDR == L1_USED_BYTES, "L1 地址表首尾相接，不能有洞也不能重叠");
static_assert(L1_USED_BYTES <= L1_BYTES,
              "L1 装不下。切 1MB 真机版本改 FC2D_L1_KB=1024 和 FC2D_HB=18；"
              "留在 512KB 就把 FC2D_HB 调小（必须整除 HO2=144）");
static_assert(L0A_S1_ADDR + L0A_SLOT_BYTES <= L0A_BYTES, "L0A 两个槽越界");
static_assert(L0B_ADDR + L0B_FULL_BYTES <= L0B_BYTES, "L0B 越界");
static_assert(L0C_ADDR + L0C_USED_BYTES <= L0C_BYTES, "L0C 越界");

static_assert(EVID_L1FREE0 != EVID_L1FREE1, "MTE1_MTE2 事件重号");
static_assert(EVID_L1READY0 != EVID_L1READY0B && EVID_L1READY0 != EVID_L1READY1 && EVID_L1READY0B != EVID_L1READY1,
              "MTE2_MTE1 事件重号");
static_assert(EVID_L0BFREE != EVID_L0FREE1_A && EVID_L0BFREE != EVID_L0FREE1_B && EVID_L0FREE1_A != EVID_L0FREE1_B,
              "M_MTE1 事件重号");
static_assert(EVID_L0BREADY != EVID_L0READY1_A && EVID_L0BREADY != EVID_L0READY1_B &&
                  EVID_L0READY1_A != EVID_L0READY1_B,
              "MTE1_M 事件重号");
static_assert(EVID_L1FREE1 < EVID_MAX_PER_KIND && EVID_L1READY1 < EVID_MAX_PER_KIND &&
                  EVID_L0FREE1_B < EVID_MAX_PER_KIND && EVID_L0READY1_B < EVID_MAX_PER_KIND,
              "事件 ID 超出单类可用数");

// ---- the band schedule ----
static_assert(XROWS <= HI, "a chunk stages more input rows than the image has");
static_assert(MID_ROWS <= HO1, "a chunk stages more conv1 rows than conv1 produces");
static_assert(A_LAST >= 0 && A_LAST + MID_ROWS == HO1, "A_LAST must be the last legal window start");
// 最后一个 band 的窗口起点正好等于 A_LAST —— 所以 conv2 侧永远不需要下边界钳位，
// padB2 恒 0、mStartPt 恒 0。
static_assert(STRIDE2 * (HO2 - HB) - PAD == A_LAST, "conv2 的最后一个 band 必须正好贴着 conv1 输出的底边");
static_assert(NCHUNK * HB == HO2, "chunks must cover the output exactly");

} // namespace FusedConv2d

#endif // FUSED_CONV2D_GEOMETRY_H
