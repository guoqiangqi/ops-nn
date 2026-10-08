/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dec_enc_fused_kernel_shape.h
 * \brief DecEncFusedKernel 的几何 —— host 和 device 共用的唯一出处
 *
 * ---------------------------------------------------------------------------
 * 这个算子算什么
 * ---------------------------------------------------------------------------
 * 一路输入 x[1, 4, 2160, 3840] 复用八次，和另外八个参数张量分八路做互不相关的
 * 逐元素计算，八路结果拼成 y[1, 32, 2160, 3840]。拼接**不是** concat 算子 ——
 * 第 k 路直接写到 y 的通道段 [4k, 4k+4)，所以片上根本不存在"拼接"这一步。
 *
 * 八路的语义（o 是该路内的输出通道 0..3，i 是输入通道，t 是空间块号 0..15）：
 *
 *   路 0  y[o] = x[o] * channelScale[o]          channel_scale    [1,4,1,1]
 *   路 1  y[o] = x[o] ^ globalExponent           global_exponent  [1,1,1,1]
 *   路 2  y[o] = x[o] + globalBias               global_bias      [1,1,1,1]
 *   路 3  y[o] = sum_i channelMix[o,i] * x[i]    channel_mix      [1,4,4,1,1]
 *   路 4  y[o] = x[o] * tileScale[t,o]           tile_scale       [16,4,1,1]
 *   路 5  y[o] = x[o] ^ tileExponent[t]          tile_exponent    [16,1,1,1]
 *   路 6  y[o] = x[o] + tileBias[t]              tile_bias        [16,1,1,1]
 *   路 7  y[o] = sum_i tileMix[t,o,i] * x[i]     tile_mix         [16,4,4,1,1]
 *
 * **路号在代码里从 0 起，而需求描述里的"第几路"从 1 起** —— 代码的路 k 就是描述里的
 * 第 k+1 路。0 基是因为输出通道段直接由路号算出（第 k 路写 y 的通道 [4k, 4k+4)），
 * 1 基会让这个式子到处 -1。
 *
 * ---------------------------------------------------------------------------
 * t 是什么：前处理/后处理为什么不搬数据
 * ---------------------------------------------------------------------------
 * 路 4..7 的描述里带一组 reshape -> transpose -> reshape 的前处理
 * （[1,4,2160,3840] -> [1,4,4,540,4,960] -> perm(0,2,4,1,3,5) -> [1,4,4,4,540,960]
 * -> [16,4,540,960]），算完再用逆变换转回去。
 *
 * **但后处理严格是前处理的逆，而中间那一步是逐像素的**（逐元素，或在通道间做
 * 4x4 混合，都不跨像素）。所以这组搬运在数学上完全抵消 —— 它唯一的作用是决定
 * 每个像素该取 16 组参数里的哪一组。于是 kernel 按原始布局读 x、按原始布局写 y，
 * 一次 transpose 都不做，只需要按像素算出组号：
 *
 *     t = (h / 540) * 4 + (w / 960)
 *
 * perm 的 (0,2,4,1,3,5) 决定了是 "h 块在高位、w 块在低位，末尾那个 4 仍是原通道"。
 * 换成别的 perm（比如 (0,1,2,4,3,5)）这个式子就错了，而且错得没有任何报错 ——
 * 只是 16 组参数被张冠李戴。**改 perm 必须同时改这里和 golden。**
 *
 * 由此得到贯穿整个 kernel 的分块纪律：**一个分块必须完整落在 16 个空间块中的
 * 某一个里面。** 跨块的分块需要两组参数，而参数是按分块提前读成标量的。
 * 这就是 ROWS_PER_TILE 必须整除 BLK_H、分块宽度取 BLK_W 的理由。
 *
 * ---------------------------------------------------------------------------
 * 纪律：凡是 host 和 device 都要知道的数，只能从这个文件算出来
 * ---------------------------------------------------------------------------
 * 这条纪律是从同仓 fused_conv2d 的一次真实事故继承来的：改 kernel 几何时漏改了
 * tiling 里那份同名常量，于是 tiling 按一套分带、kernel 按另一套分带，输出只写了
 * 一部分，上板才发现，而 tiling UT 把错误的期望一起断言进去了。
 *
 * 约束：这个头会被 host 编译器编（op_host/op_tiling），所以里面不能出现
 * __aicore__、half 或任何 AscendC 的东西 —— 只有纯 C++。也不能用 <algorithm> /
 * <cmath>：device 那条编译链没有。
 */

#ifndef DEC_ENC_FUSED_KERNEL_SHAPE_H
#define DEC_ENC_FUSED_KERNEL_SHAPE_H

#include <cstdint>

// ---------------------------------------------------------------------------
// host 和 device 共用一份函数体，但两边对函数的要求不一样。
//
// device 侧（ccec）要求被 kernel 调用的函数带 [aicore] 属性 —— 不带属性的函数被
// 当成 host 函数，根本不生成 device 代码，链接期报 "undefined symbol"，而那条错误
// 完全不提"少了个属性"。host 侧（普通 g++ 编 op_tiling）当然没有这个属性，写上去
// 编不过。__NPU_ARCH__ 只有 kernel 那条编译链会定义，所以用它分。
// ---------------------------------------------------------------------------
#if defined(__NPU_ARCH__)
#define DEFK_FN __aicore__ inline
#else
#define DEFK_FN inline
#endif

namespace DecEncFusedKernelShape {

// 几何修订号。**改判据或 UB 布局都要 +1，并在下面记一行。**
// 理由同 fused_conv2d：运行时没有任何办法知道加载进来的 tiling 是哪一版，而拒绝
// 文本三个月不变，于是"代码推了也重编了，但编的是另一棵树"靠看日志分辨不出来。
// 这个号打在 tiling 的成功和拒绝两条日志里。
//
//   1  初版：形状写死 [1,4,2160,3840] fp32，分块 = ROWS_PER_TILE 行 x 960 列
//   2  参数区八段的起始偏移改为 32 字节对齐。初版紧凑排布让其中七段不对齐，而 5102
//      的 DataCopyPad 要求目的 UB 地址 32 字节对齐 —— 上板第一次执行就 507015
//      （ACL_ERROR_RT_AICORE_EXCEPTION）。参数区 1,504 -> 1,568 字节，UB 占用
//      231,904 -> 231,968
#define DEFK_GEOM_REV "geom2"

// ---------------------------------------------------------------------------
// 唯一支持的形状。这一版一个二进制只服务这一个形状，别的形状全部在 tiling 拦掉
// —— 判据是 op_host/op_tiling/dec_enc_fused_kernel_tiling.cpp 里 TilingForDecEncFusedKernel
// 内联的 ShapeMatches() 加 EXPECTED_INPUT / EXPECTED_OUTPUT 两张表，没有单独的函数。
//
// **只有下面这些形状和预算常量是 constexpr。** 派生的分块几何（rowsPerTile、
// tilesPerBlock、tileTotal、chTileElems、ubBytes）**不是** —— DEFK_FN 展开成 inline 而
// 不是 constexpr，所以 PickRowsPerTile() / DeriveWithRows() / LocateTile() 都进不了常量
// 表达式，Geometry 的字段是普通的运行期 int32_t。host 在 tiling 里调它们算出几何，
// 再逐字段下发给 kernel。
// ---------------------------------------------------------------------------
constexpr int32_t BATCH = 1;
constexpr int32_t CIN = 4;
constexpr int32_t HIN = 2160;
constexpr int32_t WIN = 3840;
constexpr int32_t PATHS = 8;
constexpr int32_t COUT = CIN * PATHS; // 32

// 前处理把图切成 HBLK x WBLK 个空间块，块号 t = hBlk * WBLK + wBlk。
constexpr int32_t HBLK = 4;
constexpr int32_t WBLK = 4;
constexpr int32_t TILES = HBLK * WBLK;  // 16
constexpr int32_t BLK_H = HIN / HBLK;   // 540
constexpr int32_t BLK_W = WIN / WBLK;   // 960

constexpr int64_t X_PLANE = static_cast<int64_t>(HIN) * WIN;        // 8,294,400
constexpr int64_t X_ELEMS = static_cast<int64_t>(CIN) * X_PLANE;    // 33,177,600
constexpr int64_t Y_ELEMS = static_cast<int64_t>(COUT) * X_PLANE;   // 265,420,800

constexpr int32_t ELEM_BYTES = 4; // fp32，唯一支持的 dtype

// ---------------------------------------------------------------------------
// 八个参数张量的元素数，按算子输入顺序（x 是输入 0，参数是输入 1..8）。
// ---------------------------------------------------------------------------
constexpr int32_t N_CHANNEL_SCALE = CIN;              // 4    [1,4,1,1]
constexpr int32_t N_GLOBAL_EXPONENT = 1;                // 1    [1,1,1,1]
constexpr int32_t N_GLOBAL_BIAS = 1;                // 1    [1,1,1,1]
constexpr int32_t N_CHANNEL_MIX = CIN * CIN;        // 16   [1,4,4,1,1]
constexpr int32_t N_TILE_SCALE = TILES * CIN;      // 64   [16,4,1,1]
constexpr int32_t N_TILE_EXPONENT = TILES;            // 16   [16,1,1,1]
constexpr int32_t N_TILE_BIAS = TILES;            // 16   [16,1,1,1]
constexpr int32_t N_TILE_MIX = TILES * CIN * CIN; // 256 [16,4,4,1,1]

// ---------------------------------------------------------------------------
// 八段参数被拼进 UB 里**一块**常驻缓冲，省掉八次独立的小搬运和八个 TBuf。
// 下面是每段在那块缓冲里的起始下标。
//
// ===========================================================================
// **每一段的起始偏移都必须 32 字节对齐。** 这不是优化，是硬性要求。
// ===========================================================================
// 5102 的 DataCopyPad（底层走 copy_gm_to_ubuf_align_v2）要求**目的 UB 地址 32 字节
// 对齐**。不对齐不会返回错误码，而是直接把 AI core 打挂：
//
//     ACL_ERROR_RT_AICORE_EXCEPTION / 507015
//
// 而那个错误码里**没有任何字样提示是对齐问题** —— 它和越界、非法指令共用同一个码。
//
// 这条在初版上踩过，而且是上板第一次执行就挂。当时八段按元素紧挨着排：
//
//     元素偏移   0,   4,   5,   6,  22,  86, 102, 118
//     字节偏移   0,  16,  20,  24,  88, 344, 408, 472
//                ^ 只有第一段是 32 的倍数，其余七段全不是
//
// 于是 LoadParams 里第一次 DataCopyPad 成功、第二次就炸。
//
// 为什么 CPU 仿真的 kernel UT 没抓到：那个 UT 只驱动四个向量原语，**从不调用
// LoadParams**，所以这条路径在任何测试里都没被走过。现在靠下面的 static_assert
// 在编译期钉住，比再补一条运行期用例可靠 —— 它每次构建都查，忘不掉。
//
// 新增或调整参数段时**不要手算偏移**，让 AlignUpElems() 去算。
// ---------------------------------------------------------------------------
constexpr int32_t UB_ALIGN_BYTES = 32;
constexpr int32_t ALIGN_ELEMS = UB_ALIGN_BYTES / ELEM_BYTES; // fp32 下是 8 个元素

// 只在常量表达式里求值，所以是真 constexpr 而不是 DEFK_FN —— 它不会被 kernel 在
// 运行期调用，不需要 [aicore] 属性。
constexpr int32_t AlignUpElems(int32_t n)
{
    return (n + ALIGN_ELEMS - 1) / ALIGN_ELEMS * ALIGN_ELEMS;
}

constexpr int32_t OFF_CHANNEL_SCALE = 0;
constexpr int32_t OFF_GLOBAL_EXPONENT = AlignUpElems(OFF_CHANNEL_SCALE + N_CHANNEL_SCALE);
constexpr int32_t OFF_GLOBAL_BIAS = AlignUpElems(OFF_GLOBAL_EXPONENT + N_GLOBAL_EXPONENT);
constexpr int32_t OFF_CHANNEL_MIX = AlignUpElems(OFF_GLOBAL_BIAS + N_GLOBAL_BIAS);
constexpr int32_t OFF_TILE_SCALE = AlignUpElems(OFF_CHANNEL_MIX + N_CHANNEL_MIX);
constexpr int32_t OFF_TILE_EXPONENT = AlignUpElems(OFF_TILE_SCALE + N_TILE_SCALE);
constexpr int32_t OFF_TILE_BIAS = AlignUpElems(OFF_TILE_EXPONENT + N_TILE_EXPONENT);
constexpr int32_t OFF_TILE_MIX = AlignUpElems(OFF_TILE_BIAS + N_TILE_BIAS);
constexpr int32_t N_PARAM_TOTAL = OFF_TILE_MIX + N_TILE_MIX; // 392（对齐后，不是 374）

// 逐段钉住对齐。少一条就等于把上面那次 507015 的门又打开一条缝。
static_assert(OFF_CHANNEL_SCALE * ELEM_BYTES % UB_ALIGN_BYTES == 0, "channel_scale 段未 32 字节对齐");
static_assert(OFF_GLOBAL_EXPONENT * ELEM_BYTES % UB_ALIGN_BYTES == 0, "global_exponent 段未 32 字节对齐");
static_assert(OFF_GLOBAL_BIAS * ELEM_BYTES % UB_ALIGN_BYTES == 0, "global_bias 段未 32 字节对齐");
static_assert(OFF_CHANNEL_MIX * ELEM_BYTES % UB_ALIGN_BYTES == 0, "channel_mix 段未 32 字节对齐");
static_assert(OFF_TILE_SCALE * ELEM_BYTES % UB_ALIGN_BYTES == 0, "tile_scale 段未 32 字节对齐");
static_assert(OFF_TILE_EXPONENT * ELEM_BYTES % UB_ALIGN_BYTES == 0, "tile_exponent 段未 32 字节对齐");
static_assert(OFF_TILE_BIAS * ELEM_BYTES % UB_ALIGN_BYTES == 0, "tile_bias 段未 32 字节对齐");
static_assert(OFF_TILE_MIX * ELEM_BYTES % UB_ALIGN_BYTES == 0, "tile_mix 段未 32 字节对齐");

// 每一段都必须完整落在参数缓冲内（对齐是往上取整，别把最后一段顶出去）。
static_assert(OFF_TILE_MIX + N_TILE_MIX <= N_PARAM_TOTAL, "tile_mix 段越过参数缓冲末尾");

// ---------------------------------------------------------------------------
// 5102 的片上容量。芯片属性，不是形状。
// ---------------------------------------------------------------------------
constexpr int32_t UB_BYTES = 253952; // 248 KB，MC62CM12AA.ini 的 ub_size

// 一次搬进 UB 的参数区字节数。整块按 32 字节向上取整 —— 注意这和上面**每一段**的
// 起始对齐是两件事：整块对齐只保证缓冲边界，段内偏移不对齐照样会 507015。
constexpr int32_t PARAM_BYTES = ((N_PARAM_TOTAL * ELEM_BYTES) + 31) / 32 * 32;

// ---------------------------------------------------------------------------
// UB 驻留预算，单位是"通道分块"（一个通道、一个分块的 fp32 数据）。
//
//   输入 CIN 个通道，双缓冲          -> 2 * CIN = 8
//   输出一次只做一个通道，双缓冲     -> 2
//
// 输出为什么一次只做一个通道：一个分块要出 PATHS * CIN = 32 个输出通道，而它们在
// GM 里两两相隔一整张图（y 的通道平面），无论如何都是 32 次独立搬出。既然搬出次数
// 固定，攒齐 32 个通道再搬没有任何好处，只是把 UB 吃掉 8 倍 —— 一个通道一个通道地
// 算完就搬，V 和 MTE3 之间天然形成 32 级流水，UB 还只要两个槽。
//
// 不需要额外的 scratch：
//   - 混合路（路 3/7）在**向量寄存器**里累加（Muls 起头，之后三次 Axpy），UB 的输出槽
//     每 64 个元素只被 StoreAlign 写一次，从不回读
//   - pow 路（路 1/5）在输出槽里就地做 Ln -> Muls -> Exp
//   - 零值保护用的掩码是 MaskReg（向量寄存器），不占 UB
// ---------------------------------------------------------------------------
constexpr int32_t RESIDENT_CH_TILES = 2 * CIN + 2; // 10

// 一个分块的宽度固定取整个空间块的宽度。再宽就跨 wBlk 边界，一个分块里会出现两组
// 参数；再窄只是把搬运切碎（一行 960 个 fp32 = 3840 字节，已经远在 MTE 的效率拐点
// 之上）。
constexpr int32_t COLS_PER_TILE = BLK_W;

/*!
 * \brief 选分块高度：BLK_H 的最大约数，且 UB 装得下。
 *
 * 必须整除 BLK_H（540），分块才不会跨 hBlk 边界 —— 见文件头"t 是什么"那一节。
 * 540 = 2^2 * 3^3 * 5，约数里 6 以下的有 1,2,3,4,5,6，再往上是 9。
 *
 * 当前预算下结果是 6：10 * 6 * 960 * 4 = 230,400 字节，加上参数区 1,568 -> 231,968
 * 字节，在 253,952 之内；下一个约数 9 要 345,600 + 1,568 = 347,168 字节，装不下。
 */
DEFK_FN int32_t PickRowsPerTile()
{
    int32_t best = 0;
    for (int32_t rows = 1; rows <= BLK_H; ++rows) {
        if (BLK_H % rows != 0) {
            continue;
        }
        const int32_t bytes = RESIDENT_CH_TILES * rows * COLS_PER_TILE * ELEM_BYTES + PARAM_BYTES;
        if (bytes <= UB_BYTES) {
            best = rows;
        }
    }
    return best;
}

/*!
 * \brief 由分块高度推出全部派生量。host 下发，device 读，谁都不许在自己那边另推。
 */
struct Geometry {
    int32_t rowsPerTile;   // 一个分块多少行
    int32_t colsPerTile;   // 一个分块多少列（= BLK_W）
    int32_t tilesPerBlock; // 一个空间块切成多少分块（BLK_H / rowsPerTile）
    int32_t tileTotal;     // 全图分块数（TILES * tilesPerBlock）
    int32_t chTileElems;   // 一个通道分块的元素数
    int32_t chTileBytes;   // 一个通道分块的字节数
    int32_t ubBytes;       // 实际用掉的 UB
};

DEFK_FN Geometry DeriveWithRows(int32_t rowsPerTile)
{
    Geometry g{};
    g.rowsPerTile = rowsPerTile;
    g.colsPerTile = COLS_PER_TILE;
    g.tilesPerBlock = BLK_H / rowsPerTile;
    g.tileTotal = TILES * g.tilesPerBlock;
    g.chTileElems = rowsPerTile * COLS_PER_TILE;
    g.chTileBytes = g.chTileElems * ELEM_BYTES;
    g.ubBytes = RESIDENT_CH_TILES * g.chTileBytes + PARAM_BYTES;
    return g;
}

/*!
 * \brief 分块号 -> 它在图上的位置。
 *
 * 分块号的排法是 tileIdx = t * tilesPerBlock + sub，即**先走完一个空间块里的所有
 * 分块，再换下一个空间块**。这样同一个核连续处理的分块大概率共享同一组参数，而且
 * 一个空间块内的分块在 GM 里是连续的 540 行中的一段。
 */
struct TilePos {
    int32_t t;    // 空间块号 0..15
    int32_t row0; // 分块首行在整图里的行号
    int32_t col0; // 分块首列在整图里的列号
};

DEFK_FN TilePos LocateTile(const Geometry& g, int32_t tileIdx)
{
    TilePos p{};
    p.t = tileIdx / g.tilesPerBlock;
    const int32_t sub = tileIdx % g.tilesPerBlock;
    const int32_t hBlk = p.t / WBLK;
    const int32_t wBlk = p.t % WBLK;
    p.row0 = hBlk * BLK_H + sub * g.rowsPerTile;
    p.col0 = wBlk * BLK_W;
    return p;
}

// ---------------------------------------------------------------------------
// 拒绝文本。**只在 host 侧编译** —— ccec 把字符串字面量放在 __gm__ 地址空间里，
// `const __gm__ char[N]` 转不成 `const char*`，device 那条编译链会直接挂。
// 同仓 fused_conv2d 的 RejectText 被同样的 #if 包着，是同一个理由。
// ---------------------------------------------------------------------------
#if !defined(__NPU_ARCH__)
/*!
 * \brief 这一版支持的形状，用于拼拒绝信息。
 *
 * 这个算子刻意只服务一个形状：所有几何都是编译期常量，UB 布局、分块表、参数分段
 * 全按它定死。别的形状不是"慢一点"，是**算错**，所以在 tiling 一律拒掉，让调用方
 * 在 tiling 期拿到干净的报错，而不是在运行期拿到错数。
 */
inline const char* SupportedShapeText()
{
    return "x[1, 4, 2160, 3840], channel_scale[1, 4, 1, 1], global_exponent[1, 1, 1, 1], "
           "global_bias[1, 1, 1, 1], channel_mix[1, 4, 4, 1, 1], tile_scale[16, 4, 1, 1], "
           "tile_exponent[16, 1, 1, 1], tile_bias[16, 1, 1, 1], tile_mix[16, 4, 4, 1, 1] "
           "-> y[1, 32, 2160, 3840]，全部 fp32";
}
#endif

} // namespace DecEncFusedKernelShape

#endif // DEC_ENC_FUSED_KERNEL_SHAPE_H
