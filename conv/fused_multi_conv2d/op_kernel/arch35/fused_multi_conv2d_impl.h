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
 * \file fused_multi_conv2d_impl.h
 * \brief conv1 -> conv2 片上融合，MC62 (__NPU_ARCH__ == 5102)，**运行期形状**
 *
 * 融合了什么
 * ---------
 *     x --conv1--> int32 --量化/反量化 + 可选 ReLU--> mid（**全程留在 L1**）
 *       --conv2--> int32 --量化/反量化 + 可选 ReLU--> y（NCHW，直接到 GM）
 *
 * 中间量 mid 从头到尾待在 L1，两个卷积之间没有 GM 往返 —— 那是这个融合的全部
 * 意义。整个算子是纯 cube 的：NCHW->NC1HWC0 由 MTE2 的 Dn2Nz 在 GM->L1 的路上做，
 * 两次量化和两次 ReLU 由 fixpipe 随路做，一条向量指令都没有。
 *
 * 形状是运行期的，几何是 host 算好的
 * --------------------------------
 * 上一版 kernel 开头调 FusedMultiConv2dShape::DeriveWithHb() 自己把整套几何推一遍，
 * 每个 chunk 再调 MakeBand() 现搭两张 129 个 int 的分块表。功能上是对的（host 的
 * tiling 调的是同一个函数），但上板量出来这条路很贵 —— **scalar 时间 3.8us -> 18.9us**：
 *
 *   * DeriveWithHb 里两轮 PickTileK 各要试几十个候选、每个候选四五个整数除法，
 *     加上两轮 PickL0bChunks 和一遍逐 band 校验，一次 launch 五百多个标量除法；
 *   * MakeTiles 每次清 128 个 int 再按值返回 516 字节，MakeBand 返回的结构体
 *     一千多字节，每个 chunk 两遍；
 *   * 这些数**对一次 launch 而言全是常量**。
 *
 * 现在照 conv2d_v2 的做法：几何由 host 的 tiling 算完（还是那个 DeriveWithHb），
 * 逐字段下发成 S::FlatGeom，kernel 开头把每个字段读成 const 局部量直接用。
 * 「host 和 device 只有一份几何」这条纪律因此更紧了 —— kernel 连重算的机会都没有。
 *
 * 留在 device 上现算的只有逐 band 的窗口算术（四个 pad、行数、conv1 的 M 分块），
 * 它随 chunk 变，本来就不是常量；而且只有加减乘和三次除法，见 MakeBandLite。
 *
 * 分带
 * ----
 * 一个 chunk 出 hb 行 conv2 输出。它的窗口覆盖 midRows = stride2*(hb-1)+kh2 行
 * conv1 输出，其中真实存在的那些（midReal 行）由 conv1 现算，落在 L1 的 mid 段；
 * 上下够不着的部分由 conv2 的 padT2 / padB2 补零。conv1 自己再往上游要
 * stride1*(midReal-1)+kh1 行 x，两头同样可能被钳（padT1 / padB1）。
 *
 * **padB2 不恒为 0。** 上一版按固定形状证明过「最后一个 band 正好贴着 conv1 输出
 * 的底边」，那只在 pad2 <= (ho1+2*pad2-kh2) % stride2 时成立 —— 比如 stride2 = 1
 * 就永远不成立。所以这一版每个 band 的四个 pad 都是现算的。
 *
 * MTE2 的排布
 * ----------
 * W-split 且 w1 常驻 L0B 时，MTE2 按输入通道/K 切 fmap，不切 conv1 的 M。
 * K 的最内层是输入通道，因此先搬 tileK1 个通道正好够第一条 img2col/MMAD；
 * 第一条仍使用原来的完整 M，运行期间再搬剩余通道。这样 conv1 的 M tile 数、
 * img2col/MMAD 数和对齐后的 Cube 工作量都与优化前完全相同，fmap 字节也只搬一次。
 *
 * w2 和剩余 fmap 通道由一条 MTE1->MTE2 反向事件启动：第一条 img2col 退役后
 * 才允许这两笔 MTE2 开始。仅在 C++ 里把 MTE2->MTE1 wait 写到 w2 之前不够，
 * ccec 会合法地把互相独立的 w2 MTE2 重排到该 wait 之前；反向硬件事件才能
 * 把「conv1 已经开始」变成编译器不能跨过的真依赖。
 *
 * bias 走 BT
 * ----------
 * 两个 bias 都经 BT（C2）表在第一条 mmad 之前进 L0C，加在**累加器的量纲**上，
 * 落在量化和 ReLU 之前 —— 正好是 conv + bias -> quant -> relu。两个 bias 都是
 * 可选的：不带时首条 mmad 用 cmatrixInitVal = 1 把 L0C 清零。
 *
 * 精确性：累加器是 int32，卷积内部没有舍入。全算子的舍入只有两处 —— conv1 的
 * 出口量化和 conv2 的出口量化。golden 把这两处都建模了，int8 通路的 UT 逐位相等。
 */

#ifndef FUSED_MULTI_CONV2D_IMPL_H
#define FUSED_MULTI_CONV2D_IMPL_H

#include "fused_multi_conv2d_tensorutils.h"
#include "fused_multi_conv2d_geometry.h"

namespace FusedMultiConv2d {

// Load a disjoint input-channel interval into its final NC1HWC0 C1 strips.
// cBegin/channels are C0 aligned.  The source advances by a complete NCHW
// channel plane while the destination advances by the complete band position
// count, so a second call appends C1 strips without touching the first prefix.
template <typename T>
__aicore__ inline void LoadFmChannels(LocalTensor<T> fm, GlobalTensor<T> x, int xImgBase,
                                     const S::BandLite& currentBand, int hi, int wi, int c0,
                                     int cBegin, int channels)
{
    if (channels <= 0) {
        return;
    }
    const int posAll = currentBand.xRows * currentBand.wIn;
    const int dstC1Base = cBegin / c0 * posAll * c0;
    const int srcCBase = xImgBase + cBegin * hi * wi;
    if (currentBand.wIn == wi) {
        GM2L1_DN2NZ(fm[dstC1Base], x[srcCBase + currentBand.xRow0 * wi], channels, currentBand.xRows * wi, hi * wi,
                    posAll);
        return;
    }
    for (int r = 0; r < currentBand.xRows; ++r) {
        GM2L1_DN2NZ(fm[dstC1Base + r * currentBand.wIn * c0],
                    x[srcCBase + (currentBand.xRow0 + r) * wi + currentBand.xCol0], channels, currentBand.wIn, hi * wi, posAll);
    }
}

// chunk -> (图, band, 列段) 的自增。列段跑得最快、band 次之、图最慢 —— 和 host
// 侧 MakeBand 的拆法逐字对应（见 shape.h 的 MakeBand，那里按同一个顺序拆 chunk）。
//
// 抽成函数是因为现在有**两处**要走这一步：循环尾推进真正的 (img, band, woSegIdx)，
// 以及预取下一个 chunk 的 fm 时向前看一格。两处必须是同一个函数 —— batch 边界
// （img 自增）那一格错开就是静默读错 GM 地址，不报任何错。
__aicore__ inline void AdvanceChunk(int nchunk, int nwseg, int& img, int& band, int& woSegIdx)
{
    if (++woSegIdx == nwseg) {
        woSegIdx = 0;
        if (++band == nchunk) {
            band = 0;
            ++img;
        }
    }
}

// tiling 下发给 kernel 的全部东西：一份算好的几何 + 逐层的量化配置。
// 用一个结构体而不是六十个形参，是为了让 kernel 入口和 UT 的手搭 tiling 只有
// 一处需要对齐 —— 而那一处的字段清单又由共用头的 FC2D_FLAT_FIELDS 生成。
struct KernelArgs {
    S::FlatGeom g;
    uint8_t fixedShift1, fixedShift2;
    bool hasBias1, hasBias2;
    bool relu1, relu2;
};

// C 是一条通路的全部 dtype 决策（geometry.h 里的 Cfg<>）。出包时由
// fused_multi_conv2d.cpp 用 DefaultCfg 实例化；UT 里四条通路各实例化一次，一个进程
// 就能把 int8 的数值和 fp16 / A16W8 的搬运都跑完。
template <typename C>
__aicore__ inline void FusedMultiConv2dKernel(GM_ADDR x_, GM_ADDR w1_, GM_ADDR b1_, GM_ADDR w2_, GM_ADDR b2_,
                                         GM_ADDR dq2_, GM_ADDR q1_, GM_ADDR q2_, GM_ADDR y_, const KernelArgs& args)
{
    using XT = typename C::XT;
    using FmT = typename C::FmT;
    using WtT = typename C::WtT;
    using MidT = typename C::MidT;
    using OutT = typename C::OutT;
    using AccT = typename C::AccT;
    using BiasT = typename C::BiasT;
    constexpr bool MID_IS_FP16 = C::MID_IS_FP16;
    constexpr int X_BYTES = C::ELEM_BYTES;
    constexpr int WEIGHT_BYTES = C::WEIGHT_ELEM_BYTES;
    constexpr int MID_BYTES = C::MID_ELEM_BYTES;
    constexpr int BIAS_BYTES = C::BIAS_ELEM_BYTES;

    TPipe pipe;
    (void)pipe; // 不再需要 UB，留着只是因为框架要求 kernel 里有一个

    // ---- tiling 值全部落成 const 局部量 --------------------------------------
    // 一处读、处处用。热路径上引用 args.g.xxx 会让编译器每次重新取那个字段（它是
    // 个引用参数，别名分析救不了），而这些值在整个 kernel 里都不会变。
    const S::FlatGeom& g = args.g;

    const int c0 = g.c0;
    const int midC0 = g.midC0;
    const int weightC0 = g.weightC0;
    const int ci = g.ci;
    const int hi = g.hi;
    const int wi = g.wi;
    const int wo2 = g.wo2;
    const int cout1 = g.cout1;
    const int cout2 = g.cout2;
    // L0B 里每前进一段 K，跨距是 **align16(cout)**，不是 cout —— FRACTAL_Z 的 N 维
    // 本来就补到 16，L0NZ2NZ 也是按 16 行一组的分形搬过去的。cout1 在 tiling 里强制
    // 16 对齐，两个数相等；cout2 不是（可以小到 2），那时拿 cout2 去乘会算出一个既
    // 不对、又不是分形对齐的 L0B 地址 —— 上板报「CUBE 指令参数越界」，wide1790 就
    // 是炸在这里。mmad 的 n 同样取对齐值，照 conv_iterate_base_impl.h:508 的
    // currentNL0Align。fixpipe 那边相反，要的是**真实**通道数，所以下面几条
    // L0C2L1_* / L0C2GM_* 仍然传 cout1 / cout2。
    const int cout1A = S::Align(cout1, S::MMAD_M0);
    const int cout2A = S::Align(cout2, S::MMAD_M0);
    // 两层各自的 kernel 大小。conv1 的窗口决定要灌多少行/列 x，conv2 的决定
    // midRows 和 wSub —— 它们本来就是两件事，只是以前恰好相等。
    const int kh1 = g.kh1;
    const int kw1 = g.kw1;
    const int kh2 = g.kh2;
    const int kw2 = g.kw2;
    const int stride1 = g.stride1;
    const int stride2 = g.stride2;
    const int k1 = g.k1;
    const int nchunk = g.nchunk;
    const int nwseg = g.nwseg;
    const int tileK1 = g.tileK1;
    const int tileK2 = g.tileK2;
    const int l0bChunks1 = g.l0bChunks1;
    const int l0bChunkK1 = g.l0bChunkK1;
    const int tilesPerChunk1 = g.tilesPerChunk1;
    const int l0bChunks2 = g.l0bChunks2;
    // ping-pong 开关和槽间距。装不下两个槽时 PP=0、Slot=0，两个槽号指向同一块，
    // 下面的段环逐字退回 geom12 的单缓冲。
    const int l0bPP1 = g.l0bPP1;
    const int l0bPP2 = g.l0bPP2;
    const int l0bSlot1 = g.l0bSlot1Elems;
    const int l0bSlot2 = g.l0bSlot2Elems;
    const int l0bChunkK2 = g.l0bChunkK2;
    const int tilesPerChunk2 = g.tilesPerChunk2;
    const int l0cStride = g.l0cStride;
    // 权重在 L1 里的摆法：0 = 整套常驻，1 = 按 L0B 段滚动（两个槽）。见 shape.h
    // 里 DeriveWith 那段。滚动只在 l0bChunks > 1 时可能为 1，所以它必然落在
    // 「!wXResident」那一支里 —— 下面不需要为 wXResident 再分情形。
    const int w1Stage = g.w1Stage;
    const int w2Stage = g.w2Stage;
    // 一个 L0B 段在 L1 里的元素数。**常驻和滚动两支共用** —— 常驻那支按
    // w1l1[c * w1SegElems] 摆（各段各自的位置），滚动那支按 (sent & 1) 摆（两个槽）。
    // PickL0bChunksIn 要求 k1 % l0bChunks1 == 0，所以 l0bChunks1 * w1SegElems
    // 恰好等于 w1Full = cout1A * k1，分段覆盖整套、不多不少。
    const int w1SegElems = l0bChunkK1 * cout1A;
    // w1 分段常驻：整套常驻、且不止一段时，前缀那条整套 GM->L1 拆成按段发（见下面
    // 「常驻 w1 的头两段」和 l0bLoadChunkIdx 循环里的 landing 分支）。
    const bool w1Piecewise = (w1Stage == 0) && (l0bChunks1 > 1);
    const int xPlane = g.xPlane;
    const int yPlane = g.yPlane;
    const int yPlaneM = g.yPlaneM;
    // dtype 必须和这个编译单元一致。对不上说明 binary.json 的组合选错了，此时
    // L1 地址表按错误的 C0 排 —— 与其算出一堆错数，不如什么都不做。
    // 这是 kernel 侧唯一剩下的几何校验：别的每一条都在 host 的 tiling 里查过了，
    // 在这里重查一遍只会在两边对 L1 大小的认知不同时制造一个更难查的分歧。
    if (g.elemBytes != X_BYTES || g.weightElemBytes != WEIGHT_BYTES ||
        g.midElemBytes != MID_BYTES || g.biasElemBytes != BIAS_BYTES || nwseg <= 0 || g.mMax2 <= 0) {
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        printf("[fused-multi-conv2d] tiling dtype bytes x/w/mid/bias=%d/%d/%d/%d, binary=%d/%d/%d/%d\n",
               g.elemBytes, g.weightElemBytes, g.midElemBytes, g.biasElemBytes,
               X_BYTES, WEIGHT_BYTES, MID_BYTES, BIAS_BYTES);
#endif
        return;
    }

    // ---- L1 / L0 侧的事件 ----
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE0> l1Free0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0> l1Ready0;
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE1> l1Free1;
    // Reverse edge used once per streamed chunk: MTE2 may enqueue the remaining
    // fmap channel strips and w2
    // only after conv1's first img2col has actually reached MTE1.
    SEvent<PIPE_MTE1, PIPE_MTE2, false, EVID_MTE2LAUNCH> mte2Launch;
    DEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY1_A, EVID_L1READY1_B> l1Ready1;
    // w2 单独一个 MTE2->MTE1 事件：conv1 不等它，conv2 才等。见下面灌 w2 那段。
    // 只在「整套常驻」那一支用得上 —— 按段滚动时没有整套搬运这回事。
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READYW2> l1ReadyW2;
    // 权重按 L0B 段滚动时的两个事件。L1 里只有两个槽：
    //   wReady  MTE2 -> MTE1   这一段搬到了，L0NZ2NZ 可以读
    //   wFree   MTE1 -> MTE2   L0NZ2NZ 读完了，这个槽可以被下一段覆盖（预置 2 个信用）
    // 不需要反向边：wFree 的 wait 挡在 **MTE2** 队列上，紧随其后的 GM2L1 也在 MTE2，
    // 顺序流水过不去。上面 mte2Launch 那条反向边针对的是「MTE2 能越过挡在 **MTE1**
    // 上的 wait」，方向不同 —— 和 fm 预取那一段同一个论证。
    DEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_WREADY_A, EVID_WREADY_B> wReady;
    DEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_WFREE_A, EVID_WFREE_B> wFree;
    SEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE0> l0Free0;
    SEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY0> l0Ready0;
    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE1_A, EVID_L0FREE1_B> l0Free1;
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY1_A, EVID_L0READY1_B> l0Ready1;
    // geom13：L0B 也双缓冲。
    //
    // **这一对的信用有两条不变量，缺一条都是静默错数（CPU 仿真里看不见）：**
    //   1. set 必须发在**消费这个槽的 mmad 之后**。set 走 M 流水，它前面的 mmad
    //      全退休才生效；发在灌载段头部的话，它只排在「上一轮 mad 段」之后，
    //      而 DEvent 的 wait#n 配 set#n 又把实际等到的那一笔再往前推一轮 ——
    //      两者叠起来，覆盖某个槽的 L0NZ2NZ 只保证「两段之前」退休，而真正还在
    //      读这个槽的是「一段之前」。L0A 的 l0Free1 一直是对的（set 在 t 环头部
    //      = 上一条 mmad 之后），照它写。
    //   2. 信用深度必须等于缓冲深度。预置 2 个信用对 ping-pong（两个槽）正好；
    //      单缓冲（l0bPP == 0 且不止一段，PickL0bChunks 装不下两个槽时就会这样）
    //      必须临时扣住一个把深度降到 1，否则 MTE1 能跑到 mmad 前面两段。
    //
    // 扣/还都夹在段环两端，所以每个相位（conv1 / conv2）对 l0bFree 都是净零，
    // 相位边界上恒有满额 2 个信用可取 —— 这一点是故意的：要是让某个相位净欠一个
    // 跨到下一个相位，就会出现「信用恰好用光、而唯一的 set 排在 wait 后面」的
    // 死锁，而且和别的事件错配一样，CPU 仿真里完全看不见。
    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0BFREE, EVID_L0BFREE_B> l0bFree;
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0BREADY, EVID_L0BREADY_B> l0bReady;
    // L0C 的两个信用 = 两个槽。一个槽从「本子块的第一条 mmad」占到「它的 fixpipe
    // 读完」为止，所以 conv1 的子块 i 在占一个槽的同时，子块 i+1 已经可以在另一个
    // 槽上发 mmad —— 这正是 fixpipe 那 9.14us 能被盖住的原因。
    // g.l0cStride == 0（单缓冲、装不下两个槽）时下面会永久扣住一个信用，指令流
    // 因此和这一笔之前逐字相同。
    DEvent<PIPE_FIX, PIPE_M, true, EVID_FIXFREE, EVID_FIXFREE_B> fixFree;
    DEvent<PIPE_M, PIPE_FIX, false, EVID_FIXREADY, EVID_FIXREADY_B> fixReady;
    SEvent<PIPE_MTE1, PIPE_FIX, true, EVID_MIDFREE> midFree;
    SEvent<PIPE_FIX, PIPE_MTE1, false, EVID_MIDREADY> midReady;

    GlobalTensor<XT> x;
    x.SetGlobalBuffer((__gm__ XT*)x_);
    GlobalTensor<WtT> w1;
    w1.SetGlobalBuffer((__gm__ WtT*)w1_);
    GlobalTensor<BiasT> b1;
    b1.SetGlobalBuffer((__gm__ BiasT*)b1_);
    GlobalTensor<WtT> w2;
    w2.SetGlobalBuffer((__gm__ WtT*)w2_);
    GlobalTensor<BiasT> b2;
    b2.SetGlobalBuffer((__gm__ BiasT*)b2_);
    // conv2 出口的 per-channel 反量化表，一个通道一个 uint64（低 32 位是那个
    // 通道 fp32 系数的位型）。只有 int8 进 / fp16 出这条通路用得上。
    GlobalTensor<uint64_t> dq2;
    dq2.SetGlobalBuffer((__gm__ uint64_t*)dq2_);
    GlobalTensor<uint64_t> q1;
    q1.SetGlobalBuffer((__gm__ uint64_t*)q1_);
    GlobalTensor<uint64_t> q2;
    q2.SetGlobalBuffer((__gm__ uint64_t*)q2_);
    GlobalTensor<OutT> y;
    y.SetGlobalBuffer((__gm__ OutT*)y_);

    // 定点定标的三个方向。进 cube 用原值，出 cube（fixpipe）和灌 bias（BT）用补值。
    //   conv2d_small_kernel.h:354   mp.fixShiftVal = fixedShiftValue
    //   conv2d_small_kernel.h:937   cp.fixShiftVal = 58 - fixedShiftValue   (L1->BT)
    //   conv2d_small_kernel.h:1111  fp.fixShiftVal = 58 - fixedShiftValue   (fixpipe)
    // 写反了不报错，只是数值差一个 2 的幂 —— 这是最容易静默出错的地方。
    const uint8_t fixShiftIn1 = C::CONV1_USES_FIX_SHIFT ? args.fixedShift1 : 0;
    const uint8_t fixShiftIn2 = C::CONV2_USES_FIX_SHIFT ? args.fixedShift2 : 0;
    // 下面两个补值只有 fp16 定点通路用得上。int8 通路的缩放走 VREQ8 的 L1 表，
    // 而 int8 的 mmad（s8s8->s32）根本不看 fixShiftVal —— MmadCal 的通用分支把它
    // 写死成 0，所以传下去也是无害的。
    const uint8_t fixShiftOut1 = C::MID_IS_FP16
        ? (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)args.fixedShift1) : 0;
    const uint8_t fixShiftOut2 = C::CONV2_USES_FIX_SHIFT
        ? (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)args.fixedShift2) : 0;
    const uint8_t biasShift1 = C::BIAS_IS_FP16 ? fixShiftOut1 : 0;
    const uint8_t biasShift2 = C::BIAS_IS_FP16 ? fixShiftOut2 : 0;

    // 全部按运行期字节地址直接构造，零次 TPipe::InitBuffer。地址表由 host 的
    // tiling 排好下发，「不重叠 / 不越界 / 对齐」由 DeriveWithHb 保证。
    LocalTensor<FmT> fm = TensorAt<TPosition::A1, FmT>(g.fmAddr, g.fmElems);
    LocalTensor<MidT> mid = TensorAt<TPosition::A1, MidT>(g.midAddr, g.midElems);
    LocalTensor<WtT> w1l1 = TensorAt<TPosition::A1, WtT>(g.w1Addr, g.w1Elems);
    LocalTensor<WtT> w2l1 = TensorAt<TPosition::A1, WtT>(g.w2Addr, g.w2Elems);
    // bias 和反量化表这三个张量的**声明长度**按 64 字节向上取整，不按通道数：
    //   * CPU 仿真建张量时断言长度是 32 字节的整数倍（CreateTensor 报
    //     "tensor length is 8 bytes, which should be 32 bytes align"，直接 SIGABRT）；
    //   * L1_TO_BT 的 burst 是 64 字节一档，cout2 = 2 时它会读满 64 字节。
    // cout2 可以小到 2 —— bias2 只有 8 字节、反量化表只有 16 字节，两条都不够。
    // 多声明的部分不会越段：这三段在 L1 里各自都是 512 字节起步、512 对齐的
    // （BiasSegBytes / dq2Bytes 都 Align 到 L1_SEG_ALIGN）。
    constexpr int SEG_TENSOR_ALIGN = 64;
    const int b1Elems = S::Align(cout1 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT);
    const int b2Elems = S::Align(cout2 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT);
    const int dq2Elems = S::Align(cout2 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) / (int)sizeof(uint64_t);
    LocalTensor<BiasT> b1l1 = TensorAt<TPosition::A1, BiasT>(g.b1Addr, b1Elems);
    LocalTensor<BiasT> b2l1 = TensorAt<TPosition::A1, BiasT>(g.b2Addr, b2Elems);
    // 反量化表也常驻 L1 —— fixpipe 取的是 L1 地址。不走这条通路时 dq2Bytes 是 0，
    // 这个张量不会被碰。
    LocalTensor<uint64_t> dq2l1 = TensorAt<TPosition::A1, uint64_t>(g.dq2Addr, dq2Elems);
    const int q1Elems = S::Align(cout1 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) / (int)sizeof(uint64_t);
    LocalTensor<uint64_t> q1l1 = TensorAt<TPosition::A1, uint64_t>(g.q1Addr, q1Elems);
    const int q2Elems = S::Align(cout2 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) / (int)sizeof(uint64_t);
    LocalTensor<uint64_t> q2l1 = TensorAt<TPosition::A1, uint64_t>(g.q2Addr, q2Elems);

    // The same physical ping-pong slots have two typed views.  Conv1 consumes
    // fp16 A tiles on A16W8, while conv2 consumes the int8 fused mid.
    DBuff<FmT, TPosition::A2> l0a1;
    l0a1.InitAt(L0A_S0_ADDR, C::L0A1_SLOT_ELEMS);
    DBuff<MidT, TPosition::A2> l0a2;
    l0a2.InitAt(L0A_S0_ADDR, C::L0A2_SLOT_ELEMS);
    LocalTensor<WtT> l0b = TensorAt<TPosition::B2, WtT>(L0B_ADDR, g.l0bElems);
    LocalTensor<AccT> l0c = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, g.l0cElems);
    // BT 的**目的类型必须是 int32_t**，源是 bias 的原类型 —— 不能两边都写 half。
    //
    // kernel_operator_data_copy_intf_impl.h:465 里，5102 只有
    //     dst = int32_t  且  src ∈ {half, bfloat16, float}
    // 这一条走 isEnableConv = 2；而 dav_m510/kernel_operator_data_copy_impl.h:201
    // 的 CopyCbufToBt **只在 convControl == 2 时转发 fixVal**，其余情况一律传 0。
    // 写成 DBuff<half> 会落到「同类型」分支，isEnableConv = 0，定点定标被**静默
    // 丢掉** —— bias 摆错二进制小数点，不报任何错。
    DBuff<int32_t, TPosition::C2> biasBT;
    biasBT.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);

    // ---- 前缀：conv1 的权重 + 两个 bias ----
    // FRACTAL_Z 直接连续拷贝 —— 它展平之后就是 L0B 要的 NZ 块，没有格式转换。
    //
    // **w2 不在这里灌**，它挪到了第一个 chunk 的 MTE2 相位、排在 fm 后面。理由见
    // 那一段：MTE2 是一条**顺序**流水，把 w2 放在这里等于让 conv1 先干等它搬完。
    l1Free0.wait();
    // 滚动时 w1l1 只有两个段那么大，整套搬进去会越界 —— 那一支的搬运在 conv1 的
    // l0bLoadChunkIdx 循环里逐段发。
    //
    // w1 分段常驻：**整套常驻那一支也不在这里灌了**。它原来是一条阻塞的整套 GM->L1，
    // 排在前缀里、在下面那条 PipeBarrier<PIPE_ALL> **之前** —— 于是第一条 mmad 要
    // 等全部 w1 落地，而它只需要第一段。179_184 上整套是 589,824 B = 3.07us，第一段
    // 只有 32,768 B = 0.17us。搬运因此挪进 band 循环、排在 fm 后面按段发，和滚动那
    // 一支共用 wReady / wFree，整个 kernel 只发一轮、之后直接读 L1。
    // l0bChunks1 == 1 时一段就是整套，拆不出东西来，保持原样。
    if (w1Stage == 0 && !w1Piecewise) {
        GM2L1(w1l1, w1, 1, g.w1Elems * WEIGHT_BYTES / 32, 0, 0);
    }
    // bias 是可选的。不带 bias 时这两条搬运和下面的 L1->BT 都不发 —— 累加初值
    // 改由 mmad 的 cmatrixInitVal 清零提供。
    // bias1 一定够 32 字节（cout1 是 C0 的整数倍，C0 >= 16，最窄也有 32 字节），
    // 直接走整块搬运。
    if (args.hasBias1) {
        GM2L1(b1l1, b1, 1, cout1 * (int)sizeof(BiasT) / 32, 0, 0);
    }
    // **bias2 不一定。** cout2 现在可以不是 16 的整数倍（比如 2），那就只有 8 字节，
    // 整块搬运算出来是 0 个 burst —— 一个字节都不搬，而且不报错；写成向上取整又会
    // 越过 GM 上那个张量的尾巴去读。DataCopyPad 按字节数搬，两头都躲开。
    if (args.hasBias2) {
        GM2L1PAD(b2l1, b2, 1, cout2 * (int)sizeof(BiasT), 0, 0);
    }
    // 反量化表放在前缀里灌，不参与下面 w2 那种重叠 —— 它最多 4 KB（cout2 <= 512），
    // 而且下面那条 PipeBarrier<PIPE_ALL> 正好替它把「MTE2 写完、FIX 才能取」这件事
    // 办了（和 BT 表同一个理由：没有 MTE2 -> FIX 的硬件事件）。
    // 字节数：cout2 是 16 的整数倍，cout2*8 必然整除 32，不需要 DataCopyPad。
    if constexpr (C::NEEDS_DEQ_TABLE) {
        // 同上：cout2 = 2 时这张表只有 16 字节。
        GM2L1PAD(dq2l1, dq2, 1, cout2 * (int)sizeof(uint64_t), 0, 0);
    }
    if constexpr (C::NEEDS_Q1_TABLE) {
        GM2L1PAD(q1l1, q1, 1, cout1 * (int)sizeof(uint64_t), 0, 0);
    }
    if constexpr (C::NEEDS_Q2_TABLE) {
        GM2L1PAD(q2l1, q2, 1, cout2 * (int)sizeof(uint64_t), 0, 0);
    }
    l1Ready0.set();
    l1Ready0.wait();

    l0Free0.wait();
    // bias 必须和乘积摆在同一个二进制小数点上 —— 传补值，和 fixpipe 一致。
    if (args.hasBias1) {
        L1_TO_BT(biasBT.get(0), b1l1, cout1, biasShift1);
    }
    if (args.hasBias2) {
        L1_TO_BT(biasBT.get(1), b2l1, cout2, biasShift2);
    }
    l0Ready0.set();
    l0Ready0.wait();

    // BT 表由 FIX 流水通过 AscendC 自己的 L1 -> FB 拷贝去读，而这个事件集里没有
    // MTE2 -> FIX 的硬件事件。一次全排空是最便宜也最不含糊的办法。
    PipeBarrier<PIPE_ALL>();

    // 分带范围。**听 tiling 的** —— 上一版有个 FC2D_KERNEL_OWNS_CHUNKS 开关让
    // kernel 自己按编译期的 NCHUNK 推，那是形状写死时期的穿刺手段；现在几何本来
    // 就来自 tiling，kernel 没有第二份真相可以用。
    const int chunkStartIdx = g.chunksPerCore * (int)GetBlockIdx();
    const int chunkEndIdx = Min(g.chunkTotal, g.chunksPerCore * ((int)GetBlockIdx() + 1));
    // chunk -> (图, 图内第几个 band, 图内第几个列段)。整个 kernel 只在这里除两次，
    // 之后靠自增走 —— 每个 chunk 一次除法是白花的标量开销。
    // 列段跑得最快：chunkTotal 正好等于核数时每个核就是一个列段，L1 里的 fm /
    // mid 只按这一段的宽度排（见 shape.h 的 MakeBandLite）。
    const int perImg = nchunk * nwseg;
    int img = (perImg > 0) ? (chunkStartIdx / perImg) : 0;
    int rem = chunkStartIdx - img * perImg;
    int band = rem / nwseg;
    int woSegIdx = rem - band * nwseg;

    // L0A 双缓冲槽，每次 l0Free1.wait() 推进一格。用运行计数而不是 tile 下标，
    // 是为了让「wait 用的 flag」和「wait 拿到的 buffer」按构造对齐 —— 一个 chunk
    // 里的 wait 次数随形状变，很容易是奇数，正是老写法会错的那种情形。
    int l0Slot = 0;

    // L0C 的槽号。**每消费一个 fixFree 信用就 +1** —— DEvent 内部的 wait 计数正是
    // 这样走的，两者的奇偶因此永远一致，槽号和事件 ID 一一对应。conv2 一次消费
    // l0cSlots 个信用（双缓冲时是 2，偶数），所以它不会把这个对应关系错开。
    const int l0cSlots = (l0cStride == 0) ? 1 : 2;
    int l0cSlot = 0;
    if (l0cSlots == 1) {
        // 单缓冲：永久扣住一个信用，同一时刻只允许一个子块占着 L0C。
        // 这一笔和循环之后那条 set 配对，DEvent 的析构仍然只需要排掉 2 个 preset。
        fixFree.wait();
        ++l0cSlot;
    }

    // w1 分段常驻：常驻 w1 分段灌载的进度。两个计数器和滚动那一支同名同义：
    //   w1SentCnt  已经**发出**的段数        w1DoneCnt  已经**等到落地**的段数
    // 都是 kernel 级的 —— 第一遍 l0bLoadChunkIdx 扫完就都等于 l0bChunks1，之后每一遍
    // （conv1MTileIdx / 下一个 chunk）整套已经常驻，一条事件都不再发。
    int w1SentCnt = 0;
    int w1DoneCnt = 0;

    for (int chunk = chunkStartIdx; chunk < chunkEndIdx; ++chunk) {
        if (chunk > chunkStartIdx) {
            PipeBarrier<PIPE_ALL>();
        }

        // 逐 band 的窗口。加减乘 + MakeTileSpec 里的三次除法，没有数组也没有
        // 大结构体拷贝 —— 上一版这里是两张 129 个 int 的表加一千多字节的返回值。
        S::BandLite currentBand;
        S::MakeBandLite(g, band, woSegIdx, currentBand);
        if (currentBand.conv1Tile.n == 0) {
            // host 的 tiling 已经逐 band 校验过（DeriveWithHb 里那个循环），
            // 走到这里说明 host 和 device 的几何真的分家了。宁可不写也别写错数。
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
            printf("[fused-multi-conv2d] chunk %d 的 conv1 分块表是空的 —— host/device 几何不一致\n", chunk);
#endif
            break;
        }
        const int xImgBase = img * xPlane;
        const int yImgBase = img * yPlane;
        // 融合点：conv1 按这个 M 写 mid 的 NZ，conv2 按同一个数把它当 midReal 行
        // 的图读。两者必须是同一个量 —— 见 geometry.h 顶部那段布局恒等式。
        const int midM = currentBand.conv1MPerBand;

        // ---- A phase: publish only the channels needed by conv1 K tile 0 ----
        // The M tile remains unchanged.  Other geometries keep the original
        // one-shot fmap load, so their instruction stream is unchanged.
        // **只有本核的第一个 chunk 在这里灌 fm。** 后面每个 chunk 的 fm 都在上一个
        // chunk 的 conv2 相位里预取好了（见 conv1 结束处那段）。
        //
        // streamFm（把 fm 按输入通道切两笔）也只留给第一个 chunk，而且**必须**只留给
        // 它：预取那一支是整幅一次灌完、l1Ready1 只 set 一次，被预取的 chunk 如果还
        // 去等 remainder 的那一次 set，set/wait 就不配对 —— 8 个核整齐停在同一条
        // MTE1 指令上、报 aicore timeout，而 CPU 仿真里完全看不见（唯一一条
        // streamFm 成立的 UT 形状 chunksPerCore 正好是 1，预取路径一次都不走）。
        bool streamFm = false;
        S::FmLoadSpec fmLoad = {1, ci};
        if (chunk == chunkStartIdx) {
            l1Free1.wait();
            fmLoad = S::MakeFmLoadSpec(ci, c0, tileK1, l0bChunks1, nwseg, currentBand.conv1Tile.n);
            streamFm = fmLoad.n == 2;
            LoadFmChannels(fm, x, xImgBase, currentBand, hi, wi, c0, 0, fmLoad.firstC);
            l1Ready1.set();
        }
        // Emit the consumer wait immediately.  Placing w2 before this wait made
        // the real 5102 front end drain w2 before conv1 became runnable.
        l1Ready1.wait();

        // ---- 常驻 w1 的头两段 ----
        // 位置是刻意的，**排在 fm 后面、w2 前面**：
        //   * 在 fm 后面 —— MTE1 的第一条是 L0NZ2NZ、第二条才是 img2col，而
        //     img2col 等的是 fm。把权重抢到 fm 前面，img2col 就晚一个段的时间，
        //     第一条 mmad 反而不会更早（它两个操作数都要）。
        //   * 在 w2 前面 —— MTE2 是**顺序**流水。w2 整套排在前面，第一条 L0NZ2NZ
        //     就得等完一整套 w2，正是上面那条 delayW2 注释说的同一件事。
        // 只发两段 = wFree 的信用数（DEvent 预置 2），outstanding 恒 <= 2，和滚动
        // 那一支同一笔账。w1Piecewise 蕴含 l0bChunks1 >= 2，所以这个 while 发得满。
        if (w1Piecewise && w1SentCnt == 0) {
            while (w1SentCnt < 2) {
                wFree.wait();
                GM2L1(w1l1[w1SentCnt * w1SegElems], w1[w1SentCnt * w1SegElems], 1,
                      w1SegElems * WEIGHT_BYTES / 32, 0, 0);
                wReady.set();
                ++w1SentCnt;
            }
        }
        bool fmChannelsPending = false;

        // If conv1 has no work beyond its first img2col, there is nothing with
        // which w2 could overlap.  Keep that degenerate case as an eager load;
        // otherwise a reverse MTE1->MTE2 edge below launches it after img2col 0.
        const bool delayW2 = w2Stage == 0 && chunk == chunkStartIdx &&
                             currentBand.conv1Tile.n * l0bChunks1 * tilesPerChunk1 > 1;
        if (w2Stage == 0 && chunk == chunkStartIdx && !delayW2) {
            GM2L1(w2l1, w2, 1, g.w2Elems * WEIGHT_BYTES / 32, 0, 0);
            l1ReadyW2.set();
        }

        midFree.wait();

        // L0B 的 WAR 信用见 l0bFree 声明处那两条不变量。常驻那一支在本相位开头
        // 扣一个、相位结束归还；段环那一支每段「wait 在灌之前、set 在 mmad 之后」，
        // 逐段配平。两支都不再需要 l0bFirst —— 预置的 2 个信用就是头两次 wait。

        // ---- conv1 ----
        // img2col 的一次性配置：fmatrix（l1H / l1W / 四个 pad）、pad 值、重复次数，
        // 外加两个 64 位的指令配置字。整个 conv1 相位它们都不变，所以发一次。
        //
        // 位置是刻意的：上面刚做过 PipeBarrier<PIPE_ALL>（chunk 边界或前缀），
        // 也就是说这三个寄存器被改写时，上一个相位的 img2col 一条都没有在飞。
        Load3DCtx<FmT> load3dCtx1;
        // 最后一个实参 weightC0/c0：A16W8 是 2（x 的 C0=16、权重 K0=32），其余三条
        // 通路是 1。它让 LOAD3D_RUN 按 B 侧的 K 次序点 kStartPt。
        LOAD3D_BEGIN<FmT>(load3dCtx1, currentBand.xRows, currentBand.wIn, ci, kh1, kw1, currentBand.padL1, currentBand.padR1, currentBand.padT1,
                           currentBand.padB1, stride1, stride1, 1, 1, weightC0 / c0);

        // 整套 w1 装得进 L0B 时提到 M 循环外面灌一次；装不下（按 K 折成多段）时
        // 只能放在里面，每个 M 子块把每一段各灌一遍。
        // 权重段滚动环。segElems 是一个 L0B 段的元素数；L1 里两个槽，槽号就是
        // 计数器的奇偶。
        //   w1Sent  已经**发出**的搬运数     w1Used  已经**消费**的段数
        // 账：wReady 是 total 个 set 对 total 个 wait；wFree 预置 2 个信用，
        // total 个 wait 对 total 个 set。outstanding 恒 <= 2。
        // 循环结束时两个计数器都等于 total，wFree 回到 2 个信用、wReady 回到 0 ——
        // 所以 conv2 可以接着用同一对事件。
        const int w1SegTotal = (w1Stage != 0) ? currentBand.conv1Tile.n * l0bChunks1 : 0;
        int w1Sent = 0;
        int w1Used = 0;
        while (w1Sent < 2 && w1Sent < w1SegTotal) {
            wFree.wait();
            GM2L1(w1l1[(w1Sent & 1) * w1SegElems], w1[(w1Sent % l0bChunks1) * w1SegElems], 1,
                  w1SegElems * WEIGHT_BYTES / 32, 0, 0);
            wReady.set();
            ++w1Sent;
        }

        const bool w1Resident = (l0bChunks1 == 1);
        if (w1Resident) {
            l0bFree.wait();
            L0NZ2NZ(l0b, w1l1, cout1A, k1, cout1A, k1);
            l0bReady.set();
            l0bReady.wait();
        }

        bool l0aFirst = true;
        // DEvent credits continue across M tiles. Physical L0B slots must use
        // the same flattened segment sequence, including odd segment counts.
        int l0bConv1SegBase = 0;
        for (int conv1MTileIdx = 0; conv1MTileIdx < currentBand.conv1Tile.n; ++conv1MTileIdx) {
            const int l0bPhase1 = l0bConv1SegBase & 1;
            l0bConv1SegBase += l0bChunks1;
            // 分块的单位是**位置**（扁平的输出下标），不是行 —— 一个子块可以从
            // 一行中间开始、跨到下一行。img2col 的 mStartPt / mExtension 和
            // fixpipe 的 mSize 都不要求 16 对齐（见 UT 的两条对齐探针）。
            const int m0_1 = S::TileRow0(currentBand.conv1Tile, conv1MTileIdx);
            const int mCt = S::TileRows(currentBand.conv1Tile, conv1MTileIdx);
            // 本子块落在哪个 L0C 槽。信用要到下面第一条 mmad 之前才 wait —— 这里
            // 只是把地址算出来，真正的先后由 fixFree 保证。单缓冲时 l0cStride = 0，
            // 两个槽号指向同一块，和这一笔之前完全一样。
            LocalTensor<AccT> l0c1t = l0c[(l0cSlot & 1) * l0cStride];

            // **段环：ping-pong 时 mmad 落后灌载一段。** 本轮把第 l0bLoadChunkIdx 段灌进
            // l0b[((l0bLoadChunkIdx+l0bPhase1)&1)*l0bSlot1]，发的却是第 l0bMadChunkIdx = l0bLoadChunkIdx-1 段的 mmad —— 这笔
            // L1->L0B 于是压在**上一段的 mmad**底下，而不是卡在两段之间。
            //
            // geom12 里 L0B 是整个 kernel 唯一一个单缓冲的级（l0bFree/l0bReady
            // 是 SEvent，L0NZ2NZ 的目标没有槽号），每个段边界都是「MMA 退休 ->
            // 灌一整块 -> MMA 发射」。179_184 上这笔是 9+9 段 x 64 KB = 3.88us，
            // 正好等于实测 mac_exe_time(22.447) 减去纯 MMA 发射(18.72) 的 3.73us。
            //
            // l0bPP1 == 0 时 conv1MadLag = 0 且 l0bSlot1 = 0 —— 整个循环逐字退回 geom12。
            const int conv1MadLag = (l0bPP1 != 0) ? 1 : 0;
            // 单缓冲时把 l0bFree 的深度降到 1（见声明处不变量 2）。两端配平、净零。
            const bool l0bDepth1Conv1 = (l0bPP1 == 0) && !w1Resident;
            if (l0bDepth1Conv1) {
                l0bFree.wait();
            }
            for (int l0bLoadChunkIdx = 0; l0bLoadChunkIdx < l0bChunks1 + conv1MadLag; ++l0bLoadChunkIdx) {
                if (!w1Resident && l0bLoadChunkIdx < l0bChunks1) {
                    l0bFree.wait();
                    if (w1Stage != 0) {
                        wReady.wait();
                        L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase1) & 1) * l0bSlot1], w1l1[(w1Used & 1) * w1SegElems], cout1A,
                                l0bChunkK1, cout1A, l0bChunkK1);
                        wFree.set();
                        ++w1Used;
                    } else {
                        // w1 分段常驻：第一遍 l0bLoadChunkIdx 扫过去的时候段还在飞，逐段等；扫完一遍
                        // （w1DoneCnt == l0bChunks1）之后整套已经常驻在 L1 里，后面每
                        // 一遍直接读，一条事件都不发。landing 为真的次数**恰好**是
                        // l0bChunks1，因为 w1DoneCnt 和 l0bLoadChunkIdx 在第一遍里同步自增。
                        const bool landing = w1Piecewise && (w1DoneCnt < l0bChunks1);
                        if (landing) {
                            wReady.wait();   // 第 l0bLoadChunkIdx 段落地 —— 发的顺序就是 l0bLoadChunkIdx 的顺序
                            ++w1DoneCnt;
                        }
                        L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase1) & 1) * l0bSlot1], w1l1[l0bLoadChunkIdx * w1SegElems], cout1A,
                                l0bChunkK1, cout1A, l0bChunkK1);
                        if (landing) {
                            // 归还的**不是**「这个槽可以覆盖」—— 常驻各段各自的位置，
                            // 谁也不覆盖谁。归还的是「MTE2 可以再跑一段」：没有它，
                            // MTE2 会跑到 MTE1 前面两段以上，把 wReady 的同一个 flag
                            // 连 set 两次，丢掉一次、下一个 wait 挂死。和滚动那一支
                            // 里 wFree 的作用完全一样（见事件声明处那段注释）。
                            wFree.set();
                            if (w1SentCnt < l0bChunks1) {
                                wFree.wait();
                                GM2L1(w1l1[w1SentCnt * w1SegElems], w1[w1SentCnt * w1SegElems], 1,
                                      w1SegElems * WEIGHT_BYTES / 32, 0, 0);
                                wReady.set();
                                ++w1SentCnt;
                            }
                        }
                        // 账：wReady  2(头) + (l0bChunks1-2)(尾) 个 set 对 l0bChunks1 个 wait
                        //     wFree   2(头) + (l0bChunks1-2)(尾) 个 wait 对 l0bChunks1 个 set
                        // 第一遍结束时两个都回到初值，conv2 可以接着用同一对事件。
                    }
                    l0bReady.set();
                    if (conv1MadLag == 0) {
                        l0bReady.wait();   // 单缓冲：灌完立刻等，geom12 的行为
                    }
                    // 预取下一段：这笔 GM->L1 压在紧接着的 img2col / mmad 下面。
                    if (w1Stage != 0 && w1Sent < w1SegTotal) {
                        wFree.wait();
                        GM2L1(w1l1[(w1Sent & 1) * w1SegElems], w1[(w1Sent % l0bChunks1) * w1SegElems],
                              1, w1SegElems * WEIGHT_BYTES / 32, 0, 0);
                        wReady.set();
                        ++w1Sent;
                    }
                }
                const int l0bMadChunkIdx = l0bLoadChunkIdx - conv1MadLag;   // 本轮发第几段的 mmad
                if (l0bMadChunkIdx < 0) {
                    continue;               // ping-pong 的第一轮：只灌，不算
                }
                if (conv1MadLag != 0 && !w1Resident) {
                    l0bReady.wait();        // 等第 l0bMadChunkIdx 段落地 —— 它是**上一轮**灌的
                }
                const int l0bSrc1 = ((l0bMadChunkIdx + l0bPhase1) & 1) * l0bSlot1;
                for (int t = 0; t < tilesPerChunk1; ++t) {
                    const int kLocal = t * tileK1;                  // L0B 里的偏移（本段之内）
                    const int k0 = l0bMadChunkIdx * l0bChunkK1 + kLocal;        // 全局 K 偏移，给 img2col
                    const bool firstConv1Op = conv1MTileIdx == 0 && l0bMadChunkIdx == 0 && t == 0;
                    // K tile 1 is the first consumer of the remaining channel
                    // strips.  Its wait can overlap the first full-M MMAD.  The
                    // DEvent alternates IDs for the prefix/remainder credits.
                    if (fmChannelsPending && !firstConv1Op) {
                        l1Ready1.wait();
                        fmChannelsPending = false;
                    }
                    // 「除了本 chunk 的第一次」才 set。写成「除了 t == 0」的话每进
                    // 一个 conv1MTileIdx 就欠一个信用，很快把 preset 的 2 个耗尽，MTE1 流水永久
                    // 挂死 —— 8 个核整齐地停在同一条指令上，表现为 aicore timeout 而
                    // 不是任何访存异常。CPU 仿真里是隐形的。
                    if (!l0aFirst) {
                        l0Free1.set();
                    }
                    l0aFirst = false;
                    l0Free1.wait();
                    const int sl = l0Slot++;
                    // l1H 是 currentBand.xRows（本 band 实际灌进来的行数），上下缺的由
                    // padT1 / padB1 补，左右是整宽灌进来的 —— 全在 load3dCtx1 里。
                    // 四条通路走**同一条** img2col：每条 load3d 只带一个 K 分形，
                    // 分形之间的 L0A 落点由 LOAD3D_RUN 自己算。A16W8 曾经在这里
                    // 分出一支 LOAD3D_RUN_WHOLE_K（一条指令带整个 tileK1），那是
                    // 上板精度全错的根因 —— 见 tensorutils.h 里 LOAD3D_RUN 上方那段。
                    LOAD3D_RUN<FmT>(load3dCtx1, l0a1.get(sl), fm, k0, m0_1, tileK1, mCt);
                    l0Ready1.set();

                    // Source order alone was insufficient: ccec legally moved the
                    // independent w2 MTE2 ahead of the earlier MTE1 wait.  This
                    // reverse event is a real hardware dependency, so both w2 and
                    // the remaining fmap channels start only after img2col 0 retires.
                    if (conv1MTileIdx == 0 && l0bMadChunkIdx == 0 && t == 0 && (delayW2 || streamFm)) {
                        mte2Launch.set();
                        mte2Launch.wait();
                        // Keep conv1's dependency first on the sequential MTE2
                        // pipe.  MTE1 may consume the remainder-ready credit while
                        // the following w2 transfer continues in parallel.
                        if (streamFm) {
                            LoadFmChannels(fm, x, xImgBase, currentBand, hi, wi, c0, fmLoad.firstC,
                                           ci - fmLoad.firstC);
                            l1Ready1.set();
                            fmChannelsPending = true;
                        }
                        if (delayW2) {
                            GM2L1(w2l1, w2, 1, g.w2Elems * WEIGHT_BYTES / 32, 0, 0);
                            l1ReadyW2.set();
                        }
                    }
                    l0Ready1.wait();
                    if (l0bMadChunkIdx == 0 && t == 0) {
                        // 每个子块的第一条 mmad 负责给 L0C 定初值 —— 它们是各自独立的
                        // 一次累加，不能沿用上一个子块的残留。两条路：
                        //   带 bias  cmatrixSource = 1（C 取自 BT） + cmatrixInitVal = 0
                        //   不带     cmatrixSource = 0（C 取自 L0C） + cmatrixInitVal = 1（清零）
                        // 对照 conv/common/op_kernel/arch35/conv_iterate_impl.h:356 / :359。
                        // 整个 K 只能初始化一次，所以条件是 l0bLoadChunkIdx == 0 && t == 0，不是 t == 0。
                        fixFree.wait();
                        ++l0cSlot;
                        if (args.hasBias1) {
                            MMAD_BIAS(l0c1t, l0a1.get(sl), l0b[l0bSrc1 + kLocal * cout1A], biasBT.get(0), mCt,
                                      tileK1, cout1A, fixShiftIn1);
                        } else {
                            MMAD(l0c1t, l0a1.get(sl), l0b[l0bSrc1 + kLocal * cout1A], mCt, tileK1, cout1A,
                                 /*cmatrixInitVal*/ true, fixShiftIn1);
                        }
                    } else {
                        MMAD(l0c1t, l0a1.get(sl), l0b[l0bSrc1 + kLocal * cout1A], mCt, tileK1, cout1A, false,
                             fixShiftIn1);
                    }
                }
                // 归还本段的 L0B WAR 信用。**位置就是这条不变量本身**：排在本段
                // 全部 mmad 之后，所以它生效时这个槽真的没人在读了。
                // mc < 0 那一轮（ping-pong 的头一轮只灌不算）走的是上面的 continue，
                // 不会走到这里 —— set 的次数因此恰好等于 wait 的次数（l0bChunks1）。
                if (!w1Resident) {
                    l0bFree.set();
                }
            }
            if (l0bDepth1Conv1) {
                l0bFree.set();
            }

            // ---- 融合点：int32 L0C -> 量化 + 可选 ReLU -> mid（L1）----
            // 出来的 [cout1/C0][m][C0] 正好是 conv2 的 img2col 要的 NC1HWC0。
            // 通路只在量化模式上分岔，寻址和 relu 完全一样：
            //   fp16  DEQF16，反缩放由 fixShiftVal 完成（deqScalar 被硬件忽略）
            //   int8  VREQ8，缩放由 q1l1 的 per-channel 表决定
            fixReady.set();
            fixReady.wait();
            if constexpr (C::NEEDS_Q1_TABLE) {
                L0C2L1_VREQ8(mid[m0_1 * midC0], l0c1t, q1l1, mCt, cout1, midM, mCt,
                              args.relu1, /*unitFlag*/ 0, /*nzStride*/ midM);
            } else if constexpr (MID_IS_FP16) {
                // nzStride 传 midM（**不是** align16(midM)）：conv2 的 img2col 算出来的
                // C1 跨距是 l1H*l1W = midReal*wSub = midM，两边必须是同一个数。
                // midM 不是 16 的整数倍时这两者会差几个位置，那就是融合点错位。
                L0C2L1_DEQF16(mid[m0_1 * midC0], l0c1t, mCt, cout1, midM, mCt, fixShiftOut1, args.relu1,
                              /*unitFlag*/ 0, /*nzStride*/ midM);
            }
            fixFree.set();
        }
        // 常驻那一支：整个 conv1 相位共用同一套 w1，L0B 从头到尾没人覆盖它，
        // 所以信用一直扣着，到这里（conv1 的 mmad 全发完了）才归还。
        if (w1Resident) {
            l0bFree.set();
        }

        // fm 用完了。这条 set 发在 MTE1 队列上，conv1 的最后一条 img2col 在同一
        // 条队列上排在它前面，所以不需要额外的屏障。
        //
        // **conv2 相位不得读 fm** —— 它只读 mid（img2col）和 w2l1（L0B）。以后谁
        // 在下面加了读 fm 的东西，读到的是已经被下一个 chunk 覆盖掉的数据，而且
        // 是静默错数。
        l1Free1.set();
        // 预取下一个 chunk 的 fm，让这一笔 GM->L1 盖在 conv2 相位下面。
        //
        // 为什么盖在 conv2 而不是 conv1：conv2 是 MAC 受限的（a16w8_target 上
        // mac 13.0us vs mte1 7.0us），MTE1/MTE2 有空闲；conv1 反过来是 MTE1 受限
        // （31.4 vs 26.0），往那里加搬运是加在关键路径上。
        //
        // 不需要反向边：这里的 wait_flag(MTE1, MTE2) 挡在 **MTE2** 队列上，紧随
        // 其后的 Dn2Nz 也在 MTE2 上，顺序流水过不去。上面 mte2Launch 那条反向边
        // 针对的是「MTE2 指令能越过挡在 **MTE1** 上的 wait」，方向不同。
        if (chunk + 1 < chunkEndIdx) {
            int nImg = img;
            int nBand = band;
            int nWg = woSegIdx;
            AdvanceChunk(nchunk, nwseg, nImg, nBand, nWg);
            S::BandLite nextBand;
            S::MakeBandLite(g, nBand, nWg, nextBand);
            // conv1Tile.n == 0 只可能是 host/device 几何分家，下一轮循环开头会 break 掉、
            // 不会去 wait，所以这里跳过预取是安全的（少一个信用，不会挂）。
            if (nextBand.conv1Tile.n != 0) {
                l1Free1.wait();
                LoadFmChannels(fm, x, nImg * xPlane, nextBand, hi, wi, c0, 0, ci);
                l1Ready1.set();
            }
        }

        midReady.set();
        midReady.wait();
        // w2 的搬运在 conv1 期间一直在飞，到这里才需要它落地。
        // 滚动那一支没有整套搬运，也就没有这个事件（set 和 wait 都不发，账是平的）。
        if (w2Stage == 0 && chunk == chunkStartIdx) {
            l1ReadyW2.wait();
        }

        // ---- conv2 + 收尾 ----
        // 换相位：mid 是另一张图（midReal 行、宽 wSub、通道 cout1），pad 和 stride
        // 也都是第二层的。midReady.wait() 保证 conv1 的 img2col 全部落地了 ——
        // 它们的结果已经过了 mmad 和 fixpipe，所以改 fmatrix 不会打到在飞的指令。
        Load3DCtx<MidT> load3dCtx2;
        // conv2 的两侧 C0 恒相同（mid 和权重都是 int8 -> 都是 32），所以这里恒为 1 ——
        // 显式传是为了「两侧 C0 之比」这件事在两处都摆在明面上。
        LOAD3D_BEGIN<MidT>(load3dCtx2, currentBand.midReal, currentBand.wSub, cout1, kh2, kw2, currentBand.padL2, currentBand.padR2, currentBand.padT2,
                            currentBand.padB2, stride2, stride2, 1, 1, weightC0 / midC0);

        // 整套 w2 装得进 L0B 时提到 run/M 循环外面灌一次。切了列之后一个 run 只有
        // 一行 conv2 输出，run 数等于 hb —— 再按老写法「每个 M 子块重灌一次」的话，
        // 光重灌权重就能和 img2col 一样贵。conv1 那边一直是这么做的（w1Resident）。
        // conv2 的段环，和 conv1 那段逐字同构。段的消费顺序是 (run, q, l0bLoadChunkIdx) 展平。
        const int w2SegElems = l0bChunkK2 * cout2A;
        const int w2SegTotal = (w2Stage != 0) ? currentBand.nRun * currentBand.conv2Tile.n * l0bChunks2 : 0;
        int w2Sent = 0;
        int w2Used = 0;
        while (w2Sent < 2 && w2Sent < w2SegTotal) {
            wFree.wait();
            GM2L1(w2l1[(w2Sent & 1) * w2SegElems], w2[(w2Sent % l0bChunks2) * w2SegElems], 1,
                  w2SegElems * WEIGHT_BYTES / 32, 0, 0);
            wReady.set();
            ++w2Sent;
        }

        const bool w2Resident = (l0bChunks2 == 1);
        if (w2Resident) {
            // conv1 相位已经把它的信用还掉了，这里恒有满额 2 个可取。
            l0bFree.wait();
            L0NZ2NZ(l0b, w2l1, cout2A, l0bChunkK2, cout2A, l0bChunkK2);
            l0bReady.set();
            l0bReady.wait();
        }

        // conv2 的输出按 run 走。不切列时一个 run 就是整个 band（nRun = 1，和以前
        // 一模一样）；切了列之后一个 run 是一行 —— fixpipe 的一段连续写不能跨行，
        // 因为 y 是 NCHW，一行结束就跳到下一行的第 0 列去了。
        // With three folded segments, successive tiles must use slots
        // 0,1,0 then 1,0,1. Restarting at slot 0 would wait for the credit
        // from segment 1 while overwriting segment 2 of the previous tile.
        // Carry this phase across both q and run; single-slot/resident paths
        // still address slot 0 because l0bSlot2 is zero.
        int l0bConv2SegBase = 0;
        for (int run = 0; run < currentBand.nRun; ++run) {
        for (int q = 0; q < currentBand.conv2Tile.n; ++q) {
            const int l0bPhase2 = l0bConv2SegBase & 1;
            l0bConv2SegBase += l0bChunks2;
            const int mOff = S::TileRow0(currentBand.conv2Tile, q);
            const int mQ = S::TileRows(currentBand.conv2Tile, q);
            // w2 装不进 L0B 时按 K 折，每个 M 子块把每一段各灌一遍。要省掉重灌得让
            // l0bLoadChunkIdx 循环在 q 外面，那样每个 q 都要留一块 L0C，多数形状放不下。
            // 和 conv1 那个段环逐字同构：ping-pong 时 mmad 落后灌载一段。
            // conv2 这边也不需要 l0bFirst：conv1 相位已经把自己的信用还掉了，
            // 进到这里恒是满额 2 个。
            const int conv2MadLag = (l0bPP2 != 0) ? 1 : 0;
            // 和 conv1 那边同一笔账。**bb_Conv_454_Conv_456 走的就是这一支**：
            // l0bChunks2 = 4、l0bPP2 = 0、l0bSlot2Elems = 0，四段轮流灌进同一块
            // l0b[0]，每段只有一条 mmad（tilesPerChunk2 = 1）。深度不降到 1 的话，
            // 第 j 段的 L0NZ2NZ 会压在第 j-1 段那条 mmad 还在读 l0b[0] 的时候。
            const bool l0bDepth1Conv2 = (l0bPP2 == 0) && !w2Resident;
            if (l0bDepth1Conv2) {
                l0bFree.wait();
            }
            for (int l0bLoadChunkIdx = 0; l0bLoadChunkIdx < l0bChunks2 + conv2MadLag; ++l0bLoadChunkIdx) {
                if (!w2Resident && l0bLoadChunkIdx < l0bChunks2) {
                    l0bFree.wait();
                    if (w2Stage != 0) {
                        wReady.wait();
                        L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase2) & 1) * l0bSlot2], w2l1[(w2Used & 1) * w2SegElems], cout2A,
                                l0bChunkK2, cout2A, l0bChunkK2);
                        wFree.set();
                        ++w2Used;
                    } else {
                        L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase2) & 1) * l0bSlot2], w2l1[l0bLoadChunkIdx * w2SegElems], cout2A, l0bChunkK2,
                                cout2A, l0bChunkK2);
                    }
                    l0bReady.set();
                    if (conv2MadLag == 0) {
                        l0bReady.wait();   // 单缓冲：灌完立刻等，geom12 的行为
                    }
                    if (w2Stage != 0 && w2Sent < w2SegTotal) {
                        wFree.wait();
                        GM2L1(w2l1[(w2Sent & 1) * w2SegElems], w2[(w2Sent % l0bChunks2) * w2SegElems],
                              1, w2SegElems * WEIGHT_BYTES / 32, 0, 0);
                        wReady.set();
                        ++w2Sent;
                    }
                }
                const int mc2 = l0bLoadChunkIdx - conv2MadLag;   // 本轮发第几段的 mmad
                if (mc2 < 0) {
                    continue;                // ping-pong 的第一轮：只灌，不算
                }
                if (conv2MadLag != 0 && !w2Resident) {
                    l0bReady.wait();         // 等第 mc2 段落地 —— 它是**上一轮**灌的
                }
                const int l0bSrc2 = ((mc2 + l0bPhase2) & 1) * l0bSlot2;
                for (int t = 0; t < tilesPerChunk2; ++t) {
                    const int kLocal = t * tileK2;
                    const int k0 = mc2 * l0bChunkK2 + kLocal;
                    if (!l0aFirst) {
                        l0Free1.set();
                    }
                    l0aFirst = false;
                    l0Free1.wait();
                    const int sl = l0Slot++;
                    // mStartPt 是**这一段虚拟图像里**的扁平输出下标：这张图 midReal
                    // 行 x wSub 列，卷出来是 hb 行 x outCols 列，所以第 run*rowsPerRun
                    // 行的第 mOff 个位置就是 run*mRun + mOff。
                    LOAD3D_RUN<MidT>(load3dCtx2, l0a2.get(sl), mid, k0, run * currentBand.mRun + mOff, tileK2, mQ);
                    l0Ready1.set();
                    l0Ready1.wait();
                    if (mc2 == 0 && t == 0) {
                        // conv2 的一个子块可能比一个 L0C 槽还宽（l0c2 > l0cStride，
                        // a16w8_target 就是 40,960 > 32,768），所以它坐在槽 0 上、
                        // 一次占掉**全部**槽。顺带把 conv1 那两条 fixpipe 都等齐了 ——
                        // 比 midReady 更强的一条边。
                        for (int cr = 0; cr < l0cSlots; ++cr) {
                            fixFree.wait();
                            ++l0cSlot;
                        }
                        if (args.hasBias2) {
                            MMAD_BIAS(l0c, l0a2.get(sl), l0b[l0bSrc2 + kLocal * cout2A], biasBT.get(1), mQ,
                                      tileK2, cout2A, fixShiftIn2);
                        } else {
                            MMAD(l0c, l0a2.get(sl), l0b[l0bSrc2 + kLocal * cout2A], mQ, tileK2, cout2A,
                                 /*cmatrixInitVal*/ true, fixShiftIn2);
                        }
                    } else {
                        MMAD(l0c, l0a2.get(sl), l0b[l0bSrc2 + kLocal * cout2A], mQ, tileK2, cout2A, false,
                             fixShiftIn2);
                    }
                }
                if (!w2Resident) {
                    l0bFree.set();
                }
            }
            if (l0bDepth1Conv2) {
                l0bFree.set();
            }
            // ---- 收尾：一条 fixpipe 直接到 GM，NCHW，不碰 UB ----
            // COLUMN_MAJOR 写出来是 dst[n][m] = [通道, 位置]，行距传 ho2*wo2，
            // 那就是 NCHW。bias2 已经在 L0C 里（BT 槽 1），reluEn 让硬件在换算
            // 之后随路做 relu。三条出口分支都写 NCHW —— 一个算子的输出排布随 dtype
            // 变的话，调用方迟早踩坑。
            fixReady.set();
            fixReady.wait();
            // y 是 NCHW，一行之内连续。整幅宽度时 rowsPerRun = hb、outCol0 = 0，
            // 这个式子退化成老的 outRow0*wo2 + mOff（mOff 可以跨行，因为整幅宽度下
            // 跨行也是连续的）；切了列时 rowsPerRun = 1，一个 run 就锁在一行里。
            const int yOff = yImgBase + (currentBand.outRow0 + run * currentBand.rowsPerRun) * wo2 + currentBand.outCol0 + mOff;
            // 三条出口，按 **Y** 分派：
            if constexpr (C::NEEDS_DEQ_TABLE) {
                // int8 进 / fp16 出：int32 累加器按通道反量化成 fp16。
                L0C2GM_NZ2DN_VDEQF16(y[yOff], l0c, dq2l1, mQ, cout2, yPlaneM, mQ, args.relu2);
            } else if constexpr (MID_IS_FP16) {
                L0C2GM_NZ2DN_DEQF16(y[yOff], l0c, mQ, cout2, yPlaneM, mQ, fixShiftOut2, args.relu2);
            } else {
                L0C2GM_NZ2DN_VREQ8(y[yOff], l0c, q2l1, mQ, cout2, yPlaneM, mQ, args.relu2);
            }
            for (int cr = 0; cr < l0cSlots; ++cr) {
                fixFree.set();
            }
        }
        }
        // 常驻那一支：整个 conv2 相位共用同一套 w2，到这里才归还。
        if (w2Resident) {
            l0bFree.set();
        }

        midFree.set();
        // l1Free1.set() 已经挪到 conv1 结束处。压在这里的时候 fm 的缓冲白占着
        // 整个 conv2 相位，而 conv2 一个字节都不读 fm。
        l0Free1.set();
        // l0bFree 不在这里归还了：两个相位各自配平（常驻那支在相位末尾还、段环
        // 那支逐段还），chunk 末尾再还一笔就会多还，等于把深度又放大回去。

        AdvanceChunk(nchunk, nwseg, img, band, woSegIdx);
    }

    if (l0cSlots == 1) {
        fixFree.set(); // 归还循环之前扣住的那个信用
    }
    l1Free0.set();
    l0Free0.set();
}

} // namespace FusedMultiConv2d

#endif // FUSED_MULTI_CONV2D_IMPL_H
