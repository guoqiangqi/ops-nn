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
 * \file fused_conv2d_impl.h
 * \brief quantise -> conv1 -> conv2 fused on-chip, MC62 (__NPU_ARCH__ == 5102)
 *
 * What this fuses
 * ---------------
 *     x fp16 NCHW --quant--> int8 --conv1 3x3 s1 p1--> int32
 *       --requant+ReLU--> mid int8 (never leaves the chip)
 *       --conv2 3x3 s2 p1--> int32 --dequant--> fp16 --+bias2--> --ReLU-->
 *       y fp16 NCHW
 *
 * Three things happen on the VECTOR side and two on the CUBE, in one kernel and
 * one core: MC62CM12AA.ini says cube_vector_combine=fuse and kernel_macros.h
 * puts 5102 under ASCEND_IS_AICORE constexpr(true).
 *
 *   vector   量化（转置 + 乘 scale + 取整到 int8）
 *   cube     conv1，fixpipe 顺带做重量化和 ReLU
 *   cube     conv2
 *   vector   加 fp16 bias、ReLU、转回 NCHW
 *
 * 中间量 mid 从头到尾待在 L1，两个卷积之间没有 GM 往返 —— 那是这个融合的全部
 * 意义。量化后的特征图也只在 UB -> L1 走一趟，不落 GM。
 *
 * 两次转置
 * --------
 * x 是 NCHW，img2col 要的是 NC1HWC0；conv2 的 fixpipe 吐出来的是
 * [位置, 通道]，而 y 要 NCHW。两次都用 AscendC 的 Transpose
 * （TRANSPOSE_NCHW2NHWC / TRANSPOSE_NHWC2NCHW，dav_m510 上都实现了）。
 *
 * 都在 fp16 上做，这是硬约束不是偏好:实现里把 imageBlockNum = H*W*sizeof(T)/32
 * 当整数用，一段 r 行的 H*W = r*112，r*112*2/32 = r*7 恒为整数，而 int8 的
 * r*112/32 = r*3.5 只有偶数 r 才整除。所以先转置后量化。
 *
 * bias 走的两条不同的路
 * ---------------------
 *   bias1  int32，经 BT（C2）表进 L0C 当累加初值。加在累加器的量纲上，落在重量化
 *          和 conv1 的 ReLU 之前 —— 正好是 conv + bias -> relu。
 *   bias2  fp16，在向量侧加，落在 conv2 的反量化之后、ReLU 之前。它走不了 BT:
 *          那条路是在反量化之前按 int32 的量纲加，和「在 fp16 上累加 bias」不是
 *          同一个运算。
 *
 * 事件图里两处值得说的
 * --------------------
 * (1) 5102 有 FIX_V / V_FIX 这对硬件事件（kernel_event.h 里那个
 *     __NPU_ARCH__ == 5102 的 #if），收尾那步 fixpipe -> 向量的交接就靠它。
 *     但**没有 MTE3_FIX**，所以「MTE3 把 UB 搬空了，fixpipe 可以覆写」没法直接
 *     表达。绕法是让转置的目标缓冲 YCOL 去承担 MTE3 那一侧:FIX 只碰 YROW（和 V
 *     用 V_FIX 交接），MTE3 只碰 YCOL（和 V 用 MTE3_V 交接），两对都存在。
 * (2) UB 的 A 相位（量化）和 B 相位（收尾）共用同一段地址，而它们之间同样缺一条
 *     MTE3 -> FIX 的边。conv1 和 conv2 的接缝上因此有一次 PipeBarrier<PIPE_ALL>。
 *     每个 band 一次，8 次;这里本来就有 midReady 这条硬依赖把流水拉直，代价有限。
 *     真要抠，可以用 MTE3->V->FIX 两跳代替，留给以后。
 *
 * M / K tiling
 * ------------
 *     conv1   L0A 卡住   5 个子块 {5,8,8,8,8} 行 x 9 个 K tile（32）= 45 条 mmad
 *     conv2   L0C 卡住   3 个子块 6 行      x 6 个 K tile（96）= 18 条 mmad
 * conv2 装不进一个 L0C:align16(M2)*COUT2 = 96,768 个 int32 = 387 KB，L0C 只有
 * 256 KB。所以 3 个子块是结构性的，不是可选项。
 *
 * 精确性:两个累加器都是 int32 且证明不会溢出，卷积内部没有舍入。全算子的舍入
 * 只有四处 —— 量化的乘和取整、conv1 的重量化、conv2 的反量化、fp16 的加 bias。
 * golden 把这四处都建模了，UT 必须逐位相等。
 */

#ifndef FUSED_CONV2D_IMPL_H
#define FUSED_CONV2D_IMPL_H

#include "fused_conv2d_tensorutils.h"
#include "fused_conv2d_geometry.h"

namespace FusedConv2d {

// NCHW -> NHWC，用底层的 16x16 vnchwconv 手写。
//
// 为什么不用高阶的 Transpose(TRANSPOSE_NCHW2NHWC):它在这颗芯片上产出的是没写过
// 的内存 —— 实测 qnhwc[0] 拿到的是别的位置的 x 值，qnhwc[1] 直接超出输入取值范围。
// 换成 TBuf::GetWithOffset 取张量之后依旧。底层这条每个参数都能自己算清楚，而且
// 不需要 sharedTmpBuffer。
//
// 源 qsrc 是 [CI][segPos]（通道在外），目的 qnhwc 是 [segPos][CI]。一次 vnchwconv
// 转一个 16x16 块:
//   srcList[i] = &src[(16g + i) * segPos + p0]   通道 16g+i 的 16 个连续位置
//   dstList[j] = &dst[(p0 + j) * CI + 16g]       位置 p0+j 的 16 个连续通道
// repeat 沿位置方向走:源前进 16 个 half（1 个 32 B 块），目的前进 16*CI 个 half。
// CI = 32 所以只有两个通道组，每组一条指令。
__aicore__ inline void TransNchw2Nhwc(LocalTensor<XT> dst, LocalTensor<XT> src, int rows)
{
    constexpr int FRAC = 16;
    const int segPos = rows * WI;
    LocalTensor<XT> srcList[FRAC];
    LocalTensor<XT> dstList[FRAC];
    TransDataTo5HDParams p;
    p.dstHighHalf = false;
    p.srcHighHalf = false;
    p.repeatTimes = (uint8_t)(segPos / FRAC);
    p.dstRepStride = (uint16_t)(FRAC * CI * (int)sizeof(XT) / 32); // 32 个块
    p.srcRepStride = (uint16_t)(FRAC * (int)sizeof(XT) / 32);      // 1 个块
    for (int g = 0; g < CI / FRAC; ++g) {
        for (int i = 0; i < FRAC; ++i) {
            srcList[i] = src[(g * FRAC + i) * segPos];
            dstList[i] = dst[i * CI + g * FRAC];
        }
        TransDataTo5HD<XT>(dstList, srcList, p);
    }
}

// 见 geometry.h 里 FC2D_MBARRIER 那段。
__aicore__ inline void MmadBarrier()
{
#if FC2D_MBARRIER
    PipeBarrier<PIPE_M>();
#endif
}

__aicore__ inline void FusedConv2dKernel(GM_ADDR x_, GM_ADDR qs_, GM_ADDR w1_, GM_ADDR b1_, GM_ADDR s1_, GM_ADDR w2_,
                                         GM_ADDR b2_, GM_ADDR s2_, GM_ADDR y_, uint32_t chunksPerCore,
                                         uint32_t chunkTotal)
{
    TPipe pipe;

    // ---- L1 / L0 侧的事件（和上一版同构）----
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE0> l1Free0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0> l1Ready0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0B> l1Ready0b;
    // fm 的 L1 缓冲现在是 MTE3 写的（UB -> L1），不再是 MTE2，所以这一对换了边。
    SEvent<PIPE_MTE1, PIPE_MTE3, true, EVID_L1FREE1> l1Free1;
    SEvent<PIPE_MTE3, PIPE_MTE1, false, EVID_L1READY1> l1Ready1;
    SEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE0> l0Free0;
    SEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY0> l0Ready0;
    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE1_A, EVID_L0FREE1_B> l0Free1;
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY1_A, EVID_L0READY1_B> l0Ready1;
    SEvent<PIPE_M, PIPE_MTE1, true, EVID_L0BFREE> l0bFree;
    SEvent<PIPE_MTE1, PIPE_M, false, EVID_L0BREADY> l0bReady;
    SEvent<PIPE_FIX, PIPE_M, true, EVID_FIXFREE> fixFree;
    SEvent<PIPE_M, PIPE_FIX, false, EVID_FIXREADY> fixReady;
    SEvent<PIPE_MTE1, PIPE_FIX, true, EVID_MIDFREE> midFree;
    SEvent<PIPE_FIX, PIPE_MTE1, false, EVID_MIDREADY> midReady;

    // ---- 向量侧的事件 ----
    // A 相位（量化）:MTE2 灌进 UB -> V 转置/量化 -> MTE3 搬进 L1 -> 下一段可以复用 UB
    SEvent<PIPE_MTE3, PIPE_MTE2, true, 0> ubFree;
    SEvent<PIPE_MTE2, PIPE_V, false, 0> ubReady;
    SEvent<PIPE_V, PIPE_MTE3, false, 0> ubQuantDone;

    GlobalTensor<XT> x;
    x.SetGlobalBuffer((__gm__ XT*)x_);
    GlobalTensor<QScaleT> qs;
    qs.SetGlobalBuffer((__gm__ QScaleT*)qs_);
    GlobalTensor<WtT> w1;
    w1.SetGlobalBuffer((__gm__ WtT*)w1_);
    GlobalTensor<Bias1T> b1;
    b1.SetGlobalBuffer((__gm__ Bias1T*)b1_);
    GlobalTensor<ScaleT> s1;
    s1.SetGlobalBuffer((__gm__ ScaleT*)s1_);
    GlobalTensor<WtT> w2;
    w2.SetGlobalBuffer((__gm__ WtT*)w2_);
    GlobalTensor<Bias2T> b2;
    b2.SetGlobalBuffer((__gm__ Bias2T*)b2_);
    GlobalTensor<ScaleT> s2;
    s2.SetGlobalBuffer((__gm__ ScaleT*)s2_);
    GlobalTensor<OutT> y;
    y.SetGlobalBuffer((__gm__ OutT*)y_);

    // 全部按编译期字节地址直接构造，零次 TPipe::InitBuffer。地址表和「不重叠 /
    // 不越界 / 对齐」的 static_assert 都在 geometry.h 里。
    LocalTensor<FmT> fm = TensorAt<TPosition::A1, FmT>(FM_L1_ADDR, FM_L1_ELEMS);
    LocalTensor<MidT> mid = TensorAt<TPosition::A1, MidT>(MID_L1_ADDR, MID_L1_ELEMS);
    LocalTensor<WtT> w1l1 = TensorAt<TPosition::A1, WtT>(W1_L1_ADDR, W1_L1_ELEMS);
    LocalTensor<WtT> w2l1 = TensorAt<TPosition::A1, WtT>(W2_L1_ADDR, W2_L1_ELEMS);
    LocalTensor<ScaleT> s1l1 = TensorAt<TPosition::A1, ScaleT>(S1_L1_ADDR, S1_L1_ELEMS);
    LocalTensor<ScaleT> s2l1 = TensorAt<TPosition::A1, ScaleT>(S2_L1_ADDR, S2_L1_ELEMS);
    LocalTensor<Bias1T> b1l1 = TensorAt<TPosition::A1, Bias1T>(B1_L1_ADDR, B1_L1_ELEMS);
    LocalTensor<Bias2T> b2l1 = TensorAt<TPosition::A1, Bias2T>(B2_L1_ADDR, B2_L1_ELEMS);

    DBuff<FmT, TPosition::A2> l0a;
    l0a.InitAt(L0A_S0_ADDR, L0A_SLOT_ELEMS);
    LocalTensor<WtT> l0b = TensorAt<TPosition::B2, WtT>(L0B_ADDR, L0B_FULL_ELEMS);
    LocalTensor<AccT> l0c = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, L0C_SHARED_ELEMS);
    DBuff<Bias1T, TPosition::C2> bt;
    bt.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);

    // UB 和 L1/L0 不一样:**必须**经 TPipe 注册，不能像上面那样按裸字节地址构造。
    // CPU 仿真里 UB 张量走的是一条带校验的 CreateTensor 路径（长度不是 32 的倍数
    // 会直接 SIGABRT，实测过），裸地址构出来的张量没有真实落点，一读就 SIGSEGV。
    // 所以这里申一整块 UB，再按 geometry.h 里那张编译期偏移表切 —— 地址规划还是
    // 编译期的，只是落点由 TPipe 给。
    // UB 走 TPipe 注册（裸地址构出来的 UB 张量在仿真里没有落点），而且每个子缓冲
    // 用 TBuf::GetWithOffset 取 —— 不是自己 ub[off].ReinterpretCast<T>() 切。
    // 手工切出来的张量当目的地能用，当多操作数指令（Add / Transpose / UB->UB
    // DataCopy）的第二操作数就静默失效，实测过。
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, UB_END_ADDR);
    LocalTensor<XT> qsrc = ubBuf.GetWithOffset<XT>(UB_QSRC_BYTES / (int)sizeof(XT), UB_QSRC_ADDR);
    LocalTensor<XT> qnhwc = ubBuf.GetWithOffset<XT>(UB_QNHWC_BYTES / (int)sizeof(XT), UB_QNHWC_ADDR);
    LocalTensor<FmT> qi8 = ubBuf.GetWithOffset<FmT>(UB_QI8_BYTES, UB_QI8_ADDR);

    // ---- 前缀：权重、bias1、两张量化表、bias2、量化 scale ----
    l1Free0.wait();
    // FRACTAL_Z 直接连续拷贝 —— 它展平之后就是 L0B 要的 NZ 块，没有格式转换。
    GM2L1(w1l1, w1, 1, W1_L1_ELEMS * (int)sizeof(WtT) / 32, 0, 0);
    // 256 B，正好 8 个 32 B 块，不需要字节粒度的 DataCopyPad。
    GM2L1(b1l1, b1, 1, COUT1 * (int)sizeof(Bias1T) / 32, 0, 0);
    GM2L1(b2l1, b2, 1, COUT2 * (int)sizeof(Bias2T) / 32, 0, 0);
    GM2L1(s1l1, s1, 1, S1_L1_ELEMS * (int)sizeof(ScaleT) / 32, 0, 0);
    GM2L1(s2l1, s2, 1, S2_L1_ELEMS * (int)sizeof(ScaleT) / 32, 0, 0);
    l1Ready0.set();
    l1Ready0.wait();

    l0Free0.wait();
    L1_TO_BT(bt.get(0), b1l1, COUT1);
    L1_TO_BT(bt.get(1), b2l1, COUT2);
    l0Ready0.set();
    l0Ready0.wait();


    // 两张量化表由 FIX 流水通过 AscendC 自己的 L1 -> FB 拷贝去读，而这个事件集里
    // 没有 MTE2 -> FIX 的硬件事件。一次全排空是最便宜也最不含糊的办法。
    PipeBarrier<PIPE_ALL>();

    // 量化 scale 是个标量，直接从 GM 上标量读 —— 不搬进 UB。原来那条
    // DataCopyPad 要在一个只有 4 字节的 GM 缓冲上做字节粒度取数，是个多余的
    // 越界风险。kernel 把它窄化成 half 之后再乘（Muls<half>），golden 做同样的
    // 窄化，所以主机和设备乘的是同一个数，逐位可对。
    const half qScaleH = (half)qs.GetValue(0);

    int cLo = (int)chunksPerCore * (int)GetBlockIdx();
    int cHi = Min((int)chunkTotal, (int)chunksPerCore * ((int)GetBlockIdx() + 1));

    // L0A 双缓冲槽，每次 l0Free1.wait() 推进一格。见上一版那段长注释:用运行计数
    // 而不是 tile 下标，是为了让「wait 用的 flag」和「wait 拿到的 buffer」按构造
    // 对齐 —— 每个 chunk 推进 45 + 18 = 63 次，是奇数，正是老写法会错的那种情形。
    int l0Slot = 0;

    for (int chunk = cLo; chunk < cHi; ++chunk) {
        if (chunk > cLo) {
            PipeBarrier<PIPE_ALL>();
        }

        // ---- 这个 band 的两个窗口，以及它们各自的 pad ----
        // conv2 侧:aRaw + MID_ROWS = 2*HB*(chunk+1) <= HO1，最后一个 band 取等号
        // （geometry.h 有 static_assert），所以 padB2 恒 0、mStartPt 恒 0。
        int aRaw = STRIDE2 * HB * chunk - PAD;
        int a = Max(0, aRaw);
        int padT2 = a - aRaw; // 1 on chunk 0, else 0
        // conv1 侧两头都可能钳，所以 xRows 和 padB1 是运行期的。
        int bRow = Max(0, a - PAD);
        int padT1 = bRow - (a - PAD);           // 1 on chunk 0, else 0
        int xEnd = Min(HI, a + MID_ROWS + PAD); // exclusive
        int xRows = xEnd - bRow;                // 38 / 39 / 38
        int padB1 = a + MID_ROWS + PAD - xEnd;  // 0 / 0 / 1

        // ---- A 相位:把 x 的一段从 GM 灌进 UB、转置、量化，再搬进 L1 ----
        //
        // fmNeed(ct) = Min(xRows, CONV1_FM_ROWS[ct] - padT1)。表是按中间 band 打的;
        // chunk 0 有一行虚拟上 pad 少要一行，最后一个 band 的第 39 行是 padBottom
        // 被 xRows 截掉。三种情况下都严格递增，也都不超过 FM_SEG_ROWS_MAX 行。
        int fmDone = 0;
        l1Free1.wait();

        // 首段。剩下四段在下面的 ct 循环里边算边灌 —— conv1 一开工，它们就在
        // 后台走。串行前缀因此只有 6 或 7 行 x（21~25 KB），不是整窗的 136 KB。
        {
            const int fmNext = Min(xRows, CONV1_FM_ROWS[0] - padT1);
            const int segPos = (fmNext - fmDone) * WI;

            ubFree.wait();
            // x 是 NCHW:通道 c 的这一段行是连续的 segPos 个 half，通道之间隔着
            // (PLANE_IN - segPos) 个。一条指令搬完 CI 个通道。
            GM2UB(qsrc, x[(bRow + fmDone) * WI], CI, segPos * (int)sizeof(XT) / 32,
                  (PLANE_IN - segPos) * (int)sizeof(XT) / 32, 0);
            ubReady.set();

            ubReady.wait();
            // NCHW -> NHWC。Cin = 32 = 一个 C0，所以 NHWC 就是 img2col 要的 NC1HWC0。
            TransNchw2Nhwc(qnhwc, qsrc, fmNext - fmDone);
            PipeBarrier<PIPE_V>();
            Muls(qnhwc, qnhwc, qScaleH, segPos * CI);
            PipeBarrier<PIPE_V>();
            // CAST_RINT = round-half-to-even + 饱和到 [-128, 127]。
            Cast(qi8, qnhwc, RoundMode::CAST_RINT, segPos * CI);
            ubQuantDone.set();

            ubQuantDone.wait();
            UB2L1(fm[fmDone * WI * C0], qi8, 1, segPos * C0 / 32, 0, 0);
            ubFree.set();
            l1Ready1.set();

            fmDone = fmNext;
        }

        // w2 排在 fm 首段之后:conv1 一旦开工，这 55,296 B 就在后台走。
        GM2L1(w2l1, w2, 1, W2_L1_ELEMS * (int)sizeof(WtT) / 32, 0, 0);
        l1Ready0b.set();

        midFree.wait();

        l0bFree.wait();
        L0NZ2NZ(l0b, w1l1, COUT1, K1, COUT1, K1);
        l0bReady.set();
        l0bReady.wait();

        for (int rep1 = 0; rep1 < REP1; ++rep1) { // FC2D_PROBE==1 时跑两遍
        for (int ct = 0; ct < CONV1_M_TILES; ++ct) {
            // 子块排布查表:5 / 8 / 8 / 8 / 8。Wo1 = 112 = 7*16，所以 rows*WO1 对
            // 任意行数都 16 对齐。
            const int rowsCt = CONV1_TILE_ROWS[ct];
            const int mCt = rowsCt * WO1;
            const int m0_1 = CONV1_TILE_ROW0[ct] * WO1;

            // 等本子块要的 fm 行到位，然后立刻把下一段发出去。
            // 账:set 5 次（首段 1 + 循环里 4），wait 5 次。rep1 > 0（探针）时 fm 早
            // 就全在 L1 了，一次都不能再做，否则 wait 10 次 / set 5 次直接死锁。
            if (rep1 == 0) {
                l1Ready1.wait();
                if (ct + 1 < CONV1_M_TILES) {
                    const int fmNext = Min(xRows, CONV1_FM_ROWS[ct + 1] - padT1);
                    const int segRows = fmNext - fmDone;
                    const int segPos = segRows * WI;

                    ubFree.wait();
                    GM2UB(qsrc, x[(bRow + fmDone) * WI], CI, segPos * (int)sizeof(XT) / 32,
                          (PLANE_IN - segPos) * (int)sizeof(XT) / 32, 0);
                    ubReady.set();

                    ubReady.wait();
                    TransNchw2Nhwc(qnhwc, qsrc, segRows);
                    PipeBarrier<PIPE_V>();
                    Muls(qnhwc, qnhwc, qScaleH, segPos * CI);
                    PipeBarrier<PIPE_V>();
                    Cast(qi8, qnhwc, RoundMode::CAST_RINT, segPos * CI);
                    ubQuantDone.set();

                    ubQuantDone.wait();
                    UB2L1(fm[fmDone * WI * C0], qi8, 1, segPos * C0 / 32, 0, 0);
                    ubFree.set();
                    l1Ready1.set();

                    fmDone = fmNext;
                }
            }
            for (int g = 0; g < TILES1; ++g) {
                int k0 = g * TILE_K1;
                // `ct > 0 || g > 0`，不是 `g > 0`。写成后者的话每进一个 ct 就欠
                // 一个信用，到第三个子块就把 preset 的 2 个耗尽，MTE1 流水永久挂死
                // ——8 个核整齐地停在同一条指令上，表现为 aicore timeout 而不是任何
                // 访存异常。CPU 仿真里是隐形的:功能模型不真按 flag 阻塞。
                if (rep1 > 0 || ct > 0 || g > 0) {
                    l0Free1.set();
                }
                l0Free1.wait();
                int sl = l0Slot++;
                // l1H 传 xRows（本 band 实际灌进来的行数），不是 XROWS；下边界缺的
                // 那一行由 padB1 补。只有 C1 == 1 才允许这样传 —— 多 strip 时 l1H
                // 还兼作 strip 间距。TILE_K1 = 32 = 一个 C0 fractal，一条 load3d。
                L12L0A_IMG2COL(l0a.get(sl), fm, xRows, WI, CI, KH, KW, PAD, PAD, padT1, padB1, STRIDE1, STRIDE1, 1, 1,
                               k0, m0_1, TILE_K1, mCt);
                l0Ready1.set();
                l0Ready1.wait();
                if (g == 0) {
                    // 每个子块都要自己的 bias 初始化:它们是各自独立的一次累加。
                    fixFree.wait();
                    MMAD_BIAS(l0c, l0a.get(sl), l0b[k0 * COUT1], bt.get(0), mCt, TILE_K1, COUT1);
                } else {
                    MMAD(l0c, l0a.get(sl), l0b[k0 * COUT1], mCt, TILE_K1, COUT1, false);
                }
                MmadBarrier();
            }

            // ---- 融合点：int32 L0C -> 逐通道重量化 + ReLU -> int8 L1 ----
            // reluEn = true。硬件把 relu 做在量化之后，golden 做在量化之后，两者
            // 和「先 relu 后量化」逐位相同（scale1 > 0、offset 为 0）。
            fixReady.set();
            fixReady.wait();
            L0C2L1_VREQ8(mid[CONV1_TILE_ROW0[ct] * WO1 * C0], l0c, s1l1, mCt, COUT1, M1, mCt, true);
            fixFree.set();
        }
        } // rep1

        midReady.set();
        midReady.wait();

        l1Ready0b.wait();
        l0bFree.set();
        l0bFree.wait();
        L0NZ2NZ(l0b, w2l1, COUT2, K2, COUT2, K2);
        l0bReady.set();
        l0bReady.wait();

        // ---- conv2 + 收尾 ----
        for (int rep2 = 0; rep2 < REP2; ++rep2) { // FC2D_PROBE==2 时跑两遍
        for (int q = 0; q < CONV2_M_TILES; ++q) {
            const int rowsQ = CONV2_TILE_ROWS[q];
            const int mQ = rowsQ * WO2;
            const int mOff = CONV2_TILE_ROW0[q] * WO2;
        for (int t = 0; t < TILES2; ++t) {
            int k0 = t * TILE_K2;
            l0Free1.set();
            l0Free1.wait();
            int sl = l0Slot++;
            // mStartPt 就是 mOff:这个 band 的第一行 conv2 输出总是落在虚拟图像的
            // 第 0 行（见上面 aRaw 那段），没有额外起点偏移。padB2 恒 0。
            // TILE_K2 = 96 = 三个 C0 fractal，发三条 load3d。
            L12L0A_IMG2COL(l0a.get(sl), mid, MID_ROWS, WO1, COUT1, KH, KW, PAD, PAD, padT2, 0, STRIDE2, STRIDE2, 1, 1,
                           k0, mOff, TILE_K2, mQ);
            l0Ready1.set();
            l0Ready1.wait();
            if (t == 0) {
                // bias2 经 BT 的槽 1 进 L0C 当累加初值 —— 和 conv1 同构。
                fixFree.wait();
                MMAD_BIAS(l0c, l0a.get(sl), l0b[k0 * COUT2], bt.get(1), mQ, TILE_K2, COUT2);
            } else {
                MMAD(l0c, l0a.get(sl), l0b[k0 * COUT2], mQ, TILE_K2, COUT2, false);
            }
            MmadBarrier();
        }
            // ---- 收尾:一条 fixpipe 直接到 GM，NCHW，不碰 UB ----
            //
            // COLUMN_MAJOR 写出来是 dst[n][m] = [通道, 位置]，行距传 Ho2*Wo2，
            // 那就是 NCHW。bias2 已经在 L0C 里（BT 槽 1），reluEn 让硬件在反量化
            // 之后随路做 relu。于是 conv2 的收尾没有任何向量指令。
            fixReady.set();
            fixReady.wait();
            L0C2GM_NZ2DN_VDEQF16(y[(HB * chunk + CONV2_TILE_ROW0[q]) * WO2], l0c, s2l1, mQ, COUT2, HO2 * WO2, mQ,
                                 true);
            fixFree.set();
        }
        } // rep2

        midFree.set();
        l1Free1.set();
        l0Free1.set();
        l0bFree.set();
    }

    l1Free0.set();
    l0Free0.set();
}

} // namespace FusedConv2d

#endif // FUSED_CONV2D_IMPL_H
