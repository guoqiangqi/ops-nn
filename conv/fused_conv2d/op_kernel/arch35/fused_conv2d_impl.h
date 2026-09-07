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

// NCHW -> NC1HWC0 不再由向量单元做。上一版这里是一段手写的 16x16 vnchwconv
// （TransDataTo5HD），因为高阶 Transpose 在这颗芯片上返回未写内存。现在整段
// 删掉了：MTE2 的 Dn2Nz 在 GM->L1 的路上就把排布做好了，见 GM2L1_DN2NZ。

// 见 geometry.h 里 FC2D_MBARRIER 那段。
__aicore__ inline void MmadBarrier()
{
#if FC2D_MBARRIER
    PipeBarrier<PIPE_M>();
#endif
}

__aicore__ inline void FusedConv2dKernel(GM_ADDR x_, GM_ADDR w1_, GM_ADDR b1_, GM_ADDR w2_, GM_ADDR b2_,
                                         GM_ADDR y_, uint32_t chunksPerCore, uint32_t chunkTotal,
                                         uint8_t fixedShift1, uint8_t fixedShift2, bool hasBias1, bool hasBias2,
                                         bool relu1, bool relu2, uint64_t quantScale1, uint64_t quantScale2)
{
    TPipe pipe;
    (void)pipe; // 不再需要 UB，留着只是因为框架要求 kernel 里有一个

    // ---- L1 / L0 侧的事件（和上一版同构）----
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE0> l1Free0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0> l1Ready0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0B> l1Ready0b;
    // fm 的 L1 缓冲又变回 MTE2 写的（GM -> L1 的 Dn2Nz），所以这一对换回来。
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE1> l1Free1;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY1> l1Ready1;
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

    // 向量侧的事件没有了 —— 这一版一条向量指令都不发。

    GlobalTensor<XT> x;
    x.SetGlobalBuffer((__gm__ XT*)x_);
    GlobalTensor<WtT> w1;
    w1.SetGlobalBuffer((__gm__ WtT*)w1_);
    GlobalTensor<Bias1T> b1;
    b1.SetGlobalBuffer((__gm__ Bias1T*)b1_);
    GlobalTensor<WtT> w2;
    w2.SetGlobalBuffer((__gm__ WtT*)w2_);
    GlobalTensor<Bias2T> b2;
    b2.SetGlobalBuffer((__gm__ Bias2T*)b2_);
    GlobalTensor<OutT> y;
    y.SetGlobalBuffer((__gm__ OutT*)y_);

    // 定点定标的三个方向。进 cube 用原值，出 cube（fixpipe）和灌 bias（BT）用补值。
    //   conv2d_small_kernel.h:354   mp.fixShiftVal = fixedShiftValue
    //   conv2d_small_kernel.h:937   cp.fixShiftVal = 58 - fixedShiftValue   (L1->BT)
    //   conv2d_small_kernel.h:1111  fp.fixShiftVal = 58 - fixedShiftValue   (fixpipe)
    // 写反了不报错，只是数值差一个 2 的幂 —— 这是这一版最容易静默出错的地方。
    const uint8_t fixShiftIn1 = fixedShift1;
    const uint8_t fixShiftIn2 = fixedShift2;
    // 下面两个补值只有 fp16 定点通路用得上。int8 通路的缩放走 REQ8 的 deqScalar，
    // 而 int8 的 mmad（s8s8->s32）根本不看 fixShiftVal —— MmadCal 的通用分支把它
    // 写死成 0，所以传下去也是无害的。
    const uint8_t fixShiftOut1 = (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)fixedShift1);
    const uint8_t fixShiftOut2 = (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)fixedShift2);

    // 全部按编译期字节地址直接构造，零次 TPipe::InitBuffer。地址表和「不重叠 /
    // 不越界 / 对齐」的 static_assert 都在 geometry.h 里。
    LocalTensor<FmT> fm = TensorAt<TPosition::A1, FmT>(FM_L1_ADDR, FM_L1_ELEMS);
    LocalTensor<MidT> mid = TensorAt<TPosition::A1, MidT>(MID_L1_ADDR, MID_L1_ELEMS);
    LocalTensor<WtT> w1l1 = TensorAt<TPosition::A1, WtT>(W1_L1_ADDR, W1_L1_ELEMS);
    LocalTensor<WtT> w2l1 = TensorAt<TPosition::A1, WtT>(W2_L1_ADDR, W2_L1_ELEMS);
    LocalTensor<Bias1T> b1l1 = TensorAt<TPosition::A1, Bias1T>(B1_L1_ADDR, B1_L1_ELEMS);
    LocalTensor<Bias2T> b2l1 = TensorAt<TPosition::A1, Bias2T>(B2_L1_ADDR, B2_L1_ELEMS);

    DBuff<FmT, TPosition::A2> l0a;
    l0a.InitAt(L0A_S0_ADDR, L0A_SLOT_ELEMS);
    LocalTensor<WtT> l0b = TensorAt<TPosition::B2, WtT>(L0B_ADDR, L0B_FULL_ELEMS);
    LocalTensor<AccT> l0c = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, L0C_SHARED_ELEMS);
    // BT 的**目的类型必须是 int32_t**，源是 fp16 的 bias —— 不能两边都写 half。
    //
    // kernel_operator_data_copy_intf_impl.h:465 里，5102 只有
    //     dst = int32_t  且  src ∈ {half, bfloat16, float}
    // 这一条走 isEnableConv = 2；而 dav_m510/kernel_operator_data_copy_impl.h:201
    // 的 CopyCbufToBt **只在 convControl == 2 时转发 fixVal**，其余情况一律传 0。
    // 写成 DBuff<half> 会落到「同类型」分支，isEnableConv = 0，定点定标被**静默
    // 丢掉** —— bias 摆错二进制小数点，不报任何错。
    //
    // 顺带也修好了长度：L1_TO_BT 的 oneDataLen 按 sizeof(TDst)==sizeof(TSrc) 判
    // 「一个 C2 槽还是两个」。half->half 会误取 2，lenBurst 算成 8 块(256 B)，是
    // 64 个 half(128 B)的两倍；int32<-half 取 1，得到正确的 4 块。
    DBuff<int32_t, TPosition::C2> bt;
    bt.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);

    // 不再申请 UB。上一版这里有一大段解释「UB 必须经 TPipe 注册、子缓冲要用
    // GetWithOffset」的注释 —— 那些结论仍然成立，只是这一版用不上了。

    // ---- 前缀：两套权重 + 两个 fp16 bias ----
    // 定点场景不需要量化表：fixpipe 的 deqScalar 恒为 FLOAT_ONE_FIXED_POINT，
    // 缩放全由 fixShiftVal 完成。上一版的 s1 / s2 两张 uint64 表已删。
    l1Free0.wait();
    // FRACTAL_Z 直接连续拷贝 —— 它展平之后就是 L0B 要的 NZ 块，没有格式转换。
    GM2L1(w1l1, w1, 1, W1_L1_ELEMS * (int)sizeof(WtT) / 32, 0, 0);
    // 256 B，正好 8 个 32 B 块，不需要字节粒度的 DataCopyPad。
    // fp16 bias：64*2 = 128 B = 4 块，96*2 = 192 B = 6 块，都整除 32。
    // bias 是可选的。不带 bias 时这两条搬运和下面的 L1->BT 都不发 —— 累加初值
    // 改由 mmad 的 cmatrixInitVal 清零提供（见下面 g == 0 那一支）。
    if (hasBias1) {
        GM2L1(b1l1, b1, 1, COUT1 * (int)sizeof(BiasT) / 32, 0, 0);
    }
    if (hasBias2) {
        GM2L1(b2l1, b2, 1, COUT2 * (int)sizeof(BiasT) / 32, 0, 0);
    }
    l1Ready0.set();
    l1Ready0.wait();

    l0Free0.wait();
    // bias 必须和乘积摆在同一个二进制小数点上 —— 传补值，和 fixpipe 一致。
    // 这一条写反了不报错，只是 bias 加错量级（conv_instr_impl.h:115 的形式）。
    if (hasBias1) {
        L1_TO_BT(bt.get(0), b1l1, COUT1, fixShiftOut1);
    }
    if (hasBias2) {
        L1_TO_BT(bt.get(1), b2l1, COUT2, fixShiftOut2);
    }
    l0Ready0.set();
    l0Ready0.wait();


    // 两张量化表由 FIX 流水通过 AscendC 自己的 L1 -> FB 拷贝去读，而这个事件集里
    // 没有 MTE2 -> FIX 的硬件事件。一次全排空是最便宜也最不含糊的办法。
    PipeBarrier<PIPE_ALL>();

    // 进 cube 用原值，出 cube（fixpipe）和灌 bias（BT）用补值。三处方向不一样，
    // 写反了只是数值不对、不报任何错。见 geometry.h 里 FIX_SHIFT_LEN_A16W16 那段。

    // 分带范围。走哪条由 FC2D_KERNEL_OWNS_CHUNKS 决定（定义在
    // fused_conv2d_shape.h，默认 1 = 穿刺期的临时路径，交付前置 0）。
    //
    // 背景：HB 是 kernel 侧的编译期常量，NCHUNK = HO2/HB 完全由它决定。让 host
    // 再算一遍同一个数，就有了两份可以各自漂移的真相 —— 上一次 kernel 改成
    // HB=6、tiling 还留着 HB=18，tiling 发下 chunkTotal=8 / chunksPerCore=1，
    // 每个核只跑了 1 个 chunk，输出正好只写了 1/3，上板才发现。
    int cLo;
    int cHi;
#if FC2D_KERNEL_OWNS_CHUNKS
    // 临时路径：kernel 自己推。host 只需要把 blockDim 发对，而
    // blockDim = min(aicNum, NCHUNK) 在 HB=18(NCHUNK=8) 和 HB=6(NCHUNK=24) 下
    // 都是 8，所以拿按旧 HB 编出来的 tiling 也能覆盖全部 chunk。
    {
        const int nBlocks = (int)GetBlockNum();
        const int perCore = (NCHUNK + nBlocks - 1) / nBlocks;
        cLo = perCore * (int)GetBlockIdx();
        cHi = Min(NCHUNK, perCore * ((int)GetBlockIdx() + 1));
    }
    (void)chunksPerCore;
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    // 仿真下把 host / device 不一致喊出来。真机上不做：kernel 已经自洽，为一条
    // 打印去踩 GM 不值得。
    if ((int)chunkTotal != NCHUNK) {
        printf("[fused-conv2d] 提示: tiling 的 chunkTotal=%d 与 kernel 的 NCHUNK=%d 不一致，"
               "当前按 kernel 自己的分带跑（FC2D_KERNEL_OWNS_CHUNKS=1）\n",
               (int)chunkTotal, NCHUNK);
    }
#else
    (void)chunkTotal;
#endif
#else
    // 正常路径（交付形态）：听 tiling 的。此时 host 的 HB 必须和
    // fused_conv2d_shape.h 一致，否则又会出现「只写一部分输出」。
    cLo = (int)chunksPerCore * (int)GetBlockIdx();
    cHi = Min((int)chunkTotal, (int)chunksPerCore * ((int)GetBlockIdx() + 1));
#endif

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

        // ---- A 相位：一条 Dn2Nz 把整个 band 从 GM(NCHW) 排进 L1(NC1HWC0) ----
        //
        // 上一版这里是「分 5 段灌 UB、转置、量化、再搬进 L1」，为的是让串行前缀
        // 短一点。现在整段没有了：MTE2 一条指令排完，向量单元完全不参与。
        //
        // nValue = xRows*WI 是通道内连续的位置数；dValue = CI 是通道数，它的源跨度
        // 是一整个通道平面 PLANE_IN。dstNzC0Stride 由包装内部取 = positions，正好
        // 让两条 C1 strip 相距 xRows*WI*C0 —— 和下面 img2col 传 l1H = xRows 自洽。
        l1Free1.wait();
        GM2L1_DN2NZ(fm, x[bRow * WI], CI, xRows * WI, PLANE_IN);
        l1Ready1.set();
        l1Ready1.wait();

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

            // fm 整块已经在 L1 里了（A 相位一条 Dn2Nz 搞定），这里不再有
            // 「边算边灌」的分段逻辑。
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
                    // 每个子块的第一条 mmad 负责给 L0C 定初值 —— 它们是各自独立的
                    // 一次累加，不能沿用上一个子块的残留。两条路：
                    //   带 bias  cmatrixSource = 1（C 取自 BT） + cmatrixInitVal = 0
                    //   不带     cmatrixSource = 0（C 取自 L0C） + cmatrixInitVal = 1（清零）
                    // 对照 conv/common/op_kernel/arch35/conv_iterate_impl.h:356 / :359。
                    // 漏掉任何一支都不报错，只是从上一个子块的残留上继续累加。
                    fixFree.wait();
                    if (hasBias1) {
                        MMAD_BIAS(l0c, l0a.get(sl), l0b[k0 * COUT1], bt.get(0), mCt, TILE_K1, COUT1, fixShiftIn1);
                    } else {
                        MMAD(l0c, l0a.get(sl), l0b[k0 * COUT1], mCt, TILE_K1, COUT1, /*cmatrixInitVal*/true,
                             fixShiftIn1);
                    }
                } else {
                    MMAD(l0c, l0a.get(sl), l0b[k0 * COUT1], mCt, TILE_K1, COUT1, false, fixShiftIn1);
                }
                MmadBarrier();
            }

            // ---- 融合点：int32 L0C -> 逐通道重量化 + ReLU -> int8 L1 ----
            // reluEn = true。硬件把 relu 做在量化之后，golden 做在量化之后，两者
            // 和「先 relu 后量化」逐位相同（scale1 > 0、offset 为 0）。
            fixReady.set();
            fixReady.wait();
            // 定点场景配的是标量 DEQF16，不是逐通道的 VDEQF16（conv_instr_impl.h:328
            // 的 isFixedPoint 分支）。逐通道的缩放折进 fp16 权重即可，不花代价。
            // 出来的 [COUT1/16][m][16] 正好是 conv2 的 img2col 要的 NC1HWC0。
            // 融合点。两条通路只在量化模式上分岔，寻址和 relu 完全一样。
            //   fp16  DEQF16，反缩放由 fixShiftVal 完成（deqScalar 被硬件忽略）
            //   int8  REQ8，标量重量化，缩放由属性给的 deqScalar 决定
            if constexpr (IS_FP16) {
                L0C2L1_DEQF16(mid[CONV1_TILE_ROW0[ct] * WO1 * C0], l0c, mCt, COUT1, M1, mCt, fixShiftOut1, relu1);
            } else {
                L0C2L1_REQ8(mid[CONV1_TILE_ROW0[ct] * WO1 * C0], l0c, mCt, COUT1, M1, mCt, quantScale1, relu1);
            }
            fixFree.set();
        }
        } // rep1

        midReady.set();
        midReady.wait();

        l1Ready0b.wait();

        // ---- conv2 + 收尾 ----
        for (int rep2 = 0; rep2 < REP2; ++rep2) { // FC2D_PROBE==2 时跑两遍
        for (int q = 0; q < CONV2_M_TILES; ++q) {
            const int rowsQ = CONV2_TILE_ROWS[q];
            const int mQ = rowsQ * WO2;
            const int mOff = CONV2_TILE_ROW0[q] * WO2;
        // fp16 的 w2 整套 110,592 B 装不进 64 KB 的 L0B（int8 时 55,296 B 装得下），
        // 所以按 K 切两半，每半 96*288*2 = 55,296 B。代价是每个 M 子块要重灌两次
        // L0B —— 每 chunk 多 6 次 x 55,296 B 的 MTE1。要省掉它得让 hc 循环在 q 外面，
        // 那样每个 q 都要留一块 L0C，3 块 = 387 KB > 256 KB，放不下。
        for (int hc = 0; hc < L0B2_CHUNKS; ++hc) {
        l0bFree.set();
        l0bFree.wait();
        L0NZ2NZ(l0b, w2l1[hc * L0B2_CHUNK_K * COUT2], COUT2, L0B2_CHUNK_K, COUT2, L0B2_CHUNK_K);
        l0bReady.set();
        l0bReady.wait();
        for (int t = 0; t < TILES2_PER_CHUNK; ++t) {
            const int kLocal = t * TILE_K2;              // L0B 里的偏移（本半之内）
            const int k0 = hc * L0B2_CHUNK_K + kLocal;   // 全局 K 偏移，给 img2col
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
            if (hc == 0 && t == 0) {
                // bias2 经 BT 的槽 1 进 L0C 当累加初值 —— 和 conv1 同构。整个 K
                // 只能初始化一次，所以条件是 hc == 0 && t == 0，不是 t == 0。
                fixFree.wait();
                if (hasBias2) {
                    MMAD_BIAS(l0c, l0a.get(sl), l0b[kLocal * COUT2], bt.get(1), mQ, TILE_K2, COUT2, fixShiftIn2);
                } else {
                    MMAD(l0c, l0a.get(sl), l0b[kLocal * COUT2], mQ, TILE_K2, COUT2, /*cmatrixInitVal*/true,
                         fixShiftIn2);
                }
            } else {
                MMAD(l0c, l0a.get(sl), l0b[kLocal * COUT2], mQ, TILE_K2, COUT2, false, fixShiftIn2);
            }
            MmadBarrier();
        }
        }
            // ---- 收尾:一条 fixpipe 直接到 GM，NCHW，不碰 UB ----
            //
            // COLUMN_MAJOR 写出来是 dst[n][m] = [通道, 位置]，行距传 Ho2*Wo2，
            // 那就是 NCHW。bias2 已经在 L0C 里（BT 槽 1），reluEn 让硬件在反量化
            // 之后随路做 relu。于是 conv2 的收尾没有任何向量指令。
            fixReady.set();
            fixReady.wait();
            // 两条通路都写 NCHW（COLUMN_MAJOR）。int8 那条特意没有沿用旧版的
            // ROW_MAJOR/NHWC —— 一个算子的输出排布随 dtype 变，调用方迟早踩坑。
            if constexpr (IS_FP16) {
                L0C2GM_NZ2DN_DEQF16(y[(HB * chunk + CONV2_TILE_ROW0[q]) * WO2], l0c, mQ, COUT2, HO2 * WO2, mQ,
                                    fixShiftOut2, relu2);
            } else {
                L0C2GM_NZ2DN_REQ8(y[(HB * chunk + CONV2_TILE_ROW0[q]) * WO2], l0c, mQ, COUT2, HO2 * WO2, mQ,
                                  quantScale2, relu2);
            }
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
