/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_IMPL_H
#define FUSED_MULTI_CONV2D_IMPL_H

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
#error \
    "fused_multi_conv2d is MC62-only: this header requires __NPU_ARCH__ == 5102 (device arch dav-510r2). Build with --soc=mc62."
#endif

#include <cstdint>

#include "fused_multi_conv2d_tensorutils.h"
#include "fused_multi_conv2d_geometry.h"

namespace FusedMultiConv2d {

namespace S = FusedMultiConv2dShape;

#ifndef DTYPE_X
#define DTYPE_X half
#endif

#ifndef DTYPE_FILTER1
#ifdef ORIG_DTYPE_FILTERS
template <int Code>
struct FilterTypeOf;
template <>
struct FilterTypeOf<DT_FLOAT16> {
    using T = half;
};
template <>
struct FilterTypeOf<DT_INT8> {
    using T = int8_t;
};
template <int Code>
using FilterTypeOfT = typename FilterTypeOf<Code>::T;
#define DTYPE_FILTER1 FilterTypeOfT<ORIG_DTYPE_FILTERS>
#else

#define DTYPE_FILTER1 DTYPE_X
#endif
#endif
#ifndef DTYPE_FILTER2
#define DTYPE_FILTER2 DTYPE_FILTER1
#endif
#ifndef DTYPE_Y
#define DTYPE_Y DTYPE_X
#endif

namespace geom_detail {
template <typename A, typename B>
struct SameT {
    static constexpr bool value = false;
};
template <typename A>
struct SameT<A, A> {
    static constexpr bool value = true;
};
template <bool C, typename T, typename F>
struct Choose {
    using type = T;
};
template <typename T, typename F>
struct Choose<false, T, F> {
    using type = F;
};
} // namespace geom_detail

template <typename X_, typename W_, typename Mid_, typename Y_>
struct Cfg {
    using XT = X_;
    using FmT = X_;
    using WtT = W_;
    using MidT = Mid_;
    using OutT = Y_;
    using AccT = int32_t;

    static constexpr bool INPUT_IS_FP16 = geom_detail::SameT<X_, half>::value;
    static constexpr bool WEIGHT_IS_FP16 = geom_detail::SameT<W_, half>::value;
    static constexpr bool MID_IS_FP16 = geom_detail::SameT<Mid_, half>::value;

    static constexpr bool BIAS_IS_FP16 = INPUT_IS_FP16 && WEIGHT_IS_FP16 && MID_IS_FP16;
    using BiasT = typename geom_detail::Choose<BIAS_IS_FP16, half, int32_t>::type;

    static constexpr int ELEM_BYTES = (int)sizeof(X_);
    static constexpr int WEIGHT_ELEM_BYTES = (int)sizeof(W_);
    static constexpr int MID_ELEM_BYTES = (int)sizeof(Mid_);
    static constexpr int BIAS_ELEM_BYTES = (int)sizeof(BiasT);
    static constexpr int L0A1_SLOT_ELEMS = S::L0A_SLOT_BYTES / ELEM_BYTES;
    static constexpr int L0A2_SLOT_ELEMS = S::L0A_SLOT_BYTES / MID_ELEM_BYTES;

    static constexpr bool OUT_IS_FP16 = geom_detail::SameT<Y_, half>::value;
    static constexpr bool NEEDS_Q1_TABLE = !MID_IS_FP16;
    static constexpr bool NEEDS_Q2_TABLE = !OUT_IS_FP16;

    static constexpr bool NEEDS_DEQ_TABLE = OUT_IS_FP16 && !MID_IS_FP16;
    static constexpr bool CONV1_USES_FIX_SHIFT = INPUT_IS_FP16;
    static constexpr bool CONV2_USES_FIX_SHIFT = MID_IS_FP16;

    static_assert(INPUT_IS_FP16 || geom_detail::SameT<X_, int8_t>::value, "入口只有两种：fp16 定点，或 int8 量化");
    static_assert(WEIGHT_IS_FP16 || geom_detail::SameT<W_, int8_t>::value, "权重只有两种：fp16 或 int8");
    static_assert(MID_IS_FP16 || geom_detail::SameT<Mid_, int8_t>::value, "中间结果只有两种：fp16 或 int8");
    static_assert(OUT_IS_FP16 || geom_detail::SameT<Y_, int8_t>::value, "出口只有两种：fp16 或 int8");
    static_assert(geom_detail::SameT<W_, Mid_>::value, "filter2 dtype must match the fused mid dtype");
    static_assert(!(MID_IS_FP16 && !OUT_IS_FP16), "fp16 conv2 input / int8 output is not implemented");
};

using DefaultCfg = Cfg<DTYPE_X, DTYPE_FILTER1, DTYPE_FILTER2, DTYPE_Y>;

using XT = DefaultCfg::XT;
using FmT = DefaultCfg::FmT;
using WtT = DefaultCfg::WtT;
using MidT = DefaultCfg::MidT;
using OutT = DefaultCfg::OutT;
using AccT = DefaultCfg::AccT;

using S::FIX_SHIFT_LEN_A16W16;

constexpr int L0A_BYTES = S::L0A_BYTES;
constexpr int BT_BYTES = S::BT_BYTES;

constexpr int L0A_SLOT_BYTES = S::L0A_SLOT_BYTES;
constexpr int L0A_SLOT_ELEMS = DefaultCfg::L0A1_SLOT_ELEMS;
constexpr int L0A_S0_ADDR = 0;
constexpr int L0A_S1_ADDR = L0A_S0_ADDR + L0A_SLOT_BYTES;
constexpr int L0B_ADDR = 0;
constexpr int L0C_ADDR = 0;

constexpr int BT_SLOT_ELEMS = S::BT_SLOT_ELEMS;
constexpr int BT_S0_ADDR = 0;
constexpr int BT_S1_ADDR = BT_S0_ADDR + S::BT_SLOT1_BYTE_OFF;

static_assert(L0A_S1_ADDR + L0A_SLOT_BYTES <= L0A_BYTES, "L0A 两个槽越界");
static_assert(BT_S1_ADDR + BT_SLOT_ELEMS * 4 <= BT_BYTES, "BT 两个槽越界");

#ifndef FC2D_FIXED_EVID
#define FC2D_FIXED_EVID 0
#endif

constexpr int EVID_L1FREE0 = 0, EVID_L1FREE1 = 1, EVID_MTE2LAUNCH = 2, EVID_WFREE_A = 3, EVID_WFREE_B = 4;
constexpr int EVID_L1READY0 = 0, EVID_L1READY1_A = 1, EVID_L1READY1_B = 2, EVID_L1READYW2 = 3, EVID_WREADY_A = 4,
              EVID_WREADY_B = 5;

constexpr int EVID_L0FREE0 = 0, EVID_L0BFREE = 1, EVID_L0FREE1_A = 2, EVID_L0FREE1_B = 3, EVID_L0BFREE_B = 4;
constexpr int EVID_L0READY0 = 0, EVID_L0BREADY = 1, EVID_L0READY1_A = 2, EVID_L0READY1_B = 3, EVID_L0BREADY_B = 4;

constexpr int EVID_FIXFREE = 0, EVID_FIXFREE_B = 1, EVID_FIXREADY = 0, EVID_FIXREADY_B = 1;
constexpr int EVID_MIDFREE = 0, EVID_MIDREADY = 0;

constexpr int EVID_MAX_PER_KIND = 8;

static_assert(EVID_L1FREE0 != EVID_L1FREE1 && EVID_L1FREE0 != EVID_MTE2LAUNCH && EVID_L1FREE1 != EVID_MTE2LAUNCH &&
                  EVID_WFREE_A != EVID_WFREE_B && EVID_WFREE_A > EVID_MTE2LAUNCH && EVID_WFREE_B > EVID_MTE2LAUNCH,
              "MTE1_MTE2 事件重号");
static_assert(EVID_L1READY0 != EVID_L1READY1_A && EVID_L1READY0 != EVID_L1READY1_B && EVID_L1READY0 != EVID_L1READYW2 &&
                  EVID_L1READY1_A != EVID_L1READY1_B && EVID_L1READY1_A != EVID_L1READYW2 &&
                  EVID_L1READY1_B != EVID_L1READYW2 && EVID_WREADY_A != EVID_WREADY_B &&
                  EVID_WREADY_A > EVID_L1READYW2 && EVID_WREADY_B > EVID_L1READYW2,
              "MTE2_MTE1 事件重号");
static_assert(EVID_L0BFREE != EVID_L0FREE1_A && EVID_L0BFREE != EVID_L0FREE1_B && EVID_L0FREE1_A != EVID_L0FREE1_B &&
                  EVID_L0BFREE_B != EVID_L0BFREE && EVID_L0BFREE_B != EVID_L0FREE1_A &&
                  EVID_L0BFREE_B != EVID_L0FREE1_B && EVID_L0BFREE_B < EVID_MAX_PER_KIND,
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

// 将 cBegin 起的 channels 个输入通道搬入 L1，通道区间按 c0 对齐。
template <typename T>
__aicore__ inline void LoadFmChannels(LocalTensor<T> fm, GlobalTensor<T> x, int xImgBase,
                                      const S::BandLite& currentBand, int hi, int wi, int c0, int cBegin, int channels)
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
                    x[srcCBase + (currentBand.xRow0 + r) * wi + currentBand.xCol0], channels, currentBand.wIn, hi * wi,
                    posAll);
    }
}

// 按列段、行带、batch 的顺序推进输出分块。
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

struct KernelArgs {
    S::FlatGeom g;
    uint8_t fixedShift1, fixedShift2; // 每层定点定标 S。
    bool hasBias1, hasBias2;
    bool relu1, relu2;
};

// 按 args 分块计算两个卷积，中间结果保存在 L1。
template <typename C>
__aicore__ inline void FusedMultiConv2dKernel(GM_ADDR x_, GM_ADDR w1_, GM_ADDR b1_, GM_ADDR w2_, GM_ADDR b2_,
                                              GM_ADDR dq2_, GM_ADDR q1_, GM_ADDR q2_, GM_ADDR y_,
                                              const KernelArgs& args)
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
    (void)pipe;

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

    const int cout1A = S::Align(cout1, S::MMAD_M0);
    const int cout2A = S::Align(cout2, S::MMAD_M0);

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

    const int l0bPP1 = g.l0bPP1;
    const int l0bPP2 = g.l0bPP2;
    const int l0bSlot1 = g.l0bSlot1Elems;
    const int l0bSlot2 = g.l0bSlot2Elems;
    const int l0bChunkK2 = g.l0bChunkK2;
    const int tilesPerChunk2 = g.tilesPerChunk2;
    const int l0cStride = g.l0cStride;

    const int w1Stage = g.w1Stage;
    const int w2Stage = g.w2Stage;

    const int w1SegElems = l0bChunkK1 * cout1A;

    const bool w1Piecewise = (w1Stage == 0) && (l0bChunks1 > 1);
    const int xPlane = g.xPlane;
    const int yPlane = g.yPlane;
    const int yPlaneM = g.yPlaneM;

    if (g.elemBytes != X_BYTES || g.weightElemBytes != WEIGHT_BYTES || g.midElemBytes != MID_BYTES ||
        g.biasElemBytes != BIAS_BYTES || nwseg <= 0 || g.mMax2 <= 0) {
        return;
    }

    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE0> l1Free0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0> l1Ready0;
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE1> l1Free1;

    SEvent<PIPE_MTE1, PIPE_MTE2, false, EVID_MTE2LAUNCH> mte2Launch;
    DEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY1_A, EVID_L1READY1_B> l1Ready1;

    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READYW2> l1ReadyW2;

    DEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_WREADY_A, EVID_WREADY_B> wReady;
    DEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_WFREE_A, EVID_WFREE_B> wFree;
    SEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE0> l0Free0;
    SEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY0> l0Ready0;
    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE1_A, EVID_L0FREE1_B> l0Free1;
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY1_A, EVID_L0READY1_B> l0Ready1;

    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0BFREE, EVID_L0BFREE_B> l0bFree;
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0BREADY, EVID_L0BREADY_B> l0bReady;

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

    GlobalTensor<uint64_t> dq2;
    dq2.SetGlobalBuffer((__gm__ uint64_t*)dq2_);
    GlobalTensor<uint64_t> q1;
    q1.SetGlobalBuffer((__gm__ uint64_t*)q1_);
    GlobalTensor<uint64_t> q2;
    q2.SetGlobalBuffer((__gm__ uint64_t*)q2_);
    GlobalTensor<OutT> y;
    y.SetGlobalBuffer((__gm__ OutT*)y_);

    const uint8_t fixShiftIn1 = C::CONV1_USES_FIX_SHIFT ? args.fixedShift1 : 0;
    const uint8_t fixShiftIn2 = C::CONV2_USES_FIX_SHIFT ? args.fixedShift2 : 0;

    const uint8_t fixShiftOut1 = C::MID_IS_FP16 ? (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)args.fixedShift1) : 0;
    const uint8_t fixShiftOut2 = C::CONV2_USES_FIX_SHIFT ? (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)args.fixedShift2) : 0;
    const uint8_t biasShift1 = C::BIAS_IS_FP16 ? fixShiftOut1 : 0;
    const uint8_t biasShift2 = C::BIAS_IS_FP16 ? fixShiftOut2 : 0;

    LocalTensor<FmT> fm = TensorAt<TPosition::A1, FmT>(g.fmAddr, g.fmElems);
    LocalTensor<MidT> mid = TensorAt<TPosition::A1, MidT>(g.midAddr, g.midElems);
    LocalTensor<WtT> w1l1 = TensorAt<TPosition::A1, WtT>(g.w1Addr, g.w1Elems);
    LocalTensor<WtT> w2l1 = TensorAt<TPosition::A1, WtT>(g.w2Addr, g.w2Elems);

    constexpr int SEG_TENSOR_ALIGN = 64;
    const int b1Elems = S::Align(cout1 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT);
    const int b2Elems = S::Align(cout2 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT);
    const int dq2Elems = S::Align(cout2 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) / (int)sizeof(uint64_t);
    LocalTensor<BiasT> b1l1 = TensorAt<TPosition::A1, BiasT>(g.b1Addr, b1Elems);
    LocalTensor<BiasT> b2l1 = TensorAt<TPosition::A1, BiasT>(g.b2Addr, b2Elems);

    LocalTensor<uint64_t> dq2l1 = TensorAt<TPosition::A1, uint64_t>(g.dq2Addr, dq2Elems);
    const int q1Elems = S::Align(cout1 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) / (int)sizeof(uint64_t);
    LocalTensor<uint64_t> q1l1 = TensorAt<TPosition::A1, uint64_t>(g.q1Addr, q1Elems);
    const int q2Elems = S::Align(cout2 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) / (int)sizeof(uint64_t);
    LocalTensor<uint64_t> q2l1 = TensorAt<TPosition::A1, uint64_t>(g.q2Addr, q2Elems);

    DBuff<FmT, TPosition::A2> l0a1;
    l0a1.InitAt(L0A_S0_ADDR, C::L0A1_SLOT_ELEMS);
    DBuff<MidT, TPosition::A2> l0a2;
    l0a2.InitAt(L0A_S0_ADDR, C::L0A2_SLOT_ELEMS);
    LocalTensor<WtT> l0b = TensorAt<TPosition::B2, WtT>(L0B_ADDR, g.l0bElems);
    LocalTensor<AccT> l0c = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, g.l0cElems);

    DBuff<int32_t, TPosition::C2> biasBT;
    biasBT.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);

    l1Free0.wait();

    if (w1Stage == 0 && !w1Piecewise) {
        GM2L1(w1l1, w1, 1, g.w1Elems * WEIGHT_BYTES / 32, 0, 0);
    }

    if (args.hasBias1) {
        GM2L1(b1l1, b1, 1, cout1 * (int)sizeof(BiasT) / 32, 0, 0);
    }

    if (args.hasBias2) {
        GM2L1PAD(b2l1, b2, 1, cout2 * (int)sizeof(BiasT), 0, 0);
    }

    if constexpr (C::NEEDS_DEQ_TABLE) {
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

    if (args.hasBias1) {
        L1_TO_BT(biasBT.get(0), b1l1, cout1, biasShift1);
    }
    if (args.hasBias2) {
        L1_TO_BT(biasBT.get(1), b2l1, cout2, biasShift2);
    }
    l0Ready0.set();
    l0Ready0.wait();

    PipeBarrier<PIPE_ALL>();

    const int chunkStartIdx = g.chunksPerCore * (int)GetBlockIdx();
    const int chunkEndIdx = Min(g.chunkTotal, g.chunksPerCore * ((int)GetBlockIdx() + 1));

    const int perImg = nchunk * nwseg;
    int img = (perImg > 0) ? (chunkStartIdx / perImg) : 0;
    int rem = chunkStartIdx - img * perImg;
    int band = rem / nwseg;
    int woSegIdx = rem - band * nwseg;

    int l0Slot = 0;

    const int l0cSlots = (l0cStride == 0) ? 1 : 2;
    int l0cSlot = 0;
    if (l0cSlots == 1) {
        fixFree.wait();
        ++l0cSlot;
    }

    int w1SentCnt = 0;
    int w1DoneCnt = 0;

    for (int chunk = chunkStartIdx; chunk < chunkEndIdx; ++chunk) {
        if (chunk > chunkStartIdx) {
            PipeBarrier<PIPE_ALL>();
        }

        S::BandLite currentBand;
        S::MakeBandLite(g, band, woSegIdx, currentBand);
        if (currentBand.conv1Tile.n == 0) {
            break;
        }
        const int xImgBase = img * xPlane;
        const int yImgBase = img * yPlane;

        const int midM = currentBand.conv1MPerBand;

        bool streamFm = false;
        S::FmLoadSpec fmLoad = {1, ci};
        if (chunk == chunkStartIdx) {
            l1Free1.wait();
            fmLoad = S::MakeFmLoadSpec(ci, c0, tileK1, l0bChunks1, nwseg, currentBand.conv1Tile.n);
            streamFm = fmLoad.n == 2;
            LoadFmChannels(fm, x, xImgBase, currentBand, hi, wi, c0, 0, fmLoad.firstC);
            l1Ready1.set();
        }

        l1Ready1.wait();

        if (w1Piecewise && w1SentCnt == 0) {
            while (w1SentCnt < 2) {
                wFree.wait();
                GM2L1(w1l1[w1SentCnt * w1SegElems], w1[w1SentCnt * w1SegElems], 1, w1SegElems * WEIGHT_BYTES / 32, 0,
                      0);
                wReady.set();
                ++w1SentCnt;
            }
        }
        bool fmChannelsPending = false;

        const bool delayW2 = w2Stage == 0 && chunk == chunkStartIdx &&
                             currentBand.conv1Tile.n * l0bChunks1 * tilesPerChunk1 > 1;
        if (w2Stage == 0 && chunk == chunkStartIdx && !delayW2) {
            GM2L1(w2l1, w2, 1, g.w2Elems * WEIGHT_BYTES / 32, 0, 0);
            l1ReadyW2.set();
        }

        midFree.wait();

        Load3DCtx<FmT> load3dCtx1;

        LOAD3D_BEGIN<FmT>(load3dCtx1, currentBand.xRows, currentBand.wIn, ci, kh1, kw1, currentBand.padL1,
                          currentBand.padR1, currentBand.padT1, currentBand.padB1, stride1, stride1, 1, 1,
                          weightC0 / c0);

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

        int l0bConv1SegBase = 0;
        for (int conv1MTileIdx = 0; conv1MTileIdx < currentBand.conv1Tile.n; ++conv1MTileIdx) {
            const int l0bPhase1 = l0bConv1SegBase & 1;
            l0bConv1SegBase += l0bChunks1;

            const int m0_1 = S::TileRow0(currentBand.conv1Tile, conv1MTileIdx);
            const int mCt = S::TileRows(currentBand.conv1Tile, conv1MTileIdx);

            LocalTensor<AccT> l0c1t = l0c[(l0cSlot & 1) * l0cStride];

            const int conv1MadLag = (l0bPP1 != 0) ? 1 : 0;

            const bool l0bDepth1Conv1 = (l0bPP1 == 0) && !w1Resident;
            if (l0bDepth1Conv1) {
                l0bFree.wait();
            }
            for (int l0bLoadChunkIdx = 0; l0bLoadChunkIdx < l0bChunks1 + conv1MadLag; ++l0bLoadChunkIdx) {
                if (!w1Resident && l0bLoadChunkIdx < l0bChunks1) {
                    l0bFree.wait();
                    if (w1Stage != 0) {
                        wReady.wait();
                        L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase1) & 1) * l0bSlot1], w1l1[(w1Used & 1) * w1SegElems],
                                cout1A, l0bChunkK1, cout1A, l0bChunkK1);
                        wFree.set();
                        ++w1Used;
                    } else {
                        const bool landing = w1Piecewise && (w1DoneCnt < l0bChunks1);
                        if (landing) {
                            wReady.wait();
                            ++w1DoneCnt;
                        }
                        L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase1) & 1) * l0bSlot1], w1l1[l0bLoadChunkIdx * w1SegElems],
                                cout1A, l0bChunkK1, cout1A, l0bChunkK1);
                        if (landing) {
                            wFree.set();
                            if (w1SentCnt < l0bChunks1) {
                                wFree.wait();
                                GM2L1(w1l1[w1SentCnt * w1SegElems], w1[w1SentCnt * w1SegElems], 1,
                                      w1SegElems * WEIGHT_BYTES / 32, 0, 0);
                                wReady.set();
                                ++w1SentCnt;
                            }
                        }
                    }
                    l0bReady.set();
                    if (conv1MadLag == 0) {
                        l0bReady.wait();
                    }

                    if (w1Stage != 0 && w1Sent < w1SegTotal) {
                        wFree.wait();
                        GM2L1(w1l1[(w1Sent & 1) * w1SegElems], w1[(w1Sent % l0bChunks1) * w1SegElems], 1,
                              w1SegElems * WEIGHT_BYTES / 32, 0, 0);
                        wReady.set();
                        ++w1Sent;
                    }
                }
                const int l0bMadChunkIdx = l0bLoadChunkIdx - conv1MadLag;
                if (l0bMadChunkIdx < 0) {
                    continue;
                }
                if (conv1MadLag != 0 && !w1Resident) {
                    l0bReady.wait();
                }
                const int l0bSrc1 = ((l0bMadChunkIdx + l0bPhase1) & 1) * l0bSlot1;
                for (int t = 0; t < tilesPerChunk1; ++t) {
                    const int kLocal = t * tileK1;
                    const int k0 = l0bMadChunkIdx * l0bChunkK1 + kLocal;
                    const bool firstConv1Op = conv1MTileIdx == 0 && l0bMadChunkIdx == 0 && t == 0;

                    if (fmChannelsPending && !firstConv1Op) {
                        l1Ready1.wait();
                        fmChannelsPending = false;
                    }

                    if (!l0aFirst) {
                        l0Free1.set();
                    }
                    l0aFirst = false;
                    l0Free1.wait();
                    const int sl = l0Slot++;

                    LOAD3D_RUN<FmT>(load3dCtx1, l0a1.get(sl), fm, k0, m0_1, tileK1, mCt);
                    l0Ready1.set();

                    if (conv1MTileIdx == 0 && l0bMadChunkIdx == 0 && t == 0 && (delayW2 || streamFm)) {
                        mte2Launch.set();
                        mte2Launch.wait();

                        if (streamFm) {
                            LoadFmChannels(fm, x, xImgBase, currentBand, hi, wi, c0, fmLoad.firstC, ci - fmLoad.firstC);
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
                        fixFree.wait();
                        ++l0cSlot;
                        if (args.hasBias1) {
                            MMAD_BIAS(l0c1t, l0a1.get(sl), l0b[l0bSrc1 + kLocal * cout1A], biasBT.get(0), mCt, tileK1,
                                      cout1A, fixShiftIn1);
                        } else {
                            MMAD(l0c1t, l0a1.get(sl), l0b[l0bSrc1 + kLocal * cout1A], mCt, tileK1, cout1A, true,
                                 fixShiftIn1);
                        }
                    } else {
                        MMAD(l0c1t, l0a1.get(sl), l0b[l0bSrc1 + kLocal * cout1A], mCt, tileK1, cout1A, false,
                             fixShiftIn1);
                    }
                }

                if (!w1Resident) {
                    l0bFree.set();
                }
            }
            if (l0bDepth1Conv1) {
                l0bFree.set();
            }

            fixReady.set();
            fixReady.wait();
            if constexpr (C::NEEDS_Q1_TABLE) {
                L0C2L1_VREQ8(mid[m0_1 * midC0], l0c1t, q1l1, mCt, cout1, midM, mCt, args.relu1, 0, midM);
            } else if constexpr (MID_IS_FP16) {
                L0C2L1_DEQF16(mid[m0_1 * midC0], l0c1t, mCt, cout1, midM, mCt, fixShiftOut1, args.relu1, 0, midM);
            }
            fixFree.set();
        }

        if (w1Resident) {
            l0bFree.set();
        }

        l1Free1.set();

        if (chunk + 1 < chunkEndIdx) {
            int nImg = img;
            int nBand = band;
            int nWg = woSegIdx;
            AdvanceChunk(nchunk, nwseg, nImg, nBand, nWg);
            S::BandLite nextBand;
            S::MakeBandLite(g, nBand, nWg, nextBand);

            if (nextBand.conv1Tile.n != 0) {
                l1Free1.wait();
                LoadFmChannels(fm, x, nImg * xPlane, nextBand, hi, wi, c0, 0, ci);
                l1Ready1.set();
            }
        }

        midReady.set();
        midReady.wait();

        if (w2Stage == 0 && chunk == chunkStartIdx) {
            l1ReadyW2.wait();
        }

        Load3DCtx<MidT> load3dCtx2;

        LOAD3D_BEGIN<MidT>(load3dCtx2, currentBand.midReal, currentBand.wSub, cout1, kh2, kw2, currentBand.padL2,
                           currentBand.padR2, currentBand.padT2, currentBand.padB2, stride2, stride2, 1, 1,
                           weightC0 / midC0);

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
            l0bFree.wait();
            L0NZ2NZ(l0b, w2l1, cout2A, l0bChunkK2, cout2A, l0bChunkK2);
            l0bReady.set();
            l0bReady.wait();
        }

        int l0bConv2SegBase = 0;
        for (int run = 0; run < currentBand.nRun; ++run) {
            for (int q = 0; q < currentBand.conv2Tile.n; ++q) {
                const int l0bPhase2 = l0bConv2SegBase & 1;
                l0bConv2SegBase += l0bChunks2;
                const int mOff = S::TileRow0(currentBand.conv2Tile, q);
                const int mQ = S::TileRows(currentBand.conv2Tile, q);

                const int conv2MadLag = (l0bPP2 != 0) ? 1 : 0;

                const bool l0bDepth1Conv2 = (l0bPP2 == 0) && !w2Resident;
                if (l0bDepth1Conv2) {
                    l0bFree.wait();
                }
                for (int l0bLoadChunkIdx = 0; l0bLoadChunkIdx < l0bChunks2 + conv2MadLag; ++l0bLoadChunkIdx) {
                    if (!w2Resident && l0bLoadChunkIdx < l0bChunks2) {
                        l0bFree.wait();
                        if (w2Stage != 0) {
                            wReady.wait();
                            L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase2) & 1) * l0bSlot2],
                                    w2l1[(w2Used & 1) * w2SegElems], cout2A, l0bChunkK2, cout2A, l0bChunkK2);
                            wFree.set();
                            ++w2Used;
                        } else {
                            L0NZ2NZ(l0b[((l0bLoadChunkIdx + l0bPhase2) & 1) * l0bSlot2],
                                    w2l1[l0bLoadChunkIdx * w2SegElems], cout2A, l0bChunkK2, cout2A, l0bChunkK2);
                        }
                        l0bReady.set();
                        if (conv2MadLag == 0) {
                            l0bReady.wait();
                        }
                        if (w2Stage != 0 && w2Sent < w2SegTotal) {
                            wFree.wait();
                            GM2L1(w2l1[(w2Sent & 1) * w2SegElems], w2[(w2Sent % l0bChunks2) * w2SegElems], 1,
                                  w2SegElems * WEIGHT_BYTES / 32, 0, 0);
                            wReady.set();
                            ++w2Sent;
                        }
                    }
                    const int mc2 = l0bLoadChunkIdx - conv2MadLag;
                    if (mc2 < 0) {
                        continue;
                    }
                    if (conv2MadLag != 0 && !w2Resident) {
                        l0bReady.wait();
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

                        LOAD3D_RUN<MidT>(load3dCtx2, l0a2.get(sl), mid, k0, run * currentBand.mRun + mOff, tileK2, mQ);
                        l0Ready1.set();
                        l0Ready1.wait();
                        if (mc2 == 0 && t == 0) {
                            for (int cr = 0; cr < l0cSlots; ++cr) {
                                fixFree.wait();
                                ++l0cSlot;
                            }
                            if (args.hasBias2) {
                                MMAD_BIAS(l0c, l0a2.get(sl), l0b[l0bSrc2 + kLocal * cout2A], biasBT.get(1), mQ, tileK2,
                                          cout2A, fixShiftIn2);
                            } else {
                                MMAD(l0c, l0a2.get(sl), l0b[l0bSrc2 + kLocal * cout2A], mQ, tileK2, cout2A, true,
                                     fixShiftIn2);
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

                fixReady.set();
                fixReady.wait();

                const int yOff = yImgBase + (currentBand.outRow0 + run * currentBand.rowsPerRun) * wo2 +
                                 currentBand.outCol0 + mOff;

                if constexpr (C::NEEDS_DEQ_TABLE) {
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

        if (w2Resident) {
            l0bFree.set();
        }

        midFree.set();

        l0Free1.set();

        AdvanceChunk(nchunk, nwseg, img, band, woSegIdx);
    }

    if (l0cSlots == 1) {
        fixFree.set();
    }
    l1Free0.set();
    l0Free0.set();
}

} // namespace FusedMultiConv2d

#endif
