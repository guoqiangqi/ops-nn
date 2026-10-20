/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_GEOMETRY_H
#define FUSED_MULTI_CONV2D_GEOMETRY_H

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
#error "fused_multi_conv2d is MC62-only: this header requires __NPU_ARCH__ == 5102 (device arch dav-510r2). Build with --soc=mc62."
#endif

#include <cstdint>

#include "../fused_multi_conv2d_shape.h"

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
template <typename A, typename B> struct SameT { static constexpr bool value = false; };
template <typename A> struct SameT<A, A> { static constexpr bool value = true; };
template <bool C, typename T, typename F> struct Choose { using type = T; };
template <typename T, typename F> struct Choose<false, T, F> { using type = F; };
}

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

constexpr int EVID_L1FREE0 = 0, EVID_L1FREE1 = 1, EVID_MTE2LAUNCH = 2, EVID_WFREE_A = 3,
              EVID_WFREE_B = 4;
constexpr int EVID_L1READY0 = 0, EVID_L1READY1_A = 1, EVID_L1READY1_B = 2, EVID_L1READYW2 = 3,
              EVID_WREADY_A = 4, EVID_WREADY_B = 5;

constexpr int EVID_L0FREE0 = 0, EVID_L0BFREE = 1, EVID_L0FREE1_A = 2, EVID_L0FREE1_B = 3,
              EVID_L0BFREE_B = 4;
constexpr int EVID_L0READY0 = 0, EVID_L0BREADY = 1, EVID_L0READY1_A = 2, EVID_L0READY1_B = 3,
              EVID_L0BREADY_B = 4;

constexpr int EVID_FIXFREE = 0, EVID_FIXFREE_B = 1, EVID_FIXREADY = 0, EVID_FIXREADY_B = 1;
constexpr int EVID_MIDFREE = 0, EVID_MIDREADY = 0;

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

}

#endif
