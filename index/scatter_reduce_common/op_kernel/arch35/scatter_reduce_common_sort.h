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
 * \file scatter_reduce_common_sort.h
 * \brief Main scatter-reduce MUL path: global sort (core 0) + count-balanced segment split across cores +
 *        sliceSize column-tiling. Order-independent product, no atomics. This is NOT SIMT -- it is the
 *        sort-based reducer, kept in its own file. ScatterReduceSimt member-function DEFINITIONS for
 *        MulRangeIntoAcc / LoadWiden / NarrowStore / SortReduceProcess live here.
 *
 * FRAGMENT header: #include'd from the dispatcher (scatter_reduce_common_simt.h) AFTER the ScatterReduceSimt
 * class declaration and the subword widen/narrow helpers it reuses. Not standalone-compilable.
 */
#ifndef SCATTER_REDUCE_COMMON_SORT_H
#define SCATTER_REDUCE_COMMON_SORT_H

#include <cfloat>

// Deep-prefetch fold skeleton shared by MUL and MAX/MIN: prime PREFETCH_DEPTH-1 scattered loads, then walk
// the range keeping AHEAD loads in flight to hide the DMA latency, applying the Mode-selected fold per row. The
// prefetch mechanics (prime DataCopyPad + per-iteration AHEAD prefetch DataCopyPad/AllocTensor/EnQue + DeQue/
// FreeTensor) were duplicated verbatim between MulRangeIntoAcc and MaxMinRangeIntoAcc; only the in-loop fold
// (and MAX/MIN's trailing PipeBarrier) differed. FoldRangeIntoAcc carries that single skeleton; the per-row
// fold and the EXACT barrier rhythm of each path are selected by `if constexpr (Mode == MODE_MUL)` -- MUL's
// native branch emits no barrier, MAX/MIN folds always emit the trailing PipeBarrier<PIPE_V>() they had at the
// end of every iteration. `tmp` is only read by the MAX/MIN int8 sign-extend (unused, may be empty, for MUL).
// Shared deep-prefetch load management (see header decl): prime the first `primed` scattered loads. Identical
// prime block formerly inlined verbatim in FoldRangeIntoAcc and DivRangeIntoVar.
// int8 由 SubwordWidenToI32 零扩展而来, 需手工补符号: v -= (v >> 7) * 256。
// 7 = 8位宽减符号位, 256 = 2^8, 均由 int8 的位宽决定, 非经验值。
constexpr int32_t INT8_SIGN_SHIFT = 8 * static_cast<int32_t>(sizeof(int8_t)) - 1;
constexpr int32_t INT8_SIGN_SPAN = 1 << (8 * static_cast<int32_t>(sizeof(int8_t)));

// 浮点除法取 0 ULP 档: 默认的 DivAlgo::INTRINSIC 是硬件近似除, 实测 fp32 单次除法约 6.4% 的
// 输入偏 1 ULP; 本算子对重复索引是链式相除, 偏差逐次累积, 与正确舍入的竞品相比会被 cross_check
// 的比值判据判红。FTZ_FALSE 保留次正规数, 与 IEEE 一致。
static constexpr AscendC::DivConfig PRECISE_DIV = {AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::PrimePrefetch(
    TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T primed, ADDR_T rowStride, ADDR_T colOff,
    const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    for (ADDR_T p = 0; p < primed; p++) {
        ADDR_T pp = originPosGm_.GetValue(startJ + p);
        LocalTensor<PARAMS_T> b = updQue.template AllocTensor<PARAMS_T>();
        DataCopyPad(b, xGm_[static_cast<ADDR_T>(pp) * rowStride + colOff], cp, pad);
        updQue.EnQue(b);
    }
}

// Shared deep-prefetch load management (see header decl): inside the consume loop, prefetch the row AHEAD ahead
// of `j` while still in range. Identical AHEAD block formerly inlined verbatim in the two consume loops.
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::PrefetchAhead(
    TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T j, ADDR_T cnt, ADDR_T AHEAD,
    ADDR_T rowStride, ADDR_T colOff, const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    if (j + AHEAD < cnt) {
        ADDR_T posN = originPosGm_.GetValue(startJ + j + AHEAD);
        LocalTensor<PARAMS_T> bn = updQue.template AllocTensor<PARAMS_T>();
        DataCopyPad(bn, xGm_[static_cast<ADDR_T>(posN) * rowStride + colOff], cp, pad);
        updQue.EnQue(bn);
    }
}

// 缩放域向量折叠: 尾数恒在 [2^-32,2^32) 或 0/±inf/NaN, 指数走 int32。f32 直乘在长链上必然
// 溢出/冲洗, 搬到缩放域后中间量不越界, 特值对归一化是恒等变换故无需分类补丁。
constexpr int32_t F32_EXP_BIAS = 127;
constexpr int32_t F32_MANT_BITS = 23;
constexpr int32_t F32_EXP_ALL1 = 255;
constexpr int32_t SCALED_SHIFT = 32;
constexpr int32_t SCALED_E_CLAMP = 190; // 尾数在 [2^-32,2^32) 下, 越过此指数真值必已溢出/下溢

// 次正规抬升因子: 2^127(fp32 可精确表示的最大 2 的幂)。
// 任意次正规 v×2^127 都落进正规域([2^-22, 2)), 且乘法精确(纯指数移位, 无舍入)。
constexpr double SCALED_SUB_LIFT_F = 1.7014118346046923e+38;

// 把 v 原地拆成尾数(指数域复位到 bias), 指数增量留在 d。0/次正规(bexp==0)与 inf/NaN(bexp==255)
// 增量取 0、原值不动, 后续直乘即得 IEEE 结果。
//
// 🔴 FixSub(原生 fp32 输入)必须为真: 次正规必须先抬进正规域再拆。
//    不抬时 bexp==0 的增量记 0、值按次正规留着, 于是**尾数除法直接溢出** —— 尾数 ∈ [1,2),
//    除以 <2^-126 的次正规得 >2^126, 而 ScaledRenormLowVec 只会做 ×2^32 的单侧归一, 救不回来;
//    真值明明完全落在更新量的指数里。实测 ScatterDiv_L1_033: updates 含 753 个次正规, 结果
//    应下溢为 0 的 36 个元素被算成 ±inf。
//    fp16/int8 输入抬宽后不存在 fp32 次正规(fp16 次正规全部映射到 fp32 正规), 故那条档
//    FixSub=false, 保持原指令序列不变。
//    s 是调用方给的 ACC 宽度暂存(原值由调用方保证已消费), 不新增任何 UB 分配。
template <bool FixSub, typename ACC>
__aicore__ inline void ScaledSplitVec(LocalTensor<ACC>& v, LocalTensor<int32_t>& d, LocalTensor<uint8_t>& mk,
                                      LocalTensor<uint8_t>& mk2, LocalTensor<ACC>& s, int32_t width)
{
    LocalTensor<uint32_t> vb = v.template ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> db = d.template ReinterpretCast<uint32_t>();
    ShiftLeft(db, vb, static_cast<uint32_t>(1), width); // 丢符号位
    PipeBarrier<PIPE_V>();
    ShiftRight(db, db, static_cast<uint32_t>(F32_MANT_BITS + 1), width); // 逻辑右移 -> 偏置指数
    PipeBarrier<PIPE_V>();
    // 两个条件用两次顺序 Select 合并, 不碰按位运算(8bit 掩码上的 And/Or 在本设备不受支持)
    CompareScalar(mk, d, 0, CMPMODE::NE, width);
    CompareScalar(mk2, d, F32_EXP_ALL1, CMPMODE::NE, width);
    PipeBarrier<PIPE_V>();
    if constexpr (FixSub) {
        // s = mk ? 1.0 : 2^127 —— 正规/特值乘 1.0 是恒等, 次正规(含 ±0)乘 2^127 抬进正规域
        Duplicate(s, static_cast<ACC>(1.0), width);
        PipeBarrier<PIPE_V>();
        Select(s, mk, s, static_cast<ACC>(SCALED_SUB_LIFT_F), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
        PipeBarrier<PIPE_V>();
        Mul(v, v, s, width);
        PipeBarrier<PIPE_V>();
        ShiftLeft(db, vb, static_cast<uint32_t>(1), width); // 放大后重取偏置指数
        PipeBarrier<PIPE_V>();
        ShiftRight(db, db, static_cast<uint32_t>(F32_MANT_BITS + 1), width);
        PipeBarrier<PIPE_V>();
    }
    Adds(d, d, -F32_EXP_BIAS, width);
    PipeBarrier<PIPE_V>();
    if constexpr (FixSub) {
        // 复位用的指数: inf/NaN 取 0(原值不动); 精确零也取 0(否则复位会把 0 写成 ±1.0)
        Select(d, mk2, d, static_cast<int32_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
        PipeBarrier<PIPE_V>();
        CompareScalar(mk2, v, static_cast<ACC>(0), CMPMODE::NE, width); // 复用 mk2: v != 0(±0 都算零)
        PipeBarrier<PIPE_V>();
        Select(d, mk2, d, static_cast<int32_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
        PipeBarrier<PIPE_V>();
    } else {
        Select(d, mk, d, static_cast<int32_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width); // bexp==0(零/次正规): 指数不动
        PipeBarrier<PIPE_V>();
        Select(d, mk2, d, static_cast<int32_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width); // bexp==255(inf/NaN): 指数不动
        PipeBarrier<PIPE_V>();
    }
    LocalTensor<int32_t> vi = v.template ReinterpretCast<int32_t>();
    ShiftLeft(d, d, F32_MANT_BITS, width);
    PipeBarrier<PIPE_V>();
    Sub(vi, vi, d, width); // 指数域复位到 bias, 符号与尾数位保留
    PipeBarrier<PIPE_V>();
    ShiftRight(d, d, F32_MANT_BITS, width); // 还原增量供调用方累加
    PipeBarrier<PIPE_V>();
    if constexpr (FixSub) {
        // 被抬过的原件(指数增量在复位后仍不含 2^127)补回 -127。零/特值带着它无害: 0 乘任何
        // 2 的幂仍是 ±0, inf/NaN 乘任何 2 的幂仍是 inf/NaN。
        LocalTensor<int32_t> si = s.template ReinterpretCast<int32_t>();
        Duplicate(si, static_cast<int32_t>(0), width);
        PipeBarrier<PIPE_V>();
        Select(si, mk, si, static_cast<int32_t>(-F32_EXP_BIAS), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
        PipeBarrier<PIPE_V>();
        Add(d, d, si, width);
        PipeBarrier<PIPE_V>();
    }
}

// 位级拷贝(不经算术)。Adds(dst, src, 0) **不是**拷贝: -0.0 + 0.0 = +0.0, 负零的符号被吃掉。
// 实测 ScatterDiv_L1_149: updates 的除数全是 -0.0, 拷成 +0.0 后 var/(-0.0) 的 +inf 变成 -inf。
// 骨架与 PrescanRows/GatherHitRows 的纯搬运循环逐条一致(Arange 不用, 只做 DataCopy/StoreAlign)。
template <typename T>
__aicore__ inline void CopyBitExact(const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t n)
{
    auto sp = (__ubuf__ int32_t*)src.GetPhyAddr();
    auto dp = (__ubuf__ int32_t*)dst.GetPhyAddr();
    constexpr uint32_t VL = GetVecLen() / sizeof(int32_t);
    const uint16_t loops = static_cast<uint16_t>((static_cast<uint32_t>(n) + VL - 1U) / VL);
    uint32_t remain = static_cast<uint32_t>(n);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> r;
        for (uint16_t i = 0; i < loops; i++) {
            AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<int32_t>(remain);
            AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<int32_t>(i, VL);
            AscendC::Reg::DataCopy(r, sp, off);
            AscendC::Reg::StoreAlign(dp + static_cast<uint32_t>(i) * VL, r, m);
        }
    }
}

// 尾数单侧归一: 乘完 |m| < 2^33, 一次 x2^-32 必回带内(MUL 的尾数只增不减)。
template <typename ACC>
__aicore__ inline void ScaledRenormVec(LocalTensor<ACC>& m, LocalTensor<int32_t>& e, LocalTensor<int32_t>& d,
                                       LocalTensor<ACC>& s, LocalTensor<uint8_t>& mk, LocalTensor<uint8_t>& mk2,
                                       int32_t width)
{
    const ACC up = static_cast<ACC>(4294967296.0); // 2^32
    const ACC dn = static_cast<ACC>(1.0 / 4294967296.0);
    // |m| >= 2^32 用两次比较取代 Abs(省一块暂存); 两条件的"或"由两次顺序 Select 完成
    CompareScalar(mk, m, up, CMPMODE::LT, width);   // 非(m >= 2^32)
    CompareScalar(mk2, m, -up, CMPMODE::GT, width); // 非(m <= -2^32)
    Duplicate(s, static_cast<ACC>(1.0), width);
    Duplicate(d, static_cast<int32_t>(0), width);
    PipeBarrier<PIPE_V>();
    Select(s, mk, s, dn, SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    Select(d, mk, d, static_cast<int32_t>(SCALED_SHIFT), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    PipeBarrier<PIPE_V>();
    Select(s, mk2, s, dn, SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    Select(d, mk2, d, static_cast<int32_t>(SCALED_SHIFT), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    PipeBarrier<PIPE_V>();
    Mul(m, m, s, width);
    Add(e, e, d, width);
    PipeBarrier<PIPE_V>();
}

// 尾数单侧下修(除法用): 除完 |m| > 2^-33, 一次 x2^32 必回带内。0/±inf/NaN 不受影响:
// 比较为假, 选中因子 1.0。
template <typename ACC>
__aicore__ inline void ScaledRenormLowVec(LocalTensor<ACC>& m, LocalTensor<int32_t>& e, LocalTensor<int32_t>& d,
                                          LocalTensor<ACC>& s, LocalTensor<uint8_t>& mk, LocalTensor<uint8_t>& mk2,
                                          int32_t width)
{
    const ACC up = static_cast<ACC>(4294967296.0);
    const ACC dnb = static_cast<ACC>(1.0 / 4294967296.0);
    // |m| < 2^-32 = 两条件之"与", 由两次顺序 Select 完成(不碰 8bit 掩码的按位运算)
    CompareScalar(mk, m, dnb, CMPMODE::LT, width);   // m < 2^-32
    CompareScalar(mk2, m, -dnb, CMPMODE::GT, width); // m > -2^-32
    Duplicate(s, up, width);
    Duplicate(d, static_cast<int32_t>(-SCALED_SHIFT), width);
    PipeBarrier<PIPE_V>();
    Select(s, mk, s, static_cast<ACC>(1.0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    Select(d, mk, d, static_cast<int32_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    PipeBarrier<PIPE_V>();
    Select(s, mk2, s, static_cast<ACC>(1.0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    Select(d, mk2, d, static_cast<int32_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
    PipeBarrier<PIPE_V>();
    Mul(m, m, s, width);
    Add(e, e, d, width);
    PipeBarrier<PIPE_V>();
}

// 物化 m * 2^e: 指数钳到 +-190 后对半拆成两个可表示的 2 的幂, 各乘一次。
// 越界自然给 ±inf/±0(IEEE), 不需要显式饱和判断; 两步都是精确乘法, 不引入舍入。
template <typename ACC>
__aicore__ inline void ScaledMaterializeVec(LocalTensor<ACC>& m, LocalTensor<int32_t>& e, LocalTensor<int32_t>& d,
                                            int32_t width)
{
    Mins(e, e, SCALED_E_CLAMP, width);
    PipeBarrier<PIPE_V>();
    Maxs(e, e, -SCALED_E_CLAMP, width);
    PipeBarrier<PIPE_V>();
    ShiftRight(d, e, 1, width); // 算术右移 = floor(e/2)
    PipeBarrier<PIPE_V>();
    Sub(e, e, d, width);
    Adds(d, d, F32_EXP_BIAS, width);
    PipeBarrier<PIPE_V>();
    ShiftLeft(d, d, F32_MANT_BITS, width);
    Adds(e, e, F32_EXP_BIAS, width);
    PipeBarrier<PIPE_V>();
    Mul(m, m, d.template ReinterpretCast<ACC>(), width);
    ShiftLeft(e, e, F32_MANT_BITS, width);
    PipeBarrier<PIPE_V>();
    Mul(m, m, e.template ReinterpretCast<ACC>(), width);
    PipeBarrier<PIPE_V>();
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::FoldRangeIntoAcc(
    LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
    TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff,
    ADDR_T width, const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    if (startJ >= endJ) {
        return;
    }
    constexpr ADDR_T AHEAD = static_cast<ADDR_T>(PREFETCH_AHEAD); // 留一笔给正在折叠的行
    const ADDR_T cnt = endJ - startJ;
    const ADDR_T primed = (cnt < AHEAD) ? cnt : AHEAD;
    PrimePrefetch(updQue, startJ, primed, rowStride, colOff, cp, pad);
    constexpr bool kScaledMul = kScaledFold && (Mode == MODE_MUL);
    // 次正规抬升只在**原生 fp32** 输入上需要(fp16/int8 抬宽后不会有 fp32 次正规)。
    constexpr bool kFixSub = kScaledFold && AscendC::IsSameType<PARAMS_T, AccT>::value;
    if constexpr (kScaledMul) { // 累加器进缩放域: 之后每步的中间量不会溢出/冲洗
        ScaledSplitVec<kFixSub>(accUb, scaledDlt_, scaledMk_, scaledMk2_, rowAccUb, static_cast<int32_t>(width));
        Adds(scaledExp_, scaledDlt_, 0, static_cast<int32_t>(width));
        PipeBarrier<PIPE_V>();
    }
    for (ADDR_T j = 0; j < cnt; j++) {
        LocalTensor<PARAMS_T> curRaw = updQue.template DeQue<PARAMS_T>();
        PrefetchAhead(updQue, startJ, j, cnt, AHEAD, rowStride, colOff, cp, pad);
        if constexpr (kScaledMul) {
            // 缩放域一步: 取出 updates -> 拆尾数/指数 -> 指数累加 -> 尾数相乘 -> 单侧归一。
            if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) {
                CopyBitExact(rowAccUb, curRaw, static_cast<int32_t>(width)); // 位级拷贝: 保住 -0.0 的符号
            } else {
                Cast(rowAccUb, curRaw, RoundMode::CAST_NONE, static_cast<int32_t>(width));
            }
            PipeBarrier<PIPE_V>();
            // 暂存借用本轮的 curRaw: 值已拷进 rowAccUb, 队列这块在 FreeTensor 之前不再被读。
            if constexpr (kFixSub) {
                LocalTensor<AccT> scratch = curRaw.template ReinterpretCast<AccT>();
                ScaledSplitVec<true>(rowAccUb, scaledDlt_, scaledMk_, scaledMk2_, scratch,
                                     static_cast<int32_t>(width));
            } else {
                ScaledSplitVec<false>(rowAccUb, scaledDlt_, scaledMk_, scaledMk2_, rowAccUb,
                                      static_cast<int32_t>(width)); // 暂存不参与(FixSub=false)
            }
            Add(scaledExp_, scaledExp_, scaledDlt_, static_cast<int32_t>(width));
            PipeBarrier<PIPE_V>();
            Mul(accUb, accUb, rowAccUb, static_cast<int32_t>(width));
            PipeBarrier<PIPE_V>();
            ScaledRenormVec(accUb, scaledExp_, scaledDlt_, rowAccUb, scaledMk_, scaledMk2_,
                            static_cast<int32_t>(width));
        } else if constexpr (Mode == MODE_MUL) {
            // ---- MUL fold: native vmul has no trailing barrier; widen path barriers ----
            if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) {
                Mul(accUb, accUb, curRaw, static_cast<int32_t>(width));
            } else {
                if constexpr (sizeof(PARAMS_T) == 1) { // int8/uint8 -> int32 via Reg
                    SubwordWidenToI32(rowAccUb, curRaw, static_cast<uint32_t>(width));
                } else { // fp16 -> float
                    Cast(rowAccUb, curRaw, RoundMode::CAST_NONE, static_cast<int32_t>(width));
                }
                PipeBarrier<PIPE_V>();
                Mul(accUb, accUb, rowAccUb, static_cast<int32_t>(width));
                PipeBarrier<PIPE_V>();
            }
        } else {
            // ---- MAX/MIN fold (was MaxMinRangeIntoAcc): every branch ends with a trailing PipeBarrier ----
            if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) { // fp32 / int32: native
                if constexpr (Mode == MODE_MAX) {
                    Max(accUb, accUb, curRaw, static_cast<int32_t>(width));
                } else {
                    Min(accUb, accUb, curRaw, static_cast<int32_t>(width));
                }
            } else if constexpr (sizeof(PARAMS_T) == 1) { // int8/uint8 -> int32
                SubwordWidenToI32(rowAccUb, curRaw, static_cast<uint32_t>(width));
                if constexpr (AscendC::IsSameType<PARAMS_T, int8_t>::value) { // sign-extend int8: v -= 256*(v>>7)
                    PipeBarrier<PIPE_V>();
                    ShiftRight(tmp, rowAccUb, INT8_SIGN_SHIFT, static_cast<int32_t>(width));
                    Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(width));
                    Sub(rowAccUb, rowAccUb, tmp, static_cast<int32_t>(width));
                }
                PipeBarrier<PIPE_V>();
                if constexpr (Mode == MODE_MAX) {
                    Max(accUb, accUb, rowAccUb, static_cast<int32_t>(width));
                } else {
                    Min(accUb, accUb, rowAccUb, static_cast<int32_t>(width));
                }
            } else { // fp16 -> float
                Cast(rowAccUb, curRaw, RoundMode::CAST_NONE, static_cast<int32_t>(width));
                PipeBarrier<PIPE_V>();
                if constexpr (Mode == MODE_MAX) {
                    Max(accUb, accUb, rowAccUb, static_cast<int32_t>(width));
                } else {
                    Min(accUb, accUb, rowAccUb, static_cast<int32_t>(width));
                }
            }
            PipeBarrier<PIPE_V>();
        }
        updQue.FreeTensor(curRaw);
    }
    if constexpr (kScaledMul) { // 回到 IEEE 域: 指数钳位后对半拆成两个精确的 2 的幂各乘一次
        ScaledMaterializeVec(accUb, scaledExp_, scaledDlt_, static_cast<int32_t>(width));
    }
}

// Deep-prefetch multiply: accUb *= product of updates[originPos[startJ..endJ)]. accUb is initialised by the
// caller (var row, or the first update). Thin wrapper over the shared FoldRangeIntoAcc prefetch skeleton (the
// MODE_MUL fold). `tmp` is unused on the MUL path, so the empty MUL-side scratch is forwarded.
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::MulRangeIntoAcc(
    LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
    TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff,
    ADDR_T width, const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    FoldRangeIntoAcc(accUb, rowAccUb, tmp, updQue, startJ, endJ, rowStride, colOff, width, cp, pad);
}

// Deep-prefetch max/min fold: accUb = max/min(accUb, updates[originPos[startJ..endJ)]) over columns
// [colOff,colOff+width). Thin wrapper over the shared FoldRangeIntoAcc prefetch skeleton (the MAX/MIN fold:
// int8/uint8 widen to int32 with int8 sign-extended via tmp; fp16 -> float; fp32/int32 native; trailing
// PipeBarrier per iteration). max/min are associative+commutative, so this partial combines across cores.
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::MaxMinRangeIntoAcc(
    LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
    TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff,
    ADDR_T width, const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    FoldRangeIntoAcc(accUb, rowAccUb, tmp, updQue, startJ, endJ, rowStride, colOff, width, cp, pad);
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::LoadWiden(
    LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb, const GlobalTensor<PARAMS_T>& srcGm, ADDR_T off,
    ADDR_T sliceSize, event_t evMV, const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) {
        DataCopyPad(accUb.template ReinterpretCast<PARAMS_T>(), srcGm[off], cp, pad);
        SetFlag<HardEvent::MTE2_V>(evMV);
        WaitFlag<HardEvent::MTE2_V>(evMV);
    } else {
        DataCopyPad(varUb, srcGm[off], cp, pad);
        SetFlag<HardEvent::MTE2_V>(evMV);
        WaitFlag<HardEvent::MTE2_V>(evMV);
        if constexpr (sizeof(PARAMS_T) == 1) { // int8/uint8 -> int32 via Reg (high-level Cast broken)
            SubwordWidenToI32(accUb, varUb, static_cast<uint32_t>(sliceSize));
        } else { // fp16 -> float
            Cast(accUb, varUb, RoundMode::CAST_NONE, static_cast<int32_t>(sliceSize));
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::NarrowStore(
    LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb, const GlobalTensor<PARAMS_T>& dstGm, ADDR_T off,
    ADDR_T sliceSize, event_t evVM3, const DataCopyExtParams& cp)
{
    if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) {
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
        DataCopyPad(dstGm[off], accUb.template ReinterpretCast<PARAMS_T>(), cp);
    } else {
        if constexpr (sizeof(PARAMS_T) == 1) { // int32 -> int8/uint8 via Reg (low-byte wrap)
            SubwordNarrowFromI32(varUb, accUb, static_cast<uint32_t>(sliceSize));
        } else { // float -> half
            if constexpr (kScaledFold) {
                // 🔴 fp32->fp16 的 Cast 在溢出时**饱和**到 ±65504, 而 IEEE(以及 golden 侧 numpy
                //    窄回)给 ±inf。RNE 的分界是中点 65520: |x| >= 65520 的舍入结果必为 ±inf,
                //    65519.99… 仍舍到 65504。故只在 |x| >= 65520 处补 ±inf, 不用 65504 当判据
                //    (后者会把本该是 65504 的值错改成 inf)。
                //    实测 ScatterDiv_L1_859: 真值 -65516.9 应得 -inf, Cast 给了 -65504(单元素 FAIL)。
                //    只挂在缩放域档(MUL/DIV 浮点): MAX/MIN 的累加值恒取自输入, 不可能越界;
                //    该档 tmp 有 2*cPad 的 int32 区, scaledDlt_ 在窄回时已死, 借作 ±inf 常量。
                LocalTensor<uint8_t> omask = scaledMk_;
                LocalTensor<int32_t> ti = scaledDlt_;
                LocalTensor<AccT> infT = ti.template ReinterpretCast<AccT>();
                const int32_t nEl = static_cast<int32_t>(sliceSize);
                // 掩码取"越界为真", 不用"未越界为真": NaN 在两个方向上比较皆为假, 后者会把
                // 真输入里的 NaN(0/0、inf/inf 的 IEEE 结果)误改成 +inf。
                Duplicate(ti, static_cast<int32_t>(0x7F800000), nEl); // +inf
                PipeBarrier<PIPE_V>();
                CompareScalar(omask, accUb, static_cast<AccT>(65520.0), CMPMODE::GE, nEl);
                PipeBarrier<PIPE_V>();
                Select(accUb, omask, infT, accUb, SELMODE::VSEL_TENSOR_TENSOR_MODE, nEl);
                PipeBarrier<PIPE_V>();
                Duplicate(ti, static_cast<int32_t>(-8388608), nEl); // 0xFF800000 = -inf
                PipeBarrier<PIPE_V>();
                CompareScalar(omask, accUb, static_cast<AccT>(-65520.0), CMPMODE::LE, nEl);
                PipeBarrier<PIPE_V>();
                Select(accUb, omask, infT, accUb, SELMODE::VSEL_TENSOR_TENSOR_MODE, nEl);
                PipeBarrier<PIPE_V>();
            }
            Cast(varUb, accUb, RoundMode::CAST_NONE, static_cast<int32_t>(sliceSize));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
        DataCopyPad(dstGm[off], varUb, cp);
    }
}

// 归并分片单位由 host 按 UB 容量反解(见 ResolveSortTile)经 tiling 下发, 此处不再有任何常量。
// 排序分片大小不写死: host 按 UB 实测容量反解(见 ResolveSortTile), 经 tiling 下发。
// 写死意味着"先手算 buffer 再拿 UB 判, 判不下就拍个更小的数", 既是魔数又要 host/kernel 两处同步。

// Phase 1 of every sort-based reducer: produce, in GM, sortedIdx[M] (ascending int32 keys) + originPos[M]
// (original update slot per sorted slot), then SyncAll. M<=sortTile: one core, one AscendC::Sort (fast path,
// already optimal for small M). M>sortTile: a TRUE PARALLEL MERGE SORT -- all P2 (=largest pow2<=blockNum)
// cores too, not just core 0). Chunks pad to runLen0 with INT32_MAX so all runs share a length and a core's
// 段起点压缩: 排序后同行条目连续, 段起点 = 与前一条 key 不同的位置。向量比较 + GatherMask 压缩,
// 标量从此只在段级别出现(每段两次), 而不是每条目一次。骨架照抄 CompactInRangeLane64。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline uint32_t ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::CompactSegStarts(
    const LocalTensor<INDICES_T>& curUb, const LocalTensor<INDICES_T>& prvUb, const LocalTensor<int32_t>& bndUb,
    uint32_t n)
{
    if (n == 0) {
        return 0;
    }
    using KU = typename Conditional<sizeof(INDICES_T) == sizeof(int64_t), uint64_t, uint32_t>::type;
    auto cp = (__ubuf__ KU*)curUb.GetPhyAddr();
    auto pp = (__ubuf__ KU*)prvUb.GetPhyAddr();
    auto bp = (__ubuf__ int32_t*)bndUb.GetPhyAddr();
    const uint16_t repeatElm = static_cast<uint16_t>(platform::GetVRegSize() / sizeof(INDICES_T));
    const uint16_t repeatTimes = static_cast<uint16_t>((n + repeatElm - 1U) / repeatElm);
    uint32_t sreg1 = n;
    const int32_t advance = static_cast<int32_t>(repeatElm);
    __VEC_SCOPE__
    {
        AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
        AscendC::Reg::UnalignReg ureg;
        AscendC::Reg::RegTensor<int32_t> idsReg, sqzIdx;
        AscendC::Reg::RegTensor<KU> cReg, pReg;
        AscendC::Reg::MaskReg neReg, packedMask;
        AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Arange(idsReg, (int32_t)0);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            AscendC::Reg::MaskReg pnum = AscendC::Reg::UpdateMask<KU>(sreg1);
            AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<KU>(i, repeatElm);
            AscendC::Reg::DataCopy(cReg, cp, off);
            AscendC::Reg::DataCopy(pReg, pp, off);
            AscendC::Reg::Compare<KU, CMPMODE::NE>(neReg, cReg, pReg, pnum);
            if constexpr (sizeof(INDICES_T) == sizeof(int64_t)) {
                AscendC::Reg::MaskPack<AscendC::Reg::HighLowPart::LOWEST>(packedMask, neReg);
                AscendC::Reg::GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(sqzIdx, idsReg, packedMask);
            } else {
                AscendC::Reg::GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(sqzIdx, idsReg, neReg);
            }
            AscendC::Reg::DataCopyUnAlign<int32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(bp, sqzIdx, ureg);
            AscendC::Reg::Adds(idsReg, idsReg, advance, preg);
        }
        AscendC::Reg::DataCopyUnAlignPost(bp, ureg);
    }
    return static_cast<uint32_t>(AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::RowOf(ADDR_T k)
{
    // 排序 key 就是索引真值(不再折算低位), 故行号直接取 key, 无需经 originPos 回读原始索引。
    // 界外条目已在装载时丢弃, 故这里读到的 key 必然在界内; 消费端的越界守卫因此成为冗余保险。
    return static_cast<ADDR_T>(sortedIdxGm_.GetValue(k));
}

// ======================= 变长 run 的归并排序(装载即过滤) =======================
// 固有下界里"每条索引读一次"是必付的; 界外条目(idx<0 或 >=varFirstDim)既不参与归约也不改变结果,
// 它们唯一的作用是在归并树里被搬 nRounds 遍 —— 那是下界外的自造流量。
// 所以在那一次必付的读发生的瞬间就把它们丢掉: 不是新增相位, 也不是一个判据(界外条目在任何形态下
// 都不该进排序)。代价是 run 不再等长, 归并树因此按 (base,len) 走, 每轮搬的是界内条目数而非 M。
// 各轮的 (base,len) 由同一张长度表的前缀唯一确定, 且前缀在轮间稳定:
//   第 rr 轮第 i 个 run: base = pre[i<<rr], len = pre[(i+1)<<rr] - pre[i<<rr]
//   第 rr 轮 pair p 的输出基址 = pre[p<<(rr+1)] (正好等于它左 run 的输入基址)
// 故只需一张表、发布一次; 唯一的特例是第 0 轮 —— 它的输入还在槽位上(i*runLen0)。

// 排序几何: run 数 P2(>= blockNum 的 2 的幂, 升到每个 run 装得进一次 Sort)、run 长、归并轮数。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortGeometry(ADDR_T n, ADDR_T& P2,
                                                                                          ADDR_T& runLen0,
                                                                                          ADDR_T& nRounds) const
{
    // run 数只由 host 解一次下发: scratch 分区(sortPadM)与归并前缀的 UB 都按它定尺, 内核再推一份
    // 会和那两笔账错位。host 的取值自下界(每个 run 装得进一次 Sort)起算, 故 runLen0 <= sortTile 成立。
    P2 = static_cast<ADDR_T>(tiling_.sortRunCount);
    if (P2 == 0) {
        P2 = 1;
    }
    runLen0 = (n + P2 - 1) / P2;
    nRounds = 0;
    for (ADDR_T q = P2; q > 1; q /= 2) {
        nRounds++;
    }
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortIndices(ADDR_T base, ADDR_T M,
                                                                                           ADDR_T varFirstDim)
{
    // ---------- small-M fast path: a single AscendC::Sort on core 0 ----------
    if (M <= static_cast<ADDR_T>(tiling_.sortTile)) {
        return SortIndicesSmallM(base, M);
    }
    ADDR_T P2 = 0;
    ADDR_T runLen0 = 0;
    ADDR_T nRounds = 0;
    SortGeometry(M, P2, runLen0, nRounds);
    // ping-pong A(scratch)=sel 0, B(sortedIdx/origin)=sel 1. Pick start so the last round lands in B.
    const int curSel = ((nRounds & 1) == 0) ? 1 : 0;
    SortLocalRuns(base, M, P2, runLen0, curSel, varFirstDim);
    // 必须在此回收: TPipe::InitBuffer 是单调 bump 分配器, TBuf 出作用域**不**回收(只有 Reset 回滚)。
    // 不回收则排序组 + 前缀 + 归并组三者共存, 真实峰值远超 host 按单相位反解的容量。
    pipe_.Reset();
    // 前缀缓冲与归并树的输出缓冲同生命周期: 一次搬入、各轮复用(前缀在轮间不变)。
    TBuf<TPosition::VECCALC> bPre;
    pipe_.InitBuffer(bPre, static_cast<uint32_t>((P2 + 1) * sizeof(int32_t) + 32));
    LocalTensor<int32_t> preUb = bPre.Get<int32_t>();
    const event_t e2s = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_S));
    const ADDR_T count = StageRunPrefix(P2, preUb, e2s);
    SortMergeTree(preUb, count, M, P2, runLen0, nRounds, curSel);
    pipe_.Reset();
    return count;
}

// 把 P2 条 run 长度一次批量搬进 UB, 原地算成前缀(pre[0..P2]), 返回 count = pre[P2]。
// 每个核各自算一份: 长度表在 SortLocalRuns 末尾已经 DCCI + SyncAll 过, 各核读到的输入相同,
// 算出的前缀必然相同 —— 因此不需要某个核落盘给别人读, 也不需要额外的集合同步。
// 这里必须是"一次 DMA + UB 内访问": 逐元素访 GM 的记账开销不在固有下界内。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::StageRunPrefix(
    ADDR_T P2, LocalTensor<int32_t>& preUb, event_t e2s)
{
    DataCopyExtParams cp{1, static_cast<uint32_t>(P2 * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(preUb, runLenGm_, cp, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(e2s);
    WaitFlag<HardEvent::MTE2_S>(e2s);
    // 原地改成 exclusive 前缀: pre[i] = sum(len[0..i)), 末项 pre[P2] = count
    ADDR_T acc = 0;
    for (ADDR_T i = 0; i < P2; i++) {
        const ADDR_T t = static_cast<ADDR_T>(preUb.GetValue(static_cast<uint32_t>(i)));
        preUb.SetValue(static_cast<uint32_t>(i), static_cast<int32_t>(acc));
        acc += t;
    }
    preUb.SetValue(static_cast<uint32_t>(P2), static_cast<int32_t>(acc));
    return acc;
}

// 第 rr 轮第 i 个 run 的 (基址, 长度), 取自 UB 里的前缀。rr==0 的输入还在槽位上(i*runLen0),
// 之后各轮都是连续布局。各轮的 (base,len) 全由这一张前缀唯一确定, 且轮间稳定。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::RunSpan(const LocalTensor<int32_t>& preUb,
                                                                                     ADDR_T i, ADDR_T rr,
                                                                                     ADDR_T runLen0, ADDR_T& base,
                                                                                     ADDR_T& len) const
{
    const ADDR_T lo = static_cast<ADDR_T>(preUb.GetValue(static_cast<uint32_t>(i << rr)));
    const ADDR_T hi = static_cast<ADDR_T>(preUb.GetValue(static_cast<uint32_t>((i + 1) << rr)));
    len = hi - lo;
    base = (rr == 0) ? (i * runLen0) : lo;
}

// 缓冲与基线逐块相同(键 / 排序结果 / Sort 载荷 / 全局位置) + 一块 32B 的长度暂存。
// 界外条目的剔除不需要任何额外缓冲: 排完序它们必成前缀(<0)与后缀(>=varFirstDim), 取中间一段即可。
#define SCATTER_SORT_DECL_BUFS()                                                      \
    constexpr int32_t shiftOff = 32 / sizeof(INDICES_T);                              \
    constexpr uint32_t SORT_PAD = 2 * 32;                                             \
    const uint32_t tPad = (static_cast<uint32_t>(tiling_.sortTile) + 31) / 32 * 32;   \
    TBuf<TPosition::VECCALC> bKey, bSorted, bOrigin, bPos64, bLen;                    \
    pipe_.InitBuffer(bKey, tPad * sizeof(INDICES_T) + SORT_PAD);                      \
    pipe_.InitBuffer(bSorted, (tPad + shiftOff) * sizeof(INDICES_T) + SORT_PAD);      \
    pipe_.InitBuffer(bOrigin, tPad * sizeof(uint32_t) + SORT_PAD);                    \
    pipe_.InitBuffer(bPos64, tPad * sizeof(int64_t) + SORT_PAD);                      \
    pipe_.InitBuffer(bLen, 32);                                                       \
    TBuf<TPosition::VECCALC> bUpd, bWide, bPerm;                                      \
    pipe_.InitBuffer(bUpd, valPayload_ ? (tPad * sizeof(PARAMS_T) + SORT_PAD) : 32U); \
    pipe_.InitBuffer(bWide, valPayload_ ? (tPad * sizeof(int32_t) + SORT_PAD) : 32U); \
    pipe_.InitBuffer(bPerm, valPayload_ ? (tPad * sizeof(int32_t) + SORT_PAD) : 32U); \
    LocalTensor<PARAMS_T> updUb = bUpd.template Get<PARAMS_T>();                      \
    LocalTensor<int32_t> wideUb = bWide.template Get<int32_t>();                      \
    LocalTensor<int32_t> permUb = bPerm.template Get<int32_t>();                      \
    LocalTensor<INDICES_T> keyUb = bKey.template Get<INDICES_T>();                    \
    LocalTensor<uint32_t> originUb = bOrigin.template Get<uint32_t>();                \
    LocalTensor<int64_t> pos64Ub = bPos64.template Get<int64_t>();                    \
    LocalTensor<int32_t> lenUb = bLen.template Get<int32_t>();                        \
    LocalTensor<INDICES_T> shiftSorted = bSorted.template Get<INDICES_T>()[shiftOff]; \
    DataCopyPadExtParams<INDICES_T> padIdx{false, 0, 0, 0};                           \
    const event_t e2v = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));  \
    const event_t v2s = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));     \
    const event_t v2m3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3)); \
    const event_t s2m3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3)); \
    const event_t m3s = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_S));  \
    const event_t m3v = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V))

// DataCopyPad 的 UB 源地址需 32B 对齐, 故切片边界向外对齐到这么多个元素。
// 多带进来的界外条目每个 run 不超过 2*(该值-1) 条, 由折叠侧**既有**的越界守卫接住。
#define SCATTER_SLICE_ALIGN ((32 / sizeof(INDICES_T) > 4U) ? (32 / sizeof(INDICES_T)) : 4U)

// ss==1 档: 把本 run 的 updates 按排序置换重排, 以**值的比特**写进位置载荷。
// 为什么: 折叠阶段原先按位置去 xGm 随机取值 —— 每条目一次随机 GM 读, 是该档的主项
// 。改为在局部排序阶段重排,
// 那里本 run 的 updates 在 GM 上是**连续**的, 一次 DMA 进 UB 后用 Reg::Gather 按置换重排,
// 折叠于是变成顺序读, 随机访问彻底消失。归并树/scratch/workspace 一律不动。
// 载荷仍是 int64: 4 字节类型按位重解释后原样放进去(数值即比特), 1 字节类型走仓内既有的
// SubwordWidenToI32。2 字节类型不在此路(其 int16->int32 的位保留通道未验证), 仍走位置载荷。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline bool ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::PermuteRunValues(
    ADDR_T from, ADDR_T cl, LocalTensor<PARAMS_T>& updUb, LocalTensor<int32_t>& wideUb, LocalTensor<int32_t>& permUb,
    LocalTensor<uint32_t>& originUb, LocalTensor<int64_t>& pos64Ub, event_t e2v)
{
    if constexpr (sizeof(PARAMS_T) != sizeof(int32_t) && sizeof(PARAMS_T) != 1 && sizeof(PARAMS_T) != 2) {
        return false;
    } else {
        DataCopyExtParams cpU{1, static_cast<uint32_t>(cl * sizeof(PARAMS_T)), 0, 0, 0};
        DataCopyPad(updUb, xGm_[from], cpU, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        if constexpr (sizeof(PARAMS_T) == 1) {
            SubwordWidenToI32(wideUb, updUb, static_cast<uint32_t>(cl));
        } else if constexpr (sizeof(PARAMS_T) == 2) {
            // 2 字节档: 按**比特**抬进 int32 低半(不是数值转换), 折叠侧按位取回。
            // 否则每条目要回 xGm_ 做一次随机 gather —— 实测那是该档 97% 的标量来源。
            Cast(wideUb, updUb.template ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, static_cast<int32_t>(cl));
        }
        PipeBarrier<PIPE_V>();
        // 按置换取值: Reg::Gather 的索引是元素下标, 与仓内 kth_value / loss 系列用法同款
        __local_mem__ int32_t* srcAddr = (sizeof(PARAMS_T) == sizeof(int32_t)) ?
                                             (__local_mem__ int32_t*)updUb.GetPhyAddr() :
                                             (__local_mem__ int32_t*)wideUb.GetPhyAddr();
        __local_mem__ uint32_t* idxAddr = (__local_mem__ uint32_t*)originUb.GetPhyAddr();
        __local_mem__ int32_t* dstAddr = (__local_mem__ int32_t*)permUb.GetPhyAddr();
        constexpr uint32_t VL = GetVecLen() / sizeof(uint32_t);
        const uint16_t loops = static_cast<uint16_t>((cl + VL - 1) / VL);
        uint32_t remain = static_cast<uint32_t>(cl);
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<uint32_t> idxReg;
            AscendC::Reg::RegTensor<int32_t> valReg;
            for (uint16_t i = 0; i < loops; i++) {
                AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<uint32_t>(remain);
                AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<uint32_t>(i, VL);
                AscendC::Reg::DataCopy(idxReg, idxAddr, off);
                AscendC::Reg::Gather(valReg, srcAddr, idxReg, m);
                AscendC::Reg::StoreAlign(dstAddr + static_cast<uint32_t>(i) * VL, valReg, m);
            }
        }
        PipeBarrier<PIPE_V>();
        // 数值展宽到 int64: 4 字节档这一步保留的是比特(int32 数值即原比特), 折叠侧按位取回
        Cast(pos64Ub, permUb, RoundMode::CAST_NONE, static_cast<int32_t>(cl));
        PipeBarrier<PIPE_V>();
        return true;
    }
}

// 把值载荷按位取回。4 字节档: int64 的低 32 位即原比特; 1 字节档: 低 8 位(SubwordWidenToI32
// 不做符号扩展, 故按原始字节重解释)。拆包在标量侧做, 不需要向量拆包指令。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline PARAMS_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::PayloadToParam(int64_t v) const
{
    if constexpr (sizeof(PARAMS_T) == sizeof(int32_t)) {
        const int32_t w = static_cast<int32_t>(v);
        return *reinterpret_cast<const PARAMS_T*>(&w);
    } else if constexpr (sizeof(PARAMS_T) == 2) {
        const uint16_t h = static_cast<uint16_t>(static_cast<uint32_t>(v) & 0xFFFFU);
        return *reinterpret_cast<const PARAMS_T*>(&h);
    } else {
        const uint8_t b = static_cast<uint8_t>(static_cast<uint32_t>(v) & 0xFFU);
        return *reinterpret_cast<const PARAMS_T*>(&b);
    }
}

// 已排好的键上二分: 第一个 >= bound 的下标。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::LowerBoundKey(
    const LocalTensor<INDICES_T>& keys, ADDR_T n, int64_t bound) const
{
    ADDR_T lo = 0;
    ADDR_T hi = n;
    while (lo < hi) {
        const ADDR_T mid = (lo + hi) / 2;
        if (static_cast<int64_t>(keys.GetValue(static_cast<uint32_t>(mid))) < bound) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// small-M 快路: 0 号核一次 Sort, 整段写回(与基线逐条同序)。
// 这条路**不做界外切片**: M <= sortTile 恰是"没有归并树"的判定, 而本次优化压的是归并搬运量 ——
// 没有归并则剔除界外一分不省,
// 切片+发布长度+读回长度全是净开销(对小用例是净开销)。界外条目照旧由折叠侧既有的越界守卫跳过, 故该路与基线逐位一致。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortIndicesSmallM(ADDR_T base, ADDR_T M)
{
    if (blockIdx_ == 0 && M > 0) {
        SCATTER_SORT_DECL_BUFS();
        DataCopyExtParams cpIdx{1, static_cast<uint32_t>(M * sizeof(INDICES_T)), 0, 0, 0};
        DataCopyPad(keyUb, idxGm_[base], cpIdx, padIdx);
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        AscendC::Sort<INDICES_T, true, scatterSortConfig>(shiftSorted, originUb, keyUb, static_cast<uint32_t>(M));
        bool doneS = false;
        if (valPayload_) {
            doneS = PermuteRunValues(base, M, updUb, wideUb, permUb, originUb, pos64Ub, e2v);
        }
        if (!doneS) {
            Cast(pos64Ub, originUb.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, static_cast<int32_t>(M));
            PipeBarrier<PIPE_V>();
            Adds(pos64Ub, pos64Ub, static_cast<int64_t>(base), static_cast<int32_t>(M));
            PipeBarrier<PIPE_V>();
        }
        DataCopyExtParams cpKey{1, static_cast<uint32_t>(M * sizeof(INDICES_T)), 0, 0, 0};
        DataCopyExtParams cpPos{1, static_cast<uint32_t>(M * sizeof(int64_t)), 0, 0, 0};
        SetFlag<HardEvent::V_MTE3>(v2m3);
        WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyPad(sortedIdxGm_, shiftSorted, cpKey);
        DataCopyPad(originPosGm_, pos64Ub, cpPos);
        pipe_.Reset();
    }
    // 键与位置表都是本核写、全核读 —— 两块都要冲刷。只刷键会让别核读到旧位置(偶发精度错)。
    AscendC::DataCacheCleanAndInvalid<INDICES_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(sortedIdxGm_);
    AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(originPosGm_);
    AscendC::SyncAll();
    return M;
}

// 一个 run: 搬入 -> Sort -> 位置展宽加基址(以上与基线逐条同序) -> 二分出界内区间 -> 向外对齐到 32B。
// 界外条目排完必成前缀(<0)与后缀(>=varFirstDim), 所以"剔除"就是取中间一段, 不需要压缩原语。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortRunAndSlice(
    ADDR_T base, ADDR_T cs, ADDR_T cl, ADDR_T varFirstDim, LocalTensor<INDICES_T>& keyUb,
    LocalTensor<uint32_t>& originUb, LocalTensor<int64_t>& pos64Ub, LocalTensor<INDICES_T>& shiftSorted,
    LocalTensor<PARAMS_T>& updUb, LocalTensor<int32_t>& wideUb, LocalTensor<int32_t>& permUb,
    DataCopyPadExtParams<INDICES_T>& padIdx, event_t e2v, event_t v2s, ADDR_T& loA, ADDR_T& lenOut)
{
    DataCopyExtParams cpIdx{1, static_cast<uint32_t>(cl * sizeof(INDICES_T)), 0, 0, 0};
    DataCopyPad(keyUb, idxGm_[base + cs], cpIdx, padIdx);
    SetFlag<HardEvent::MTE2_V>(e2v);
    WaitFlag<HardEvent::MTE2_V>(e2v);
    AscendC::Sort<INDICES_T, true, scatterSortConfig>(shiftSorted, originUb, keyUb, static_cast<uint32_t>(cl));
    // 局部位置(<= runLen0, 32 位足够) -> 全局位置(base+cs+local, 可超 2^32): 展宽后再加基址,
    // 加法与存储都在 64 位, 这是 M >= 2^32 不回绕的关键一步。
    bool done = false;
    if (valPayload_) {
        done = PermuteRunValues(base + cs, cl, updUb, wideUb, permUb, originUb, pos64Ub, e2v);
    }
    if (!done) {
        // 局部位置(<= runLen0, 32 位足够) -> 全局位置(base+cs+local, 可超 2^32)
        Cast(pos64Ub, originUb.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, static_cast<int32_t>(cl));
        PipeBarrier<PIPE_V>();
        Adds(pos64Ub, pos64Ub, static_cast<int64_t>(base + cs), static_cast<int32_t>(cl));
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_S>(v2s);
    WaitFlag<HardEvent::V_S>(v2s);
    const ADDR_T AL = static_cast<ADDR_T>(SCATTER_SLICE_ALIGN);
    const ADDR_T lo = LowerBoundKey(shiftSorted, cl, 0);
    const ADDR_T hi = LowerBoundKey(shiftSorted, cl, static_cast<int64_t>(varFirstDim));
    loA = lo / AL * AL;
    ADDR_T hiA = (hi + AL - 1) / AL * AL;
    if (hiA > cl) {
        hiA = cl;
    }
    lenOut = (hiA > loA) ? (hiA - loA) : 0;
}

// 长度一律用 DataCopyPad 精确写: 标量 SetValue 走 L1 读改写整条 cache line, 相邻核会互吞字节。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::PublishRunLen(ADDR_T r, ADDR_T lenOut,
                                                                                           LocalTensor<int32_t>& lenUb,
                                                                                           event_t s2m3, event_t m3s)
{
    lenUb.SetValue(0, static_cast<int32_t>(lenOut));
    DataCopyExtParams cpLen{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    SetFlag<HardEvent::S_MTE3>(s2m3);
    WaitFlag<HardEvent::S_MTE3>(s2m3);
    DataCopyPad(runLenGm_[r], lenUb, cpLen);
    SetFlag<HardEvent::MTE3_S>(m3s);
    WaitFlag<HardEvent::MTE3_S>(m3s);
}

// 大 M 第 2 阶段: 各核排自己的 run(r = blockIdx_, blockIdx_+blockN, ...), 排完切出界内区间写回槽位,
// 并把真实长度发布到长度表。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortLocalRuns(ADDR_T base, ADDR_T M,
                                                                                           ADDR_T P2, ADDR_T runLen0,
                                                                                           int curSel,
                                                                                           ADDR_T varFirstDim)
{
    const ADDR_T blockN = static_cast<ADDR_T>(tiling_.blockNum);
    {
        SCATTER_SORT_DECL_BUFS();
        for (ADDR_T r = static_cast<ADDR_T>(blockIdx_); r < P2; r += blockN) {
            const ADDR_T cs = r * runLen0;
            const ADDR_T cl = (cs >= M) ? 0 : ((M - cs < runLen0) ? (M - cs) : runLen0);
            ADDR_T loA = 0;
            ADDR_T lenOut = 0;
            if (cl > 0) {
                SortRunAndSlice(base, cs, cl, varFirstDim, keyUb, originUb, pos64Ub, shiftSorted, updUb, wideUb, permUb,
                                padIdx, e2v, v2s, loA, lenOut);
            }
            if (lenOut > 0) {
                DataCopyExtParams cpKey{1, static_cast<uint32_t>(lenOut * sizeof(INDICES_T)), 0, 0, 0};
                DataCopyExtParams cpPos{1, static_cast<uint32_t>(lenOut * sizeof(int64_t)), 0, 0, 0};
                SetFlag<HardEvent::V_MTE3>(v2m3);
                WaitFlag<HardEvent::V_MTE3>(v2m3);
                if (curSel == 1) {
                    DataCopyPad(sortedIdxGm_[cs], shiftSorted[loA], cpKey);
                    DataCopyPad(originPosGm_[cs], pos64Ub[loA], cpPos);
                } else {
                    DataCopyPad(scratchKeysGm_[cs], shiftSorted[loA], cpKey);
                    DataCopyPad(scratchPosGm_[cs], pos64Ub[loA], cpPos);
                }
                // 本轮 MTE3 读完 shiftSorted/pos64Ub 之前, 不许下一轮的 V/MTE2 覆写它们
                SetFlag<HardEvent::MTE3_V>(m3v);
                WaitFlag<HardEvent::MTE3_V>(m3v);
            }
            PublishRunLen(r, lenOut, lenUb, s2m3, m3s);
        }
    }
    AscendC::DataCacheCleanAndInvalid<INDICES_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(sortedIdxGm_);
    AscendC::SyncAll();
}

// 大 M 归并树(变长 run): 每轮对每个 pair 按 runLen0 宽切片, 切片在全部 pair 上顺序编号后轮转分核 ——
// 切片不跨 pair, 分核又与 pair 大小无关, 故每核拿到的输出恒为 count/blockNum 上下一片。
// 大 M 归并树(变长 run)。布局**事实上均匀**时(count==M, 即一条界外条目都没剔掉), 各 run 长度
// 全等于 runLen0、前缀退化为 pre[i]=i*runLen0, 此时切片归属可直接用算术定位, 不必逐 pair 遍历 ——
// 这不是阈值, 是结构等价判定(长度全等 <=> 没剔除任何条目)。零界外的用例因此与基线等开销。
// merge-path 的 co-rank: 在 [max(0,outPos-rl), min(outPos,ll)] 上二分。每批两次, 与条目数无关。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::CoRank(
    const GlobalTensor<INDICES_T>& ck, ADDR_T lb, ADDR_T ll, ADDR_T rb, ADDR_T rl, ADDR_T outPos) const
{
    constexpr INDICES_T SENT = (sizeof(INDICES_T) == 8) ? static_cast<INDICES_T>(9223372036854775807LL) :
                                                          static_cast<INDICES_T>(2147483647);
    ADDR_T a = (outPos > rl) ? (outPos - rl) : 0;
    ADDR_T b = (outPos < ll) ? outPos : ll;
    while (a < b) {
        const ADDR_T mid = (a + b + 1) / 2;
        const INDICES_T lp = ck.GetValue(lb + mid - 1);
        const ADDR_T rj = outPos - mid;
        const INDICES_T rv = (rj >= rl) ? SENT : ck.GetValue(rb + rj);
        if (lp <= rv) {
            a = mid;
        } else {
            b = mid - 1;
        }
    }
    return a;
}

// 秩式归并的秩计算: self[i] 在 other 中的秩。严格(#{other<self})给左路, 非严格(#{other<=self})给右路,
// 等键时左路在前, 与顺序归并逐位同序。步长式二分: 从最高 2 的幂逐步减半, 固定次数, 每步都合法
// (不用收敛掩码 —— 掩码外 lane 的比较结果未定义, 会把已收敛的边界写成垃圾)。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::RankInto(
    const LocalTensor<INDICES_T>& selfKey, const LocalTensor<INDICES_T>& otherKey, const LocalTensor<int32_t>& posUb,
    uint32_t nSelf, uint32_t nOther, bool strict)
{
    if (nSelf == 0) {
        return;
    }
    // 全程按 32 位 lane: 键宽 8B 时拆成高低两个字, 按 (高, 低) 字典序比较。键寄存器与下标寄存器
    // 必须同 lane 数, 否则掩码按不同 lane 数解释 —— 这正是本函数此前错位半个寄存器的原因。
    constexpr int32_t KW = static_cast<int32_t>(sizeof(INDICES_T) / sizeof(int32_t));
    __local_mem__ int32_t* selfPtr = (__local_mem__ int32_t*)selfKey.GetPhyAddr();
    __local_mem__ int32_t* othPtr = (__local_mem__ int32_t*)otherKey.GetPhyAddr();
    __local_mem__ int32_t* outPtr = (__local_mem__ int32_t*)posUb.GetPhyAddr();
    constexpr uint32_t VL = GetVecLen() / sizeof(int32_t);
    const uint16_t loops = static_cast<uint16_t>((nSelf + VL - 1) / VL);
    uint16_t steps = 0;
    for (uint32_t q = 1; q <= nOther; q *= 2) {
        steps++;
    }
    const int32_t nOth = static_cast<int32_t>(nOther);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> sLo, sHi, oLo, oHi;
        AscendC::Reg::RegTensor<int32_t> loReg, nxtReg, prvReg, capReg, idsReg, gIdx, outReg;
        AscendC::Reg::MaskReg inRange, hit, eqHi, cmpLo;
        uint32_t remain = nSelf;
        for (uint16_t i = 0; i < loops; i++) {
            AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<int32_t>(remain);
            AscendC::Reg::Arange(idsReg, static_cast<int32_t>(0));
            AscendC::Reg::Adds(idsReg, idsReg, static_cast<int32_t>(i) * static_cast<int32_t>(VL), m);
            AscendC::Reg::Muls(gIdx, idsReg, KW, m);
            AscendC::Reg::Gather(sLo, selfPtr, (AscendC::Reg::RegTensor<uint32_t>&)gIdx, m);
            if (KW == 2) {
                AscendC::Reg::Adds(gIdx, gIdx, static_cast<int32_t>(1), m);
                AscendC::Reg::Gather(sHi, selfPtr, (AscendC::Reg::RegTensor<uint32_t>&)gIdx, m);
            }
            AscendC::Reg::Duplicate(loReg, static_cast<int32_t>(0), m);
            AscendC::Reg::Duplicate(capReg, nOth, m);
            for (uint16_t t = 0; t < steps; t++) {
                const int32_t step = static_cast<int32_t>(1) << (steps - 1 - t);
                AscendC::Reg::Adds(nxtReg, loReg, step, m);
                AscendC::Reg::Compare<int32_t, CMPMODE::LE>(inRange, nxtReg, capReg, m);
                AscendC::Reg::Adds(prvReg, nxtReg, static_cast<int32_t>(-1), m);
                AscendC::Reg::Muls(gIdx, prvReg, KW, m);
                AscendC::Reg::Gather(oLo, othPtr, (AscendC::Reg::RegTensor<uint32_t>&)gIdx, inRange);
                if (KW == 2) {
                    AscendC::Reg::Adds(gIdx, gIdx, static_cast<int32_t>(1), m);
                    AscendC::Reg::Gather(oHi, othPtr, (AscendC::Reg::RegTensor<uint32_t>&)gIdx, inRange);
                    AscendC::Reg::Compare<int32_t, CMPMODE::LT>(hit, oHi, sHi, inRange);
                    AscendC::Reg::Compare<int32_t, CMPMODE::EQ>(eqHi, oHi, sHi, inRange);
                    if (strict) {
                        AscendC::Reg::Compare<uint32_t, CMPMODE::LT>(cmpLo, (AscendC::Reg::RegTensor<uint32_t>&)oLo,
                                                                     (AscendC::Reg::RegTensor<uint32_t>&)sLo, inRange);
                    } else {
                        AscendC::Reg::Compare<uint32_t, CMPMODE::LE>(cmpLo, (AscendC::Reg::RegTensor<uint32_t>&)oLo,
                                                                     (AscendC::Reg::RegTensor<uint32_t>&)sLo, inRange);
                    }
                    AscendC::Reg::MaskAnd(cmpLo, cmpLo, eqHi, inRange);
                    AscendC::Reg::MaskOr(hit, hit, cmpLo, inRange);
                } else {
                    if (strict) {
                        AscendC::Reg::Compare<int32_t, CMPMODE::LT>(hit, oLo, sLo, inRange);
                    } else {
                        AscendC::Reg::Compare<int32_t, CMPMODE::LE>(hit, oLo, sLo, inRange);
                    }
                }
                AscendC::Reg::MaskAnd(hit, hit, inRange, m);
                AscendC::Reg::Select(loReg, nxtReg, loReg, hit);
            }
            AscendC::Reg::Add(outReg, idsReg, loReg, m);
            AscendC::Reg::StoreAlign(outPtr + static_cast<uint32_t>(i) * VL, outReg, m);
        }
    }
}

// 按位置写回: 源下标连续、目的下标来自秩。键与载荷都按 int32 视图逐字搬(两者都是 2 个字)。
// 位置互不相同(秩式归并的输出是双射), 故无写冲突。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::PlaceByRank(
    const LocalTensor<INDICES_T>& srcKey, const LocalTensor<int64_t>& srcPay, const LocalTensor<int32_t>& posUb,
    LocalTensor<INDICES_T>& dstKey, LocalTensor<int64_t>& dstPay, uint32_t n)
{
    if (n == 0) {
        return;
    }
    constexpr int32_t KW = static_cast<int32_t>(sizeof(INDICES_T) / sizeof(int32_t));
    constexpr int32_t PW = static_cast<int32_t>(sizeof(int64_t) / sizeof(int32_t));
    __local_mem__ int32_t* sk = (__local_mem__ int32_t*)srcKey.GetPhyAddr();
    __local_mem__ int32_t* sp = (__local_mem__ int32_t*)srcPay.GetPhyAddr();
    __local_mem__ int32_t* dk = (__local_mem__ int32_t*)dstKey.GetPhyAddr();
    __local_mem__ int32_t* dp = (__local_mem__ int32_t*)dstPay.GetPhyAddr();
    __local_mem__ int32_t* ps = (__local_mem__ int32_t*)posUb.GetPhyAddr();
    constexpr uint32_t VL = GetVecLen() / sizeof(int32_t);
    const uint16_t loops = static_cast<uint16_t>((n + VL - 1) / VL);
    uint32_t remain = n;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> posReg, sIdx, dIdx, srcIdx, val;
        for (uint16_t i = 0; i < loops; i++) {
            AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<int32_t>(remain);
            AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<int32_t>(i, VL);
            AscendC::Reg::DataCopy(posReg, ps, off);
            AscendC::Reg::Arange(sIdx, static_cast<int32_t>(0));
            AscendC::Reg::Adds(sIdx, sIdx, static_cast<int32_t>(i) * static_cast<int32_t>(VL), m);
            for (uint16_t w = 0; w < static_cast<uint16_t>(KW); w++) {
                AscendC::Reg::Muls(dIdx, posReg, KW, m);
                AscendC::Reg::Adds(dIdx, dIdx, static_cast<int32_t>(w), m);
                AscendC::Reg::Muls(srcIdx, sIdx, KW, m);
                AscendC::Reg::Adds(srcIdx, srcIdx, static_cast<int32_t>(w), m);
                AscendC::Reg::Gather(val, sk, (AscendC::Reg::RegTensor<uint32_t>&)srcIdx, m);
                AscendC::Reg::Scatter(dk, val, (AscendC::Reg::RegTensor<uint32_t>&)dIdx, m);
            }
            for (uint16_t w = 0; w < static_cast<uint16_t>(PW); w++) {
                AscendC::Reg::Muls(dIdx, posReg, PW, m);
                AscendC::Reg::Adds(dIdx, dIdx, static_cast<int32_t>(w), m);
                AscendC::Reg::Muls(srcIdx, sIdx, PW, m);
                AscendC::Reg::Adds(srcIdx, srcIdx, static_cast<int32_t>(w), m);
                AscendC::Reg::Gather(val, sp, (AscendC::Reg::RegTensor<uint32_t>&)srcIdx, m);
                AscendC::Reg::Scatter(dp, val, (AscendC::Reg::RegTensor<uint32_t>&)dIdx, m);
            }
        }
    }
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::MergeOneSlice(
    const LocalTensor<int32_t>& preUb, LocalTensor<INDICES_T>& okUb, LocalTensor<int64_t>& opUb, ADDR_T pp, ADDR_T j,
    ADDR_T rr, ADDR_T runLen0, ADDR_T count, bool uniform, int curSel, event_t s2m3, event_t m3s)
{
    constexpr INDICES_T SENT = (sizeof(INDICES_T) == 8) ? static_cast<INDICES_T>(9223372036854775807LL) :
                                                          static_cast<INDICES_T>(2147483647);
    GlobalTensor<INDICES_T> ck = (curSel == 1) ? sortedIdxGm_ : scratchKeysGm_;
    GlobalTensor<int64_t> cp = (curSel == 1) ? originPosGm_ : scratchPosGm_;
    const ADDR_T W = runLen0;
    ADDR_T lb = 0;
    ADDR_T ll = 0;
    ADDR_T rb = 0;
    ADDR_T rl = 0;
    ADDR_T oBase = 0;
    if (uniform) {
        const ADDR_T half = runLen0 << rr;
        lb = (2 * pp) * half;
        rb = lb + half;
        ll = (lb >= count) ? 0 : ((count - lb < half) ? (count - lb) : half);
        rl = (rb >= count) ? 0 : ((count - rb < half) ? (count - rb) : half);
        oBase = lb;
    } else {
        RunSpan(preUb, 2 * pp, rr, runLen0, lb, ll);
        RunSpan(preUb, 2 * pp + 1, rr, runLen0, rb, rl);
        oBase = static_cast<ADDR_T>(preUb.GetValue(static_cast<uint32_t>(pp << (rr + 1))));
    }
    const ADDR_T oTot = ll + rl;
    const ADDR_T localLo = j * W;
    if (localLo >= oTot) {
        return;
    }
    const ADDR_T outN = (oTot - localLo < W) ? (oTot - localLo) : W;
    // 本批两端各算一次 co-rank: 起点给两路起始下标, 终点给本批各取几个。
    const ADDR_T iMin = CoRank(ck, lb, ll, rb, rl, localLo);
    const ADDR_T iEnd = CoRank(ck, lb, ll, rb, rl, localLo + outN);
    const ADDR_T li = lb + iMin;
    const ADDR_T ri = rb + (localLo - iMin);
    const uint32_t nL = static_cast<uint32_t>(iEnd - iMin);
    const uint32_t nR = static_cast<uint32_t>(outN) - nL;
    // 上一片的秩计算还在读两路暂存, 本片的搬入会覆写它们 —— V -> MTE2 必须排序。
    SetFlag<HardEvent::V_MTE2>(mgV2E2_);
    WaitFlag<HardEvent::V_MTE2>(mgV2E2_);
    if (nL > 0) {
        const DataCopyExtParams cpLK{1, static_cast<uint32_t>(nL * sizeof(INDICES_T)), 0, 0, 0};
        const DataCopyExtParams cpLP{1, static_cast<uint32_t>(nL * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(mgLKeyUb_, ck[li], cpLK, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
        DataCopyPad(mgLPayUb_, cp[li], cpLP, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    }
    if (nR > 0) {
        const DataCopyExtParams cpRK{1, static_cast<uint32_t>(nR * sizeof(INDICES_T)), 0, 0, 0};
        const DataCopyExtParams cpRP{1, static_cast<uint32_t>(nR * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(mgRKeyUb_, ck[ri], cpRK, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
        DataCopyPad(mgRPayUb_, cp[ri], cpRP, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_V>(mgE2V_);
    WaitFlag<HardEvent::MTE2_V>(mgE2V_);
    RankInto(mgLKeyUb_, mgRKeyUb_, mgPosUb_, nL, nR, true);
    AscendC::PipeBarrier<PIPE_V>();
    PlaceByRank(mgLKeyUb_, mgLPayUb_, mgPosUb_, okUb, opUb, nL);
    AscendC::PipeBarrier<PIPE_V>();
    RankInto(mgRKeyUb_, mgLKeyUb_, mgPosUb_, nR, nL, false);
    AscendC::PipeBarrier<PIPE_V>();
    PlaceByRank(mgRKeyUb_, mgRPayUb_, mgPosUb_, okUb, opUb, nR);
    AscendC::PipeBarrier<PIPE_V>();
    DataCopyExtParams cpSK{1, static_cast<uint32_t>(outN * sizeof(INDICES_T)), 0, 0, 0};
    DataCopyExtParams cpSP{1, static_cast<uint32_t>(outN * sizeof(int64_t)), 0, 0, 0};
    SetFlag<HardEvent::V_MTE3>(mgV2E3_);
    WaitFlag<HardEvent::V_MTE3>(mgV2E3_);
    if (curSel == 1) {
        DataCopyPad(scratchKeysGm_[oBase + localLo], okUb, cpSK);
        DataCopyPad(scratchPosGm_[oBase + localLo], opUb, cpSP);
    } else {
        DataCopyPad(sortedIdxGm_[oBase + localLo], okUb, cpSK);
        DataCopyPad(originPosGm_[oBase + localLo], opUb, cpSP);
    }
    SetFlag<HardEvent::MTE3_V>(mgE32V_);
    WaitFlag<HardEvent::MTE3_V>(mgE32V_);
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortMergeTree(
    const LocalTensor<int32_t>& preUb, ADDR_T count, ADDR_T M, ADDR_T P2, ADDR_T runLen0, ADDR_T nRounds, int curSel)
{
    constexpr uint32_t SORT_PAD = 2 * 32;
    const uint32_t tPad = (static_cast<uint32_t>(tiling_.sortTile) + 31) / 32 * 32;
    const ADDR_T blockN = static_cast<ADDR_T>(tiling_.blockNum);
    if (count == 0) {
        return; // 全部索引越界: 无条目可归并。count 全核同值, 早退一致
    }
    const bool uniform = (count == M);
    TBuf<TPosition::VECCALC> bOK, bOP, bLK, bRK, bLP, bRP, bPos;
    pipe_.InitBuffer(bOK, tPad * sizeof(INDICES_T) + SORT_PAD);
    pipe_.InitBuffer(bOP, tPad * sizeof(int64_t) + SORT_PAD);
    pipe_.InitBuffer(bLK, tPad * sizeof(INDICES_T) + SORT_PAD);
    pipe_.InitBuffer(bRK, tPad * sizeof(INDICES_T) + SORT_PAD);
    pipe_.InitBuffer(bLP, tPad * sizeof(int64_t) + SORT_PAD);
    pipe_.InitBuffer(bRP, tPad * sizeof(int64_t) + SORT_PAD);
    pipe_.InitBuffer(bPos, tPad * sizeof(int32_t) + SORT_PAD);
    LocalTensor<INDICES_T> okUb = bOK.Get<INDICES_T>();
    LocalTensor<int64_t> opUb = bOP.Get<int64_t>();
    mgLKeyUb_ = bLK.Get<INDICES_T>();
    mgRKeyUb_ = bRK.Get<INDICES_T>();
    mgLPayUb_ = bLP.Get<int64_t>();
    mgRPayUb_ = bRP.Get<int64_t>();
    mgPosUb_ = bPos.Get<int32_t>();
    mgE2V_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    mgV2E3_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    mgE32V_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V));
    mgV2E2_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
    mgV2S_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    const event_t s2m3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
    const event_t m3s = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_S));
    for (ADDR_T rr = 0; rr < nRounds; rr++) {
        const ADDR_T nPair = P2 >> (rr + 1);
        if (uniform) {
            // 均匀布局: 第 t 片属于 pair t>>(rr+1)、片内序号 t & (2^(rr+1)-1), 直接算术定位
            const ADDR_T per = static_cast<ADDR_T>(1) << (rr + 1);
            for (ADDR_T t = static_cast<ADDR_T>(blockIdx_); t < P2; t += blockN) {
                MergeOneSlice(preUb, okUb, opUb, t / per, t - (t / per) * per, rr, runLen0, count, true, curSel, s2m3,
                              m3s);
            }
        } else {
            ADDR_T t = 0; // 全局切片序号, 用于轮转分核
            for (ADDR_T pp = 0; pp < nPair; pp++) {
                ADDR_T lb = 0;
                ADDR_T ll = 0;
                ADDR_T rb = 0;
                ADDR_T rl = 0;
                RunSpan(preUb, 2 * pp, rr, runLen0, lb, ll);
                RunSpan(preUb, 2 * pp + 1, rr, runLen0, rb, rl);
                const ADDR_T nsp = (ll + rl + runLen0 - 1) / runLen0;
                for (ADDR_T j = 0; j < nsp; j++, t++) {
                    if (t % blockN != static_cast<ADDR_T>(blockIdx_)) {
                        continue;
                    }
                    MergeOneSlice(preUb, okUb, opUb, pp, j, rr, runLen0, count, false, curSel, s2m3, m3s);
                }
            }
        }
        // 本轮写的是键+位置两块, 且 curSel 决定落在哪一对; 四块全刷最省心, 代价是一次 DCCI。
        AscendC::DataCacheCleanAndInvalid<INDICES_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(sortedIdxGm_);
        AscendC::DataCacheCleanAndInvalid<INDICES_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(scratchKeysGm_);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(originPosGm_);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(scratchPosGm_);
        curSel ^= 1;
        AscendC::SyncAll();
    }
}
// 本核是否整体接管该段。段完整落在范围内自然整体处理; MUL 浮点路径则一律整体接管(行归属),
// 因为 updates 单独连乘会脱离 var 的量级约束而溢出 —— 同 SortDivRowProcess 的取舍。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline bool ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::TakeSegmentWhole(ADDR_T segEnd,
                                                                                              ADDR_T posEnd)
{
    if constexpr (Mode == MODE_MUL && AscendC::IsSameType<AccT, float>::value) {
        return true;
    }
    return segEnd <= posEnd;
}

// 取较小值(避免三目表达式占行, 且语义直白)。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::MinAddr(ADDR_T a, ADDR_T b)
{
    return (a < b) ? a : b;
}

// MUL 浮点走行归属时, 左边缘那段由前一个核整体接管, 本核直接跳过它; 其余 Mode 原样返回。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline ADDR_T ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SkipSpilledLeftEdge(ADDR_T k, ADDR_T M)
{
    if constexpr (Mode == MODE_MUL && AscendC::IsSameType<AccT, float>::value) {
        while (k > 0 && k < M && RowOf(k) == RowOf(k - 1)) {
            k++;
        }
    }
    return k;
}

// Sort-based position-split reducer for MUL/MAX/MIN (all three are associative+commutative, so a row's
// updates can be split across cores and combined). Phase1 (SortIndices) groups equal indices contiguously.
// Phase3: every core walks the sorted array, owns the segments whose start falls in its count-balanced
// position range [blockIdx*M/P,(blockIdx+1)*M/P), and for each owned segment (one var row) folds that row's
// updates (MUL: product; MAX/MIN: max/min) into var[row] -- a single contention-free write. A segment that
// spills past the range boundary is split: each covering core writes an in-range partial, the owner folds
// them (3b). The count-balanced split is what keeps each core's segment walk O(M/P) (not O(M)) and spreads
// a hot all-to-one row across cores -- the two things the DIV column/row split cannot both do.
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortReduceProcessChunk(ADDR_T base,
                                                                                                    ADDR_T M,
                                                                                                    ADDR_T sliceSize,
                                                                                                    ADDR_T varFirstDim)
{
    // ACC: float for fp16 (match golden fp32 intermediate); native for fp32/int32; int32 for int8/uint8.
    // The int8/uint8 widening is forced by HARDWARE -- vmul has no 8-bit form -- not by math (mod 256 is
    // preserved through int32 wrapping). int8/uint8 widen/narrow via Reg (high-level Cast i8<->i32 is
    // broken on this device); fp16 via Cast; fp32/int32 are native.
    using ACC = AccT;
    // 界外条目在装载时已被丢弃, 故这里起 M 就是界内条目数(折叠与分核都按它)。
    valPayload_ = false;
    M = SortIndices(base, M, varFirstDim);
    pipe_.Reset(); // free phase-1 sort/merge UB before the phase-3 buffers (else they coexist -> UB overflow)

    // 轴选择由 host 按搬运量模型下发; 此处按真实片长兜可行性 —— 每核不足 2 个位置时位置切分无出口。
    if (tiling_.parallelAxis == 1UL || M <= static_cast<ADDR_T>(tiling_.blockNum)) {
        SortColumnsParallel(M, sliceSize, varFirstDim);
        return;
    }

    // -------- Phase 3: every core reduces its count-balanced segments --------
    const ADDR_T posBegin = blockIdx_ * M / static_cast<ADDR_T>(tiling_.blockNum);
    const ADDR_T posEnd = (blockIdx_ + 1) * M / static_cast<ADDR_T>(tiling_.blockNum);
    // Under the tiling invariant blockNum <= M every core owns >=1 sorted position (posBegin < posEnd). We do
    // NOT early-return on an empty range: the per-chunk SyncAll barriers below are collective, so a core that
    // bailed here would hang every core that still has work. If a future tiling change ever breaks the
    // invariant, ownsRange keeps the empty core OUT of the fold (which would otherwise emit a spurious
    // left-edge partial) but still INSIDE every barrier -- degrading to alive-but-wrong, never to deadlock.
    const bool ownsRange = posBegin < posEnd;
    // Deep-prefetch double-buffer for the update-row loads (scattered, latency-bound: keep PREFETCH_DEPTH
    // DMAs in flight). The product is PER-COLUMN independent, so a wide row is processed in column chunks of
    // CHUNK = min(sliceSize, CHUNK_MAX), where CHUNK_MAX is the widest chunk that fits the phase-3 UB budget.
    // This makes sliceSize unbounded -- the chunk is a UB-derived tile, not a cap.
    // 列切分上限由 host 按 UB 实测容量反解后下发(见 tiling 的 ubChunkMax), kernel 只做取小。
    const ADDR_T CHUNK = MinAddr(sliceSize, static_cast<ADDR_T>(tiling_.ubChunkMax));
    const uint32_t cPad = (static_cast<uint32_t>(CHUNK) + 31) / 32 * 32;
    const ADDR_T sAlign = (CHUNK + 7) / 8 * 8; // per-core partial slot stride (one chunk wide)
    TBuf<TPosition::VECCALC> bAcc, bVar, bRowAcc;
    TQue<QuePosition::VECIN, PREFETCH_DEPTH> updQue;
    pipe_.InitBuffer(bAcc, cPad * sizeof(ACC));
    pipe_.InitBuffer(bVar, cPad * sizeof(PARAMS_T));
    pipe_.InitBuffer(bRowAcc, cPad * sizeof(ACC));
    pipe_.InitBuffer(updQue, PREFETCH_DEPTH, cPad * sizeof(PARAMS_T));
    LocalTensor<ACC> accUb = bAcc.Get<ACC>();
    LocalTensor<PARAMS_T> varUb = bVar.Get<PARAMS_T>();
    LocalTensor<ACC> rowAccUb = bRowAcc.Get<ACC>();
    // MAX/MIN int8 needs a signed-extend scratch (the int32 widen is zero-extended).
    TBuf<TPosition::VECCALC> bTmp;
    pipe_.InitBuffer(bTmp, ScaledTmpElems(cPad) * sizeof(int32_t));
    LocalTensor<int32_t> tmp = bTmp.Get<int32_t>();
    BindScaledState(tmp, cPad);
    const event_t evMV0 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    const event_t evVM3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    const event_t evM3M2 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_MTE2));
    const event_t evVM2 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
    const event_t evVS = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    const event_t evSM3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
    DataCopyPadExtParams<PARAMS_T> pad{false, 0, 0, 0};
    DataCopyPadExtParams<ACC> padAcc{false, 0, 0, 0};

    // every core runs the SAME chunk count (sliceSize/CHUNK is tiling-derived) so the per-chunk SyncAll
    // stays collective; blockNum <= M guarantees posBegin < posEnd, so no core skips the barrier.
    for (ADDR_T c0 = 0; c0 < sliceSize; c0 += CHUNK) {
        const ADDR_T chunkW = (sliceSize - c0 < CHUNK) ? (sliceSize - c0) : CHUNK;
        DataCopyExtParams cp{1, static_cast<uint32_t>(chunkW * sizeof(PARAMS_T)), 0, 0, 0};
        DataCopyExtParams cpAcc{1, static_cast<uint32_t>(chunkW * sizeof(ACC)), 0, 0, 0};
        ADDR_T ownerSplitRow = -1;
        ADDR_T ownerSplitEnd = 0;
        // empty-range core (only reachable if blockNum <= M is ever violated): skip the fold but still hit the
        // barriers below. ownerSplitRow stays -1, so SortPhase3bCombine is a no-op for it too.
        if (ownsRange) {
            SortPhase3aFold(posBegin, posEnd, M, sliceSize, varFirstDim, c0, chunkW, sAlign, accUb, varUb, rowAccUb,
                            tmp, updQue, evMV0, evVM3, evM3M2, cp, cpAcc, pad, ownerSplitRow, ownerSplitEnd, evVS,
                            evSM3);
        }
        // flush this core's MTE3 partial writes to GM before the barrier, so the owner core's MTE2 reads in
        // 3b see fresh data (same cross-core consistency guard as SortIndices' sortedIdxGm_ flush).
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(partialGm_);
        AscendC::SyncAll(); // #2: every contributing core's partial for this chunk is in the workspace
        SortPhase3bCombine(M, sliceSize, c0, chunkW, sAlign, ownerSplitRow, ownerSplitEnd, accUb, varUb, rowAccUb, tmp,
                           evMV0, evVM3, evM3M2, evVM2, cp, cpAcc, pad, padAcc, evVS, evSM3);
        // barrier before the next chunk reuses the partial workspace: this chunk's 3b reads of partialGm_
        // must finish before the next chunk's 3a overwrites the same per-core slots (different cores). The
        // last chunk has no successor, so skip it (single-chunk cases pay no extra barrier).
        if (c0 + CHUNK < sliceSize) {
            AscendC::SyncAll();
        }
    }
}

// SortReduceProcess Phase 3a: in-range fold for columns [c0,c0+chunkW). Whole segments fold var-first and
// write var; a segment that spans this core's right boundary writes a pure in-range partial to
// partialGm_[blockIdx] and returns its (row,end) in ownerSplitRow/ownerSplitEnd for phase 3b. The left-edge
// 左边缘段(起点落在前一个核的范围内)的折叠: 本核只把范围内的部分算成 partial 落 workspace,
// 由持有该段起点的核在 3b 合并。抽出以免 SortPhase3aFold 继续膨胀。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::FoldSpilledLeftEdge(
    ADDR_T& k, ADDR_T posEnd, ADDR_T varFirstDim, ADDR_T sliceSize, ADDR_T c0, ADDR_T chunkW, ADDR_T sAlign,
    LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
    TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, event_t evMV0, event_t evVM3, event_t evM3M2,
    const DataCopyExtParams& cp, const DataCopyExtParams& cpAcc, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    using ACC = AccT;
    ADDR_T r = RowOf(k);
    ADDR_T s = k;
    while (k < posEnd && RowOf(k) == r) {
        k++;
    }
    if (r >= 0 && static_cast<ADDR_T>(r) < varFirstDim) {
        ADDR_T p0 = originPosGm_.GetValue(s);
        LoadWiden(accUb, varUb, xGm_, static_cast<ADDR_T>(p0) * sliceSize + c0, chunkW, evMV0, cp, pad);
        if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN) && AscendC::IsSameType<PARAMS_T, int8_t>::value) {
            ShiftRight(tmp, accUb, INT8_SIGN_SHIFT, static_cast<int32_t>(chunkW));
            Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(chunkW));
            Sub(accUb, accUb, tmp, static_cast<int32_t>(chunkW));
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Mode == MODE_MUL) {
            MulRangeIntoAcc(accUb, rowAccUb, tmp, updQue, s + 1, k, sliceSize, c0, chunkW, cp, pad);
        } else {
            MaxMinRangeIntoAcc(accUb, rowAccUb, tmp, updQue, s + 1, k, sliceSize, c0, chunkW, cp, pad);
        }
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3); // pure partial, no narrow
        DataCopyPad(partialGm_[static_cast<ADDR_T>(blockIdx_) * sAlign].template ReinterpretCast<ACC>(), accUb, cpAcc);
        SetFlag<HardEvent::MTE3_MTE2>(evM3M2);
        WaitFlag<HardEvent::MTE3_MTE2>(evM3M2); // store before reuse
    }
}

// 救援触发: 非有限、零(本段非空), 或 MUL 窄回值贴输出 dtype 边界带(该处 1ulp 漂移即翻越表示域)。

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortPhase3aFold(
    ADDR_T posBegin, ADDR_T posEnd, ADDR_T M, ADDR_T sliceSize, ADDR_T varFirstDim, ADDR_T c0, ADDR_T chunkW,
    ADDR_T sAlign, LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb, LocalTensor<AccT>& rowAccUb,
    LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, event_t evMV0, event_t evVM3,
    event_t evM3M2, const DataCopyExtParams& cp, const DataCopyExtParams& cpAcc,
    const DataCopyPadExtParams<PARAMS_T>& pad, ADDR_T& ownerSplitRow, ADDR_T& ownerSplitEnd, event_t evVS,
    event_t evSM3)
{
    using ACC = AccT;
    // -------- Phase 3a: in-range product for columns [c0,c0+chunkW). Whole segments -> var; segments
    // spanning a core boundary -> partial to partialGm_[core], combined by the owner in phase 3b. --------
    // MUL 浮点走行归属: 左边缘段整体归前一个核, 本核直接跳过(见 TakeSegmentWhole 的说明)。
    ADDR_T k = SkipSpilledLeftEdge(posBegin, M);
    if (k > 0 && k < posEnd && RowOf(k) == RowOf(k - 1)) { // left edge spilled in
        FoldSpilledLeftEdge(k, posEnd, varFirstDim, sliceSize, c0, chunkW, sAlign, accUb, varUb, rowAccUb, tmp, updQue,
                            evMV0, evVM3, evM3M2, cp, cpAcc, pad);
    }
    while (k < posEnd && k < M) {
        ADDR_T r = RowOf(k);
        ADDR_T segStart = k;
        while (k < M && RowOf(k) == r) {
            k++;
        }
        ADDR_T segEnd = k;
        if (r < 0 || static_cast<ADDR_T>(r) >= varFirstDim) {
            if (segEnd > posEnd) {
                break;
            }
            continue;
        }
        const ADDR_T base = static_cast<ADDR_T>(r) * sliceSize + c0;
        // MUL 浮点采用行归属: 跨出本核范围的段也由起始核整体折叠(var-first), 不拆成跨核 partial。
        // 理由与 SortDivRowProcess 相同 —— updates 单独连乘会冲出 fp32 范围("the divisor product
        // overflows"), 而 var 从头参与时中间值受其量级约束。拆分虽能分摊热点行, 但会把本可表示的
        // 结果算成 ±inf, 与参考实现(var-first)的折叠顺序产生系统性分歧。
        if (TakeSegmentWhole(segEnd, posEnd)) { // var-first fold, write var
            LoadWiden(accUb, varUb, outputGm_, base, chunkW, evMV0, cp, pad);
            if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN) &&
                          AscendC::IsSameType<PARAMS_T, int8_t>::value) {
                ShiftRight(tmp, accUb, INT8_SIGN_SHIFT, static_cast<int32_t>(chunkW));
                Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(chunkW));
                Sub(accUb, accUb, tmp, static_cast<int32_t>(chunkW));
                PipeBarrier<PIPE_V>();
            }
            if constexpr (Mode == MODE_MUL) {
                MulRangeIntoAcc(accUb, rowAccUb, tmp, updQue, segStart, segEnd, sliceSize, c0, chunkW, cp, pad);
            } else {
                MaxMinRangeIntoAcc(accUb, rowAccUb, tmp, updQue, segStart, segEnd, sliceSize, c0, chunkW, cp, pad);
            }
            NarrowStore(accUb, varUb, outputGm_, base, chunkW, evVM3, cp);
            // the store (MTE3) reads accUb/varUb; the NEXT segment's load (MTE2) reuses them -> wait
            SetFlag<HardEvent::MTE3_MTE2>(evM3M2);
            WaitFlag<HardEvent::MTE3_MTE2>(evM3M2);
            if (segEnd > posEnd)
                break; // 该段已整体处理完, 后续位置归下一个核
        } else {       // owner of a split row -> pure in-range partial, finish in 3b
            ADDR_T p0 = originPosGm_.GetValue(segStart);
            LoadWiden(accUb, varUb, xGm_, static_cast<ADDR_T>(p0) * sliceSize + c0, chunkW, evMV0, cp, pad);
            if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN) && AscendC::IsSameType<PARAMS_T, int8_t>::value) {
                ShiftRight(tmp, accUb, INT8_SIGN_SHIFT, static_cast<int32_t>(chunkW));
                Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(chunkW));
                Sub(accUb, accUb, tmp, static_cast<int32_t>(chunkW));
                PipeBarrier<PIPE_V>();
            }
            if constexpr (Mode == MODE_MUL) {
                MulRangeIntoAcc(accUb, rowAccUb, tmp, updQue, segStart + 1, posEnd, sliceSize, c0, chunkW, cp, pad);
            } else {
                MaxMinRangeIntoAcc(accUb, rowAccUb, tmp, updQue, segStart + 1, posEnd, sliceSize, c0, chunkW, cp, pad);
            }
            ownerSplitRow = r;
            ownerSplitEnd = segEnd;
            break;
        }
    }
}
// SortReduceProcess Phase 3b: the owner of a split row folds the covering cores' in-range partials (blockIdx+1
// .. while their range start is inside the segment) plus var[r], then narrow-stores var[r]. A no-op when this
// core did not own a split row.
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortPhase3bCombine(
    ADDR_T M, ADDR_T sliceSize, ADDR_T c0, ADDR_T chunkW, ADDR_T sAlign, ADDR_T ownerSplitRow, ADDR_T ownerSplitEnd,
    LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
    event_t evMV0, event_t evVM3, event_t evM3M2, event_t evVM2, const DataCopyExtParams& cp,
    const DataCopyExtParams& cpAcc, const DataCopyPadExtParams<PARAMS_T>& pad, const DataCopyPadExtParams<AccT>& padAcc,
    event_t evVS, event_t evSM3)
{
    using ACC = AccT;
    // -------- Phase 3b: owner folds the covering cores' partials (blockIdx+1.. while their range start is
    // inside the segment -- direct test, the segEnd*P/M inverse is off by one at floor boundaries) + var --
    if (ownerSplitRow >= 0) {
        const ADDR_T r = ownerSplitRow;
        const ADDR_T base = static_cast<ADDR_T>(r) * sliceSize + c0;
        const ADDR_T bn = static_cast<ADDR_T>(tiling_.blockNum);
        for (ADDR_T c = static_cast<ADDR_T>(blockIdx_) + 1; c < bn && c * M / bn < ownerSplitEnd; c++) {
            DataCopyPad(rowAccUb, partialGm_[c * sAlign].template ReinterpretCast<ACC>(), cpAcc, padAcc);
            SetFlag<HardEvent::MTE2_V>(evMV0);
            WaitFlag<HardEvent::MTE2_V>(evMV0);
            // combine this covering core's partial (already in the signed ACC, so no re-sign-extend)
            if constexpr (Mode == MODE_MUL) {
                Mul(accUb, accUb, rowAccUb, static_cast<int32_t>(chunkW));
            } else if constexpr (Mode == MODE_MAX) {
                Max(accUb, accUb, rowAccUb, static_cast<int32_t>(chunkW));
            } else {
                Min(accUb, accUb, rowAccUb, static_cast<int32_t>(chunkW));
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evVM2);
            WaitFlag<HardEvent::V_MTE2>(evVM2); // combine read before reload
        }
        LoadWiden(rowAccUb, varUb, outputGm_, base, chunkW, evMV0, cp, pad); // fold in var[r]
        if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN) && AscendC::IsSameType<PARAMS_T, int8_t>::value) {
            ShiftRight(tmp, rowAccUb, INT8_SIGN_SHIFT, static_cast<int32_t>(chunkW));
            Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(chunkW));
            Sub(rowAccUb, rowAccUb, tmp, static_cast<int32_t>(chunkW));
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Mode == MODE_MUL) {
            Mul(accUb, accUb, rowAccUb, static_cast<int32_t>(chunkW));
        } else if constexpr (Mode == MODE_MAX) {
            Max(accUb, accUb, rowAccUb, static_cast<int32_t>(chunkW));
        } else {
            Min(accUb, accUb, rowAccUb, static_cast<int32_t>(chunkW));
        }
        PipeBarrier<PIPE_V>();
        // 救援需要整段 updates: 从 ownerSplitEnd 向下扫出同行最左排序位(段全局起点)。
        ADDR_T segStart3b = ownerSplitEnd;
        while (segStart3b > 0 && RowOf(segStart3b - 1) == r) {
            segStart3b--;
        }
        NarrowStore(accUb, varUb, outputGm_, base, chunkW, evVM3, cp);
        // the store (MTE3) reads accUb/varUb; the next chunk's loads (MTE2) reuse them -> wait
        SetFlag<HardEvent::MTE3_MTE2>(evM3M2);
        WaitFlag<HardEvent::MTE3_MTE2>(evM3M2);
    }
}

// Deep-prefetch sequential divide: accUb /= updates[originPos[startJ..endJ)] in sorted order, in the ACC
// type (float for fp16/fp32, int32 for int8/uint8/int32 -- the same ACC as MUL, so LoadWiden/NarrowStore are
// reused). Two reference-matching subtleties:
//   - INTEGER division must be EXACT trunc-toward-zero (the reference uses int64, so fp32 would lose
//     precision above 2^24); the hardware int32 vector Div is exact integer division, so divide natively.
//   - INTEGER /0 must KEEP var unchanged (the reference's choice for the C++ UB). Each 0 divisor is replaced
//     by 1 (var/1 = var) via safe = upd + (upd==0). With /0 a no-op, integer division is order-independent
//     (a theorem), so the sorted order matches the reference bit-for-bit.
// FLOAT /0 -> +-inf exactly like the reference, so no divisor fix-up. Either way var is divided directly --
// no product is formed (it would overflow where the reference's sequential divide stays bounded).
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::DivRangeIntoVar(
    LocalTensor<AccT>& accUb, LocalTensor<AccT>& updAcc, LocalTensor<int32_t>& tmp,
    TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff,
    ADDR_T width, const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad)
{
    if (startJ >= endJ) {
        return;
    }
    constexpr ADDR_T AHEAD = static_cast<ADDR_T>(PREFETCH_AHEAD); // 留一笔给正在相除的行
    const ADDR_T cnt = endJ - startJ;
    const ADDR_T primed = (cnt < AHEAD) ? cnt : AHEAD;
    PrimePrefetch(updQue, startJ, primed, rowStride, colOff, cp, pad); // origin read from GM (O(M/P) walk)
    constexpr bool kScaledDiv = kScaledFold && (Mode == MODE_DIV);
    constexpr bool kFixSubDiv = kScaledDiv && AscendC::IsSameType<PARAMS_T, AccT>::value;
    if constexpr (kScaledDiv) {
        // 暂存借用 updAcc: 它要到循环里才被写, 此刻空闲
        if constexpr (kFixSubDiv) {
            ScaledSplitVec<true>(accUb, scaledDlt_, scaledMk_, scaledMk2_, updAcc, static_cast<int32_t>(width));
        } else {
            ScaledSplitVec<false>(accUb, scaledDlt_, scaledMk_, scaledMk2_, updAcc, static_cast<int32_t>(width));
        }
        Adds(scaledExp_, scaledDlt_, 0, static_cast<int32_t>(width));
        PipeBarrier<PIPE_V>();
    }
    for (ADDR_T j = 0; j < cnt; j++) {
        LocalTensor<PARAMS_T> curRaw = updQue.template DeQue<PARAMS_T>();
        PrefetchAhead(updQue, startJ, j, cnt, AHEAD, rowStride, colOff, cp, pad);
        if constexpr (AscendC::IsSameType<AccT, int32_t>::value) { // int8/uint8/int32: exact int32 Div
            if constexpr (sizeof(PARAMS_T) == 1) {
                SubwordWidenToI32(updAcc, curRaw, static_cast<uint32_t>(width)); // int8/uint8 -> int32 (zero-ext)
                if constexpr (AscendC::IsSameType<PARAMS_T, int8_t>::value) {
                    PipeBarrier<PIPE_V>(); // sign-extend int8: v-=256*(v>>7)
                    ShiftRight(tmp, updAcc, INT8_SIGN_SHIFT, static_cast<int32_t>(width));
                    Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(width));
                    Sub(updAcc, updAcc, tmp, static_cast<int32_t>(width));
                }
            } else {
                Adds(updAcc, curRaw, 0, static_cast<int32_t>(width)); // int32: copy out of the queue
            }
            PipeBarrier<PIPE_V>();
            // 除数判零用精确等值比较 + Select(同 ops-math truncate_div/mod 的做法)。不可用 Abs 等算术
            // 变换: |INT_MIN| 不可表示, Abs 溢出回绕后判零失效, 除数会被误换成 1。
            // 掩码借 tmp 的存储: int8 符号扩展已用完 tmp, 二者不重叠。
            LocalTensor<uint8_t> zmask = tmp.template ReinterpretCast<uint8_t>();
            CompareScalar(zmask, updAcc, static_cast<AccT>(0), CMPMODE::NE, static_cast<int32_t>(width));
            PipeBarrier<PIPE_V>();
            Select(updAcc, zmask, updAcc, static_cast<AccT>(1), SELMODE::VSEL_TENSOR_SCALAR_MODE,
                   static_cast<int32_t>(width)); // upd!=0 保留, ==0 换成 1(除完即原值, 契约: 保持 var)
            PipeBarrier<PIPE_V>();
            Div(accUb, accUb, updAcc, static_cast<int32_t>(width)); // exact int32 trunc; /0 kept var
        } else { // 浮点: 缩放域一步除 —— 除数拆尾数/指数, 尾数相除、指数相减, 再单侧下修。
                 // 0/±inf/NaN 的尾数就是原值, 直除即得 IEEE 结果(/0 -> ±inf, /inf -> ±0)。
            if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) {
                // 位级拷贝, 不用 Adds(...,0): 后者把 -0.0 的符号吃掉(-0+0=+0), 除数是负零时
                // var/(-0.0)=+inf 会被算成 -inf(实测 ScatterDiv_L1_149)。
                CopyBitExact(updAcc, curRaw, static_cast<int32_t>(width));
            } else {
                Cast(updAcc, curRaw, RoundMode::CAST_NONE, static_cast<int32_t>(width));
            }
            PipeBarrier<PIPE_V>();
            if constexpr (kFixSubDiv) {
                // 暂存借本轮 curRaw: 值已拷进 updAcc, 队列这块在 FreeTensor 之前不再被读
                LocalTensor<AccT> scratch = curRaw.template ReinterpretCast<AccT>();
                ScaledSplitVec<true>(updAcc, scaledDlt_, scaledMk_, scaledMk2_, scratch,
                                     static_cast<int32_t>(width));
            } else {
                ScaledSplitVec<false>(updAcc, scaledDlt_, scaledMk_, scaledMk2_, updAcc,
                                      static_cast<int32_t>(width)); // 暂存不参与(FixSub=false)
            }
            Sub(scaledExp_, scaledExp_, scaledDlt_, static_cast<int32_t>(width));
            PipeBarrier<PIPE_V>();
            Div<AccT, PRECISE_DIV>(accUb, accUb, updAcc, static_cast<int32_t>(width));
            PipeBarrier<PIPE_V>();
            ScaledRenormLowVec(accUb, scaledExp_, scaledDlt_, updAcc, scaledMk_, scaledMk2_,
                               static_cast<int32_t>(width));
        }
        PipeBarrier<PIPE_V>();
        updQue.FreeTensor(curRaw);
    }
    if constexpr (kScaledDiv) {
        ScaledMaterializeVec(accUb, scaledExp_, scaledDlt_, static_cast<int32_t>(width));
    }
}

// all-to-one hot row still serialises on its one owning core (the divide chain is fundamentally sequential).
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortDivRowProcessChunk(ADDR_T base,
                                                                                                    ADDR_T M,
                                                                                                    ADDR_T sliceSize,
                                                                                                    ADDR_T varFirstDim)
{
    using ACC = AccT;
    M = SortIndices(
        base, M, varFirstDim); // integer /0 keeps var (a no-op) so DIV is order-independent -- no within-segment sort
    pipe_.Reset(); // free phase-1 sort/merge UB before the phase-3 buffers (else they coexist -> UB overflow)

    // 轴选择与 MUL/MAX/MIN 同源(host 下发)。DIV 从前只有位置轴, 并行度被行数锁死。
    if (tiling_.parallelAxis == 1UL || M <= static_cast<ADDR_T>(tiling_.blockNum)) {
        SortColumnsParallel(M, sliceSize, varFirstDim);
        return;
    }

    const ADDR_T bn = static_cast<ADDR_T>(tiling_.blockNum);
    const ADDR_T posBegin = static_cast<ADDR_T>(blockIdx_) * M / bn; // count-balanced position range
    const ADDR_T posEnd = (static_cast<ADDR_T>(blockIdx_) + 1) * M / bn;
    if (posBegin >= posEnd) {
        return;
    }
    const ADDR_T CHUNK = MinAddr(sliceSize, static_cast<ADDR_T>(tiling_.ubChunkMax));
    const uint32_t cPad = (static_cast<uint32_t>(CHUNK) + 31) / 32 * 32;
    // The sorted index / originPos arrays are read straight from GM (sortedIdxGm_/originPosGm_) -- the row-split
    // walk only touches this core's O(M/P) positions, so UB staging (which the old column-split needed for its
    // O(M) per-core walk) buys nothing and would cost M*8 UB, breaking the single-core sort capacity at large M.
    TBuf<TPosition::VECCALC> bAcc, bVar, bUpd, bTmp;
    TQue<QuePosition::VECIN, PREFETCH_DEPTH> updQue;
    pipe_.InitBuffer(bAcc, cPad * sizeof(ACC));
    pipe_.InitBuffer(bVar, cPad * sizeof(PARAMS_T));
    pipe_.InitBuffer(bUpd, cPad * sizeof(ACC));                     // widened update (and 0->1 safe divisor for int)
    pipe_.InitBuffer(bTmp, ScaledTmpElems(cPad) * sizeof(int32_t)); // int 0->1 / sign-extend scratch (unused for float)
    pipe_.InitBuffer(updQue, PREFETCH_DEPTH, cPad * sizeof(PARAMS_T));
    LocalTensor<ACC> accUb = bAcc.Get<ACC>();
    LocalTensor<PARAMS_T> varUb = bVar.Get<PARAMS_T>();
    LocalTensor<ACC> updAcc = bUpd.Get<ACC>();
    LocalTensor<int32_t> tmp = bTmp.Get<int32_t>();
    BindScaledState(tmp, cPad);
    const event_t evMV0 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    const event_t evVM3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    const event_t evM3M2 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_MTE2));
    const event_t evVS = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    const event_t evSM3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
    DataCopyPadExtParams<PARAMS_T> pad{false, 0, 0, 0};

    for (ADDR_T c0 = 0; c0 < sliceSize; c0 += CHUNK) {
        const ADDR_T chunkW = (sliceSize - c0 < CHUNK) ? (sliceSize - c0) : CHUNK;
        DataCopyExtParams cp{1, static_cast<uint32_t>(chunkW * sizeof(PARAMS_T)), 0, 0, 0};
        // own segments whose START is in [posBegin,posEnd): skip a segment spilled in from before posBegin
        // (it belongs to the earlier core), then process each owned segment WHOLE (even if it runs past posEnd).
        ADDR_T k = posBegin;
        if (k > 0 && RowOf(k) == RowOf(k - 1)) {
            ADDR_T rs = RowOf(k);
            while (k < M && RowOf(k) == rs) {
                k++;
            }
        }
        while (k < posEnd && k < M) {
            ADDR_T r = RowOf(k);
            ADDR_T segStart = k;
            while (k < M && RowOf(k) == r) {
                k++;
            } // segEnd may exceed posEnd: owned whole
            ADDR_T segEnd = k;
            if (r < 0 || static_cast<ADDR_T>(r) >= varFirstDim) {
                continue;
            }
            const ADDR_T base = static_cast<ADDR_T>(r) * sliceSize + c0;
            LoadWiden(accUb, varUb, outputGm_, base, chunkW, evMV0, cp, pad); // acc = var[r] (widened)
            if constexpr (AscendC::IsSameType<PARAMS_T, int8_t>::value) {     // sign-extend int8 var
                ShiftRight(tmp, accUb, INT8_SIGN_SHIFT, static_cast<int32_t>(chunkW));
                Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(chunkW));
                Sub(accUb, accUb, tmp, static_cast<int32_t>(chunkW));
                PipeBarrier<PIPE_V>();
            }
            DivRangeIntoVar(accUb, updAcc, tmp, updQue, segStart, segEnd, sliceSize, c0, chunkW, cp, pad);
            NarrowStore(accUb, varUb, outputGm_, base, chunkW, evVM3, cp); // var[r] = acc
            // store (MTE3) reads accUb/varUb; the next segment's load (MTE2) reuses them -> wait
            SetFlag<HardEvent::MTE3_MTE2>(evM3M2);
            WaitFlag<HardEvent::MTE3_MTE2>(evM3M2);
        }
    }
}

// sliceSize==1, ALL modes (MUL/DIV/MAX/MIN), large M/varFirstDim (beyond the single-core scalar UB cap): sort
// the indices (Phase 1), then SCALAR-fold each var row. Mirrors SortDivRowProcess's row-ownership split -- each
// core owns the segments whose START is in its count-balanced position range and folds them WHOLE; rows are
// single-owner so there is NO cross-core combine and NO barrier after SortIndices. The fold is a plain scalar
// reduce in AccT (fp32 for fp16 -> no fp16 mid-chain overflow; int32 for int8/uint8 -> the scalar int8->int32
// cast sign-extends correctly, unlike the broken vector Cast, and mod-2^k matches the reference; native for
// fp32/int32). MUL=product, MAX/MIN=running max/min (never overflows), DIV=sequential in-place divide (/0 ->
// inf for float, keep-var for int -- matches the reference, never forms the divisor product). Read/written one
// element at a time via GetValue/SetValue/DataCopyPad -> no UB capacity limit, no atomic CAS storm. This is
// what lets sort cover sliceSize==1 (the vector fold's width-1 crash is sidestepped) for every mode.
// 折叠一片: var 行窗口整段载入 -> 段结果按段累, 每步的值整批 gather、折叠用**张量级**算子(整数除法
// 精确, Reg::Div 是浮点器) -> 段结果散回窗口 -> 窗口整段写回。
// 取代"每段 1 次 2~4 字节 DMA + 4 次事件往返"。行跨度超窗口容量时返回 false, 调用方退回按段标量。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline bool ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::FoldTileWindow(
    ADDR_T k, uint32_t cnt, const LocalTensor<INDICES_T>& curKeyUb, const LocalTensor<int32_t>& bndUb,
    const LocalTensor<int64_t>& payUb, const LocalTensor<PARAMS_T>& varUb, const LocalTensor<AccT>& accUb,
    const LocalTensor<int32_t>& redUb, const LocalTensor<int32_t>& zmUb, uint32_t winCap, event_t e2v, event_t evs,
    event_t ev3, event_t em3v)
{
    const uint32_t nSeg = cnt - 1U; // 末段起点留给下一片定界
    if (nSeg == 0U) {
        return false;
    }
    const uint32_t nEnt = static_cast<uint32_t>(bndUb.GetValue(nSeg));
    const int32_t rLo = static_cast<int32_t>(curKeyUb.GetValue(static_cast<uint32_t>(bndUb.GetValue(0))));
    const int32_t rHi = static_cast<int32_t>(curKeyUb.GetValue(static_cast<uint32_t>(bndUb.GetValue(nSeg - 1U))));
    if (rHi < rLo || nEnt == 0U) {
        return false;
    }
    const uint32_t nRows = static_cast<uint32_t>(rHi - rLo) + 1U;
    if (nRows > winCap) {
        return false; // 行过稀: 窗口装不下
    }
    int32_t maxRun = 0;
    for (uint32_t r = 0; r < nSeg; r++) {
        const int32_t len = bndUb.GetValue(r + 1U) - bndUb.GetValue(r);
        if (len > maxRun) {
            maxRun = len;
        }
    }
    DataCopyExtParams cpP{1, static_cast<uint32_t>(nEnt * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(payUb, originPosGm_[k], cpP, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    DataCopyExtParams cpV{1, static_cast<uint32_t>(nRows * sizeof(PARAMS_T)), 0, 0, 0};
    DataCopyPad(varUb, outputGm_[static_cast<ADDR_T>(rLo)], cpV, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(e2v);
    WaitFlag<HardEvent::MTE2_V>(e2v);
    if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) {
        Adds(accUb, varUb.template ReinterpretCast<AccT>(), static_cast<AccT>(0), static_cast<int32_t>(nRows));
    } else if constexpr (sizeof(PARAMS_T) == 1) {
        SubwordWidenToI32(accUb, varUb, nRows);
    } else {
        Cast(accUb, varUb, RoundMode::CAST_NONE, static_cast<int32_t>(nRows));
    }
    AscendC::PipeBarrier<PIPE_V>();
    // 段号 -> 行偏移(aoArr), 段初值 = var[行](accArr)
    // 三个数组在同一块缓冲里按 stride 分区; 余量与 bRed 的 InitBuffer 同取 SORT_SEG_PAD_ELEMS,
    // 否则 valArr 的分区起点会越过缓冲尾。
    const uint32_t stride = winCap + static_cast<uint32_t>(ScatterReduceCommon::SORT_SEG_PAD_ELEMS);
    LocalTensor<int32_t> aoArr = redUb;
    LocalTensor<AccT> accArr = redUb[stride].template ReinterpretCast<AccT>();
    LocalTensor<AccT> valArr = redUb[2U * stride].template ReinterpretCast<AccT>();
    SegRowsAndInit(bndUb, curKeyUb, accUb, aoArr, accArr, nSeg, rLo, false);
    AscendC::PipeBarrier<PIPE_V>();
    // 折叠单位元: 段取完后填它, 折了等于不折。是 dtype 的值域端点, 不是任何硬件参数。
    AccT kIdent;
    if constexpr (Mode == MODE_MUL || Mode == MODE_DIV) {
        kIdent = static_cast<AccT>(1);
    } else if constexpr (Mode == MODE_MAX) {
        kIdent = AscendC::IsSameType<AccT, float>::value ? static_cast<AccT>(-3.402823466e+38) :
                                                           static_cast<AccT>(-2147483647 - 1);
    } else {
        kIdent = AscendC::IsSameType<AccT, float>::value ? static_cast<AccT>(3.402823466e+38) :
                                                           static_cast<AccT>(2147483647);
    }
    for (int32_t t = 0; t < maxRun; t++) {
        GatherStepVals(bndUb, payUb, valArr, nSeg, t, kIdent);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (Mode == MODE_MUL) {
            Mul(accArr, accArr, valArr, static_cast<int32_t>(nSeg));
        } else if constexpr (Mode == MODE_DIV) {
            // 除数 0 保留原值: 换成 1(除完即原值), 与 ScalarReduceFold 同口径
            LocalTensor<uint8_t> zmask = zmUb.template ReinterpretCast<uint8_t>();
            CompareScalar(zmask, valArr, static_cast<AccT>(0), CMPMODE::NE, static_cast<int32_t>(nSeg));
            AscendC::PipeBarrier<PIPE_V>();
            Select(valArr, zmask, valArr, static_cast<AccT>(1), SELMODE::VSEL_TENSOR_SCALAR_MODE,
                   static_cast<int32_t>(nSeg));
            AscendC::PipeBarrier<PIPE_V>();
            Div(accArr, accArr, valArr, static_cast<int32_t>(nSeg));
        } else if constexpr (Mode == MODE_MAX) {
            Max(accArr, accArr, valArr, static_cast<int32_t>(nSeg));
        } else {
            Min(accArr, accArr, valArr, static_cast<int32_t>(nSeg));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    // 🔴 Reg 级 Scatter 把段结果写回 accUb 后, 必须**向量→标量排空**再让后面的张量级
    //    Adds/Cast 读 accUb: PipeBarrier<PIPE_V> 只保证向量指令序, 不保证 Reg(__VEC_SCOPE__)
    //    的写已对张量级/标量可见。少了这一对, 窄回读到的是本节初的 accUb(=var 原值), 整窗
    //    写回原值 —— 实测 ScatterMul_L1_614(ss==1 int32 MUL): 段行恒等于 var,
    //    14~20/5447 万元素错, 随机数据相关; 加上后 8/8 连过。evs 原本就在参数里, 只是没被用上。
    SegRowsAndInit(bndUb, curKeyUb, accUb, aoArr, accArr, nSeg, rLo, true); // 段结果散回窗口
    SetFlag<HardEvent::V_S>(evs);
    WaitFlag<HardEvent::V_S>(evs);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (AscendC::IsSameType<PARAMS_T, AccT>::value) {
        Adds(varUb.template ReinterpretCast<AccT>(), accUb, static_cast<AccT>(0), static_cast<int32_t>(nRows));
    } else if constexpr (sizeof(PARAMS_T) == 1) {
        SubwordNarrowFromI32(varUb, accUb, nRows);
    } else {
        Cast(varUb, accUb, RoundMode::CAST_NONE, static_cast<int32_t>(nRows));
    }
    AscendC::PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(ev3);
    WaitFlag<HardEvent::V_MTE3>(ev3);
    DataCopyPad(outputGm_[static_cast<ADDR_T>(rLo)], varUb, cpV);
    SetFlag<HardEvent::MTE3_V>(em3v);
    WaitFlag<HardEvent::MTE3_V>(em3v);
    return true;
}


// 取第 t 步的值: 每段取自己第 t 个条目的值; 已取完的段填单位元(折了等于不折)。
// 只搬不算 —— 算术交给张量级算子, 因为 Reg::Div 是浮点除法器, 整数走它会丢精度。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::GatherStepVals(
    const LocalTensor<int32_t>& bndUb, const LocalTensor<int64_t>& payUb, const LocalTensor<AccT>& valArr,
    uint32_t nSeg, int32_t t, AccT ident)
{
    __local_mem__ int32_t* bp = (__local_mem__ int32_t*)bndUb.GetPhyAddr();
    __local_mem__ int32_t* yp = (__local_mem__ int32_t*)payUb.GetPhyAddr();
    __local_mem__ AccT* vp = (__local_mem__ AccT*)valArr.GetPhyAddr();
    constexpr uint32_t VL = GetVecLen() / sizeof(int32_t);
    const uint16_t loops = static_cast<uint16_t>((nSeg + VL - 1) / VL);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> idsReg, loReg, hiReg, posReg, vidReg;
        AscendC::Reg::RegTensor<AccT> valReg, identReg;
        AscendC::Reg::MaskReg alive;
        uint32_t remain = nSeg;
        for (uint16_t i = 0; i < loops; i++) {
            AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<int32_t>(remain);
            AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<int32_t>(i, VL);
            AscendC::Reg::DataCopy(loReg, bp, off);
            AscendC::Reg::Arange(idsReg, static_cast<int32_t>(0));
            AscendC::Reg::Adds(idsReg, idsReg, static_cast<int32_t>(i) * static_cast<int32_t>(VL) + 1, m);
            AscendC::Reg::Gather(hiReg, bp, (AscendC::Reg::RegTensor<uint32_t>&)idsReg, m); // bnd[r+1]
            AscendC::Reg::Adds(posReg, loReg, t, m);
            AscendC::Reg::Compare<int32_t, CMPMODE::LT>(alive, posReg, hiReg, m);
            AscendC::Reg::Muls(vidReg, posReg, static_cast<int32_t>(2), m); // 载荷低字 = 值比特
            AscendC::Reg::Gather(valReg, yp, (AscendC::Reg::RegTensor<uint32_t>&)vidReg, m);
            if constexpr (sizeof(PARAMS_T) == 1) {
                // 1 字节档的载荷只有低 8 位是值(PayloadToParam 取 &0xFF), 高位须屏蔽
                AscendC::Reg::RegTensor<AccT> mskReg;
                AscendC::Reg::Duplicate(mskReg, static_cast<AccT>(0xFF), m);
                AscendC::Reg::And(valReg, valReg, mskReg, m);
                if constexpr (AscendC::IsSameType<PARAMS_T, int8_t>::value) {
                    // int8 需符号扩展: v -= 256*(v>>7)
                    AscendC::Reg::RegTensor<AccT> shReg, hiReg2;
                    AscendC::Reg::Duplicate(shReg, static_cast<AccT>(7), m);
                    AscendC::Reg::ShiftRight(hiReg2, valReg, shReg, m);
                    AscendC::Reg::Muls(hiReg2, hiReg2, static_cast<AccT>(256), m);
                    AscendC::Reg::Sub(valReg, valReg, hiReg2, m);
                }
            }
            AscendC::Reg::Duplicate(identReg, ident, m);
            AscendC::Reg::Select(valReg, valReg, identReg, alive); // 取完的段填单位元
            AscendC::Reg::StoreAlign(vp + static_cast<uint32_t>(i) * VL, valReg, m);
        }
    }
}

// 段首行号整批取出(段号 -> 行号), 以及把段结果散回行窗口。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SegRowsAndInit(
    const LocalTensor<int32_t>& bndUb, const LocalTensor<INDICES_T>& curKeyUb, const LocalTensor<AccT>& accWin,
    const LocalTensor<int32_t>& aoArr, const LocalTensor<AccT>& accArr, uint32_t nSeg, int32_t rLo, bool store)
{
    constexpr int32_t KW = static_cast<int32_t>(sizeof(INDICES_T) / sizeof(int32_t));
    __local_mem__ int32_t* bp = (__local_mem__ int32_t*)bndUb.GetPhyAddr();
    __local_mem__ int32_t* kp = (__local_mem__ int32_t*)curKeyUb.GetPhyAddr();
    __local_mem__ AccT* wp = (__local_mem__ AccT*)accWin.GetPhyAddr();
    __local_mem__ int32_t* op = (__local_mem__ int32_t*)aoArr.GetPhyAddr();
    __local_mem__ AccT* ap = (__local_mem__ AccT*)accArr.GetPhyAddr();
    constexpr uint32_t VL = GetVecLen() / sizeof(int32_t);
    const uint16_t loops = static_cast<uint16_t>((nSeg + VL - 1) / VL);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> loReg, srcReg, rowReg, aoReg;
        AscendC::Reg::RegTensor<AccT> accReg;
        uint32_t remain = nSeg;
        for (uint16_t i = 0; i < loops; i++) {
            AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<int32_t>(remain);
            AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<int32_t>(i, VL);
            if (store) {
                AscendC::Reg::DataCopy(aoReg, op, off);
                AscendC::Reg::DataCopy(accReg, ap, off);
                AscendC::Reg::Scatter(wp, accReg, (AscendC::Reg::RegTensor<uint32_t>&)aoReg, m);
            } else {
                AscendC::Reg::DataCopy(loReg, bp, off);
                AscendC::Reg::Muls(srcReg, loReg, KW, m);
                AscendC::Reg::Gather(rowReg, kp, (AscendC::Reg::RegTensor<uint32_t>&)srcReg, m);
                AscendC::Reg::Adds(aoReg, rowReg, -rLo, m);
                AscendC::Reg::StoreAlign(op + static_cast<uint32_t>(i) * VL, aoReg, m);
                AscendC::Reg::Gather(accReg, wp, (AscendC::Reg::RegTensor<uint32_t>&)aoReg, m);
                AscendC::Reg::StoreAlign(ap + static_cast<uint32_t>(i) * VL, accReg, m);
            }
        }
    }
}


// 一个段的折叠与写回(段界由调用方给)。整段逻辑原样搬出, 只为把"求段界"和"折一段"分开:
// 前者可以整片向量化, 后者按段走。
// 长单段的**密集折叠**: 本片 [k, k+n) 全压在同一行, 值整段 gather 成 int32 后做 VL 宽累加,
// 再一次乘进 var[r]。替代逐条标量链(O(len) 次标量 GM 读 + O(len) 次标量乘)。
// 口径: 乘法可交换, 与逐条顺序折等价(整数乘 mod 2^32 精确)。仅用于 4 字节整型 MUL 档。
// 实测 ScatterMul_L1_614 最大行 744 条命中独占该核标量热点(msprof aiv_scalar_ratio ~0.36);
// 用 FoldTileWindow 逐步折同一条段是**负优化**(每步只 1 条 lane 有效): 同种子 79.7us vs 44.0us。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline bool ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::FoldRunDense(
    ADDR_T k, uint32_t n, ADDR_T r, LocalTensor<int64_t>& payUb, LocalTensor<PARAMS_T>& varUb,
    LocalTensor<AccT>& valsUb, LocalTensor<int32_t>& laneUb, LocalTensor<PARAMS_T>& resUb, uint32_t winCap,
    event_t e2v, event_t evs, event_t evSM3, event_t evM3S, const DataCopyExtParams& cp1)
{
    if (n == 0U || r < 0 || static_cast<ADDR_T>(r) >= static_cast<ADDR_T>(tiling_.varFirstDim)) {
        return false;
    }
    constexpr uint32_t VL = GetVecLen() / sizeof(int32_t);
    const uint32_t padN = (n + VL - 1U) / VL * VL;
    if (padN > winCap) {
        return false; // 装不下 -> 调用方退回逐条标量链
    }
    DataCopyExtParams cpP{1, static_cast<uint32_t>(n * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(payUb, originPosGm_[k], cpP, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(e2v);
    WaitFlag<HardEvent::MTE2_V>(e2v);
    { // 值 gather: vals[i] = 载荷低字(第 2i 个 int32); 尾部 lane 由掩码挡住, 累加前补 1
        auto yp = (__ubuf__ int32_t*)payUb.GetPhyAddr();
        auto vp = (__ubuf__ int32_t*)valsUb.GetPhyAddr();
        uint32_t remain = n;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int32_t> idsR, vidR, valR;
            for (uint16_t i = 0; i < static_cast<uint16_t>(padN / VL); i++) {
                AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<int32_t>(remain);
                AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<int32_t>(i, static_cast<int32_t>(VL));
                AscendC::Reg::Arange(idsR, static_cast<int32_t>(0));
                AscendC::Reg::Adds(idsR, idsR, static_cast<int32_t>(i) * static_cast<int32_t>(VL), m);
                AscendC::Reg::Muls(vidR, idsR, static_cast<int32_t>(2), m);
                AscendC::Reg::Gather(valR, yp, (AscendC::Reg::RegTensor<uint32_t>&)vidR, m);
                AscendC::Reg::StoreAlign(vp + static_cast<uint32_t>(i) * VL, valR, m);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    // 非整块尾部补单位元 1(乘法单位元, 折了等于不折)
    for (uint32_t q = n; q < padN; q++) {
        valsUb.SetValue(q, static_cast<AccT>(1));
    }
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<AccT> lane = laneUb.template ReinterpretCast<AccT>();
    Duplicate(lane, static_cast<AccT>(1), static_cast<int32_t>(VL));
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t c = 0; c < padN / VL; c++) {
        Mul(lane, lane, valsUb[static_cast<uint32_t>(c * VL)], static_cast<int32_t>(VL));
        AscendC::PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_S>(evs);
    WaitFlag<HardEvent::V_S>(evs);
    AccT acc = static_cast<AccT>(outputGm_.GetValue(r));
    for (uint32_t j = 0; j < VL; j++) {
        acc = static_cast<AccT>(acc * lane.GetValue(j));
    }
    resUb.SetValue(0, static_cast<PARAMS_T>(acc));
    SetFlag<HardEvent::S_MTE3>(evSM3);
    WaitFlag<HardEvent::S_MTE3>(evSM3);
    DataCopyPad(outputGm_[r], resUb, cp1);
    SetFlag<HardEvent::MTE3_S>(evM3S);
    WaitFlag<HardEvent::MTE3_S>(evM3S);
    return true;
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::FoldSegScalar1(
    ADDR_T r, ADDR_T segStart, ADDR_T segEnd, ADDR_T posEnd, const LocalTensor<PARAMS_T>& resUb,
    const DataCopyExtParams& cp1, event_t evSM3, event_t evM3S)
{
    constexpr bool isFloat = AscendC::IsSameType<PARAMS_T, half>::value || AscendC::IsSameType<PARAMS_T, float>::value;
    const ADDR_T varFirstDim = static_cast<ADDR_T>(tiling_.varFirstDim);
    (void)posEnd;
    if (r < 0 || static_cast<ADDR_T>(r) >= varFirstDim) {
        return;
    }
    AccT acc = static_cast<AccT>(outputGm_.GetValue(static_cast<ADDR_T>(r))); // var[r], widened to AccT
    for (ADDR_T j = segStart; j < segEnd; j++) {
        // 值载荷档: 载荷里直接就是重排好的 updates 值比特, 顺序读, 无随机访问。
        const int64_t pay = originPosGm_.GetValue(j);
        const AccT u = valPayload_ ? static_cast<AccT>(PayloadToParam(pay)) :
                                     static_cast<AccT>(xGm_.GetValue(static_cast<ADDR_T>(pay)));
        if constexpr (Mode == MODE_MUL) {
            acc = acc * u;
        } // fp32 / int product
        else if constexpr (Mode == MODE_MAX) {
            acc = (acc != acc) ? acc : ((acc > u) ? acc : u);
        } // NaN passthrough
        else if constexpr (Mode == MODE_MIN) {
            acc = (acc != acc) ? acc : ((acc < u) ? acc : u);
        } // (a!=a): codebase idiom
        else {
            if constexpr (isFloat) {
                acc = acc / u;
            } // MODE_DIV: float /0 -> inf
            else {
                if (u != static_cast<AccT>(0)) {
                    acc = acc / u;
                }
            }
        } // integer /0 keeps var
    }
    // 快路径算出**非有限**结果时, 用缩放折叠(scalar.h: ScaledStep/ScaledMaterialize)重算本段。
    // 起因: fp 链一旦中间步溢出成 ±inf 就再也回不来, 而真值常常是可表示的 ——
    // ScatterDiv_L0_040(var 全 -3.4e38, updates (-100,100)) 先除到一个 |u|<1 的更新即
    // 6.8e38 > fp32 上限 -> inf, 真值却是 3.6e32(dump 原文 "Expected: 3.60988...e+32
    // Actual: inf")。ttk 的判据(mix_tolerance 注释标 !292)只接受"真值确实超范围"的 inf,
    // 所以这是算子缺陷。同族: ScatterMul_L1_985。
    // 口径: 只在非有限时触发 -> 常规形态零额外开销; 真值确实超范围时重算照样给 ±inf;
    // 真输入里的 ±inf/NaN 由 ScaledStep 原样按 IEEE 传播(不做任何"零吸收")。
    if constexpr (isFloat && (Mode == MODE_MUL || Mode == MODE_DIV)) {
        if (!ScaledIsFinite(acc)) {
            AccT m = static_cast<AccT>(outputGm_.GetValue(static_cast<ADDR_T>(r)));
            int64_t sexp = 0;
            ScaledNormalize(m, sexp);
            for (ADDR_T j = segStart; j < segEnd; j++) {
                // 与快路同一套载荷语义: 值载荷档里存的是值比特, 不是位置
                const int64_t pj = originPosGm_.GetValue(j);
                const AccT u = valPayload_ ? static_cast<AccT>(PayloadToParam(pj)) :
                                             static_cast<AccT>(xGm_.GetValue(static_cast<ADDR_T>(pj)));
                ScaledStep<Mode == MODE_DIV, AccT>(m, sexp, u);
            }
            // m 非有限 = 真输入里本就有 ±inf/NaN(或除 0), 此时指数无意义, 直接取 m
            acc = ScaledIsFinite(m) ? ScaledMaterialize(m, sexp) : m;
        }
    }
    resUb.SetValue(0, static_cast<PARAMS_T>(acc));
    SetFlag<HardEvent::S_MTE3>(evSM3);
    WaitFlag<HardEvent::S_MTE3>(evSM3);
    DataCopyPad(outputGm_[static_cast<ADDR_T>(r)], resUb, cp1); // coherent 1-element write to var[r]
    SetFlag<HardEvent::MTE3_S>(evM3S);
    WaitFlag<HardEvent::MTE3_S>(evM3S);
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortScalarSliceSize1Chunk(
    ADDR_T base, ADDR_T M, ADDR_T varFirstDim)
{
    constexpr bool isFloat = AscendC::IsSameType<PARAMS_T, half>::value || AscendC::IsSameType<PARAMS_T, float>::value;
    // 值载荷只用于本档(ss==1 的标量折叠): 这里每条目仅 1 个元素, 载荷装得下一个值。
    valPayload_ = (sizeof(PARAMS_T) == sizeof(int32_t) || sizeof(PARAMS_T) == 1 || sizeof(PARAMS_T) == 2);
    M = SortIndices(base, M, varFirstDim);
    pipe_.Reset();
    // MULTI-CORE fold (row-ownership): each core folds the rows whose segment STARTS in its count-balanced
    // position range, WHOLE (no cross-core combine). The expensive O(M) product is parallelised across cores.
    // The write uses DataCopyPad (MTE/DMA, coherent) instead of scalar SetValue -- scalar SetValue goes through
    // L1 (read-modify-write the cache line), so neighbouring cores writing adjacent var rows lose each other's
    // bytes. DataCopyPad writes straight to GM (byte-precise DMA), the same coherent path the sliceSize>=2 sort
    // uses -- verified coherent at the adjacent-core boundary even for sub-32B unaligned single-element writes.
    //
    // Reads are scalar GetValue: the sequential sortedIdx/originPos scans are hardware-prefetched, and the xGm
    // gather is SCATTERED (originPos permutes positions) so it cannot be batched cheaply. A measured DataCopyPad
    // tile-staging variant (the "A opt") REGRESSED to 0.72-0.81x -- it added MTE2 DMA + per-tile sync overhead on
    // reads that were already cheap, without touching the dominant scattered gather. Scalar reads kept.
    TBuf<TPosition::VECCALC> bRes;
    pipe_.InitBuffer(bRes, 32);
    LocalTensor<PARAMS_T> resUb = bRes.Get<PARAMS_T>();
    const event_t evSM3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
    const event_t evM3S = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_S));
    const DataCopyExtParams cp1{1, static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
    const ADDR_T bn = static_cast<ADDR_T>(tiling_.blockNum);
    const ADDR_T posBegin = static_cast<ADDR_T>(blockIdx_) * M / bn;
    const ADDR_T posEnd = (static_cast<ADDR_T>(blockIdx_) + 1) * M / bn;
    if (posBegin >= posEnd) {
        return;
    } // no SyncAll past this point -> a quiet core cannot deadlock the rest
    ADDR_T k = posBegin;
    if (k > 0 && RowOf(k) == RowOf(k - 1)) { // segment spilled from earlier core
        const ADDR_T rs = RowOf(k);
        while (k < M && RowOf(k) == rs) {
            k++;
        }
    }
    // 段界整片向量求: 搬入本片键与"前一条"键, 相邻不等处即段起点, GatherMask 压缩成边界表。
    // 标量从每条目一次降到每段两次。片长用 host 已反解的 sortTile, 不另造数。
    const uint32_t segTile = static_cast<uint32_t>(tiling_.sortTile);
    // 窗口向量折叠的适用档: 4 字节**整型 MUL/MAX/MIN**。
    // 🔴 DIV 必须排除(2026-11-17 实测): 整除链是逐步截断且**不可结合**((a/b)/c != a/(b*c)),
    //    而本段对 DIV 用的 `Div(accArr, accArr, valArr, n)` 是**浮点除法器** —— 函数头原注释
    //    "整数除法精确" 不成立。ScatterDiv_L0_003(int32, 517 万元素)实测偶发错 145~148 个元素
    //    (随机数据相关, HEAD 三连 100% PASS)。整除一律回到逐段标量折叠, 那里是精确截断链。
    //    这不是阈值, 是前提不成立: 没有整型除法向量原语可用。
    constexpr bool kWinFold = !isFloat && sizeof(PARAMS_T) == sizeof(int32_t) && Mode != MODE_DIV;
    constexpr uint32_t kSegPad = static_cast<uint32_t>(ScatterReduceCommon::SORT_SEG_PAD_ELEMS);
    TBuf<TPosition::VECCALC> bCur, bPrv, bBnd, bPay, bWVar, bWAcc, bRed, bZm;
    pipe_.InitBuffer(bCur, (segTile + kSegPad) * sizeof(INDICES_T));
    pipe_.InitBuffer(bPrv, (segTile + kSegPad) * sizeof(INDICES_T));
    pipe_.InitBuffer(bBnd, (segTile + kSegPad) * sizeof(int32_t));
    LocalTensor<INDICES_T> curKeyUb = bCur.template Get<INDICES_T>();
    LocalTensor<INDICES_T> prvKeyUb = bPrv.template Get<INDICES_T>();
    LocalTensor<int32_t> bndUb = bBnd.template Get<int32_t>();
    LocalTensor<int64_t> payUb;
    LocalTensor<PARAMS_T> wVarUb;
    LocalTensor<AccT> wAccUb;
    LocalTensor<int32_t> redUb;
    LocalTensor<int32_t> zmUb;
    // 🔴 这五块只有窗口向量折叠档用得到(调用点同样由 kWinFold 门控), **必须条件化分配**:
    //    无条件开会给段折叠相位的 UB 账本凭空加 29B/元素, 而 sortTile 是按 struct.h 的
    //    SortSegFoldUbBytesPerElem 反解的 -> 非 winFold 档(uint8/fp16)整卡 aivec UB 越界。
    //    与 struct.h 那份账本同生同灭, 改一边即错配。
    if constexpr (kWinFold) {
        pipe_.InitBuffer(bPay, (segTile + kSegPad) * sizeof(int64_t));
        pipe_.InitBuffer(bWVar, (segTile + kSegPad) * sizeof(PARAMS_T));
        pipe_.InitBuffer(bWAcc, (segTile + kSegPad) * sizeof(AccT));
        pipe_.InitBuffer(bRed, 3U * (segTile + kSegPad) * sizeof(int32_t)); // aoArr / accArr / valArr 三份
        pipe_.InitBuffer(bZm, (segTile + kSegPad) * sizeof(int32_t));       // 除零掩码, 不与上面重叠
        payUb = bPay.template Get<int64_t>();
        wVarUb = bWVar.template Get<PARAMS_T>();
        wAccUb = bWAcc.template Get<AccT>();
        redUb = bRed.template Get<int32_t>();
        zmUb = bZm.template Get<int32_t>();
    }
    const event_t evWV3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    const event_t evWM3V = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V));
    const event_t evWSV = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
    const event_t evSegM2V = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    const event_t evSegVS = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    const DataCopyPadExtParams<INDICES_T> padK{false, 0, 0, 0};
    if (k == 0 && k < posEnd && k < M) {
        // 片首要读"前一条"键, k==0 无前一条; 首段用标量定界一次, 之后 k 必 > 0。
        const ADDR_T r0 = RowOf(0);
        ADDR_T e0 = 0;
        while (e0 < M && RowOf(e0) == r0) {
            e0++;
        }
        FoldSegScalar1(r0, 0, e0, posEnd, resUb, cp1, evSM3, evM3S);
        k = e0;
    }
    while (k < posEnd && k < M) {
        const uint32_t n = static_cast<uint32_t>(MinAddr(static_cast<ADDR_T>(segTile), M - k));
        DataCopyExtParams cpK{1, static_cast<uint32_t>(n * sizeof(INDICES_T)), 0, 0, 0};
        DataCopyPad(curKeyUb, sortedIdxGm_[k], cpK, padK);
        DataCopyPad(prvKeyUb, sortedIdxGm_[k - 1], cpK, padK); // k>0 恒成立: 片首必是段起点
        SetFlag<HardEvent::MTE2_V>(evSegM2V);
        WaitFlag<HardEvent::MTE2_V>(evSegM2V);
        const uint32_t cnt = CompactSegStarts(curKeyUb, prvKeyUb, bndUb, n);
        SetFlag<HardEvent::V_S>(evSegVS);
        WaitFlag<HardEvent::V_S>(evSegVS);
        if (cnt == 0) {
            k += static_cast<ADDR_T>(n); // 整片都是前一个核的段尾
            continue;
        }
        if (cnt == 1 && bndUb.GetValue(0) == 0) {
            // 整片只剩一个段。原先要"标量定界"(逐条 RowOf 找段的真实结尾)再逐条标量折叠 ——
            // 段长可达整个片长, 那是 O(len) 次标量 GM 读 + O(len) 次标量乘。其实不需要知道
            // 段的真实结尾: 行内顺序折叠与分段折叠等价(var 是累加值), 本片 [k, k+n) 折进去即可,
            // 下一片接着折同一条段。故直接把本片当作"已知结束的一段"交给向量窗口:
            //   bnd = [0, n) ⇒ nSeg=1, nEnt=n, rLo=rHi=该行。
            // 实测 ScatterMul_L1_614: 最大行有 744 条命中, 这一段独占该核的标量热点
            // (msprof: aic_scalar_ratio 0.37)。
            if constexpr (kWinFold) {
                if (FoldRunDense(k, n, RowOf(k), payUb, wVarUb, wAccUb, zmUb, resUb, segTile, evSegM2V, evSegVS,
                                 evSM3, evM3S, cp1)) {
                    k += static_cast<ADDR_T>(n);
                    continue;
                }
            }
            // 窗口装不下(行过稀)才退回标量定界 + 逐条折叠
            const ADDR_T r = RowOf(k);
            ADDR_T e = k;
            while (e < M && RowOf(e) == r) {
                e++;
            }
            FoldSegScalar1(r, k, e, posEnd, resUb, cp1, evSM3, evM3S);
            k = e;
            continue;
        }
        if constexpr (kWinFold) {
            // 本片的完整段全部落在本核范围内时才整窗折 —— 否则按段走, 避免与属主核重复。
            if (k + static_cast<ADDR_T>(bndUb.GetValue(cnt - 1U)) <= posEnd) {
                if (FoldTileWindow(k, cnt, curKeyUb, bndUb, payUb, wVarUb, wAccUb, redUb, zmUb, segTile, evSegM2V,
                                   evWSV, evWV3, evWM3V)) {
                    k += static_cast<ADDR_T>(bndUb.GetValue(cnt - 1U));
                    continue;
                }
            }
        }
        // 片可以越过 posEnd, 但只折**起点落在本核范围内**的段 —— 否则与属主核重复折叠。
        uint32_t t = 0;
        for (; t + 1U < cnt; t++) {
            const ADDR_T ss = k + static_cast<ADDR_T>(bndUb.GetValue(t));
            if (ss >= posEnd) {
                break;
            }
            const ADDR_T se = k + static_cast<ADDR_T>(bndUb.GetValue(t + 1U));
            FoldSegScalar1(RowOf(ss), ss, se, posEnd, resUb, cp1, evSM3, evM3S);
        }
        if (t + 1U < cnt) {
            break; // 本片已越过本核范围
        }
        k += static_cast<ADDR_T>(bndUb.GetValue(cnt - 1U)); // 末段起点留到下一片定界
    }
}

// M <= blockNum 时的列并行折叠(由 SortReduceProcess 在排序后转入)。形态是"行少列多"(M 个段、每段
// sliceSize 列), 位置切分在该档每核只摊到 1 个排序位, 跨核分段/部分合并的机械开销与复杂度全是
// 白付, 且实测死锁(SMsortD/E/F: MAX, M==blockNum, 索引分散; SMsortA 全同行反而通过 -- 触发条件
// 是 per==1 下多段跨核)。归约本身按列独立(同一段的每一列只依赖该段自己的 updates 列), 于是把
// 并行轴换到列: 列块 c0 从 blockIdx 起按 blockNum 步进轮转, 每列块单写者 -- 无部分合并、无任何
// 集合同步屏障; 每段 var-first 折叠(与 TakeSegmentWhole 分支同款节奏与语义, 含 int8 符号扩展)。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortColumnsParallel(ADDR_T M,
                                                                                                 ADDR_T sliceSize,
                                                                                                 ADDR_T varFirstDim)
{
    using ACC = AccT;
    // 列轴切分由 host 推导下发: colsPerCore 是并行粒度(每核一段连续列), colChunk 是该段内
    // 每轮的宽度(受 UB 容量约束)。顺序不能反 —— 先顶满 UB 再发列块会让尾轮只有部分核在干活。
    const ADDR_T CHUNK = MinAddr(sliceSize, static_cast<ADDR_T>(tiling_.colChunk));
    const uint32_t cPad = (static_cast<uint32_t>(CHUNK) + 31) / 32 * 32;
    TBuf<TPosition::VECCALC> bAcc, bVar, bRowAcc, bTmp;
    TQue<QuePosition::VECIN, PREFETCH_DEPTH> updQue;
    pipe_.InitBuffer(bAcc, cPad * sizeof(ACC));
    pipe_.InitBuffer(bVar, cPad * sizeof(PARAMS_T));
    pipe_.InitBuffer(bRowAcc, cPad * sizeof(ACC));
    pipe_.InitBuffer(updQue, PREFETCH_DEPTH, cPad * sizeof(PARAMS_T));
    pipe_.InitBuffer(bTmp, ScaledTmpElems(cPad) * sizeof(int32_t));
    LocalTensor<ACC> accUb = bAcc.Get<ACC>();
    LocalTensor<PARAMS_T> varUb = bVar.Get<PARAMS_T>();
    LocalTensor<ACC> rowAccUb = bRowAcc.Get<ACC>();
    LocalTensor<int32_t> tmp = bTmp.Get<int32_t>();
    BindScaledState(tmp, cPad);
    const event_t evMV0 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    const event_t evVM3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    const event_t evM3M2 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_MTE2));
    const event_t evVS = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    const event_t evSM3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
    const ADDR_T per = static_cast<ADDR_T>(tiling_.colsPerCore);
    const ADDR_T cBegin = static_cast<ADDR_T>(blockIdx_) * per;
    const ADDR_T cEnd = MinAddr(sliceSize, cBegin + per);
    for (ADDR_T c0 = cBegin; c0 < cEnd; c0 += CHUNK) {
        const ADDR_T chunkW = (cEnd - c0 < CHUNK) ? (cEnd - c0) : CHUNK;
        DataCopyExtParams cp{1, static_cast<uint32_t>(chunkW * sizeof(PARAMS_T)), 0, 0, 0};
        DataCopyPadExtParams<PARAMS_T> pad{false, 0, 0, 0};
        ADDR_T k = 0;
        while (k < M) {
            const ADDR_T r = RowOf(k);
            const ADDR_T segStart = k;
            while (k < M && RowOf(k) == r) {
                k++;
            }
            if (r < 0 || static_cast<ADDR_T>(r) >= varFirstDim) {
                continue; // 越界段跳过(与 3a 的守卫同款; 排序补齐项的 SENT 也落在这里)
            }
            const ADDR_T base = static_cast<ADDR_T>(r) * sliceSize + c0;
            LoadWiden(accUb, varUb, outputGm_, base, chunkW, evMV0, cp, pad);
            // int8 的 var 经 SubwordWidenToI32 是零扩展; MAX/MIN 要比得对, DIV 要除得对。
            if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN || Mode == MODE_DIV) &&
                          AscendC::IsSameType<PARAMS_T, int8_t>::value) {
                ShiftRight(tmp, accUb, INT8_SIGN_SHIFT, static_cast<int32_t>(chunkW));
                Muls(tmp, tmp, INT8_SIGN_SPAN, static_cast<int32_t>(chunkW));
                Sub(accUb, accUb, tmp, static_cast<int32_t>(chunkW));
                PipeBarrier<PIPE_V>();
            }
            if constexpr (Mode == MODE_MUL) {
                MulRangeIntoAcc(accUb, rowAccUb, tmp, updQue, segStart, k, sliceSize, c0, chunkW, cp, pad);
            } else if constexpr (Mode == MODE_DIV) {
                // rowAccUb 在 DIV 里充当 updAcc(同型同长), 列轴 buffer 数与 MUL/MAX/MIN 一致
                DivRangeIntoVar(accUb, rowAccUb, tmp, updQue, segStart, k, sliceSize, c0, chunkW, cp, pad);
            } else {
                MaxMinRangeIntoAcc(accUb, rowAccUb, tmp, updQue, segStart, k, sliceSize, c0, chunkW, cp, pad);
            }
            NarrowStore(accUb, varUb, outputGm_, base, chunkW, evVM3, cp);
            // 本段 store(MTE3 读 accUb/varUb)与下一段 load(MTE2 复用)之间必须等落完
            SetFlag<HardEvent::MTE3_MTE2>(evM3M2);
            WaitFlag<HardEvent::MTE3_MTE2>(evM3M2);
        }
    }
}

// SortReduceProcess 的分片外壳。排序 scratch 是 O(片长) 而非 O(全量 M) —— 否则 workspace 预算就是算子
// 支持的更新条数上限(每条目 32B, 61.7GiB 预算只够 M 约 2^31, 官方用例 b053/b051/bound_034
// 的 M 正好 2^31, 天花板已踩穿)。切片后 workspace 恒定, M 无上限。
// 正确性: MAX/MIN/MUL/DIV 逐行折叠, 片是 updates 的连续递增切片, 按片顺序折叠等价于按
// 原始位置顺序折叠, 与参考实现同序。片间必须插 DCCI + SyncAll: 下一片要读本片写回的 var。
// 片数 = ceil(M/CH) 由 tiling 决定, 各核一致, 故该屏障不会因核间分叉而死锁。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortReduceProcess(ADDR_T M,
                                                                                               ADDR_T sliceSize,
                                                                                               ADDR_T varFirstDim)
{
    const ADDR_T CH = MinAddr(M, static_cast<ADDR_T>(tiling_.sortChunkM));
    for (ADDR_T base = 0; base < M; base += CH) {
        const ADDR_T cnt = MinAddr(CH, M - base);
        SortReduceProcessChunk(base, cnt, sliceSize, varFirstDim);
        if (base + CH < M) {
            AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                              AscendC::DcciDst::CACHELINE_OUT>(outputGm_);
            AscendC::SyncAll();
        }
    }
}

// SortDivRowProcess 的分片外壳。排序 scratch 是 O(片长) 而非 O(全量 M) —— 否则 workspace 预算就是算子
// 支持的更新条数上限(每条目 32B, 61.7GiB 预算只够 M 约 2^31, 官方用例 b053/b051/bound_034
// 的 M 正好 2^31, 天花板已踩穿)。切片后 workspace 恒定, M 无上限。
// 正确性: MAX/MIN/MUL/DIV 逐行折叠, 片是 updates 的连续递增切片, 按片顺序折叠等价于按
// 原始位置顺序折叠, 与参考实现同序。片间必须插 DCCI + SyncAll: 下一片要读本片写回的 var。
// 片数 = ceil(M/CH) 由 tiling 决定, 各核一致, 故该屏障不会因核间分叉而死锁。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortDivRowProcess(ADDR_T M,
                                                                                               ADDR_T sliceSize,
                                                                                               ADDR_T varFirstDim)
{
    const ADDR_T CH = MinAddr(M, static_cast<ADDR_T>(tiling_.sortChunkM));
    for (ADDR_T base = 0; base < M; base += CH) {
        const ADDR_T cnt = MinAddr(CH, M - base);
        SortDivRowProcessChunk(base, cnt, sliceSize, varFirstDim);
        if (base + CH < M) {
            AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                              AscendC::DcciDst::CACHELINE_OUT>(outputGm_);
            AscendC::SyncAll();
        }
    }
}

// SortScalarSliceSize1 的分片外壳。排序 scratch 是 O(片长) 而非 O(全量 M) —— 否则 workspace 预算就是算子
// 支持的更新条数上限(每条目 32B, 61.7GiB 预算只够 M 约 2^31, 官方用例 b053/b051/bound_034
// 的 M 正好 2^31, 天花板已踩穿)。切片后 workspace 恒定, M 无上限。
// 正确性: MAX/MIN/MUL/DIV 逐行折叠, 片是 updates 的连续递增切片, 按片顺序折叠等价于按
// 原始位置顺序折叠, 与参考实现同序。片间必须插 DCCI + SyncAll: 下一片要读本片写回的 var。
// 片数 = ceil(M/CH) 由 tiling 决定, 各核一致, 故该屏障不会因核间分叉而死锁。
template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::SortScalarSliceSize1(ADDR_T M,
                                                                                                  ADDR_T varFirstDim)
{
    const ADDR_T CH = MinAddr(M, static_cast<ADDR_T>(tiling_.sortChunkM));
    for (ADDR_T base = 0; base < M; base += CH) {
        const ADDR_T cnt = MinAddr(CH, M - base);
        SortScalarSliceSize1Chunk(base, cnt, varFirstDim);
        if (base + CH < M) {
            AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                              AscendC::DcciDst::CACHELINE_OUT>(outputGm_);
            AscendC::SyncAll();
        }
    }
}

#endif // SCATTER_REDUCE_COMMON_SORT_H
