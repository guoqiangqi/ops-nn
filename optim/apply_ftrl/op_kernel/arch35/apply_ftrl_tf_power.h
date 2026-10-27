// This file contains an Ascend register implementation derived from Eigen's
// GenericPacketMathFunctions.h (installed TensorFlow Eigen snapshot).
// Copyright (C) 2007 Julien Pommier
// Copyright (C) 2014 Pedro Gonnet (pedro.gonnet@gmail.com)
// Copyright (C) 2009-2019 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at http://mozilla.org/MPL/2.0/.
//
// The exp/log polynomials originated in Julien Pommier's SSE math library.
// This private candidate preserves the separately observed host packet path.
// Selected-point CPU evidence does not establish device conformance or the
// scalar-tail fallback; each new kernel still requires device verification.
#ifndef APPLY_FTRL_TF_POWER_H_
#define APPLY_FTRL_TF_POWER_H_
#include "atvoss/util/vec.h"

namespace ApplyFtrlOp {
#ifdef __CCE_AICORE__
namespace TfPacketPower {
#pragma clang fp contract(off)
namespace R = AscendC::Reg;
using F = R::RegTensor<float>;
using I = R::RegTensor<int32_t>;
using M = R::MaskReg;
constexpr R::CastTrait INT_TO_FLOAT = {
    R::RegLayout::ZERO, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};
constexpr R::CastTrait FLOAT_TO_INT = {
    R::RegLayout::ZERO, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};
constexpr R::DivSpecificMode DIV_ZERO_ULP_FTZ = {
    R::MaskMergeMode::ZEROING, true, AscendC::DivAlgo::PRECISION_0ULP_FTZ_TRUE};

__simd_callee__ inline void FlushDenormalBase(F& x, M& mask)
{
    // Match host packet DAZ before power's sign/domain checks. Integer bit
    // classification preserves both zero signs, normals, infinities and NaNs.
    I bits, magnitude, magnitudeMask, signMask, signBits;
    M subnormalOrZero;
    bits = reinterpret_cast<I&>(x);
    R::Duplicate(magnitudeMask, 0x7fffffff);
    R::And(magnitude, bits, magnitudeMask, mask);
    R::CompareScalar<int32_t, AscendC::CMPMODE::LT>(subnormalOrZero, magnitude, 0x00800000, mask);
    R::Duplicate(signMask, (-2147483647 - 1));
    R::And(signBits, bits, signMask, mask);
    F signedZero = reinterpret_cast<F&>(signBits);
    R::Select(x, signedZero, x, subnormalOrZero);
}

__simd_callee__ inline void MultiplyAdd(F& out, F& a, F& b, F& c, M& mask)
{
    // Match Eigen's non-FMA packet arithmetic: both round to binary32.
    // Preserve separate Mul/Add instructions in the compiled VF audit.
    F product, value;
    R::Mul(product, a, b, mask);
    R::Add(value, product, c, mask);
    out = value;
}

__simd_callee__ inline void FastSum(F& hi, F& lo, F& a, F& b, M& mask)
{
    F sum, delta;
    R::Add(sum, a, b, mask);
    R::Sub(delta, sum, a, mask);
    R::Sub(lo, b, delta, mask);
    hi = sum;
}

__simd_callee__ inline void Product(F& hi, F& lo, F& a, F& b, M& mask)
{
    // Eigen non-FMA twoprod: Veltkamp split and Dekker residual.
    F gamma, rho, ah, al, bh, bl, value, negative, residual;
    R::Muls(gamma, a, 4097.0f, mask);
    R::Sub(rho, a, gamma, mask);
    R::Add(ah, rho, gamma, mask);
    R::Sub(al, a, ah, mask);
    R::Muls(gamma, b, 4097.0f, mask);
    R::Sub(rho, b, gamma, mask);
    R::Add(bh, rho, gamma, mask);
    R::Sub(bl, b, bh, mask);
    R::Mul(value, a, b, mask);
    R::Neg(negative, value, mask);
    MultiplyAdd(residual, ah, bh, negative, mask);
    MultiplyAdd(residual, ah, bl, residual, mask);
    MultiplyAdd(residual, al, bh, residual, mask);
    MultiplyAdd(lo, al, bl, residual, mask);
    hi = value;
}

__simd_callee__ inline void FastSum4(F& hi, F& lo, F& ah, F& al, F& bh, F& bl, M& mask)
{
    F rh, rl, small;
    FastSum(rh, rl, ah, bh, mask);
    R::Add(small, bl, rl, mask);
    R::Add(small, small, al, mask);
    FastSum(hi, lo, rh, small, mask);
}

__simd_callee__ inline void Product3(F& hi, F& lo, F& ah, F& al, F& b, M& mask)
{
    F ch, cl, th, tl, small;
    Product(ch, cl, ah, b, mask);
    R::Mul(small, al, b, mask);
    FastSum(th, tl, ch, small, mask);
    R::Add(small, tl, cl, mask);
    FastSum(hi, lo, th, small, mask);
}

__simd_callee__ inline void Round(F& out, F& x, M& mask)
{
    R::Truncate<float, AscendC::RoundMode::CAST_ROUND, R::MaskMergeMode::ZEROING>(out, x, mask);
}

__simd_callee__ inline void Floor(F& out, F& x, M& mask)
{
    R::Truncate<float, AscendC::RoundMode::CAST_FLOOR, R::MaskMergeMode::ZEROING>(out, x, mask);
}

__simd_callee__ inline void Pow2(F& out, F& exponent, M& mask)
{
    F biased;
    I bits;
    R::Adds(biased, exponent, 127.0f, mask);
    R::Cast<int32_t, float, FLOAT_TO_INT>(bits, biased, mask);
    R::ShiftLefts(bits, bits, static_cast<int16_t>(23), mask);
    out = reinterpret_cast<F&>(bits);
}

__simd_callee__ inline void Scale(F& out, F& value, F& exponent, M& mask)
{
    // Eigen pldexp fallback: four exact powers of two avoid premature
    // overflow/underflow. The normal-range result is identical to its fast path.
    F high, low, capped, quarter, b, c, tail, tmp;
    R::Duplicate(high, 278.0f);
    R::Duplicate(low, -278.0f);
    R::Min(capped, exponent, high, mask);
    R::Max(capped, capped, low, mask);
    R::Muls(quarter, capped, 0.25f, mask);
    Floor(b, quarter, mask);
    Pow2(c, b, mask);
    R::Mul(tmp, value, c, mask);
    R::Mul(tmp, tmp, c, mask);
    R::Mul(tmp, tmp, c, mask);
    R::Muls(tail, b, 3.0f, mask);
    R::Sub(tail, capped, tail, mask);
    Pow2(c, tail, mask);
    R::Mul(out, tmp, c, mask);
}

__simd_callee__ inline void Frexp(F& mantissa, F& exponent, F& positive, M& mask)
{
    F normalized, scaled, e, correction, threshold, doubled, reduced;
    I bits, field, maskBits, halfBits;
    M subnormal, needsScale;
    R::CompareScalar<float, AscendC::CMPMODE::LT>(subnormal, positive, 1.1754943508222875e-38f, mask);
    R::Muls(scaled, positive, 8388608.0f, mask);
    R::Select(normalized, scaled, positive, subnormal);
    bits = reinterpret_cast<I&>(normalized);
    R::ShiftRights(field, bits, static_cast<int16_t>(23), mask);
    R::Adds(field, field, -126, mask);
    R::Cast<float, int32_t, INT_TO_FLOAT>(e, field, mask);
    R::Adds(correction, e, -23.0f, mask);
    R::Select(exponent, correction, e, subnormal);
    R::Duplicate(maskBits, 0x007fffff);
    R::And(bits, bits, maskBits, mask);
    R::Duplicate(halfBits, 0x3f000000);
    R::Or(bits, bits, halfBits, mask);
    mantissa = reinterpret_cast<F&>(bits);
    R::CompareScalar<float, AscendC::CMPMODE::LT>(needsScale, mantissa, 0.70710678118654752440f, mask);
    R::Muls(doubled, mantissa, 2.0f, mask);
    R::Adds(reduced, exponent, -1.0f, mask);
    R::Select(mantissa, doubled, mantissa, needsScale);
    R::Select(exponent, reduced, exponent, needsScale);
}

__simd_callee__ inline void Log2(F& hi, F& lo, F& mantissa, M& mask)
{
    constexpr float c0_hi = 0x1.715476p+0f;
    constexpr float c0_lo = 0x1.5988eep-26f;
    constexpr float c1_hi = -0x1.715476p-1f;
    constexpr float c1_lo = -0x1.5c458cp-28f;
    F x, polynomial, coefficient, ph, pl, ch, cl;
    R::Adds(x, mantissa, -1.0f, mask);
    R::Duplicate(polynomial, 0x1.8d5b3ap-4f);
    // Fixed Horner stages use immediate constants; no scalar array loads in VF.
    R::Duplicate(coefficient, -0x1.5a0a4p-3f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    R::Duplicate(coefficient, 0x1.6045ecp-3f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    R::Duplicate(coefficient, -0x1.6e6f0ap-3f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    R::Duplicate(coefficient, 0x1.a3f31p-3f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    R::Duplicate(coefficient, -0x1.ec79d8p-3f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    R::Duplicate(coefficient, 0x1.278058p-2f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    R::Duplicate(coefficient, -0x1.71549p-2f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    R::Duplicate(coefficient, 0x1.ec708p-2f);
    MultiplyAdd(polynomial, polynomial, x, coefficient, mask);
    Product(ph, pl, x, polynomial, mask);
    R::Duplicate(ch, c1_hi);
    R::Duplicate(cl, c1_lo);
    FastSum4(ph, pl, ch, cl, ph, pl, mask);
    Product3(ph, pl, ph, pl, x, mask);
    R::Duplicate(ch, c0_hi);
    R::Duplicate(cl, c0_lo);
    FastSum4(ph, pl, ch, cl, ph, pl, mask);
    Product3(hi, lo, ph, pl, x, mask);
}

__simd_callee__ inline void Exp(F& out, F& x, M& mask)
{
    F c, half, m, r, r2, even, odd, low, tmp;
    R::Duplicate(c, 1.44269504088896341f);
    R::Duplicate(half, 0.5f);
    MultiplyAdd(tmp, x, c, half, mask);
    Floor(m, tmp, mask);
    R::Duplicate(c, -0.693359375f);
    MultiplyAdd(r, m, c, x, mask);
    R::Duplicate(c, 2.12194440e-4f);
    MultiplyAdd(r, m, c, r, mask);
    R::Mul(r2, r, r, mask);
    R::Duplicate(even, 4.166965186595916748046875e-2f);
    R::Duplicate(c, 1.37449637986719608306884765625e-3f);
    MultiplyAdd(even, r2, c, even, mask);
    R::Duplicate(odd, 0.16666518151760101318359375f);
    R::Duplicate(c, 8.36894474923610687255859375e-3f);
    MultiplyAdd(odd, r2, c, odd, mask);
    R::Duplicate(c, 0.49999988079071044921875f);
    MultiplyAdd(even, r2, even, c, mask);
    R::Adds(low, r, 1.0f, mask);
    MultiplyAdd(tmp, r, odd, even, mask);
    MultiplyAdd(tmp, r2, tmp, low, mask);
    Scale(out, tmp, m, mask);
}

__simd_callee__ inline void Exp2(F& out, F& x, M& mask)
{
    F ln2, hi, lo, large, small;
    R::Duplicate(ln2, 0.69314718055994530942f);
    Product(hi, lo, ln2, x, mask);
    Exp(large, hi, mask);
    R::Adds(small, lo, 1.0f, mask);
    R::Mul(out, large, small, mask);
}

__simd_callee__ inline void General(F& out, F& x, F& y, M& mask)
{
    F mx, ex, lh, ll, f1h, f1l, f2h, f2l, fh, fl, n, r, nr, er;
    Frexp(mx, ex, x, mask);
    Log2(lh, ll, mx, mask);
    Product(f1h, f1l, ex, y, mask);
    Product3(f2h, f2l, lh, ll, y, mask);
    FastSum4(fh, fl, f1h, f1l, f2h, f2l, mask);
    Round(n, fh, mask);
    R::Sub(r, fh, n, mask);
    R::Add(r, r, fl, mask);
    Round(nr, r, mask);
    R::Sub(r, r, nr, mask);
    R::Add(n, n, nr, mask);
    Exp2(er, r, mask);
    Scale(out, er, n, mask);
}

__simd_callee__ inline void SmallInteger(F& out, F& x, F& y, M& mask)
{
    F one, reciprocal, x2, x4, value, inv2, inv3;
    M select;
    R::Duplicate(one, 1.0f);
    R::Div<float, &DIV_ZERO_ULP_FTZ>(reciprocal, one, x, mask);
    R::Mul(x2, x, x, mask);
    R::Mul(x4, x2, x2, mask);
    R::Mul(inv2, reciprocal, reciprocal, mask);
    R::Mul(inv3, reciprocal, inv2, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, -3.0f, mask);
    R::Select(out, inv3, out, select);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, -2.0f, mask);
    R::Select(out, inv2, out, select);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, -1.0f, mask);
    R::Select(out, reciprocal, out, select);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 0.0f, mask);
    R::Select(out, one, out, select);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 1.0f, mask);
    R::Select(out, x, out, select);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 2.0f, mask);
    R::Select(out, x2, out, select);
    R::Mul(value, x, x2, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 3.0f, mask);
    R::Select(out, value, out, select);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 4.0f, mask);
    R::Select(out, x4, out, select);
    R::Mul(value, x, x4, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 5.0f, mask);
    R::Select(out, value, out, select);
    R::Mul(value, x2, x4, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 6.0f, mask);
    R::Select(out, value, out, select);
    R::Mul(value, x, x2, mask);
    R::Mul(value, value, x4, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(select, y, 7.0f, mask);
    R::Select(out, value, out, select);
}

__simd_callee__ inline void Power(F& out, F& x, F& y, M& mask)
{
    // x is a loaded register: this does not overwrite the DAG base tensor.
    FlushDenormalBase(x, mask);
    F ax, ay, infinity, zero, one, nan, floorY, halfY, roundHalfY;
    F negative, special, signless;
    I nanBits;
    M xNegative, xSignBit, xZero, xOne, axOne, axInf, axGreaterOne;
    M yNegative, yZero, yOne, yInteger, yEven, yOdd, yHuge, yInf, invalid, temporary;
    R::Abs(ax, x, mask);
    R::Abs(ay, y, mask);
    R::Duplicate(infinity, __builtin_inff());
    R::Duplicate(zero, 0.0f);
    R::Duplicate(one, 1.0f);
    R::Duplicate(nanBits, 0x7fc00000);
    nan = reinterpret_cast<F&>(nanBits);
    // Work from absolute bases; apply signs and exceptional values afterwards.
    General(out, ax, y, mask);
    R::CompareScalar<float, AscendC::CMPMODE::LT>(xNegative, x, 0.0f, mask);
    // Numeric x<0 excludes -0; odd exponents use the IEEE bit sign.
    R::CompareScalar<int32_t, AscendC::CMPMODE::LT>(xSignBit, reinterpret_cast<I&>(x), 0, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(xZero, x, 0.0f, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(xOne, x, 1.0f, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(axOne, ax, 1.0f, mask);
    R::Compare<float, AscendC::CMPMODE::EQ>(axInf, ax, infinity, mask);
    R::CompareScalar<float, AscendC::CMPMODE::GT>(axGreaterOne, ax, 1.0f, mask);
    R::CompareScalar<float, AscendC::CMPMODE::LT>(yNegative, y, 0.0f, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(yZero, y, 0.0f, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(yOne, y, 1.0f, mask);
    R::Compare<float, AscendC::CMPMODE::EQ>(yInf, ay, infinity, mask);
    Floor(floorY, y, mask);
    R::Compare<float, AscendC::CMPMODE::EQ>(yInteger, floorY, y, mask);
    R::MaskNot(temporary, yInf, mask);
    R::MaskAnd(yInteger, yInteger, temporary, mask);
    R::Muls(halfY, y, 0.5f, mask);
    Round(roundHalfY, halfY, mask);
    R::Compare<float, AscendC::CMPMODE::EQ>(yEven, halfY, roundHalfY, mask);
    R::MaskNot(temporary, yEven, mask);
    R::MaskAnd(yOdd, yInteger, temporary, mask);
    R::MaskNot(temporary, yInteger, mask);
    R::MaskAnd(invalid, xNegative, temporary, mask);
    R::Select(out, nan, out, invalid);
    R::Select(special, infinity, zero, yNegative);
    R::Select(out, special, out, xZero);
    R::MaskAnd(temporary, xSignBit, yOdd, mask);
    R::Neg(negative, out, mask);
    R::Select(out, negative, out, temporary);
    R::CompareScalar<float, AscendC::CMPMODE::GE>(yHuge, ay, 744261120.0f, mask);
    R::MaskXor(temporary, yNegative, axGreaterOne, mask);
    R::Select(special, infinity, zero, temporary);
    R::MaskAnd(temporary, yNegative, xZero, mask);
    R::Select(special, infinity, special, temporary);
    R::Select(special, one, special, axOne);
    R::Select(out, special, out, yHuge);
    R::Select(signless, zero, infinity, yNegative);
    R::Neg(negative, signless, mask);
    R::Select(special, negative, signless, yOdd);
    R::Select(special, special, signless, xNegative);
    R::Select(out, special, out, axInf);
    R::Compare<float, AscendC::CMPMODE::NE>(invalid, x, x, mask);
    R::Compare<float, AscendC::CMPMODE::NE>(temporary, y, y, mask);
    R::MaskOr(invalid, invalid, temporary, mask);
    R::Select(out, nan, out, invalid);
    R::Select(out, x, out, yOne);
    R::MaskOr(temporary, xOne, yZero, mask);
    R::Select(out, one, out, temporary);
    // TensorFlow unary floating exponents in [-3,7] use repeated squaring,
    // including taking the reciprocal first for negative exponents.
    SmallInteger(out, x, y, mask);
    // The actual ApplyFtrl CPU functor branches to sqrt when lr_power=-0.5.
    // Native device sqrt precision remains part of device verification.
    F root;
    R::Sqrt(root, x, mask);
    R::CompareScalar<float, AscendC::CMPMODE::EQ>(temporary, y, 0.5f, mask);
    R::Select(out, root, out, temporary);
}

__simd_vf__ inline void Kernel(__ubuf__ float* destination, __ubuf__ float* base,
                              __ubuf__ float* exponent, uint32_t count)
{
    constexpr uint32_t LANES = AscendC::GetVecLen() / sizeof(float);
    uint16_t repeats = static_cast<uint16_t>((count + LANES - 1) / LANES);
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        uint32_t offset = repeat * LANES;
        uint32_t left = count - offset;
        M mask = R::UpdateMask<float>(left);
        F x, y, out;
        R::LoadAlign(x, base + offset);
        R::LoadAlign(y, exponent + offset);
        Power(out, x, y, mask);
        R::StoreAlign(destination + offset, out, mask);
    }
}

__simd_vf__ inline void MulKernel(__ubuf__ float* destination, __ubuf__ float* left,
                                 __ubuf__ float* right, uint32_t count)
{
    constexpr uint32_t LANES = AscendC::GetVecLen() / sizeof(float);
    uint16_t repeats = static_cast<uint16_t>((count + LANES - 1) / LANES);
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        uint32_t offset = repeat * LANES;
        uint32_t remaining = count - offset;
        M mask = R::UpdateMask<float>(remaining);
        F lhs, rhs, product;
        // Load both operands before the store: the DAG may reuse either input.
        R::LoadAlign(lhs, left + offset);
        R::LoadAlign(rhs, right + offset);
        // Match the frozen TensorFlow CPU multiplication's DAZ/FTZ behavior,
        // including signed zeros and infinity multiplied by a flushed zero.
        FlushDenormalBase(lhs, mask);
        FlushDenormalBase(rhs, mask);
        R::Mul(product, lhs, rhs, mask);
        FlushDenormalBase(product, mask);
        R::StoreAlign(destination + offset, product, mask);
    }
}
} // namespace TfPacketPower
#endif

template <typename T>
struct TfMul : public Ops::Base::Vec::ElemwiseBinaryOP<T, T, T> {
    __aicore__ inline TfMul(Ops::Base::LocalTensor<T>& destination, Ops::Base::LocalTensor<T>& left,
                           Ops::Base::LocalTensor<T>& right, uint32_t count)
    {
#ifdef __CCE_AICORE__
        static_assert(sizeof(T) == sizeof(float), "ApplyFtrl promoted multiplication computes float32");
        asc_vf_call<TfPacketPower::MulKernel>((__ubuf__ float*)destination.GetPhyAddr(),
                                             (__ubuf__ float*)left.GetPhyAddr(),
                                             (__ubuf__ float*)right.GetPhyAddr(), count);
#endif
    }
};

template <typename T>
struct TfPower : public Ops::Base::Vec::ElemwiseQuaternaryOP<T, T, T, uint64_t, uint64_t> {
    __aicore__ inline TfPower(Ops::Base::LocalTensor<T>& destination, Ops::Base::LocalTensor<T>& base,
                             Ops::Base::LocalTensor<T>& exponent, uint64_t logicalOffset,
                             uint64_t logicalElements, uint32_t count)
    {
#ifdef __CCE_AICORE__
        static_assert(sizeof(T) == sizeof(float), "ApplyFtrl promoted power computes float32");
        constexpr uint64_t TF_PACKET_WIDTH = 8;
        const uint64_t packetEnd = logicalElements - logicalElements % TF_PACKET_WIDTH;
        const uint64_t available = logicalOffset < packetEnd ? packetEnd - logicalOffset : 0;
        const uint32_t packetCount = available < count ? static_cast<uint32_t>(available) : count;
        if (packetCount < count) {
            // Explicit unverified fallback: SDK DOUBLE_FLOAT_TECH is not a
            // demonstrated implementation of host powf. Device replay must
            // report residual logical-tail errors; do not infer conformance.
            static constexpr AscendC::PowerConfig fallback = {AscendC::PowerAlgo::DOUBLE_FLOAT_TECH};
            AscendC::Power<T, false, fallback>(destination[packetCount], base[packetCount],
                                               exponent[packetCount], count - packetCount);
        }
        if (packetCount != 0) {
            // Read a register before its destination store, preserving legal
            // DAG in-place reuse. Process tails first: fallback may alias its
            // source, but cannot overwrite any packet prefix input.
            asc_vf_call<TfPacketPower::Kernel>((__ubuf__ float*)destination.GetPhyAddr(),
                                             (__ubuf__ float*)base.GetPhyAddr(),
                                             (__ubuf__ float*)exponent.GetPhyAddr(), packetCount);
        }
#endif
    }
};
} // namespace ApplyFtrlOp
#endif
