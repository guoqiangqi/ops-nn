#pragma once
#include <cstdint>


#include <cstdint>

// Integer IEEE-754 binary64 arithmetic for the FP32 overflow fallback.
// Each public arithmetic operation rounds separately to nearest, ties to even.
// No native double operation or FP32 intermediate is used here.
namespace AdamV2Wide {
constexpr uint64_t SIGN = UINT64_C(0x8000000000000000);
constexpr uint64_t INF = UINT64_C(0x7ff0000000000000);
constexpr uint64_t NAN_VALUE = UINT64_C(0x7ff8000000000000);
constexpr uint64_t FRAC = UINT64_C(0x000fffffffffffff);
constexpr uint64_t ONE = UINT64_C(0x3ff0000000000000);

struct Parts { uint64_t sig; int32_t exp; uint32_t sign; uint32_t kind; };

__aicore__ inline uint64_t ShiftJam(uint64_t x, uint32_t n)
{
    if (n == 0) return x;
    if (n >= 64) return x != 0;
    return (x >> n) | ((x << (64 - n)) != 0);
}

__aicore__ inline Parts Decode(uint64_t x)
{
    Parts p{ x & FRAC, static_cast<int32_t>((x >> 52) & 2047), static_cast<uint32_t>(x >> 63), 0 };
    if (p.exp == 2047) { p.kind = p.sig ? 2 : 1; return p; }
    if (p.exp) { p.sig |= UINT64_C(1) << 52; p.exp -= 1023; }
    else {
        p.exp = -1022;
        if (p.sig) while (p.sig < (UINT64_C(1) << 52)) { p.sig <<= 1; --p.exp; }
    }
    return p;
}

// ext carries 53 significant bits followed by guard, round and sticky bits.
__aicore__ inline uint64_t Round(uint32_t sign, int32_t exp, uint64_t ext)
{
    uint64_t s = static_cast<uint64_t>(sign) << 63;
    if (!ext) return s;
    if (ext >= (UINT64_C(1) << 56)) { ext = ShiftJam(ext, 1); ++exp; }
    while (ext < (UINT64_C(1) << 55)) { ext <<= 1; --exp; }
    if (exp < -1022) { ext = ShiftJam(ext, static_cast<uint32_t>(-1022 - exp)); exp = -1022; }
    uint64_t sig = ext >> 3;
    uint32_t tail = static_cast<uint32_t>(ext & 7);
    if (tail > 4 || (tail == 4 && (sig & 1))) ++sig;
    if (sig >= (UINT64_C(1) << 53)) { sig >>= 1; ++exp; }
    if (exp > 1023) return s | INF;
    if (sig < (UINT64_C(1) << 52)) return s | sig;
    return s | (static_cast<uint64_t>(exp + 1023) << 52) | (sig & FRAC);
}

__aicore__ inline uint32_t FloatBits(float x)
{
    union { float f; uint32_t u; } t; t.f = x; return t.u;
}
__aicore__ inline float BitsFloat(uint32_t x)
{
    union { float f; uint32_t u; } t; t.u = x; return t.f;
}

__aicore__ inline uint64_t FromFloat(float x)
{
    uint32_t b = FloatBits(x), e = (b >> 23) & 255, f = b & 0x7fffff;
    uint64_t s = static_cast<uint64_t>(b >> 31) << 63;
    if (e == 255) return s | (f ? NAN_VALUE : INF);
    if (!e && !f) return s;
    int32_t exp = e ? static_cast<int32_t>(e) - 127 : -126;
    uint64_t sig = e ? (f | 0x800000) : f;
    while (sig < 0x800000) { sig <<= 1; --exp; }
    return s | (static_cast<uint64_t>(exp + 1023) << 52) | ((sig & 0x7fffff) << 29);
}

__aicore__ inline float ToFloat(uint64_t x)
{
    Parts p = Decode(x); uint32_t s = p.sign << 31;
    if (p.kind) return BitsFloat(s | (p.kind == 2 ? 0x7fc00000 : 0x7f800000));
    if (!p.sig) return BitsFloat(s);
    uint64_t ext = ShiftJam(p.sig << 3, 29);
    if (p.exp < -126) { ext = ShiftJam(ext, static_cast<uint32_t>(-126 - p.exp)); p.exp = -126; }
    uint32_t sig = static_cast<uint32_t>(ext >> 3), tail = static_cast<uint32_t>(ext & 7);
    if (tail > 4 || (tail == 4 && (sig & 1))) ++sig;
    if (sig >= 0x1000000) { sig >>= 1; ++p.exp; }
    if (p.exp > 127) return BitsFloat(s | 0x7f800000);
    if (sig < 0x800000) return BitsFloat(s | sig);
    return BitsFloat(s | (static_cast<uint32_t>(p.exp + 127) << 23) | (sig & 0x7fffff));
}

__aicore__ inline uint64_t Add(uint64_t x, uint64_t y)
{
    Parts a = Decode(x), b = Decode(y);
    if (a.kind == 2 || b.kind == 2) return NAN_VALUE;
    if (a.kind || b.kind) {
        if (a.kind && b.kind && a.sign != b.sign) return NAN_VALUE;
        return a.kind ? x : y;
    }
    if (!a.sig && !b.sig) return static_cast<uint64_t>(a.sign & b.sign) << 63;
    if (!a.sig) return y;
    if (!b.sig) return x;
    if (a.exp < b.exp || (a.exp == b.exp && a.sig < b.sig)) { Parts t = a; a = b; b = t; }
    uint64_t aa = a.sig << 3, bb = ShiftJam(b.sig << 3, static_cast<uint32_t>(a.exp - b.exp));
    if (a.sign != b.sign && aa == bb) return 0;
    return Round(a.sign, a.exp, a.sign == b.sign ? aa + bb : aa - bb);
}
__aicore__ inline uint64_t Sub(uint64_t x, uint64_t y) { return Add(x, y ^ SIGN); }

__aicore__ inline uint64_t Mul(uint64_t x, uint64_t y)
{
    Parts a = Decode(x), b = Decode(y); uint32_t sign = a.sign ^ b.sign;
    if (a.kind == 2 || b.kind == 2) return NAN_VALUE;
    if (a.kind || b.kind) {
        if ((!a.kind && !a.sig) || (!b.kind && !b.sig)) return NAN_VALUE;
        return (static_cast<uint64_t>(sign) << 63) | INF;
    }
    if (!a.sig || !b.sig) return static_cast<uint64_t>(sign) << 63;
    uint64_t a0 = static_cast<uint32_t>(a.sig), a1 = a.sig >> 32;
    uint64_t b0 = static_cast<uint32_t>(b.sig), b1 = b.sig >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t middle = (p00 >> 32) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
    uint64_t low = (middle << 32) | static_cast<uint32_t>(p00);
    uint64_t high = p11 + (p01 >> 32) + (p10 >> 32) + (middle >> 32);
    uint32_t shift = (high & (UINT64_C(1) << 41)) ? 50 : 49;
    uint64_t ext = (high << (64 - shift)) | (low >> shift);
    if (low & ((UINT64_C(1) << shift) - 1)) ext |= 1;
    return Round(sign, a.exp + b.exp + static_cast<int32_t>(shift - 49), ext);
}

__aicore__ inline uint64_t Div(uint64_t x, uint64_t y)
{
    Parts a = Decode(x), b = Decode(y); uint64_t sign = static_cast<uint64_t>(a.sign ^ b.sign) << 63;
    if (a.kind == 2 || b.kind == 2 || (a.kind && b.kind) || (!a.kind && !b.kind && !a.sig && !b.sig)) return NAN_VALUE;
    if (a.kind || (!b.kind && !b.sig)) return sign | INF;
    if (b.kind || !a.sig) return sign;
    int32_t exp = a.exp - b.exp;
    uint64_t rem = a.sig, q = 0;
    if (rem < b.sig) { rem <<= 1; --exp; }
    for (int32_t i = 0; i < 56; ++i) {
        q <<= 1;
        if (rem >= b.sig) { rem -= b.sig; q |= 1; }
        if (i != 55) rem <<= 1;
    }
    if (rem) q |= 1;
    return Round(static_cast<uint32_t>(sign >> 63), exp, q);
}

__aicore__ inline uint64_t Sqrt(uint64_t x)
{
    Parts a = Decode(x);
    if (a.kind == 2 || (a.sign && (a.kind || a.sig))) return NAN_VALUE;
    if (a.kind || !a.sig) return x;
    uint32_t odd = static_cast<uint32_t>(a.exp) & 1;
    uint32_t shift = 58 + odd;
    uint64_t high = a.sig >> (64 - shift), low = a.sig << shift;
    uint64_t root = 0, rem = 0;
    for (int32_t i = 55; i >= 0; --i) {
        uint32_t pos = static_cast<uint32_t>(i) * 2;
        uint64_t pair = pos >= 64 ? ((high >> (pos - 64)) & 3) : ((low >> pos) & 3);
        rem = (rem << 2) | pair; root <<= 1;
        uint64_t trial = (root << 1) | 1;
        if (rem >= trial) { rem -= trial; ++root; }
    }
    if (rem) root |= 1;
    return Round(0, (a.exp - static_cast<int32_t>(odd)) / 2, root);
}

// Upper exponent bounds are deliberately conservative. The fast path is used
// only if every product/sum and the positive-epsilon division fit FP32.
__aicore__ inline int32_t Exp(float x)
{
    uint32_t b = FloatBits(x) & 0x7fffffff;
    if (!b) return -4096;
    if (b < 0x800000) return -126; // upper bound for subnormals
    return static_cast<int32_t>(b >> 23) - 127;
}
__aicore__ inline int32_t Max(int32_t a, int32_t b) { return a > b ? a : b; }
__aicore__ inline int32_t Min(int32_t a, int32_t b) { return a < b ? a : b; }
__aicore__ inline bool Nonzero(float x) { return (FloatBits(x) & 0x7fffffff) != 0; }
__aicore__ inline bool Subnormal(float x) {
    uint32_t b = FloatBits(x) & 0x7fffffff; return b && b < 0x800000;
}
__aicore__ inline bool Special(float x) { return (FloatBits(x) & 0x7f800000) == 0x7f800000; }

__aicore__ inline bool NeedsWide(float var, float m, float v, float g, float lr, float b1, float b2,
                                float eps, float wd, float step, bool mbart, uint64_t clip = ONE)
{
    if (Special(var) || Special(m) || Special(v) || Special(g) || Special(lr) || Special(b1) || Special(b2) ||
        Special(eps) || Special(wd) || (mbart && Special(step))) return true;
    // A nonpositive epsilon allows near/exact cancellation in the denominator.
    if (!(eps > 0.0f)) return true;
    // Exp is an upper bound for subnormals; division needs a lower bound.
    if ((FloatBits(eps) & 0x7f800000) == 0) return true;
    if (Subnormal(var) || Subnormal(m) || Subnormal(v) || Subnormal(g) || Subnormal(lr) ||
        Subnormal(b1) || Subnormal(b2) || (wd > 0.0f && Subnormal(wd)) || (mbart && Subnormal(step))) return true;
    int32_t clipExp = mbart || clip == ONE ? 0 : Decode(clip).exp;
    int32_t egLow = Exp(g) + clipExp;
    int32_t eg = egLow + (clip != ONE && !mbart ? 1 : 0);
    int32_t em = Exp(m), ev = Exp(v), ea = Exp(var);
    int32_t e1 = Exp(b1), e2 = Exp(b2), c1 = Max(0, e1) + 1, c2 = Max(0, e2) + 1;
    // One-minus-beta may round upwards to a power of two in FP32, so subtract
    // one exponent to obtain a lower bound for its exact binary64 magnitude.
    int32_t c1Low = Exp(1.0f - b1) - 1, c2Low = Exp(1.0f - b2) - 1;
    bool gm = Nonzero(g), mm = Nonzero(m) && Nonzero(b1), vm = Nonzero(v) && Nonzero(b2);
    bool mg = gm && b1 != 1.0f, vg = gm && b2 != 1.0f;
    if ((gm && (egLow < -126 || 2 * egLow < -126)) || (mm && e1 + em < -126) || (vm && e2 + ev < -126) ||
        (mg && c1Low + egLow < -126) || (vg && c2Low + 2 * egLow < -126)) return true;
    int32_t mBound = Max(e1 + em + 2, c1 + eg + 2);
    int32_t vBound = Max(e2 + ev + 2, c2 + 2 * eg + 3);
    if (2 * eg + 1 >= 126 || mBound >= 126 || vBound >= 126) return true;
    int32_t uBound = mBound - Exp(eps) + 1;
    // Rounded binary64 terms have a 53-bit lattice. Subtraction can expose
    // that lattice; retain this conservative lower bound through the update.
    int32_t mLow = mm ? e1 + em : 4096;
    if (mg) mLow = Min(mLow, c1Low + egLow);
    if (mm && mg) mLow -= 53;
    int32_t vLow = vm ? e2 + ev : 4096;
    if (vg) vLow = Min(vLow, c2Low + 2 * egLow);
    if (vm && vg) vLow -= 53;
    if (((mm || mg) && mLow < -126) || ((vm || vg) && vLow < -126)) return true;
    int32_t denBound = Max((vBound + (vBound > 0 ? 1 : 0)) / 2, Exp(eps)) + 2;
    int32_t uLow = mLow - denBound - 1;
    if ((mm || mg) && uLow < -126) return true;
    int32_t updateBound;
    if (mbart) {
        updateBound = Exp(step) + uBound + 1;
        if (Nonzero(step) && (mm || mg) && Exp(step) + uLow < -126) return true;
        if (wd > 0.0f) {
            int32_t lrVar = Exp(lr) + ea + 1;
            if (lrVar >= 126) return true;
            if (Nonzero(lr) && Nonzero(var) &&
                (Exp(lr) + ea < -126 || Exp(wd) + Exp(lr) + ea < -126)) return true;
            updateBound = Max(updateBound, Exp(wd) + lrVar + 1) + 1;
        }
    } else {
        if (wd > 0.0f) {
            if (Nonzero(var) && Exp(wd) + ea < -126) return true;
            uBound = Max(uBound, Exp(wd) + ea + 1) + 1;
            if (Nonzero(var)) uLow = Min(uLow, Exp(wd) + ea) - 53;
        }
        if (uBound >= 126) return true;
        if (Nonzero(lr) && (mm || mg || (wd > 0.0f && Nonzero(var))) && Exp(lr) + uLow < -126) return true;
        updateBound = Exp(lr) + uBound + 1;
    }
    return uBound >= 126 || updateBound >= 126 || Max(ea, updateBound) + 1 >= 126;
}

struct Result { uint64_t var; uint64_t m; uint64_t v; };
__aicore__ inline Result Compute(float var, float m, float v, float grad, float lr, float b1, float b2,
                                float eps, float wd, float step, bool mbart, uint64_t clip)
{
    uint64_t a = FromFloat(var), g = FromFloat(grad), beta1 = FromFloat(b1), beta2 = FromFloat(b2);
    if (!mbart && clip != ONE) g = Mul(g, clip);
    Result out;
    out.m = Add(Mul(beta1, FromFloat(m)), Mul(Sub(ONE, beta1), g));
    out.v = Add(Mul(beta2, FromFloat(v)), Mul(Sub(ONE, beta2), Mul(g, g)));
    uint64_t u = Div(out.m, Add(Sqrt(out.v), FromFloat(eps)));
    if (mbart) {
        u = Mul(FromFloat(step), u);
        if (wd > 0.0f) u = Add(u, Mul(FromFloat(wd), Mul(FromFloat(lr), a)));
        out.var = Sub(a, u);
    } else {
        if (wd > 0.0f) u = Add(u, Mul(FromFloat(wd), a));
        out.var = Sub(a, Mul(FromFloat(lr), u));
    }
    return out;
}
} // namespace AdamV2Wide

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

namespace AdamV2Wide {
// Opposing first-moment terms can discard more than seven significant bits
// even when every input and intermediate is an ordinary finite FP32 value.
// Keep the vector path for well-conditioned sums; only these lanes need the
// separately rounded binary64 operation chain and a final output conversion.
__aicore__ inline bool NeedsMomentCorrection(float m, float grad, float beta1, float clipCoeff)
{
    float g = grad * clipCoeff;
    float left = beta1 * m;
    float right = (1.0f - beta1) * g;
    if (!((FloatBits(left) ^ FloatBits(right)) & 0x80000000u)) return false;
    float a = BitsFloat(FloatBits(left) & 0x7fffffffu);
    float b = BitsFloat(FloatBits(right) & 0x7fffffffu);
    float residual = BitsFloat(FloatBits(left + right) & 0x7fffffffu);
    return residual <= (a > b ? a : b) * (1.0f / 128.0f);
}
} // namespace AdamV2Wide

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

namespace AdamV2Wide {
__aicore__ inline float HalfAbs(float value)
{
    return BitsFloat(FloatBits(value) & 0x7fffffffu);
}

// A half conversion changes at odd multiples of half a half ULP. Include
// subnormal boundaries and the finite/Inf boundary at 65520. The window is
// an arithmetic-risk selector; the correction still uses the original chain.
__aicore__ inline bool NearHalfRoundingBoundary(float value, float absoluteError)
{
    uint32_t bits = FloatBits(value) & 0x7fffffffu;
    if (bits >= 0x7f800000u) return false;
    float magnitude = BitsFloat(bits);
    uint32_t exponent = bits >> 23;
    if (exponent < 102u) return 0x1p-25f - magnitude <= absoluteError;
    if (exponent > 142u) return magnitude - 65520.0f <= absoluteError;
    uint32_t shift = exponent < 113u ? 126u - exponent : 13u;
    uint32_t significand = (bits & 0x007fffffu) | 0x00800000u;
    uint32_t remainder = significand & ((1u << shift) - 1u);
    uint32_t midpoint = 1u << (shift - 1u);
    uint32_t distance = remainder > midpoint ? remainder - midpoint : midpoint - remainder;
    float floatUlp = BitsFloat((exponent - 23u) << 23);
    return static_cast<float>(distance) * floatUlp <= absoluteError;
}

// FP16 inputs are exact in FP32. Scale the boundary window by both terms,
// since a small residual can hide the rounding of much larger products.
// The independent v/denominator checks also protect var's division chain.
__aicore__ inline bool NeedsHalfPreCorrection(float m, float v, float grad,
    float beta1, float beta2, float epsilon, float clipCoeff)
{
    float g = grad * clipCoeff;
    float ml = beta1 * m;
    float mr = (1.0f - beta1) * g;
    float vl = beta2 * v;
    float gg = g * g;
    float vr = (1.0f - beta2) * gg;
    float mt = ml + mr;
    float vt = vl + vr;
    constexpr float momentWindow = 0x1p-20f; // 8 FP32 epsilons per term sum
    if (NearHalfRoundingBoundary(mt, (HalfAbs(ml) + HalfAbs(mr)) * momentWindow) ||
        NearHalfRoundingBoundary(vt, (HalfAbs(vl) + HalfAbs(vr)) * momentWindow)) return true;
    if (((FloatBits(vl) ^ FloatBits(vr)) & 0x80000000u) != 0u) {
        float scale = HalfAbs(vl) > HalfAbs(vr) ? HalfAbs(vl) : HalfAbs(vr);
        if (scale > 0.0f && HalfAbs(vt) <= scale * 0x1p-7f) return true;
    }
    if (epsilon < 0.0f && vt >= 0.0f) {
        float epsSquared = epsilon * epsilon;
        float scale = vt > epsSquared ? vt : epsSquared;
        if (HalfAbs(vt - epsSquared) <= scale * 0x1p-3f) return true;
    }
    return false;
}

// The vector's final parameter subtraction has its own cancellation risk,
// independent of the first and second moment outputs.
__aicore__ inline bool NeedsHalfPostCorrection(float varOut, float mOut, float vOut, float originalVar)
{
    constexpr float outputWindow = 0x1p-19f; // 16 FP32 epsilons
    if (NearHalfRoundingBoundary(varOut, (HalfAbs(varOut) + HalfAbs(originalVar)) * outputWindow) ||
        NearHalfRoundingBoundary(mOut, HalfAbs(mOut) * outputWindow) ||
        NearHalfRoundingBoundary(vOut, HalfAbs(vOut) * outputWindow)) return true;
    return HalfAbs(originalVar) > 0.0f && HalfAbs(varOut) <= HalfAbs(originalVar) * 0x1p-7f;
}
} // namespace AdamV2Wide