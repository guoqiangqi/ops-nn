// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef DYNAMIC_AUGRU_COMPENSATED_MATH_H
#define DYNAMIC_AUGRU_COMPENSATED_MATH_H

namespace DynamicAUGRU {
struct WideFloat { float hi; float lo; };
#define AUGRU_WIDE_FN __simt_callee__ __aicore__ inline

AUGRU_WIDE_FN WideFloat WideAdd(WideFloat a, WideFloat b) {
  float s = a.hi + b.hi;
  if (AscendC::Simt::IsInf(s) || AscendC::Simt::IsNan(s)) return {s, 0.0F};
  float v = s - a.hi;
  float e = (a.hi - (s - v)) + (b.hi - v);
  e = e + (a.lo + b.lo);
  float hi = s + e;
  return {hi, e - (hi - s)};
}
AUGRU_WIDE_FN WideFloat WideNeg(WideFloat a) { return {-a.hi, -a.lo}; }
AUGRU_WIDE_FN WideFloat WideSub(WideFloat a, WideFloat b) { return WideAdd(a, WideNeg(b)); }
AUGRU_WIDE_FN WideFloat WideMul(WideFloat a, WideFloat b) {
  float p = a.hi * b.hi;
  if (AscendC::Simt::IsInf(p) || AscendC::Simt::IsNan(p)) return {p, 0.0F};
  float e = AscendC::Simt::Fma(a.hi, b.hi, -p);
  e = e + (a.hi * b.lo + a.lo * b.hi);
  float hi = p + e;
  return {hi, e - (hi - p)};
}
AUGRU_WIDE_FN WideFloat WideDiv(WideFloat a, WideFloat b) {
  float q = a.hi / b.hi;
  WideFloat r = WideSub(a, WideMul(b, {q, 0.0F}));
  return WideAdd({q, 0.0F}, {(r.hi + r.lo) / b.hi, 0.0F});
}

// Compensated dot product (TwoSum + product residual). Accumulate low-order
// errors separately and normalize once at the end, rather than normalizing
// every product and addition. This is not an FP32-only dot product: the low
// state component and explicit FMA product residual both contribute.
struct WideDotAccumulator { float sum; float correction; };
AUGRU_WIDE_FN void WideDotAdd(WideDotAccumulator& acc, float product, float residual) {
  float next = acc.sum + product;
  float v = next - acc.sum;
  float error = (acc.sum - (next - v)) + (product - v);
  acc.correction = acc.correction + (error + residual);
  acc.sum = next;
}
AUGRU_WIDE_FN void WideDotProduct(WideDotAccumulator& acc, WideFloat a, float b) {
  float product = a.hi * b;
  float residual = AscendC::Simt::Fma(a.hi, b, -product) + a.lo * b;
  WideDotAdd(acc, product, residual);
}
AUGRU_WIDE_FN WideFloat WideDotFinish(WideDotAccumulator acc) {
  // TwoSum's correction is undefined for infinity; the ordinary running sum
  // retains the corresponding Inf/NaN propagation without per-term branches.
  if (AscendC::Simt::IsInf(acc.sum) || AscendC::Simt::IsNan(acc.sum)) return {acc.sum, 0.0F};
  return WideAdd({acc.sum, 0.0F}, {acc.correction, 0.0F});
}

// exp(x) for non-positive x. Range reduction and a degree-13 Taylor
// polynomial retain the low component; no FP32 exp result feeds recurrence.
AUGRU_WIDE_FN WideFloat WideExpNegative(WideFloat x) {
  if (x.hi < -90.0F) return {0.0F, 0.0F};
  if (AscendC::Simt::IsNan(x.hi)) return x;
  int n = static_cast<int>(x.hi * 1.4426950408889634F - 0.5F);
  WideFloat r = WideSub(x, WideMul({static_cast<float>(n), 0.0F},
                                  {0.6931471824645996F, -1.904654299957768e-9F}));
  WideFloat p = {1.6059044372074283e-10F, -5.352526511562726e-18F};
  p = WideAdd(WideMul(p, r), {2.0876755879584152e-9F, 1.1082839809204342e-16F});
  p = WideAdd(WideMul(p, r), {2.5052107943679403e-8F, 4.4176230446483665e-16F});
  p = WideAdd(WideMul(p, r), {2.755731998149713e-7F, -7.575112209051195e-15F});
  p = WideAdd(WideMul(p, r), {2.7557318844628753e-6F, 3.793571224297229e-14F});
  p = WideAdd(WideMul(p, r), {2.4801587642286904e-5F, -3.40699609366682e-13F});
  p = WideAdd(WideMul(p, r), {1.9841270113829523e-4F, -2.725596874933456e-12F});
  p = WideAdd(WideMul(p, r), {1.3888889225199819e-3F, -3.3631094437103215e-11F});
  p = WideAdd(WideMul(p, r), {8.333333767950535e-3F, -4.34617203337595e-10F});
  p = WideAdd(WideMul(p, r), {4.16666679084301e-2F, -1.2417634698280722e-9F});
  p = WideAdd(WideMul(p, r), {1.666666716337204e-1F, -4.967053879312289e-9F});
  p = WideAdd(WideMul(p, r), {0.5F, 0.0F});
  p = WideAdd(WideMul(p, r), {1.0F, 0.0F});
  p = WideAdd(WideMul(p, r), {1.0F, 0.0F});
  return {AscendC::Simt::Ldexp(p.hi, n), AscendC::Simt::Ldexp(p.lo, n)};
}
AUGRU_WIDE_FN WideFloat WideSigmoid(WideFloat x) {
  bool positive = x.hi >= 0.0F;
  WideFloat e = WideExpNegative(positive ? WideNeg(x) : x);
  WideFloat den = WideAdd({1.0F, 0.0F}, e);
  return WideDiv(positive ? WideFloat{1.0F, 0.0F} : e, den);
}
AUGRU_WIDE_FN WideFloat WideTanh(WideFloat x) {
  bool positive = x.hi >= 0.0F;
  WideFloat e = WideExpNegative(WideMul(positive ? WideNeg(x) : x, {2.0F, 0.0F}));
  WideFloat value = WideDiv(WideSub({1.0F, 0.0F}, e), WideAdd({1.0F, 0.0F}, e));
  return positive ? value : WideNeg(value);
}
#undef AUGRU_WIDE_FN
} // namespace DynamicAUGRU
#endif
