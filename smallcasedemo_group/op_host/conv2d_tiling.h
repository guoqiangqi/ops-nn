// Merged constexpr tilings for INT8->FP16 and FP16->FP16 conv2d small cases.
//   - INT8 cases include the original 0..9 plus M-tail and N-tail tests.
//   - FP16 cases include mL0 (M-tiling) test plus regular fullload cases.
//   - L1 usage > 512KB cases are kept in the table but excluded by the
//     run script.

#ifndef CONV2D_TILING_H
#define CONV2D_TILING_H

#include "conv2d_tiling_data.h"
#include "conv2d_ops_tiling.h"

static constexpr uint32_t CUBE_K0_FP16 = 16;
static constexpr uint32_t CUBE_K0_INT8 = 32;
static constexpr uint32_t CUBE_N0 = 16;
static constexpr uint32_t CUBE_M0 = 16;

constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
constexpr uint32_t AlignUp(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }
constexpr uint32_t ConstMin(uint32_t a, uint32_t b) { return a < b ? a : b; }
constexpr uint32_t AlignDown(uint32_t a, uint32_t b) { return (a / b) * b; }

constexpr uint32_t ConstMaxHoSpan(uint32_t m, uint32_t wout)
{
    if (m == 0) return 0;
    return CeilDiv(m + wout - 1, wout);
}

constexpr uint32_t ConstInferHiL1(uint32_t hoL1, uint32_t orgHi, uint32_t kh,
                                   uint32_t strideH, uint32_t dilationH)
{
    uint32_t dilatedKH = (kh - 1) * dilationH + 1;
    uint32_t hiL1 = (hoL1 - 1) * strideH + dilatedKH;
    return hiL1 < orgHi ? hiL1 : orgHi;
}

struct Conv2DParams {
    uint32_t batch;
    uint32_t cin;
    uint32_t hin;
    uint32_t win;
    uint32_t cout;
    uint32_t kh;
    uint32_t kw;
    uint32_t strideH;
    uint32_t strideW;
    uint32_t dilationH;
    uint32_t dilationW;
    uint32_t padTop;
    uint32_t padBottom;
    uint32_t padLeft;
    uint32_t padRight;
    uint32_t groups;
    uint32_t groupDim;
    uint32_t nDim;
    uint32_t hoDim;
    uint32_t kL0;
    uint32_t hasBias;
};

// Compute hoL0 (per-chunk M) to satisfy Fixpipe scalar quant constraint.
// For FP16 F322F16 we want chunk M*N <= 16384 elements. For INT8 with
// per-channel VDEQF16 the constraint also empirically applies for safety.
constexpr uint32_t ComputeHoL0(uint32_t singleCoreM, uint32_t singleCoreCo,
                               uint32_t kMaxFixpipe = 16384)
{
    if (singleCoreCo == 0) return singleCoreM;
    uint32_t maxSafeM = kMaxFixpipe / singleCoreCo;
    if (singleCoreM <= maxSafeM) return singleCoreM;

    // Choose largest CUBE_M0-aligned candidate that divides singleCoreM.
    uint32_t cand = AlignDown(maxSafeM, CUBE_M0);
    while (cand >= CUBE_M0) {
        if (singleCoreM % cand == 0) return cand;
        cand -= CUBE_M0;
    }
    return singleCoreM;
}

template <uint32_t K0>
constexpr Conv2DOpsTiling MakeConstexprOpsTilingT(const Conv2DParams& p)
{
    Conv2DOpsTiling ot{};

    uint32_t hout = (p.hin + p.padTop + p.padBottom -
                     p.dilationH * (p.kh - 1) - 1) / p.strideH + 1;
    uint32_t wout = (p.win + p.padLeft + p.padRight -
                     p.dilationW * (p.kw - 1) - 1) / p.strideW + 1;

    // Per-group effective channels (groups==1 → same as full cin/cout).
    uint32_t groupCin  = p.cin / p.groups;
    uint32_t groupCout = p.cout / p.groups;
    uint32_t groupsPerCore = p.groups / p.groupDim;
    uint32_t effectiveCin  = groupsPerCore * groupCin;
    uint32_t effectiveCout = groupsPerCore * groupCout;

    uint32_t cinAligned  = AlignUp(effectiveCin, K0);
    uint32_t coutAligned = AlignUp(effectiveCout, CUBE_N0);
    uint32_t totalM = hout * wout;
    uint32_t kernelHxW = p.kh * p.kw;
    uint32_t kTotal = cinAligned * kernelHxW;

    uint32_t batchDim = p.batch;
    uint32_t groupDim = p.groupDim;
    uint32_t nDim = p.nDim;
    uint32_t hoDim = p.hoDim;

    uint32_t singleCoreCo = coutAligned / nDim;
    uint32_t singleCoreM = AlignUp(CeilDiv(totalM, hoDim), CUBE_M0);
    uint32_t maxM = AlignUp(totalM, CUBE_M0);
    if (singleCoreM > maxM) singleCoreM = maxM;

    uint32_t hoL1 = ConstMaxHoSpan(singleCoreM, wout);
    if (hoL1 == 0) hoL1 = 1;
    if (hoL1 > hout) hoL1 = hout;
    uint32_t hiAL1 = ConstInferHiL1(hoL1, p.hin, p.kh, p.strideH, p.dilationH);

    uint32_t hoL0 = ComputeHoL0(singleCoreM, singleCoreCo);
    // Clamp kL0 to cinAligned (Load3D can't load more cin than available per core).
    uint32_t kL0Clamped = ConstMin(p.kL0, cinAligned);

    // runInfo
    ot.runInfo.hin = p.hin; ot.runInfo.win = p.win;
    ot.runInfo.hout = hout; ot.runInfo.wout = wout;
    ot.runInfo.batch = p.batch;
    ot.runInfo.cin = p.cin; ot.runInfo.cout = p.cout;
    ot.runInfo.kh = p.kh; ot.runInfo.kw = p.kw;
    ot.runInfo.batchDim = batchDim;
    ot.runInfo.groupDim = groupDim;
    ot.runInfo.nDim = nDim;
    ot.runInfo.hoDim = hoDim;
    ot.runInfo.strideH = p.strideH; ot.runInfo.strideW = p.strideW;
    ot.runInfo.dilationH = p.dilationH; ot.runInfo.dilationW = p.dilationW;
    ot.runInfo.padTop = p.padTop; ot.runInfo.padLeft = p.padLeft;
    ot.runInfo.hasBias = p.hasBias;
    ot.runInfo.groups = p.groups;

    // apiTiling
    ot.apiTiling.orgHi = p.hin; ot.apiTiling.orgWi = p.win;
    ot.apiTiling.orgHo = hout; ot.apiTiling.orgWo = wout;
    ot.apiTiling.orgHixWi = (uint64_t)p.hin * p.win;
    ot.apiTiling.singleCoreHo = singleCoreM;
    ot.apiTiling.singleCoreWo = wout;
    ot.apiTiling.orgCi = p.cin; ot.apiTiling.orgCo = p.cout;
    ot.apiTiling.singleCoreCi = cinAligned;
    ot.apiTiling.singleCoreCo = singleCoreCo;
    ot.apiTiling.hoL1 = hoL1; ot.apiTiling.woL1 = wout;
    ot.apiTiling.kAL1 = kTotal; ot.apiTiling.kBL1 = kTotal;
    ot.apiTiling.nBL1 = singleCoreCo;
    ot.apiTiling.hoL0 = hoL0;
    ot.apiTiling.woL0 = wout;
    ot.apiTiling.kL0 = kL0Clamped; ot.apiTiling.nL0 = singleCoreCo;
    ot.apiTiling.kernelHxkernelW = kernelHxW;
    ot.apiTiling.aL1SpaceSize = hiAL1 * p.win * cinAligned;
    ot.apiTiling.cinAInCore = cinAligned;
    ot.apiTiling.cinATailInCore = cinAligned;
    ot.apiTiling.mStep = CeilDiv(singleCoreM, CUBE_M0);
    ot.apiTiling.kStep = CeilDiv(kL0Clamped, K0);
    ot.apiTiling.nStep = CeilDiv(singleCoreCo, CUBE_N0);
    ot.apiTiling.kernelH = p.kh; ot.apiTiling.kernelW = p.kw;
    ot.apiTiling.strideH = p.strideH; ot.apiTiling.strideW = p.strideW;
    ot.apiTiling.dilationH = p.dilationH; ot.apiTiling.dilationW = p.dilationW;
    ot.apiTiling.padTop = p.padTop; ot.apiTiling.padBottom = p.padBottom;
    ot.apiTiling.padLeft = p.padLeft; ot.apiTiling.padRight = p.padRight;
    ot.apiTiling.hasBias = p.hasBias;
    ot.apiTiling.groups = p.groups;

    return ot;
}

constexpr Conv2DOpsTiling MakeConstexprOpsTiling(const Conv2DParams& p)
{
    return MakeConstexprOpsTilingT<CUBE_K0_INT8>(p);
}

constexpr Conv2DOpsTiling MakeConstexprOpsTilingFp16(const Conv2DParams& p)
{
    return MakeConstexprOpsTilingT<CUBE_K0_FP16>(p);
}

// Flat tiling generator — fills ops-nn Conv2DTilingData directly.
// This is the preferred form for migration to ops-nn.
template <uint32_t K0>
constexpr Conv2DTilingData MakeConstexprFlatTiling(const Conv2DParams& p)
{
    Conv2DTilingData td{};

    uint32_t hout = (p.hin + p.padTop + p.padBottom -
                     p.dilationH * (p.kh - 1) - 1) / p.strideH + 1;
    uint32_t wout = (p.win + p.padLeft + p.padRight -
                     p.dilationW * (p.kw - 1) - 1) / p.strideW + 1;

    uint32_t groupCin  = p.cin / p.groups;
    uint32_t groupCout = p.cout / p.groups;
    uint32_t groupsPerCore = p.groups / p.groupDim;
    uint32_t effectiveCin  = groupsPerCore * groupCin;
    uint32_t effectiveCout = groupsPerCore * groupCout;

    uint32_t cinAligned  = AlignUp(effectiveCin, K0);
    uint32_t coutAligned = AlignUp(effectiveCout, CUBE_N0);
    uint32_t totalM = hout * wout;
    uint32_t kernelHxW = p.kh * p.kw;
    uint32_t kTotal = cinAligned * kernelHxW;

    uint32_t batchDim = p.batch;
    uint32_t groupDim = p.groupDim;
    uint32_t nDim = p.nDim;
    uint32_t hoDim = p.hoDim;

    uint32_t singleCoreCo = coutAligned / nDim;
    uint32_t singleCoreM = AlignUp(CeilDiv(totalM, hoDim), CUBE_M0);
    uint32_t maxM = AlignUp(totalM, CUBE_M0);
    if (singleCoreM > maxM) singleCoreM = maxM;

    uint32_t hoL1 = ConstMaxHoSpan(singleCoreM, wout);
    if (hoL1 == 0) hoL1 = 1;
    if (hoL1 > hout) hoL1 = hout;
    uint32_t hiAL1 = ConstInferHiL1(hoL1, p.hin, p.kh, p.strideH, p.dilationH);

    uint32_t hoL0 = ComputeHoL0(singleCoreM, singleCoreCo);
    uint32_t kL0Clamped2 = ConstMin(p.kL0, cinAligned);

    // --- uint64_t block ---
    td.orgHi = p.hin; td.orgWi = p.win;
    td.orgHo = hout; td.orgWo = wout;
    td.orgHixWi = (uint64_t)p.hin * p.win;
    td.singleCoreBatch = 1;
    td.singleCoreHo = singleCoreM;
    td.singleCoreWo = wout;
    td.unionDataXt = 0;
    td.hin = p.hin; td.win = p.win;
    td.hout = hout; td.wout = wout;

    // --- uint32_t block ---
    td.orgCi = p.cin; td.orgCo = p.cout;
    td.singleCoreCi = cinAligned;
    td.singleCoreCo = singleCoreCo;
    td.hoL1 = hoL1; td.woL1 = wout;
    td.kAL1 = kTotal; td.kBL1 = kTotal;
    td.khL1 = 0; td.kwL1 = 0;
    td.nBL1 = singleCoreCo;
    td.hoL0 = hoL0; td.woL0 = wout;
    td.kL0 = kL0Clamped2; td.nL0 = singleCoreCo;
    td.pBufferFlag = 0;
    td.groups = p.groups;
    td.enlarge = 0;
    td.singleCoreGroups = 0;
    td.singleCoreGroupOpt = 0;
    td.bUbNStep = 0; td.bUbKStep = 0;
    td.khUb = 0; td.kwUb = 0;
    td.kernelHxkernelW = kernelHxW;
    td.kernelHxkernelWxkernelD = kernelHxW;
    td.aL1SpaceSize = hiAL1 * p.win * cinAligned;
    td.multiNBL1 = 0;
    td.cinAInCore = cinAligned;
    td.cinATailInCore = cinAligned;
    td.cinBInCore = 0; td.cinBTailInCore = 0;
    td.mStep = CeilDiv(singleCoreM, CUBE_M0);
    td.kStep = CeilDiv(kL0Clamped2, K0);
    td.nStep = CeilDiv(singleCoreCo, CUBE_N0);
    td.fmapKStride = 0; td.weightKStride = 0;
    td.cinOffsetBlockInGM = 0; td.coutOffsetBlock = 0;
    td.nL1DivBlockSize = 0;
    td.kernelH = p.kh; td.kernelW = p.kw;
    td.strideH = p.strideH; td.strideW = p.strideW;
    td.dilationH = p.dilationH; td.dilationW = p.dilationW;
    td.padTop = p.padTop; td.padBottom = p.padBottom;
    td.padLeft = p.padLeft; td.padRight = p.padRight;
    td.innerBatch = 1;
    td.batch = p.batch;
    td.cin = p.cin; td.cout = p.cout;
    td.kh = p.kh; td.kw = p.kw;
    td.batchDim = batchDim;
    td.groupDim = groupDim;
    td.nDim = nDim;
    td.hoDim = hoDim;
    td.woDim = 0;
    td.cinOpt = 0; td.coutOpt = 0; td.groupOpt = 0;

    // --- uint8_t/int8_t block ---
    td.iterateMNOrder = 0;
    td.biasFullLoadFlag = 0;
    td.fixpParamsFullLoadFlag = 0;
    td.hf32Enable = 0; td.hf32TransMode = 0;
    td.hasBias = p.hasBias;
    td.hasScale = 0;
    td.dualOutput = 0;
    td.quantMode0 = 0; td.reluMode0 = 0; td.clipMode0 = 0;
    td.quantMode1 = 0; td.reluMode1 = 0; td.clipMode1 = 0;
    td.offsetx = 0; td.roundMode = 0;

    return td;
}

// constexpr LCM/GCD helpers for GroupOpt tiling computation.
constexpr uint32_t ConstGcd(uint32_t a, uint32_t b) {
    while (b != 0) { uint32_t t = b; b = a % b; a = t; }
    return a;
}
constexpr uint32_t ConstLcm(uint32_t a, uint32_t b) {
    return (b == 0 || a == 0) ? 0 : (a / ConstGcd(a, b)) * b;
}

// GroupOpt tiling generator: per-opt-group dimensions for single-core iteration.
// Used when groupDim==1 and the kernel iterates through opt-groups internally.
template <uint32_t K0>
constexpr Conv2DTilingData MakeConstexprFlatTilingGroupOpt(const Conv2DParams& p)
{
    Conv2DTilingData td{};

    uint32_t hout = (p.hin + p.padTop + p.padBottom -
                     p.dilationH * (p.kh - 1) - 1) / p.strideH + 1;
    uint32_t wout = (p.win + p.padLeft + p.padRight -
                     p.dilationW * (p.kw - 1) - 1) / p.strideW + 1;

    uint32_t groupCin  = p.cin / p.groups;
    uint32_t groupCout = p.cout / p.groups;

    // enlarge: number of groups packed into one opt-group block-diagonal.
    uint32_t enlarge = ConstLcm(ConstLcm(groupCin, K0) / groupCin,
                                ConstLcm(groupCout, CUBE_N0) / groupCout);
    if (enlarge > p.groups) enlarge = p.groups;

    uint32_t cinOpt  = AlignUp(enlarge * groupCin,  K0);
    uint32_t coutOpt = AlignUp(enlarge * groupCout, CUBE_N0);
    uint32_t groupOpt = CeilDiv(p.groups, enlarge);

    uint32_t totalM = hout * wout;
    uint32_t kernelHxW = p.kh * p.kw;
    uint32_t kTotal = cinOpt * kernelHxW;

    uint32_t batchDim = p.batch;
    uint32_t groupDim = p.groupDim;
    uint32_t nDim = p.nDim;
    uint32_t hoDim = p.hoDim;

    uint32_t singleCoreM = AlignUp(CeilDiv(totalM, hoDim), CUBE_M0);
    uint32_t maxM = AlignUp(totalM, CUBE_M0);
    if (singleCoreM > maxM) singleCoreM = maxM;

    uint32_t hoL1 = ConstMaxHoSpan(singleCoreM, wout);
    if (hoL1 == 0) hoL1 = 1;
    if (hoL1 > hout) hoL1 = hout;
    uint32_t hiAL1 = ConstInferHiL1(hoL1, p.hin, p.kh, p.strideH, p.dilationH);

    uint32_t hoL0 = ComputeHoL0(singleCoreM, coutOpt);
    uint32_t kL0Clamped = ConstMin(p.kL0, cinOpt);

    td.orgHi = p.hin; td.orgWi = p.win;
    td.orgHo = hout; td.orgWo = wout;
    td.orgHixWi = (uint64_t)p.hin * p.win;
    td.singleCoreBatch = 1;
    td.singleCoreHo = singleCoreM;
    td.singleCoreWo = wout;
    td.unionDataXt = 0;
    td.hin = p.hin; td.win = p.win;
    td.hout = hout; td.wout = wout;

    td.orgCi = p.cin; td.orgCo = p.cout;
    td.singleCoreCi = cinOpt;
    td.singleCoreCo = coutOpt;
    td.hoL1 = hoL1; td.woL1 = wout;
    td.kAL1 = kTotal; td.kBL1 = kTotal;
    td.khL1 = 0; td.kwL1 = 0;
    td.nBL1 = coutOpt;
    td.hoL0 = hoL0; td.woL0 = wout;
    td.kL0 = kL0Clamped; td.nL0 = coutOpt;
    td.pBufferFlag = 0;
    td.groups = p.groups;
    td.enlarge = enlarge;
    td.singleCoreGroups = enlarge;
    td.singleCoreGroupOpt = groupOpt;
    td.bUbNStep = 0; td.bUbKStep = 0;
    td.khUb = 0; td.kwUb = 0;
    td.kernelHxkernelW = kernelHxW;
    td.kernelHxkernelWxkernelD = kernelHxW;
    td.aL1SpaceSize = hiAL1 * p.win * cinOpt;
    td.multiNBL1 = 1;
    td.cinAInCore = cinOpt;
    td.cinATailInCore = cinOpt;
    td.cinBInCore = cinOpt;
    td.cinBTailInCore = cinOpt;
    td.mStep = CeilDiv(singleCoreM, CUBE_M0);
    td.kStep = CeilDiv(kL0Clamped, K0);
    td.nStep = CeilDiv(coutOpt, CUBE_N0);
    td.fmapKStride = 0; td.weightKStride = 0;
    td.cinOffsetBlockInGM = 0; td.coutOffsetBlock = 0;
    td.nL1DivBlockSize = 0;
    td.kernelH = p.kh; td.kernelW = p.kw;
    td.strideH = p.strideH; td.strideW = p.strideW;
    td.dilationH = p.dilationH; td.dilationW = p.dilationW;
    td.padTop = p.padTop; td.padBottom = p.padBottom;
    td.padLeft = p.padLeft; td.padRight = p.padRight;
    td.innerBatch = 1;
    td.batch = p.batch;
    td.cin = p.cin; td.cout = p.cout;
    td.kh = p.kh; td.kw = p.kw;
    td.batchDim = batchDim;
    td.groupDim = groupDim;
    td.nDim = nDim;
    td.hoDim = hoDim;
    td.woDim = 0;
    td.cinOpt = cinOpt;
    td.coutOpt = coutOpt;
    td.groupOpt = groupOpt;

    td.iterateMNOrder = 0;
    td.biasFullLoadFlag = 0;
    td.fixpParamsFullLoadFlag = 0;
    td.hf32Enable = 0; td.hf32TransMode = 0;
    td.hasBias = p.hasBias;
    td.hasScale = 0;
    td.dualOutput = 0;
    td.quantMode0 = 0; td.reluMode0 = 0; td.clipMode0 = 0;
    td.quantMode1 = 0; td.reluMode1 = 0; td.clipMode1 = 0;
    td.offsetx = 0; td.roundMode = 0;

    return td;
}

// ---- INT8 cases ----
//                               B  Cin Hin  Win Cout kh kw sH sW dH dW pT pB pL pR grp gDim nDim hoDim kL0 bias
static constexpr Conv2DParams kCaseParams[48] = {
    {1, 128,  88, 160, 128, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8,  64, 1},  // 0
    {1, 256,  44,  80, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1,  1,  4, 2,  64, 1},  // 1 (L1 OVERFLOW)
    {1, 256,  22,  40, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  8, 1,  32, 1},  // 2
    {1, 256,  22,  40, 512, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  4, 2,  64, 1},  // 3
    {1, 512,  22,  40, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  4, 2,  64, 1},  // 4
    {1, 256,  44,  80, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  2, 4, 128, 1},  // 5
    {4, 256,  32,  48, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1,  1,  2, 1,  64, 1},  // 6 (L1 OVERFLOW)
    {4, 256,  32,  48, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  1, 2, 128, 1},  // 7
    {4, 256,  16,  24, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  2, 1,  64, 1},  // 8
    {4, 512,  16,  24, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  2, 1,  64, 1},  // 9
    {1,  64,  40,  40,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8,  64, 1},  // 10 M-tail
    {1,  64,   3,1278,   2, 3, 3, 3, 5, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8, 576, 1},  // 11 N-tail
    {1,  64,  96,  80,  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 64, 2,  1, 4,  64, 1},  // 12 group conv (groups=64, groupDim=2)
    {1,  32,  96,  80,  16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  1,  1, 4,  32, 1},  // 13 kL0=32
    {1,  32,  96,  80,  64, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 2,  1,  1, 4,  64, 1},  // 14 group conv (groups=2)
    {1,  64,  48,  40,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  1,  1, 4,  64, 1},  // 15 group conv (groups=2)
    {1,  64,  48,  40, 128, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 2,  1,  1, 2,  64, 1},  // 16 group conv (groups=2)
    {1, 128,  24,  20, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  1,  1, 4,  64, 1},  // 17 group conv (groups=2)
    {1, 128,  24,  20, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 2,  2,  1, 1,  64, 1},  // 18 group conv (groups=2, groupDim=2, hoDim=1 修复M-tail)
    {1, 256,  12,  10, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  2,  1, 1,  64, 1},  // 19 group conv (groups=2, groupDim=2)
    {1,  64,  96,  80,  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 64, 2,  1, 4,  64, 1},  // 20 depthwise groups=64
    {1, 128,  48,  40, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 128,4,  1, 2,  64, 1},  // 21 depthwise groups=128
    {1, 256,  24,  20, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 256,8,  1, 1,  64, 1},  // 22 depthwise groups=256
    {1, 512,  12,  10, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 512,16, 1, 1,  64, 1},  // 23 depthwise groups=512
    {1,  96,  96, 150,  96, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 96, 3,  1, 8,  64, 0},  // 24 depthwise groups=96 nobias
    {1,  96,  96, 150,  96, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 96, 3,  1, 8,  64, 1},  // 25 depthwise groups=96
    {1, 192,  48,  75, 192, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 192,6,  1, 4,  64, 0},  // 26 depthwise groups=192 nobias
    {1, 192,  48,  75, 192, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 192,6,  1, 4,  64, 1},  // 27 depthwise groups=192
    {1, 384,  24,  38, 384, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 384,12, 1, 1,  64, 0},  // 28 depthwise groups=384 nobias
    {1, 384,  24,  38, 384, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 384,12, 1, 1,  64, 1},  // 29 depthwise groups=384
    {1, 768,  12,  19, 768, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 768,24, 1, 1,  64, 0},  // 30 depthwise groups=768 nobias
    {1, 768,  12,  19, 768, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 768,24, 1, 1,  64, 1},  // 31 depthwise groups=768
    {1, 288,  44,  80, 288, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 18, 3,  1, 4,  64, 1},  // 32 depthwise groups=18
    {1, 672,  22,  40, 672, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 42, 6,  1, 2,  64, 1},  // 33 depthwise groups=42
    {1,  32, 192, 300,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 8,  32, 0},  // 34 K0 test
    {1, 512,   8,  12, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  2,  2, 1,  64, 1},  // 35 nDim=2 split cout
    {1,  32, 192, 300,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 8,  32, 0},  // 36 1×1 nobias H300
    {1,  32, 192, 160,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 8,  32, 1},  // 37 3×3 conv H160
    {1,  32, 192, 160,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 8,  32, 0},  // 38 1×1 nobias H160
    {1,  32, 192, 300,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 8,  32, 1},  // 39 3×3 conv H300
    {1,  32,  32,  32,  24, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 1,  32, 1},  // 40 1×1 cout=24
    {1,  32,  32,  32,  56, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1, 1,  1, 1,  32, 1},  // 41 1×1 cout=56 stride=2
    {1, 288,  44,  80, 288, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 18, 2,  1, 4,  64, 1},  // 42 group groups=18 cinPerGroup=16 (fullload, blockDim=8)
    {1, 672,  22,  40, 672, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 42, 7,  1, 1,  64, 1},  // 43 group groups=42 cinPerGroup=16 (fullload, blockDim=7)
    {1, 288,  44,  80, 288, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 18, 1,  1, 1,  64, 1},  // 44 groupOpt groups=18 gDim=1 (single-core opt-group iteration)
    {1, 672,  22,  40, 672, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 42, 1,  1, 1,  64, 1},  // 45 groupOpt groups=42 gDim=1 (single-core opt-group iteration)
    {1, 288,  44,  80, 288, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 18, 3,  1, 1,  64, 1},  // 46 groupOpt groups=18 gDim=3 (multi-core opt-group)
    {1, 672,  22,  40, 672, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 42, 7,  1, 1,  64, 1},  // 47 groupOpt groups=42 gDim=7 (multi-core opt-group)
};

static constexpr Conv2DOpsTiling kTilings[48] = {
    MakeConstexprOpsTiling(kCaseParams[0]),
    MakeConstexprOpsTiling(kCaseParams[1]),
    MakeConstexprOpsTiling(kCaseParams[2]),
    MakeConstexprOpsTiling(kCaseParams[3]),
    MakeConstexprOpsTiling(kCaseParams[4]),
    MakeConstexprOpsTiling(kCaseParams[5]),
    MakeConstexprOpsTiling(kCaseParams[6]),
    MakeConstexprOpsTiling(kCaseParams[7]),
    MakeConstexprOpsTiling(kCaseParams[8]),
    MakeConstexprOpsTiling(kCaseParams[9]),
    MakeConstexprOpsTiling(kCaseParams[10]),
    MakeConstexprOpsTiling(kCaseParams[11]),
    MakeConstexprOpsTiling(kCaseParams[12]),
    MakeConstexprOpsTiling(kCaseParams[13]),
    MakeConstexprOpsTiling(kCaseParams[14]),
    MakeConstexprOpsTiling(kCaseParams[15]),
    MakeConstexprOpsTiling(kCaseParams[16]),
    MakeConstexprOpsTiling(kCaseParams[17]),
    MakeConstexprOpsTiling(kCaseParams[18]),
    MakeConstexprOpsTiling(kCaseParams[19]),
    MakeConstexprOpsTiling(kCaseParams[20]),
    MakeConstexprOpsTiling(kCaseParams[21]),
    MakeConstexprOpsTiling(kCaseParams[22]),
    MakeConstexprOpsTiling(kCaseParams[23]),
    MakeConstexprOpsTiling(kCaseParams[24]),
    MakeConstexprOpsTiling(kCaseParams[25]),
    MakeConstexprOpsTiling(kCaseParams[26]),
    MakeConstexprOpsTiling(kCaseParams[27]),
    MakeConstexprOpsTiling(kCaseParams[28]),
    MakeConstexprOpsTiling(kCaseParams[29]),
    MakeConstexprOpsTiling(kCaseParams[30]),
    MakeConstexprOpsTiling(kCaseParams[31]),
    MakeConstexprOpsTiling(kCaseParams[32]),
    MakeConstexprOpsTiling(kCaseParams[33]),
    MakeConstexprOpsTiling(kCaseParams[34]),
    MakeConstexprOpsTiling(kCaseParams[35]),
    MakeConstexprOpsTiling(kCaseParams[36]),
    MakeConstexprOpsTiling(kCaseParams[37]),
    MakeConstexprOpsTiling(kCaseParams[38]),
    MakeConstexprOpsTiling(kCaseParams[39]),
    MakeConstexprOpsTiling(kCaseParams[40]),
    MakeConstexprOpsTiling(kCaseParams[41]),
    MakeConstexprOpsTiling(kCaseParams[42]),
    MakeConstexprOpsTiling(kCaseParams[43]),
    MakeConstexprOpsTiling(kCaseParams[44]),
    MakeConstexprOpsTiling(kCaseParams[45]),
    MakeConstexprOpsTiling(kCaseParams[46]),
    MakeConstexprOpsTiling(kCaseParams[47]),
};

static constexpr uint32_t kNumCases = 48;

// ---- FP16 cases (fullload fits 512KB L1; hoL0 auto-computed for Fixpipe limit) ----
//                                  B  Cin Hin  Win Cout kh kw sH sW dH dW pT pB pL pR grp gDim nDim hoDim kL0 bias
static constexpr Conv2DParams kCaseParamsFp16[39] = {
    {1, 128,  44,  80, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8,  64, 1},  // 0  M-tiling test
    {1, 128,  48,  40,  64, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8,  64, 1},  // 1
    {1, 128,  88, 160, 128, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8,  64, 1},  // 2
    {1, 256,  22,  40, 512, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  4, 2,  64, 1},  // 3
    {1, 256,  44,  80, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  2, 4, 128, 1},  // 4
    {4, 256,  32,  48, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  1, 2, 128, 1},  // 5
    // Group conv FP16 (cases 6-24, mapping to INT8 cases 13-31)
    {1,  32,  96,  80,  16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  2,  1, 2,  32, 1},  // 6  FP16 group (INT8 13, gDim=2 fix)
    {1,  32,  96,  80,  64, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 2,  1,  1, 4,  64, 1},  // 7  FP16 group (INT8 14)
    {1,  64,  48,  40,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  1,  1, 4,  32, 1},  // 8  FP16 group (INT8 15, mirror INT8 kL0=32)
    {1,  64,  48,  40, 128, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 2,  1,  1, 2,  64, 1},  // 9  FP16 group (INT8 16)
    {1, 128,  24,  20, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  1,  1, 4,  64, 1},  // 10 FP16 group (INT8 17)
    {1, 128,  24,  20, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 2,  2,  1, 1,  64, 1},  // 11 FP16 group (INT8 18)
    {1, 256,  12,  10, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  2,  1, 1,  64, 1},  // 12 FP16 group (INT8 19)
    {1,  64,  96,  80,  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 64, 2,  1, 4,  64, 1},  // 13 FP16 depthwise (INT8 20)
    {1, 128,  48,  40, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 128,4,  1, 2,  64, 1},  // 14 FP16 depthwise (INT8 21)
    {1, 256,  24,  20, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 256,8,  1, 1,  64, 1},  // 15 FP16 depthwise (INT8 22)
    {1, 512,  12,  10, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 512,16, 1, 1,  64, 1},  // 16 FP16 depthwise (INT8 23)
    {1,  96,  96, 150,  96, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 96, 3,  1, 8,  64, 0},  // 17 FP16 depthwise nobias (INT8 24)
    {1,  96,  96, 150,  96, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 96, 3,  1, 8,  64, 1},  // 18 FP16 depthwise (INT8 25)
    {1, 192,  48,  75, 192, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 192,6,  1, 4,  64, 0},  // 19 FP16 depthwise nobias (INT8 26)
    {1, 192,  48,  75, 192, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 192,6,  1, 4,  64, 1},  // 20 FP16 depthwise (INT8 27)
    {1, 384,  24,  38, 384, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 384,12, 1, 1,  64, 0},  // 21 FP16 depthwise nobias (INT8 28)
    {1, 384,  24,  38, 384, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 384,12, 1, 1,  64, 1},  // 22 FP16 depthwise (INT8 29)
    {1, 768,  12,  19, 768, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 768,24, 1, 1,  64, 0},  // 23 FP16 depthwise nobias (INT8 30)
    {1, 768,  12,  19, 768, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 768,24, 1, 1,  64, 1},  // 24 FP16 depthwise (INT8 31)
    {1, 512,   8,  12, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  2,  4, 1,  16, 1},  // 25 FP16 group conv
    {1,   8, 192, 300,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 8,  16, 0},  // 26 FP16 1×1 nobias
    {1,   8, 192, 160,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 8,  16, 1},  // 27 FP16 3×3 conv
    {1,   8, 192, 160,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 8,  16, 0},  // 28 FP16 1×1 nobias
    {1,   8, 192, 300,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 8,  16, 1},  // 29 FP16 3×3 conv
    {1,  24,  32,  32,  24, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 1,  16, 1},  // 30 FP16 1×1 conv
    {1,  24,  32,  32,  56, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1, 1,  1, 1,  16, 1},  // 31 FP16 1×1 stride=2
    {1, 512,   8,  12, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2,  2,  4, 1,  16, 1},  // 32 FP16 group conv (spec #1)
    {1,   8, 192, 300,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 8,  16, 0},  // 33 FP16 1×1 nobias (spec #2)
    {1,   8, 192, 160,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 8,  16, 1},  // 34 FP16 3×3 conv (spec #3)
    {1,   8, 192, 160,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 8,  16, 0},  // 35 FP16 1×1 nobias (spec #4)
    {1,   8, 192, 300,  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 8,  16, 1},  // 36 FP16 3×3 conv (spec #5)
    {1,  24,  32,  32,  24, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,  1, 1,  16, 1},  // 37 FP16 1×1 conv (spec #6)
    {1,  24,  32,  32,  56, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1, 1,  1, 1,  16, 1},  // 38 FP16 1×1 stride=2 (spec #7)
};

static constexpr Conv2DOpsTiling kTilingsFp16[39] = {
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[0]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[1]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[2]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[3]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[4]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[5]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[6]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[7]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[8]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[9]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[10]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[11]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[12]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[13]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[14]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[15]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[16]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[17]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[18]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[19]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[20]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[21]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[22]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[23]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[24]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[25]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[26]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[27]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[28]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[29]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[30]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[31]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[32]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[33]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[34]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[35]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[36]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[37]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[38]),
};

static constexpr uint32_t kNumCasesFp16 = 39;

// ---- Flat ops-nn Conv2DTilingData arrays (for migration to ops-nn) ----

static constexpr Conv2DTilingData kFlatTilings[48] = {
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[0]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[1]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[2]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[3]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[4]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[5]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[6]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[7]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[8]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[9]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[10]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[11]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[12]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[13]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[14]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[15]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[16]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[17]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[18]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[19]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[20]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[21]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[22]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[23]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[24]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[25]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[26]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[27]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[28]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[29]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[30]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[31]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[32]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[33]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[34]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[35]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[36]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[37]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[38]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[39]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[40]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[41]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[42]),
    MakeConstexprFlatTiling<CUBE_K0_INT8>(kCaseParams[43]),
    MakeConstexprFlatTilingGroupOpt<CUBE_K0_INT8>(kCaseParams[44]),
    MakeConstexprFlatTilingGroupOpt<CUBE_K0_INT8>(kCaseParams[45]),
    MakeConstexprFlatTilingGroupOpt<CUBE_K0_INT8>(kCaseParams[46]),
    MakeConstexprFlatTilingGroupOpt<CUBE_K0_INT8>(kCaseParams[47]),
};

static constexpr Conv2DTilingData kFlatTilingsFp16[39] = {
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[0]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[1]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[2]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[3]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[4]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[5]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[6]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[7]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[8]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[9]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[10]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[11]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[12]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[13]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[14]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[15]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[16]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[17]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[18]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[19]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[20]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[21]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[22]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[23]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[24]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[25]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[26]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[27]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[28]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[29]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[30]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[31]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[32]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[33]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[34]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[35]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[36]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[37]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[38]),
};

#endif  // CONV2D_TILING_H
