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
    ot.runInfo.hasBias = 1;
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
    ot.apiTiling.kL0 = p.kL0; ot.apiTiling.nL0 = singleCoreCo;
    ot.apiTiling.kernelHxkernelW = kernelHxW;
    ot.apiTiling.aL1SpaceSize = hiAL1 * p.win * cinAligned;
    ot.apiTiling.cinAInCore = cinAligned;
    ot.apiTiling.cinATailInCore = cinAligned;
    ot.apiTiling.mStep = CeilDiv(singleCoreM, CUBE_M0);
    ot.apiTiling.kStep = CeilDiv(p.kL0, K0);
    ot.apiTiling.nStep = CeilDiv(singleCoreCo, CUBE_N0);
    ot.apiTiling.kernelH = p.kh; ot.apiTiling.kernelW = p.kw;
    ot.apiTiling.strideH = p.strideH; ot.apiTiling.strideW = p.strideW;
    ot.apiTiling.dilationH = p.dilationH; ot.apiTiling.dilationW = p.dilationW;
    ot.apiTiling.padTop = p.padTop; ot.apiTiling.padBottom = p.padBottom;
    ot.apiTiling.padLeft = p.padLeft; ot.apiTiling.padRight = p.padRight;
    ot.apiTiling.hasBias = 1;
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
    td.kL0 = p.kL0; td.nL0 = singleCoreCo;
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
    td.kStep = CeilDiv(p.kL0, K0);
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
    td.hasBias = 1;
    td.hasScale = 0;
    td.dualOutput = 0;
    td.quantMode0 = 0; td.reluMode0 = 0; td.clipMode0 = 0;
    td.quantMode1 = 0; td.reluMode1 = 0; td.clipMode1 = 0;
    td.offsetx = 0; td.roundMode = 0;

    return td;
}

// ---- INT8 cases ----
//                               B  Cin  Hin  Win Cout kh kw sH sW dH dW pT pB pL pR grp gDim nDim hoDim kL0
static constexpr Conv2DParams kCaseParams[13] = {
    {1, 128,  88, 160, 128, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8,  64},  // 0
    {1, 256,  44,  80, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1,  1,  4, 2,  64},  // 1 (L1 OVERFLOW)
    {1, 256,  22,  40, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  8, 1,  32},  // 2
    {1, 256,  22,  40, 512, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  4, 2,  64},  // 3
    {1, 512,  22,  40, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  4, 2,  64},  // 4
    {1, 256,  44,  80, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  2, 4, 128},  // 5
    {4, 256,  32,  48, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1,  1,  2, 1,  64},  // 6 (L1 OVERFLOW)
    {4, 256,  32,  48, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1,  1, 2, 128},  // 7
    {4, 256,  16,  24, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  2, 1,  64},  // 8
    {4, 512,  16,  24, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  2, 1,  64},  // 9
    {1,  64,  40,  40,  32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8,  64},  // 10 M-tail
    {1,  64,   3,1278,   2, 3, 3, 3, 5, 1, 1, 0, 0, 0, 0, 1,  1,  1, 8, 576},  // 11 N-tail
    {1,  64,  96,  80,  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 64, 2,  1, 4,  64},  // 12 group conv (groups=64, groupDim=2)
};

static constexpr Conv2DOpsTiling kTilings[13] = {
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
};

static constexpr uint32_t kNumCases = 13;

// ---- FP16 cases (fullload fits 512KB L1; hoL0 auto-computed for Fixpipe limit) ----
//                                  B  Cin Hin  Win Cout kh kw sH sW dH dW pT pB pL pR grp nDim hoDim kL0
static constexpr Conv2DParams kCaseParamsFp16[6] = {
    {1, 128,  44,  80, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1, 8,  64},  // 0  M-tiling test
    {1, 128,  48,  40,  64, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  1, 8,  64},  // 1
    {1, 128,  88, 160, 128, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1, 8,  64},  // 2
    {1, 256,  22,  40, 512, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  4, 2,  64},  // 3
    {1, 256,  44,  80, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  2, 4, 128},  // 4
    {4, 256,  32,  48, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1, 2, 128},  // 5
};

static constexpr Conv2DOpsTiling kTilingsFp16[6] = {
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[0]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[1]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[2]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[3]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[4]),
    MakeConstexprOpsTilingFp16(kCaseParamsFp16[5]),
};

static constexpr uint32_t kNumCasesFp16 = 6;

// ---- Flat ops-nn Conv2DTilingData arrays (for migration to ops-nn) ----

static constexpr Conv2DTilingData kFlatTilings[13] = {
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
};

static constexpr Conv2DTilingData kFlatTilingsFp16[6] = {
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[0]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[1]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[2]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[3]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[4]),
    MakeConstexprFlatTiling<CUBE_K0_FP16>(kCaseParamsFp16[5]),
};

#endif  // CONV2D_TILING_H
