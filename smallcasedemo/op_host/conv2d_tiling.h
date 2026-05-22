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
    // Extended: user-provided core split
    uint32_t nDim;
    uint32_t hoDim;
    uint32_t kL0;
};

constexpr Conv2DOpsTiling MakeConstexprOpsTiling(const Conv2DParams& p)
{
    Conv2DOpsTiling ot{};

    uint32_t hout = (p.hin + p.padTop + p.padBottom -
                     p.dilationH * (p.kh - 1) - 1) / p.strideH + 1;
    uint32_t wout = (p.win + p.padLeft + p.padRight -
                     p.dilationW * (p.kw - 1) - 1) / p.strideW + 1;
    uint32_t cinAligned  = AlignUp(p.cin, CUBE_K0_INT8);
    uint32_t coutAligned = AlignUp(p.cout, CUBE_N0);
    uint32_t totalM = hout * wout;
    uint32_t kernelHxW = p.kh * p.kw;
    uint32_t kTotal = cinAligned * kernelHxW;

    uint32_t batchDim = p.batch;
    uint32_t nDim = p.nDim;
    uint32_t hoDim = p.hoDim;
    uint32_t usedCores = batchDim * nDim * hoDim;

    uint32_t singleCoreCo = coutAligned / nDim;
    uint32_t singleCoreM = AlignUp(CeilDiv(totalM, hoDim), CUBE_M0);
    uint32_t maxM = AlignUp(totalM, CUBE_M0);
    if (singleCoreM > maxM) singleCoreM = maxM;

    uint32_t hoL1 = ConstMaxHoSpan(singleCoreM, wout);
    if (hoL1 == 0) hoL1 = 1;
    if (hoL1 > hout) hoL1 = hout;
    uint32_t hiAL1 = ConstInferHiL1(hoL1, p.hin, p.kh, p.strideH, p.dilationH);

    // runInfo
    ot.runInfo.hin = p.hin; ot.runInfo.win = p.win;
    ot.runInfo.hout = hout; ot.runInfo.wout = wout;
    ot.runInfo.batch = p.batch;
    ot.runInfo.cin = p.cin; ot.runInfo.cout = p.cout;
    ot.runInfo.kh = p.kh; ot.runInfo.kw = p.kw;
    ot.runInfo.batchDim = batchDim;
    ot.runInfo.nDim = nDim;
    ot.runInfo.hoDim = hoDim;
    ot.runInfo.strideH = p.strideH; ot.runInfo.strideW = p.strideW;
    ot.runInfo.dilationH = p.dilationH; ot.runInfo.dilationW = p.dilationW;
    ot.runInfo.padTop = p.padTop; ot.runInfo.padLeft = p.padLeft;
    ot.runInfo.hasBias = 1;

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
    ot.apiTiling.hoL0 = singleCoreM;
    ot.apiTiling.woL0 = wout;
    ot.apiTiling.kL0 = p.kL0; ot.apiTiling.nL0 = singleCoreCo;
    ot.apiTiling.kernelHxkernelW = kernelHxW;
    ot.apiTiling.aL1SpaceSize = hiAL1 * p.win * cinAligned;
    ot.apiTiling.cinAInCore = cinAligned;
    ot.apiTiling.cinATailInCore = cinAligned;
    ot.apiTiling.mStep = CeilDiv(singleCoreM, CUBE_M0);
    ot.apiTiling.kStep = CeilDiv(p.kL0, CUBE_K0_INT8);
    ot.apiTiling.nStep = CeilDiv(singleCoreCo, CUBE_N0);
    ot.apiTiling.kernelH = p.kh; ot.apiTiling.kernelW = p.kw;
    ot.apiTiling.strideH = p.strideH; ot.apiTiling.strideW = p.strideW;
    ot.apiTiling.dilationH = p.dilationH; ot.apiTiling.dilationW = p.dilationW;
    ot.apiTiling.padTop = p.padTop; ot.apiTiling.padBottom = p.padBottom;
    ot.apiTiling.padLeft = p.padLeft; ot.apiTiling.padRight = p.padRight;
    ot.apiTiling.hasBias = 1;
    ot.apiTiling.kL1 = kTotal;

    return ot;
}

// All 10 cases from tiling_report.md
//                               B  Cin Hin Win Cout kh kw sH sW dH dW pT pB pL pR grp nDim hoDim kL0
static constexpr Conv2DParams kCaseParams[10] = {
    {1, 128,  88, 160, 128, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1, 8,  64},
    {1, 256,  44,  80, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1,  4, 2,  64},
    {1, 256,  22,  40, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1,  8, 1,  32},
    {1, 256,  22,  40, 512, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  4, 2,  64},
    {1, 512,  22,  40, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  4, 2,  64},
    {1, 256,  44,  80, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  2, 4, 128},
    {4, 256,  32,  48, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1,  2, 1,  64},
    {4, 256,  32,  48, 256, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1,  1, 2, 128},
    {4, 256,  16,  24, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1,  2, 1,  64},
    {4, 512,  16,  24, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,  2, 1,  64},
};

static constexpr Conv2DOpsTiling kTilings[10] = {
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
};

static constexpr uint32_t kNumCases = 10;

#endif  // CONV2D_TILING_H
