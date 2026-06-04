// Runtime tiling computation for Conv2D INT8 -> FP16.
#include "conv2d_tiling.h"
#include <cstring>

static uint32_t ConstMaxHoSpan(uint32_t m, uint32_t wout)
{
    if (m == 0) return 0;
    return CeilDiv(m + wout - 1, wout);
}

static uint32_t ConstInferHiL1(uint32_t hoL1, uint32_t orgHi, uint32_t kh,
                                uint32_t strideH, uint32_t dilationH)
{
    uint32_t dilatedKH = (kh - 1) * dilationH + 1;
    uint32_t hiL1 = (hoL1 - 1) * strideH + dilatedKH;
    return hiL1 < orgHi ? hiL1 : orgHi;
}

void ComputeConv2DTiling(const Conv2DParams& p, Conv2DOpsTiling& ot)
{
    std::memset(&ot, 0, sizeof(ot));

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
}
