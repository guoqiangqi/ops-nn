#ifndef CONV2D_TILING_H
#define CONV2D_TILING_H

#include "conv2d_ops_tiling.h"

static constexpr uint32_t CUBE_K0_FP16 = 16;
static constexpr uint32_t CUBE_K0_INT8 = 32;
static constexpr uint32_t CUBE_N0 = 16;
static constexpr uint32_t CUBE_M0 = 16;

constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
constexpr uint32_t AlignUp(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }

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
    uint32_t nDim;
    uint32_t hoDim;
    uint32_t kL0;
};

// 10 cases — matching smallcasedemo tiling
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

static constexpr uint32_t kNumCases = 10;

// Runtime tiling computation
void ComputeConv2DTiling(const Conv2DParams& p, Conv2DOpsTiling& ot);

#endif  // CONV2D_TILING_H
