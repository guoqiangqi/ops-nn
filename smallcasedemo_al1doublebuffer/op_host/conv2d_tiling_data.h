#ifndef CONV2D_TILING_DATA_H
#define CONV2D_TILING_DATA_H

#include <cstdint>

struct Conv2DTilingData {
    // --- Spatial dims ---
    uint64_t hin;
    uint64_t win;
    uint64_t hout;
    uint64_t wout;

    // --- Conv params ---
    uint32_t batch;
    uint32_t cin;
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

    // --- Multi-core grid (M-mode split) ---
    uint32_t usedCoreNum;
    uint32_t batchDim;
    uint32_t hoDim;

    // --- Per-core M allocation ---
    uint32_t singleCoreM;

    // --- L1 tiling ---
    uint32_t mAL1;
    uint32_t hoL1;
    uint32_t kBL1;
    uint32_t nBL1;
    uint32_t kL1;

    // --- L0 tiling ---
    uint32_t mL0;
    uint32_t kL0;
    uint32_t nL0;

    // --- Cube step params ---
    uint32_t mStep;
    uint32_t kStep;
    uint32_t nStep;

    // --- Derived ---
    uint32_t aL1SpaceSize;
    uint32_t cinAligned;
    uint32_t coutAligned;
    uint32_t kernelHxW;

    // --- Flags ---
    uint8_t hasBias;
    uint8_t reserved[3];
};

#endif  // CONV2D_TILING_DATA_H
