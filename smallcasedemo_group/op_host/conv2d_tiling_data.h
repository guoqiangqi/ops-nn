// Flat tiling data structure aligned with ops-nn Conv2DTilingData.
// Used by the small kernel to access tiling parameters directly as
// tiling_->fieldName (same pattern as ops-nn conv2d_small_kernel.h).

#ifndef CONV2D_TILING_DATA_H
#define CONV2D_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct Conv2DTilingData {
    // --- uint64_t block (13 fields) ---
    uint64_t orgHi = 0;
    uint64_t orgWi = 0;
    uint64_t orgHo = 0;
    uint64_t orgWo = 0;
    uint64_t orgHixWi = 0;
    uint64_t singleCoreBatch = 0;
    uint64_t singleCoreHo = 0;
    uint64_t singleCoreWo = 0;
    uint64_t unionDataXt = 0;
    uint64_t hin = 0;
    uint64_t win = 0;
    uint64_t hout = 0;
    uint64_t wout = 0;

    // --- uint32_t block (64 fields) ---
    uint32_t orgCi = 0;
    uint32_t orgCo = 0;
    uint32_t singleCoreCi = 0;
    uint32_t singleCoreCo = 0;
    uint32_t hoL1 = 0;
    uint32_t woL1 = 0;
    uint32_t kAL1 = 0;
    uint32_t kBL1 = 0;
    uint32_t khL1 = 0;
    uint32_t kwL1 = 0;
    uint32_t nBL1 = 0;
    uint32_t hoL0 = 0;
    uint32_t woL0 = 0;
    uint32_t kL0 = 0;
    uint32_t nL0 = 0;
    uint32_t pBufferFlag = 0;
    uint32_t groups = 0;
    uint32_t enlarge = 0;
    uint32_t singleCoreGroups = 0;
    uint32_t singleCoreGroupOpt = 0;
    uint32_t bUbNStep = 0;
    uint32_t bUbKStep = 0;
    uint32_t khUb = 0;
    uint32_t kwUb = 0;
    uint32_t kernelHxkernelW = 0;
    uint32_t kernelHxkernelWxkernelD = 0;
    uint32_t aL1SpaceSize = 0;
    uint32_t multiNBL1 = 0;
    uint32_t cinAInCore = 0;
    uint32_t cinATailInCore = 0;
    uint32_t cinBInCore = 0;
    uint32_t cinBTailInCore = 0;
    uint32_t mStep = 0;
    uint32_t kStep = 0;
    uint32_t nStep = 0;
    uint32_t fmapKStride = 0;
    uint32_t weightKStride = 0;
    uint32_t cinOffsetBlockInGM = 0;
    uint32_t coutOffsetBlock = 0;
    uint32_t nL1DivBlockSize = 0;
    uint32_t kernelH = 0;
    uint32_t kernelW = 0;
    uint32_t strideH = 0;
    uint32_t strideW = 0;
    uint32_t dilationH = 0;
    uint32_t dilationW = 0;
    uint32_t padTop = 0;
    uint32_t padBottom = 0;
    uint32_t padLeft = 0;
    uint32_t padRight = 0;
    uint32_t innerBatch = 1;
    uint32_t batch = 0;
    uint32_t cin = 0;
    uint32_t cout = 0;
    uint32_t kh = 0;
    uint32_t kw = 0;
    uint32_t batchDim = 0;
    uint32_t groupDim = 0;
    uint32_t nDim = 0;
    uint32_t hoDim = 0;
    uint32_t woDim = 0;
    uint32_t cinOpt = 0;
    uint32_t coutOpt = 0;
    uint32_t groupOpt = 0;

    // --- uint8_t / int8_t block (16 fields) ---
    uint8_t  iterateMNOrder = 0;
    uint8_t  biasFullLoadFlag = 0;
    uint8_t  fixpParamsFullLoadFlag = 0;
    uint8_t  hf32Enable = 0;
    uint8_t  hf32TransMode = 0;
    uint8_t  hasBias = 0;
    uint8_t  hasScale = 0;
    uint8_t  dualOutput = 0;
    uint8_t  quantMode0 = 0;
    uint8_t  reluMode0 = 0;
    uint8_t  clipMode0 = 0;
    uint8_t  quantMode1 = 0;
    uint8_t  reluMode1 = 0;
    uint8_t  clipMode1 = 0;
    int8_t   offsetx = 0;
    int8_t   roundMode = 0;
};
#pragma pack()

#endif  // CONV2D_TILING_DATA_H
