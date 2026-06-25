// Tiling data structures aligned with ops-nn Conv2DTilingData layout.
// ConvRunInfo ⇔ Conv2DRunInfo, TConvApiTiling ⇔ TConv2DTiling.

#ifndef CONV2D_OPS_TILING_H
#define CONV2D_OPS_TILING_H

#include <cstdint>
#include "conv2d_tiling_data.h"

#pragma pack(1)

struct ConvRunInfo {
    uint64_t hin = 0;
    uint64_t win = 0;
    uint64_t hout = 0;
    uint64_t wout = 0;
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
    uint32_t strideH = 0;
    uint32_t strideW = 0;
    uint32_t dilationH = 0;
    uint32_t dilationW = 0;
    uint32_t padTop = 0;
    uint32_t padLeft = 0;
    uint32_t groups = 0;
    uint32_t enlarge = 0;
    uint32_t cinOpt = 0;
    uint32_t coutOpt = 0;
    uint32_t groupOpt = 0;
    uint8_t  hasBias = 0;
};

struct TConvApiTiling {
    uint64_t orgHi = 0;
    uint64_t orgWi = 0;
    uint64_t orgHo = 0;
    uint64_t orgWo = 0;
    uint64_t orgHixWi = 0;
    uint64_t singleCoreBatch = 0;
    uint64_t singleCoreHo = 0;
    uint64_t singleCoreWo = 0;
    uint64_t unionDataXt = 0;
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
    uint32_t innerBatch = 0;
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

struct Conv2DOpsTiling {
    TConvApiTiling apiTiling;
    ConvRunInfo    runInfo;
};

// Convert nested Conv2DOpsTiling to flat ops-nn Conv2DTilingData.
// Used as a bridge during migration; eventually the flat struct is
// generated directly by the tiling generator.
inline Conv2DTilingData OpsTilingToFlat(const Conv2DOpsTiling& ot)
{
    Conv2DTilingData td{};

    // --- runInfo -> flat (uint64_t) ---
    td.hin = ot.runInfo.hin;
    td.win = ot.runInfo.win;
    td.hout = ot.runInfo.hout;
    td.wout = ot.runInfo.wout;

    // --- runInfo -> flat (uint32_t) ---
    td.batch      = ot.runInfo.batch;
    td.cin        = ot.runInfo.cin;
    td.cout       = ot.runInfo.cout;
    td.kh         = ot.runInfo.kh;
    td.kw         = ot.runInfo.kw;
    td.batchDim   = ot.runInfo.batchDim;
    td.groupDim   = ot.runInfo.groupDim;
    td.nDim       = ot.runInfo.nDim;
    td.hoDim      = ot.runInfo.hoDim;
    td.woDim      = ot.runInfo.woDim;
    td.strideH    = ot.runInfo.strideH;
    td.strideW    = ot.runInfo.strideW;
    td.dilationH  = ot.runInfo.dilationH;
    td.dilationW  = ot.runInfo.dilationW;
    td.padTop     = ot.runInfo.padTop;
    td.padLeft    = ot.runInfo.padLeft;
    td.groups     = ot.runInfo.groups;
    td.enlarge    = ot.runInfo.enlarge;
    td.cinOpt     = ot.runInfo.cinOpt;
    td.coutOpt    = ot.runInfo.coutOpt;
    td.groupOpt   = ot.runInfo.groupOpt;
    td.hasBias    = ot.runInfo.hasBias;

    // --- apiTiling -> flat (uint64_t) ---
    td.orgHi           = ot.apiTiling.orgHi;
    td.orgWi           = ot.apiTiling.orgWi;
    td.orgHo           = ot.apiTiling.orgHo;
    td.orgWo           = ot.apiTiling.orgWo;
    td.orgHixWi        = ot.apiTiling.orgHixWi;
    td.singleCoreBatch = ot.apiTiling.singleCoreBatch;
    td.singleCoreHo    = ot.apiTiling.singleCoreHo;
    td.singleCoreWo    = ot.apiTiling.singleCoreWo;
    td.unionDataXt     = ot.apiTiling.unionDataXt;

    // --- apiTiling -> flat (uint32_t) ---
    td.orgCi                 = ot.apiTiling.orgCi;
    td.orgCo                 = ot.apiTiling.orgCo;
    td.singleCoreCi          = ot.apiTiling.singleCoreCi;
    td.singleCoreCo          = ot.apiTiling.singleCoreCo;
    td.hoL1                  = ot.apiTiling.hoL1;
    td.woL1                  = ot.apiTiling.woL1;
    td.kAL1                  = ot.apiTiling.kAL1;
    td.kBL1                  = ot.apiTiling.kBL1;
    td.khL1                  = ot.apiTiling.khL1;
    td.kwL1                  = ot.apiTiling.kwL1;
    td.nBL1                  = ot.apiTiling.nBL1;
    td.hoL0                  = ot.apiTiling.hoL0;
    td.woL0                  = ot.apiTiling.woL0;
    td.kL0                   = ot.apiTiling.kL0;
    td.nL0                   = ot.apiTiling.nL0;
    td.pBufferFlag           = ot.apiTiling.pBufferFlag;
    td.groups                = ot.apiTiling.groups;
    td.enlarge               = ot.apiTiling.enlarge;
    td.singleCoreGroups      = ot.apiTiling.singleCoreGroups;
    td.singleCoreGroupOpt    = ot.apiTiling.singleCoreGroupOpt;
    td.bUbNStep              = ot.apiTiling.bUbNStep;
    td.bUbKStep              = ot.apiTiling.bUbKStep;
    td.khUb                  = ot.apiTiling.khUb;
    td.kwUb                  = ot.apiTiling.kwUb;
    td.kernelHxkernelW       = ot.apiTiling.kernelHxkernelW;
    td.kernelHxkernelWxkernelD = ot.apiTiling.kernelHxkernelWxkernelD;
    td.aL1SpaceSize          = ot.apiTiling.aL1SpaceSize;
    td.multiNBL1             = ot.apiTiling.multiNBL1;
    td.cinAInCore            = ot.apiTiling.cinAInCore;
    td.cinATailInCore        = ot.apiTiling.cinATailInCore;
    td.cinBInCore            = ot.apiTiling.cinBInCore;
    td.cinBTailInCore        = ot.apiTiling.cinBTailInCore;
    td.mStep                 = ot.apiTiling.mStep;
    td.kStep                 = ot.apiTiling.kStep;
    td.nStep                 = ot.apiTiling.nStep;
    td.fmapKStride           = ot.apiTiling.fmapKStride;
    td.weightKStride         = ot.apiTiling.weightKStride;
    td.cinOffsetBlockInGM    = ot.apiTiling.cinOffsetBlockInGM;
    td.coutOffsetBlock       = ot.apiTiling.coutOffsetBlock;
    td.nL1DivBlockSize       = ot.apiTiling.nL1DivBlockSize;
    td.kernelH               = ot.apiTiling.kernelH;
    td.kernelW               = ot.apiTiling.kernelW;
    td.strideH               = ot.apiTiling.strideH;
    td.strideW               = ot.apiTiling.strideW;
    td.dilationH             = ot.apiTiling.dilationH;
    td.dilationW             = ot.apiTiling.dilationW;
    td.padTop                = ot.apiTiling.padTop;
    td.padBottom             = ot.apiTiling.padBottom;
    td.padLeft               = ot.apiTiling.padLeft;
    td.padRight              = ot.apiTiling.padRight;
    td.innerBatch            = ot.apiTiling.innerBatch;

    // --- apiTiling -> flat (uint8_t/int8_t) ---
    td.iterateMNOrder        = ot.apiTiling.iterateMNOrder;
    td.biasFullLoadFlag      = ot.apiTiling.biasFullLoadFlag;
    td.fixpParamsFullLoadFlag = ot.apiTiling.fixpParamsFullLoadFlag;
    td.hf32Enable            = ot.apiTiling.hf32Enable;
    td.hf32TransMode         = ot.apiTiling.hf32TransMode;
    td.hasBias               = ot.apiTiling.hasBias;
    td.hasScale              = ot.apiTiling.hasScale;
    td.dualOutput            = ot.apiTiling.dualOutput;
    td.quantMode0            = ot.apiTiling.quantMode0;
    td.reluMode0             = ot.apiTiling.reluMode0;
    td.clipMode0             = ot.apiTiling.clipMode0;
    td.quantMode1            = ot.apiTiling.quantMode1;
    td.reluMode1             = ot.apiTiling.reluMode1;
    td.clipMode1             = ot.apiTiling.clipMode1;
    td.offsetx               = ot.apiTiling.offsetx;
    td.roundMode             = ot.apiTiling.roundMode;

    return td;
}

#pragma pack()

#endif
