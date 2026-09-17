/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#ifndef SWIGLU_BACKWARD_GROUP_QUANT_WITH_DUAL_AXIS_TILINGDATA_H
#define SWIGLU_BACKWARD_GROUP_QUANT_WITH_DUAL_AXIS_TILINGDATA_H
#include <cstdint>

struct SwigluGroupQuantBackwardMxTilingData {
    uint32_t usedCoreNum;
    uint32_t totalRows;
    uint32_t dimBatch;
    uint32_t dimM;
    uint32_t dimN;
    uint32_t numGroups;
    uint32_t quantMode;
    uint32_t tileM;
    uint32_t tileN;
    uint32_t nTiles;
    uint32_t scale1PairStride;
    uint32_t gradWeightTileH;
    uint32_t gradWeightTileTokens;
    float alpha;
    float clampLimit;
    float bias;
};
#endif
