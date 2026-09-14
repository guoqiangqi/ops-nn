/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#ifndef SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_TILINGDATA_H
#define SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_TILINGDATA_H

#include <cstdint>


struct SwigluGroupQuantGradWithDualAxisMxTilingData {
    uint32_t usedCoreNum;
    uint32_t totalRows;
    uint32_t keepRows;
    uint32_t dimN;
    uint32_t numGroups;
    uint32_t quantMode;
    uint32_t tileM;
    uint32_t tileN;
    uint32_t nTiles;
    uint32_t scale1PairStride;
    float alpha;
    float clampLimit;
    float bias;
};

#endif
