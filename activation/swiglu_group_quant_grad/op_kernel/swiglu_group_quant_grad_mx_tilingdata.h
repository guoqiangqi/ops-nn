/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#ifndef SWIGLU_GROUP_QUANT_GRAD_MX_TILINGDATA_H
#define SWIGLU_GROUP_QUANT_GRAD_MX_TILINGDATA_H

#include <cstdint>


struct SwigluGroupQuantGradMxTilingData {
    int64_t usedCoreNum;
    int64_t totalRows;
    int64_t keepRows;
    int64_t dimN;
    int64_t numGroups;
    int64_t quantMode;
    float alpha;
    float clampLimit;
    float bias;
};

#endif
