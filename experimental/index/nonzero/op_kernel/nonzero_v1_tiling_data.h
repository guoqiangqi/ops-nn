/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file nonzero_v1_tiling_data.h
 * \brief Tiling data struct for NonZero operator
 */

#ifndef __NONZERO_V1_TILING_DATA_H__
#define __NONZERO_V1_TILING_DATA_H__

#include <cstdint>

struct NonzeroV1TilingData {
    int64_t totalRows;     // number of rows in 2D-flattened input
    int64_t cols;          // number of columns (product of dims beyond first)
    int64_t rowsPerCore;   // rows assigned per core
    int64_t tileRows;      // rows processed per tile (1 = no tiling)
    int64_t colsAlign;     // aligned columns for 32B alignment
    int64_t rowStride;     // logical stride(0) of input tensor
    int32_t dtypeFlag;     // 0=float32, 1=int32 (fp16/bf16 cast to fp32 on host)
};

#endif // __NONZERO_V1_TILING_DATA_H__
