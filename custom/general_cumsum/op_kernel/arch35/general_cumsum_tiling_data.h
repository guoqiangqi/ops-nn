/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file general_cumsum_tiling_data.h
 * \brief tiling data struct for general_cumsum
 */

#ifndef GENERAL_CUMSUM_TILING_DATA_H
#define GENERAL_CUMSUM_TILING_DATA_H

constexpr uint32_t MAX_NDIM = 8;

struct GeneralCumsumTilingData {
    int32_t needCoreNum;
    int64_t totalElements;
    int64_t perCoreScanLines;
    int64_t lastCoreScanLines;
    int32_t dim;
    int32_t ndim;
    int64_t scanDimSize;
    int64_t outerElements;
    int64_t scanStride;
    int64_t shape[MAX_NDIM];
    int64_t stride[MAX_NDIM];
    int32_t isInnermostDim;
};

#endif
