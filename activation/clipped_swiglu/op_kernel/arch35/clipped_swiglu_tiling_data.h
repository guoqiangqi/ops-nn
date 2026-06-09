/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file clipped_swiglu_tiling_data.h
 * \brief Kernel-side TilingData plain struct for ClippedSwiglu (arch35 / 910d)
 */

#ifndef _CLIPPED_SWIGLU_REGBASE_TILING_DATA_H_
#define _CLIPPED_SWIGLU_REGBASE_TILING_DATA_H_

struct ClippedSwigluTilingData {
    int64_t realCoreNum;
    int64_t dimBatchSize;
    int64_t dimH;
    int64_t groupNum;
    int64_t hUbFactor;
    int64_t bUbFactor;
    float gluAlpha;
    float gluLimit;
    float gluBias;
};

#endif
