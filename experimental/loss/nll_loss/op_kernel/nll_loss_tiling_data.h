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
 * \file nll_loss_tiling_data.h
 * \brief tiling data struct shared by host tiling and device kernel
 */

#ifndef NLL_LOSS_TILING_DATA_H
#define NLL_LOSS_TILING_DATA_H

#include <cstdint>

struct NLLLossTilingData {
    // int64 field placed first to keep 8-byte alignment identical on host and device
    int64_t ignoreIndex;         // ignore_index attr; sample with target == ignoreIndex contributes 0
    uint32_t sampleNum;          // N: number of samples (rows)
    uint32_t classNum;           // C: number of classes (columns)
    uint32_t reduction;          // 0=none, 1=mean, 2=sum
    uint32_t isWeightPresent;    // 1 if weight tensor is present, else 0
    uint32_t coreNum;            // actual number of cores used
    uint32_t bigCoreSampleNum;   // samples handled by each big core
    uint32_t smallCoreSampleNum; // samples handled by each small core
    uint32_t bigCoreNum;         // number of big cores (first bigCoreNum cores get bigCoreSampleNum)
    uint32_t tileSampleNum;      // samples processed per tile inside a core
    uint32_t useVectorPath;      // 1 = vectorised batch-gather path; 0 = scalar-gather fallback (huge C)
};
#endif // NLL_LOSS_TILING_DATA_H
