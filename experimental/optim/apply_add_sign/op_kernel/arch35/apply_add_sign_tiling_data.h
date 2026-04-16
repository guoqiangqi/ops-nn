/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file apply_add_sign_tiling_data.h
 * \brief ApplyAddSign TilingData structure definition
 */

#ifndef _APPLY_ADD_SIGN_TILING_DATA_H_
#define _APPLY_ADD_SIGN_TILING_DATA_H_

struct ApplyAddSignTilingData {
    int64_t totalNum = 0;          // Total number of elements (flattened var/m/grad)
    int64_t blockFactor = 0;       // Number of elements each core processes
    int64_t ubFactor = 0;          // Number of elements per UB loop iteration
    uint32_t signTmpBufSize = 0;   // Size of tmpBuffer required by Sign API (bytes)
    float lrValue = 0.0f;          // Learning rate (stored as float)
    float signDecayValue = 0.0f;   // Sign decay rate
    float alphaValue = 0.0f;       // Base scaling factor
    float betaValue = 0.0f;        // Exponential decay rate
};

#endif // _APPLY_ADD_SIGN_TILING_DATA_H_
