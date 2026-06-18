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
 * \file fast_hadamard_dynamic_quant_tiling_data.h
 * \brief tiling data struct
*/
#ifndef FAST_HADAMARD_DYNAMIC_QUANT_TILING_DATA_H_
#define FAST_HADAMARD_DYNAMIC_QUANT_TILING_DATA_H_
struct FastHadamardDynamicQuantTilingData {
    uint32_t batch;            // number of rows = numel(x) / fullN
    uint32_t fullN;            // row width (last dim of x)
    uint32_t hadamardN;        // Hadamard transform length per block (power of two, divides fullN)
    uint32_t logHadamardN;     // log2(hadamardN)
    float invSqrtHadamardN;    // 1 / sqrt(hadamardN)
};
#endif
