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
 * \file rms_norm_dynamic_mx_quant_struct.h
 * \brief TilingData structure for RmsNormDynamicMxQuant operator (arch35)
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_STRUCT_H
#define RMS_NORM_DYNAMIC_MX_QUANT_STRUCT_H

#include <cstdint>

namespace RmsNormDynamicMxQuantNs {

struct RmsNormDynamicMxQuantTilingData {
    uint64_t numM;
    uint64_t numN;
    uint64_t blockDim;
    uint64_t mPerCore;
    uint64_t mLastCore;
    float epsilon;
    uint32_t isOutputRstd;
    uint32_t dstType;
    uint32_t scaleAlg;
    uint64_t numBlocks;
    uint64_t ubFactor;
    uint64_t ubLoop;
    uint64_t ubFactorTail;
    uint32_t roundMode;
    uint32_t isPad;
    uint32_t tilingKey;
};

}  // namespace RmsNormDynamicMxQuantNs

#endif  // RMS_NORM_DYNAMIC_MX_QUANT_STRUCT_H
