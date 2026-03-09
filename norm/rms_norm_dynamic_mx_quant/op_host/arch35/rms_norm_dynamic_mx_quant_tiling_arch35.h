/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, either express or implied,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_dynamic_mx_quant_tiling_arch35.h
 * \brief RmsNormDynamicMxQuant tiling data structure
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_TILING_ARCH35_H
#define RMS_NORM_DYNAMIC_MX_QUANT_TILING_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(RmsNormDynamicMxQuantTilingData)
TILING_DATA_FIELD_DEF(int64_t, numM);
TILING_DATA_FIELD_DEF(int64_t, numN);
TILING_DATA_FIELD_DEF(int64_t, numBlocks)
TILING_DATA_FIELD_DEF(int64_t, blockDim)
TILING_DATA_FIELD_DEF(int64_t, mPerCore)
TILING_DATA_FIELD_DEF(int64_t, mLastCore)
TILING_DATA_FIELD_DEF(int64_t, ubFactor)
TILING_DATA_FIELD_DEF(int64_t, ubLoop)
TILING_DATA_FIELD_DEF(int64_t, ubFactorTail)
TILING_DATA_FIELD_DEF(float, epsilon)
TILING_DATA_FIELD_DEF(int32_t, dstType)
TILING_DATA_FIELD_DEF(int32_t, scaleAlg)
TILING_DATA_FIELD_DEF(int32_t, roundMode)
TILING_DATA_FIELD_DEF(int32_t, isOutputRstd)
TILING_DATA_FIELD_DEF(int32_t, isPad)
TILING_DATA_FIELD_DEF(int32_t, tilingKey)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant, RmsNormDynamicMxQuantTilingData)

struct RmsNormDynamicMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct RmsNormDynamicMxQuantTilingParam {
    int64_t numM{0};
    int64_t numN{0};
    int64_t numBlocks{0};
    int64_t blockDim{0};
    int64_t mPerCore{0};
    int64_t mLastCore{0};
    int64_t ubFactor{0};
    int64_t ubLoop{0};
    int64_t ubFactorTail{0};
    float epsilon{1e-6f};
    int32_t dstType{41};
    int32_t scaleAlg{0};
    int32_t roundMode{4};
    int32_t isOutputRstd{0};
    int32_t isPad{0};
    int32_t tilingKey{0};
    int64_t workspaceSize{0};
};

} // namespace optiling

#endif // RMS_NORM_DYNAMIC_MX_QUANT_TILING_ARCH35_H
