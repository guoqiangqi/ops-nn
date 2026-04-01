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
 * \file rms_norm_dynamic_mx_quant_tiling_key.h
 * \brief RmsNormDynamicMxQuant tiling key class for host
 */

#ifndef __OP_HOST_RMS_NORM_DYNAMIC_MX_QUANT_TILING_KEY_H__
#define __OP_HOST_RMS_NORM_DYNAMIC_MX_QUANT_TILING_KEY_H__

#include <sstream>
#include "op_host/tiling_key.h"

namespace optiling {
namespace rms_norm_dynamic_mx_quant {

enum class ComputeMode : uint64_t
{
    FULL_LOAD = 0,
    RECOMPUTE = 1,
    REDUCE_EMPTY = 2,
};

enum class OptimizeMode : uint64_t
{
    NORMAL = 0,
    OPTIMIZE = 1,
};

class RmsNormDynamicMxQuantTilingKey {
public:
    RmsNormDynamicMxQuantTilingKey& SetComputeMode(ComputeMode mode)
    {
        computeMode_ = mode;
        return *this;
    }

    RmsNormDynamicMxQuantTilingKey& SetOptimizeMode(OptimizeMode mode)
    {
        optimizeMode_ = mode;
        return *this;
    }

    uint64_t GetTilingKey() const;

private:
    ComputeMode computeMode_ = ComputeMode::FULL_LOAD;
    OptimizeMode optimizeMode_ = OptimizeMode::NORMAL;
};

} // namespace rms_norm_dynamic_mx_quant
} // namespace optiling

#endif // __OP_HOST_RMS_NORM_DYNAMIC_MX_QUANT_TILING_KEY_H__