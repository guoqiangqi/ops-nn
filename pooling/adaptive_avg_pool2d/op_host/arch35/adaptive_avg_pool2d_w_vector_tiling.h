/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool2d_w_vector_tiling.h
 * \brief Tiling for WVector template (vectorize along W, no transpose).
 *        Reuses CommonComputeInfo (no extra fields).
 */

#ifndef ADAPTIVE_AVG_POOL2D_W_VECTOR_TILING_H_
#define ADAPTIVE_AVG_POOL2D_W_VECTOR_TILING_H_

#include "adaptive_avg_pool2d_base_tiling.h"
#include "../../op_kernel/arch35/adaptive_avg_pool2d_struct.h"

namespace optiling {

DECLARE_SPLIT_TILING_CLASS(AdaptiveAvgPool2dWVectorTiling, CommonComputeInfo)

} // namespace optiling
#endif // ADAPTIVE_AVG_POOL2D_W_VECTOR_TILING_H_
