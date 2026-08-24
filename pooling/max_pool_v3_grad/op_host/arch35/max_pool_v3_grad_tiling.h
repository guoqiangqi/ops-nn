/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_v3_grad_tiling.h
 * \brief NCHW SIMD tiling helper for max_pool_v3_grad operator
 */

#ifndef MAX_POOL_V3_GRAD_TILING_H_
#define MAX_POOL_V3_GRAD_TILING_H_

#include "../../op_kernel/arch35/max_pool_v3_grad_tiling_key.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_nchw_tiling_common.h"
#include "../../../pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_struct_common.h"
#include "../../../pool_grad_common/op_host/arch35/util.h"
#include "platform/platform_info.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"

namespace optiling {
using namespace MaxPoolGradWithArgmaxNHWCNameSpace;

constexpr int64_t V3_GRAD_KERNEL_OFFSET = 1;
constexpr int64_t V3_GRAD_KSIZE_THRESHOLD = 128;
constexpr int64_t V3_GRAD_DOUBLE = 2;
constexpr int64_t V3_GRAD_DOUBLE_BUFFER = 2;
constexpr int64_t V3_GRAD_FLOAT16_SIZE = 2;
constexpr int64_t V3_GRAD_FLOAT32_SIZE = 4;
constexpr int64_t V3_GRAD_INT32_SIZE = 4;
constexpr int64_t V3_GRAD_BIG_MERGE_BUF_ALIGN = 32;

// NCHW SIMD tiling helper: 复用 MaxPoolGradNCHWTilingCommon 的 DoBufferCalculate 逻辑
// 与 max_pool_grad/op_host/arch35/max_pool_grad_nchw_tiling.cpp 中的 MaxPoolGradNCHWTilingHelper 一致
class MaxPoolV3GradNCHWTilingHelper : public MaxPoolGradNCHWTilingCommon {
public:
    MaxPoolV3GradNCHWTilingHelper(MaxPoolGradWithArgmaxInputInfoCommon* input) : MaxPoolGradNCHWTilingCommon(input) {}

protected:
    void DoBufferCalculate() override;
};

} // namespace optiling
#endif // MAX_POOL_V3_GRAD_TILING_H_
