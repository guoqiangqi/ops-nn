/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_mat_mul_v3_tiling_arch30.h
 * \brief
 */
#ifndef __OP_HOST_BATCH_MAT_MUL_V3_TILING_ARCH30_H__
#define __OP_HOST_BATCH_MAT_MUL_V3_TILING_ARCH30_H__

#include "tiling_base/tiling_base.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/batch_mat_mul_v3_tiling_data.h"

namespace optiling {
namespace batch_mat_mul_v3 {

bool IsSocVersionArch30(gert::TilingContext* context);

class BatchMatmulV3TilingArch30 {
public:
    explicit BatchMatmulV3TilingArch30(gert::TilingContext* context) : context_(context){}
    ~BatchMatmulV3TilingArch30() = default;
    ge::graphStatus DoTiling();
    ge::graphStatus PostTiling();
    BatchMatmulTilingDataArch30 bmmTilingDataArch30_{};
    gert::TilingContext *context_ = nullptr;
    uint64_t tilingKey_{0};
};
}
}
#endif // __OP_HOST_BATCH_MAT_MUL_V3_TILING_ARCH30_H__
