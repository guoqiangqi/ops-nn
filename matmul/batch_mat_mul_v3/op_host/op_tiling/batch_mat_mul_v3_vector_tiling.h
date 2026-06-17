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
 * \file batch_mat_mul_v3_vector_tiling.h
 * \brief
 */
#ifndef BATCH_MAT_MUL_V3_VECTOR_TILING_H
#define BATCH_MAT_MUL_V3_VECTOR_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
namespace batch_mat_mul_v3 {

// Vector计算模式的tiling数据结构
begin_tiling_data_def(BatchMatmulV3VectorTilingData)
    tiling_data_field_def(uint64_t, coreUsed);
    tiling_data_field_def(uint64_t, coreData);
    tiling_data_field_def(uint64_t, copyLoop);
    tiling_data_field_def(uint64_t, copyTail);
    tiling_data_field_def(uint64_t, lastCopyLoop);
    tiling_data_field_def(uint64_t, lastCopyTail);
    tiling_data_field_def(uint64_t, availableUbSize);
    tiling_data_field_def(uint64_t, totalResult);
    tiling_data_field_def(uint64_t, ptsTotal);
    tiling_data_field_def(uint64_t, dimSizeSecondLast);
    tiling_data_field_def(uint64_t, dimSizeLast);
end_tiling_data_def;

} // namespace batch_mat_mul_v3
} // namespace optiling

#endif // BATCH_MAT_MUL_V3_VECTOR_TILING_H