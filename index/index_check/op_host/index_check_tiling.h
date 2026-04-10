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
 * \file index_check_tiling.h
 * \brief IndexCheck tiling data structure
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_V2_INDEX_CHECK_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_V2_INDEX_CHECK_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
constexpr int64_t MAX_DIM_NUM = 8;

BEGIN_TILING_DATA_DEF(IndexCheckTilingData)
TILING_DATA_FIELD_DEF(int64_t, total_elements);
TILING_DATA_FIELD_DEF(int64_t, core_num);
TILING_DATA_FIELD_DEF(int64_t, elements_per_core);
TILING_DATA_FIELD_DEF(int64_t, former_core_num);
TILING_DATA_FIELD_DEF(int64_t, input_dim_num);
TILING_DATA_FIELD_DEF(int64_t, tensors_num);
TILING_DATA_FIELD_DEF_ARR(int64_t, MAX_DIM_NUM, dim_bounds);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(IndexCheck, IndexCheckTilingData)

struct IndexCheckCompileInfo {
    int32_t core_num;
    uint64_t ub_size;
};

} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_V2_INDEX_CHECK_H
