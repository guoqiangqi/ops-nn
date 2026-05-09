/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_OP_INDEX_PUT_WITH_SORT_V2_UTILS_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_OP_INDEX_PUT_WITH_SORT_V2_UTILS_H_
#include "esb_funcs.h"
#include <stdint.h>
#include "graph/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief C interface for IndexPutWithSortV2 operator
 * 
 * IR Definition (from ops-nn/index/index_put_with_sort_v2/op_host/index_put_with_sort_v2_def.cpp):
 *   Inputs:
 *     - self: REQUIRED
 *     - linear_index: REQUIRED, DT_INT64 or DT_INT32
 *     - pos_idx: REQUIRED, DT_INT32
 *     - values: REQUIRED
 *   Outputs:
 *     - self: REQUIRED
 *   Attributes:
 *     - indexed_sizes: REQUIRED, ListInt
 *     - accumulate: OPTIONAL, Bool, default false
 */
EsCTensorHolder *EsIndexPutWithSortV2(
    EsCTensorHolder *self,
    EsCTensorHolder *linear_index,
    EsCTensorHolder *pos_idx,
    EsCTensorHolder *values,
    const int64_t *indexed_sizes,
    int64_t indexed_sizes_num,
    bool accumulate);

EsCTensorHolder *EsLinearIndexV2(
    EsCTensorHolder **indices_list,
    int64_t indices_list_num,
    EsCTensorHolder *stride,
    EsCTensorHolder *value_size);

#ifdef __cplusplus
}
#endif
#endif