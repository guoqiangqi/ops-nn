/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file gather_elements_tiling.h
 * \brief
 */
#ifndef GATHER_ELEMENTS_V2_TILING_H
#define GATHER_ELEMENTS_V2_TILING_H
#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
struct GatherElementsCompileInfo {
  int32_t core_num;
  int32_t ub_size;
  uint64_t sysWorkspaceSize;
};

BEGIN_TILING_DATA_DEF(GatherElementsTilingData)
  TILING_DATA_FIELD_DEF(int64_t, tilingMode)
  // parameters of params
  TILING_DATA_FIELD_DEF(int64_t, axis)
  TILING_DATA_FIELD_DEF(int64_t, params_pre)
  TILING_DATA_FIELD_DEF(int64_t, params_axis)
  TILING_DATA_FIELD_DEF(int64_t, params_row)
  TILING_DATA_FIELD_DEF(int64_t, params_total)

  // parameters of indices
  TILING_DATA_FIELD_DEF(int64_t, need_core_num)
  TILING_DATA_FIELD_DEF(int64_t, indices_num)
  TILING_DATA_FIELD_DEF(int64_t, indices_axis)
  TILING_DATA_FIELD_DEF(int64_t, indices_num_each_core)
  TILING_DATA_FIELD_DEF(int64_t, indices_num_remaining)
  TILING_DATA_FIELD_DEF(int64_t, indices_loop_num)
  TILING_DATA_FIELD_DEF(int64_t, indices_row_num_once)
  TILING_DATA_FIELD_DEF(int64_t, indices_row_num_last)
  TILING_DATA_FIELD_DEF(int64_t, remaining_block_remain)
  TILING_DATA_FIELD_DEF(int64_t, remaining_block_num)

  // parameters of x slices and indices slices
  TILING_DATA_FIELD_DEF(int64_t, slice_thickness_once)
  TILING_DATA_FIELD_DEF(int64_t, slice_num)
  TILING_DATA_FIELD_DEF(int64_t, slice_thickness_last)

  // parameters of indices slices
  TILING_DATA_FIELD_DEF(int64_t, indices_slice_thickness_dim1)
  TILING_DATA_FIELD_DEF(int64_t, indices_slice_thickness_dim1_last)
  TILING_DATA_FIELD_DEF(int64_t, indices_slice_num_dim1)

  // shape of params
  TILING_DATA_FIELD_DEF(int64_t, params_shape_0)
  TILING_DATA_FIELD_DEF(int64_t, params_shape_1)
  TILING_DATA_FIELD_DEF(int64_t, params_shape_2)
  TILING_DATA_FIELD_DEF(int64_t, params_shape_3)
  TILING_DATA_FIELD_DEF(int64_t, params_shape_4)
  TILING_DATA_FIELD_DEF(int64_t, params_shape_5)
  TILING_DATA_FIELD_DEF(int64_t, params_shape_6)
  TILING_DATA_FIELD_DEF(int64_t, params_shape_7)

  // shape of indices
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_0)
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_1)
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_2)
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_3)
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_4)
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_5)
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_6)
  TILING_DATA_FIELD_DEF(int64_t, indices_shape_7)

  // binary
  TILING_DATA_FIELD_DEF(int64_t, dims)

  TILING_DATA_FIELD_DEF(int64_t, repeat_per_core)
  TILING_DATA_FIELD_DEF(int64_t, rounds)
  TILING_DATA_FIELD_DEF(int64_t, rounds_tail)

  TILING_DATA_FIELD_DEF(int64_t, dbFlag)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(GatherElements, GatherElementsTilingData)

// common information
struct CommonInformation{
  int64_t indices_pre;
  int64_t params_except_pre_size;
  int32_t params_block_num;
  int32_t indices_block_num;
  int32_t large_num_per_block;
  int32_t indices_block_num_large;
  int64_t params_total_ceil;
  int64_t params_total_ceil_size;
  int32_t params_dsize;
  int32_t indices_dsize;
  int64_t task_num;
};
}  // namespace optiling
#endif  // GATHER_ELEMENTS_V2_TILING_H
