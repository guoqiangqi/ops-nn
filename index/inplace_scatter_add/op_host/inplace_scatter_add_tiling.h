/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file inplace_scatter_add_tiling.h
 * \brief
 */
#ifndef INPLACE_SCATTER_ADD_TILING_H
#define INPLACE_SCATTER_ADD_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(InplaceScatterAddTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, M);
  TILING_DATA_FIELD_DEF(uint32_t, N);
  TILING_DATA_FIELD_DEF(uint32_t, K);
  TILING_DATA_FIELD_DEF(uint32_t, NAligned);
  TILING_DATA_FIELD_DEF(uint32_t, frontCoreNum);
  TILING_DATA_FIELD_DEF(uint32_t, tailCoreNum);
  TILING_DATA_FIELD_DEF(uint32_t, frontCoreIndicesNum);
  TILING_DATA_FIELD_DEF(uint32_t, tailCoreIndicesNum);
  TILING_DATA_FIELD_DEF(uint32_t, ubSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(InplaceScatterAdd, InplaceScatterAddTilingData)

struct InplaceScatterAddCompileInfo {
  int32_t totalCoreNum = 0;
  uint64_t ubSizePlatForm = 0;
};
}
#endif