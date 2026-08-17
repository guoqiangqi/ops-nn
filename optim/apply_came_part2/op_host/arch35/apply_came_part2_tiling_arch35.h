/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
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
 * \file apply_came_part2_tiling.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_APPLY_CAME_PART2_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_APPLY_CAME_PART2_H_
#include <cstdint>
#include <vector>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "log/log.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(ApplyCamePart2TilingData)
  TILING_DATA_FIELD_DEF(int64_t, ubSize);
  TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);

  TILING_DATA_FIELD_DEF(int64_t, n);
  TILING_DATA_FIELD_DEF(int64_t, m);
  TILING_DATA_FIELD_DEF(int64_t, rNumPerCore);
  TILING_DATA_FIELD_DEF(int64_t, rNumOnTailCore);
  TILING_DATA_FIELD_DEF(int64_t, rCoreNumToUse);
  TILING_DATA_FIELD_DEF(int64_t, cNumPerCore);
  TILING_DATA_FIELD_DEF(int64_t, cNumOnTailCore);
  TILING_DATA_FIELD_DEF(int64_t, cCoreNumToUse);

  TILING_DATA_FIELD_DEF(int64_t, rRcNumPerCore);
  TILING_DATA_FIELD_DEF(int64_t, rRcCoreNumToUse);
  TILING_DATA_FIELD_DEF(int64_t, rRcNumOnTailCore);

  TILING_DATA_FIELD_DEF(int64_t, rLoopCount);
  TILING_DATA_FIELD_DEF(int64_t, rNumPerLoop);
  TILING_DATA_FIELD_DEF(int64_t, rNumTailLoop);
  TILING_DATA_FIELD_DEF(int64_t, rLoopCountTailCore);
  TILING_DATA_FIELD_DEF(int64_t, rNumTailLoopTailCore);

  TILING_DATA_FIELD_DEF(int64_t, cLoopCount);
  TILING_DATA_FIELD_DEF(int64_t, cNumPerLoop);
  TILING_DATA_FIELD_DEF(int64_t, cNumTailLoop);
  TILING_DATA_FIELD_DEF(int64_t, cLoopCountTailCore);
  TILING_DATA_FIELD_DEF(int64_t, cNumTailLoopTailCore);

  TILING_DATA_FIELD_DEF(int64_t, rRcLoopCount);
  TILING_DATA_FIELD_DEF(int64_t, rRcNumPerLoop);
  TILING_DATA_FIELD_DEF(int64_t, rRcNumTailLoop);
  TILING_DATA_FIELD_DEF(int64_t, rRcLoopCountTailCore);
  TILING_DATA_FIELD_DEF(int64_t, rRcNumTailLoopTailCore);

  TILING_DATA_FIELD_DEF(int64_t, cRcLoopCount);
  TILING_DATA_FIELD_DEF(int64_t, cRcNumPerLoop);
  TILING_DATA_FIELD_DEF(int64_t, cRcNumTailLoop);

  TILING_DATA_FIELD_DEF(int64_t, tilingKey)
  TILING_DATA_FIELD_DEF(int64_t, workspaceSize)

  TILING_DATA_FIELD_DEF_STRUCT(ConfusionTransposeTiling, rcPerLoopTransposeTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ApplyCamePart2, ApplyCamePart2TilingData)

struct ApplyCamePart2CompileInfo {
  int32_t totalCoreNum = 0;
  uint64_t ubSize = 0;
};

}  // namespace optiling
#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_APPLY_CAME_PART2_H_
