/*
 * Copyright (c) 2025 联通（广东）产业互联网有限公司.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file adam_apply_one_with_decay_assign_tiling_data.h
 * \brief adam_apply_one_with_decay_assign_tiling_data
 */

#ifndef ADAM_APPLY_ONE_WITH_DECAY_ASSIGN_TILING_DATA_H
#define ADAM_APPLY_ONE_WITH_DECAY_ASSIGN_TILING_DATA_H

#include <stdint.h>
struct AdamApplyOneWithDecayAssignTilingData {
    int64_t smallCoreDataNum;
    int64_t bigCoreDataNum;
    int64_t finalBigTileNum;
    int64_t finalSmallTileNum;
    int64_t tileDataNum;
    int64_t smallTailDataNum;
    int64_t bigTailDataNum;
    int64_t tailBlockNum;
};

#endif // ADAM_APPLY_ONE_WITH_DECAY_ASSIGN_TILING_DATA_H
