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
 * \file apply_came_part1_tiling.h
 * \brief
 */
#ifndef OPS_NN_OPTIM_APPLY_CAME_PART1_TILING_ARCH35_H_
#define OPS_NN_OPTIM_APPLY_CAME_PART1_TILING_ARCH35_H_

#include <cstdint>
#include <vector>
#include "register/op_impl_registry.h"

namespace optiling {

#include "optim/apply_came_part1/op_kernel/arch35/apply_came_part1_tiling_data.h"

struct ApplyCamePart1CompileInfo {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
};

ge::graphStatus TilingApplyCamePart1(gert::TilingContext* context);

} // namespace optiling
#endif // OPS_NN_OPTIM_APPLY_CAME_PART1_TILING_ARCH35_H_
