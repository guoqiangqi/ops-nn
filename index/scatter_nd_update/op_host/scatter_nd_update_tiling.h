/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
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
 * \file scatter_nd_update.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_SCATTER_ND_UPDATE_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_SCATTER_ND_UPDATE_H_
#include <cstdint>
#include <nlohmann/json.hpp>
#include <sstream>
#include <cctype>
#include "auto_tiling_rt2.h"
#include "runtime2_util.h"
#include "op_const.h"
#include "shape_utils.h"

namespace optiling {
struct ScatterNdUpdateCompileInfo {
  std::shared_ptr<AutoTilingCompileInfo> dsl_compile_info;
  int64_t block_size{1};
  int64_t core_num{1};
  int64_t ub_size{1};
  int64_t var_size{1};
  int64_t indices_size{1};
  int64_t support_hp{1};
  bool is_tik{false};
  bool is_950{false};
  bool is_910b{false};
};
}  // namespace optiling
#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_SCATTER_ND_UPDATE_H_
