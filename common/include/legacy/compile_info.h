/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2025. All rights reserved.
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
 * \file compile_info.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_COMPILE_INFO_H_
#define OPS_BUILT_IN_OP_TILING_COMPILE_INFO_H_

#include <map>
#include <nlohmann/json.hpp>
#include <vector>
#include <tiling/platform/platform_ascendc.h>

#include "log/log.h"

#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
constexpr uint64_t kInvalidTilingId = std::numeric_limits<uint64_t>::max();
enum CubeTilingType {
  CUBE_DYNAMIC_SHAPE_TILING,
  CUBE_DEFAULT_TILING,
  CUBE_BINARY_TILING,
};

class CubeCompileInfo {
 public:
  CubeCompileInfo() = default;
  virtual ~CubeCompileInfo() = default;

  bool AnalyzeCompileInfo(const char *op_name, const char *compile_info_str);
  bool CheckRangeSize(size_t shape_dim_num) const;
  static void GetChipFeature(fe::PlatFormInfos &platform_info, const string &lable, const string &platform_info_key,
                             const string &true_value, bool &value);
  static void GetLocalMemSize(fe::PlatFormInfos &platform_info, const string &lable, const string &mem_type,
                              uint64_t &size);
  static void GetAICoreIntrinsicDtype(fe::PlatFormInfos &platform_info, const string &intrinsic_name, bool &value);
  void ParseRuntimePlatformInfo(const char *op_name, fe::PlatFormInfos &platform_info);
  uint64_t CheckTilingInRepo(const char *op_name, const int64_t *shape, size_t dim_num, bool conv = false) const;
  uint64_t CheckTilingInCostModel(const char *op_name, const int64_t *shape, size_t dim_num) const;
  uint64_t CheckDefaultTiling(const char *op_name, const int64_t *shape, size_t dim_num) const;
  uint64_t CubeTilingBatch(const char *op_name, const int64_t *shape) const;

  virtual bool AnalyzeExtendInfo(const nlohmann::json &compile_info) = 0;
  bool AnalyzeCommonCompileInfo(const nlohmann::json &compile_info);

  bool correct_range_flag = false;
  CubeTilingType tiling_type = CUBE_DYNAMIC_SHAPE_TILING;
  uint64_t default_tiling_id = kInvalidTilingId;
  std::vector<int64_t> default_range;
  std::vector<std::vector<int64_t>> repo_seeds;
  std::vector<std::vector<int64_t>> repo_range;
  std::vector<std::vector<int64_t>> cost_range;
  std::vector<std::vector<int64_t>> batch_range;  // for dynamic batch
  std::vector<uint64_t> repo_tiling_ids;
  std::vector<uint64_t> cost_tiling_ids;
  std::vector<uint64_t> batch_tiling_ids;  // for dynamic batch
  std::map<uint64_t, uint32_t> block_dim;
  std::string soc_version = "";
  platform_ascendc::SocVersion shortSocVersion;

  uint32_t core_num = 0;
  uint64_t ub_size = 0;
  uint64_t l1_size = 0;
  uint64_t l2_size = 0;
  uint64_t l0a_size = 0;
  uint64_t l0b_size = 0;
  uint64_t l0c_size = 0;
  uint64_t bt_size = 0;
  int32_t cube_freq = 0;
  bool load3d_constraints = true;
  bool intrinsic_data_move_l12ub = true;
  bool intrinsic_matmul_ub_to_ub = false;
  bool intrinsic_conv_ub_to_ub = false;
  bool intrinsic_data_move_l0c2ub = true;
  bool intrinsic_fix_pipe_l0c2out = false;
  bool intrinsic_fix_pipe_l0c2ub = false;
  bool intrinsic_data_move_out2l1_nd2nz = false;
  bool intrinsic_data_move_l12bt_bf16 = false;
};
}  // namespace optiling

#endif  // OPS_BUILT_IN_OP_TILING_COMPILE_INFO_H_