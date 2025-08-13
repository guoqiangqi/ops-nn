/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.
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
 * \file cache_tiling.h
 * \brief
 */

#ifndef OPS_BUILT_IN_OP_TILING_CACHE_TILING_H
#define OPS_BUILT_IN_OP_TILING_CACHE_TILING_H

#include <array>
#include "compile_info.h"

namespace optiling {
struct BatchmatmulCompileParas {
  bool binary_mode_flag = false;
  bool bias_flag = false;
  bool at_l1_flag = true;
  bool split_k_flag = false;
  bool pattern_flag = false;
  bool zero_flag = false;
  bool sparse_4to2_flag = false;
  bool binary_constant_flag = false;
  bool vector_pre_conv_mode = false;
  float fused_double_operand_num = 0;
  float aub_double_num = 0;
  float bub_double_num = 0;
  int64_t quant_scale = 0;
  int64_t eltwise_src = 0;
  int8_t enable_pad = 0;
  bool enable_nz_fusion = false;
  bool enable_rt_bank_cache = false;
};

struct BatchmatmulRunParas {
  bool nd_flag = false;
  bool use_pre_ub = false;
  bool trans_a_flag = false;
  bool trans_b_flag = false;
  bool format_a_nd = false;
  bool format_b_nd = false;
  bool format_out_nd = false;
  ge::Format format_a = ge::FORMAT_ND;
  ge::Format format_b = ge::FORMAT_ND;
  ge::Format format_out = ge::FORMAT_ND;
  bool reserved_bool = false;
  bool b_have_batch = false;  // dim num > 2
  bool is_batch_matmul_mode = false;  // dynamic_mode == "dynamic_mknb"
  bool is_batch_matmul_op = false;  // BatchMatMulV2 or BatchMatMul
  bool used_aligned_pattern = false;
  bool non_factor_k = false;
  bool non_factor_bmn = false;
  bool bias_flag = false;
  bool pattern_flag = false;
  bool do_not_multi_batch = false;
  bool performance_flag = false;
  bool unaligned_flag = false;
  bool zero_flag = false;
  bool is_compress_quant = false;
  bool is_bmm_fixp = false;
  bool enable_nz_fusion = false;
  bool weight_nz_flag = false;
  int8_t enable_pad = 0;
  int8_t hf32_flag = 1;
  int8_t pad_flag = 0;
  int8_t nz_fusion_flag = 0;
  int32_t dtype_a = 0;
  int32_t dtype_b = 0;
  int32_t dtype_out = 0;
  int32_t dtype_bias = 0;
  int64_t m_mapped = 1;
  int64_t k_mapped = 1;
  int64_t n_mapped = 1;
  int64_t batch_mapped = 1;
  int64_t m = 1;
  int64_t k = 1;
  int64_t n = 1;
  int64_t batch = 1;
  int64_t ori_shape_m = 1;
  int64_t ori_shape_k = 1;
  int64_t ori_shape_n = 1;
  int64_t m_pad = 0;
  int64_t k_pad = 0;
  int64_t n_pad = 0;
  int64_t nl0 = 1;
  int64_t kl0 = 1;
  int64_t dim0_a = 0;
  int64_t dim1_a = 0;
  int64_t dim2_a = 0;
  int64_t dim0_b = 0;
  int64_t dim1_b = 0;
  int64_t dim2_b = 0;
  int64_t batch_a1 = 1;
  int64_t batch_a2 = 1;
  int64_t batch_a3 = 1;
  int64_t batch_a4 = 1;
  int64_t batch_b1 = 1;
  int64_t batch_b2 = 1;
  int64_t batch_b3 = 1;
  int64_t batch_b4 = 1;
  int64_t batch_c1 = 1;
  int64_t batch_c2 = 1;
  int64_t batch_c3 = 1;
  int64_t batch_c4 = 1;
  int32_t offset_x = 0;
  int32_t index_size = 0;
  bool m_quant_check = false;
  bool n_quant_check = false;
  bool is_weight_quant_bmm = false;
  bool vector_pre_conv_mode = false;
  bool is_quant_batch_matmul_v3 = false;
  bool is_weight_quant_batch_matmul_v2 = false;
  bool is_pertoken = false;
  // 3 is perm_a dim
  std::array<size_t, 3> perm_a = {0, 0, 0};
  // 3 is perm_b dim
  std::array<size_t, 3> perm_b = {0, 0, 0};
  ge::DataType bias_dtype = ge::DT_FLOAT16;
};

struct BatchmatmulParas;
struct CoreStatus;
struct L0Status;
struct L1Status;
struct UbStatus;

class PlatformInfo {
 public:
  int64_t l1_size = (1024 * 1024);
  int64_t l2_size = (32 * 1024 * 1024);
  int64_t l0a_size = (64 * 1024);
  int64_t l0b_size = (64 * 1024);
  int64_t l0c_size = (256 * 1024);
  int64_t ub_size = (256 * 1024);
  int64_t bt_size = 1024;
  bool load3d_constraints = true;
  bool intrinsic_data_move_l12ub = true;
  bool intrinsic_data_move_l0c2ub = true;
  bool intrinsic_fix_pipe_l0c2out = false;
  bool intrinsic_fix_pipe_l0c2ub = false;
  bool intrinsic_data_move_out2l1_nd2nz = false;
  bool intrinsic_matmul_ub_to_ub = false;
  bool intrinsic_data_move_l12bt_bf16 = false;
  bool intrinsic_conv_ub_to_ub = false;
  int64_t cube_freq = 1000; // KHz
  std::string GetSocVersion();
  int64_t GetCoreNum() const;
  void SetCoreNum(uint32_t input_core_num);
  bool support_l0c2out() { return intrinsic_fix_pipe_l0c2out; }
  bool support_fix_pipe_l0c2ub() { return intrinsic_fix_pipe_l0c2ub; }
  bool support_l12bt_bf16() const { return intrinsic_data_move_l12bt_bf16; }
  static PlatformInfo &GetInstance() {
    static PlatformInfo instance;
    return instance;
  }

  void SetInstance(const CubeCompileInfo &compile_info);

 private:
  // disable new and destory outside
  PlatformInfo() = default;
  ~PlatformInfo() = default;
  // disable copy/move and operator '=' outside
  PlatformInfo(const PlatformInfo &) = delete;
  PlatformInfo(PlatformInfo &&) = delete;
  PlatformInfo &operator=(const PlatformInfo &) = delete;
  PlatformInfo &operator=(PlatformInfo &&) = delete;
  std::string ToString() const;

  int64_t core_num = 32L;
  std::string soc_version = "";
};

class Tiling {
public:
  uint64_t tiling_id;
  int64_t n_cub = 1;
  int64_t db_cub = 1;
  int64_t m_l0 = 1;
  int64_t k_l0 = 1;
  int64_t n_l0 = 1;
  int64_t batch_dim = 1;
  int64_t n_dim = 1;
  int64_t m_dim = 1;
  int64_t k_dim = 1;
  int64_t kal1_16 = 1;
  int64_t kbl1_16 = 1;
  int64_t kal1_factor = 1;
  int64_t kbl1_factor = 1;
  int64_t m_al1 = 1;
  int64_t n_bl1 = 1;
  int64_t db_al1 = 1;
  int64_t db_bl1 = 1;
  int64_t k_aub = 1;
  int64_t m_aub = 1;
  int64_t db_aub = 1;
  int64_t k_bub = 1;
  int64_t n_bub = 1;
  int64_t db_bub = 1;
  int64_t aub_dim = 1;
  int64_t bub_dim = 1;
  int64_t m1_aub = 1;
  int64_t n1_bub = 1;
  int64_t k1_aub = 1;
  int64_t k1_bub = 1;
  int64_t m_aub_dim = 1;
  int64_t n_bub_dim = 1;
  int64_t k_aub_dim = 1;
  int64_t k_bub_dim = 1;
  int64_t k_org_dim = 1;
  int64_t db_l0c = 1;
  int64_t batch_l0 = 1;
  int64_t batch_aub = 1;
  int64_t batch_bub = 1;
  int64_t batch_cub = 1;
  int32_t out_branch_flag = 1;
  int32_t bias_flag = 0;
  int32_t aub_multi_flag = 0;
  int32_t bub_multi_flag = 0;
  int64_t a_align_value = 1;
  int64_t b_align_value = 1;
  int64_t aub_align_bound = 0;
  int64_t bub_align_bound = 0;
  int64_t min_kl1_cmp_kl0 = 0;
  int32_t al1_attach_flag = 0;
  int32_t bl1_attach_flag = 0;
  int32_t abkl1_attach_flag = 0;
  int32_t l0c_multi_batch = 0;
  int64_t m_single_core = 1;
  int64_t n_single_core = 1;
  bool flag_cub_solving_bank_conflict = false;
  bool al1_full_load = false;
  bool bl1_full_load = false;
  int8_t hf32_flag = 1;
  int32_t zero_flag = 0;
  bool datatype_bf16 = false;
  uint64_t deq_scale_var = 0x3F800000;
  uint32_t l2_cache_flag = 0;
  Tiling() = default;
  void SetParams(const CoreStatus& coreStatus, const L0Status& l0Status, const L1Status& l1Status,
                 const UbStatus& ubStatus, const BatchmatmulParas& params);
  void AdjustInvalidTiling(const BatchmatmulRunParas &run_params);
  void SetWeightQuantBmmAttachFlag();
  void SetAttachFlag();
  void SetL2CacheFlag(BatchmatmulParas& params);
  void SetZeroFlagTiling(BatchmatmulParas& params);
  void GetTilingId(const BatchmatmulParas& params);
  bool GetReorderFlag(const BatchmatmulParas &params) const;
  ~Tiling() = default;
};

struct Ub2UbBatchmatmulCompileParas {
  int64_t block_m0 = 1;
  int64_t block_n0 = 16;
  int64_t block_a_k0 = 16;
  int64_t block_b_k0 = 16;
  bool is_batch_matmul = false;
  bool bm_fusion_flag = false;
  int64_t fifo_fusion_flag = 0;

  std::string pre_conv = "None";
  std::string pre_activation = "None";
  std::string post_anti_quant = "None";
  std::string post_eltwise = "None";
  std::string post_activation = "None";
  std::string post_quant = "None";
  std::string post_transform = "None";
};

bool GenTiling(const std::string &op_type, const BatchmatmulCompileParas &compile_params,
               BatchmatmulRunParas &run_params, Tiling &tiling, gert::TilingContext *context);
}; // namespace optiling

namespace gert {
enum DynamicMode {
  DYNAMIC_MKN,
  DYNAMIC_MKNB,
  WEIGHT_QUANT_BMM
};

class GemmCompileInfo : public optiling::CubeCompileInfo {
 public:
  GemmCompileInfo() = default;
  ~GemmCompileInfo() override = default;

  bool AnalyzeExtendInfo(const nlohmann::json &compile_info) override;

  bool trans_a = false;
  bool trans_b = false;
  bool repo_seed_flag = false;
  bool repo_costmodel_flag = false;
  uint32_t workspace_num = 0;
  uint32_t ub_size = 0;
  optiling::BatchmatmulCompileParas params;
  optiling::Ub2UbBatchmatmulCompileParas ub2ub_params;
  DynamicMode dynamic_mode = DYNAMIC_MKN;
};
}

#endif