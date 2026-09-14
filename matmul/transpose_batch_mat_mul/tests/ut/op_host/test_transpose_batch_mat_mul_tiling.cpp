/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <iostream>
#include <nlohmann/json.hpp>
#include <vector>
#include <cstdlib>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "../../../../mat_mul_v3/op_host/op_tiling/matmul_v3_compile_info.h"
#include "../../../op_host/op_tiling/arch35/transpose_batch_mat_mul_tiling_advanced.h"
#include "../../../op_host/op_tiling/transpose_batch_mat_mul_einsum_tiling.h"
#include "../../../op_host/op_tiling/transpose_batch_mat_mul_base_tiling.h"
#include "../../../op_host/op_tiling/transpose_batch_mat_mul_simplifiedkey.h"

using namespace std;
using namespace ge;

// 前向声明 GetCloseKShiftFlag (定义于 einsum_tiling.cpp, 未在头文件导出),
// 用于直接测试 deterministic / env 分支 (lines 121-123, 126-127, 131-132)
// 注意: 该声明必须位于全局命名空间, 不能放在文件内的匿名命名空间中,
// 否则会生成 {anonymous}::optiling 遮蔽全局 optiling 导致编译错误。
namespace optiling {
namespace transpose_batch_mat_mul {
bool GetCloseKShiftFlag(const gert::TilingContext* context);
}
} // namespace optiling

namespace {

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    if (tiling_data == nullptr) {
        return "";
    }
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    return result;
}

struct TilingTestParam {
    string case_name;
    string op_type;
    string compile_info;

    // input
    ge::Format x1_format;
    ge::Format x1_ori_format;
    ge::Format x2_format;
    ge::Format x2_ori_format;
    ge::Format y_format;
    ge::Format y_ori_format;
    bool trans_a;
    bool trans_b;
    int32_t offset_x;
    bool enable_hf32;
    std::initializer_list<int64_t> x1_shape;
    std::initializer_list<int64_t> x2_shape;
    std::initializer_list<int64_t> y_shape;

    bool private_attr;
    int32_t input_size;
    int32_t hidden_size;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    string tiling_data;

    std::initializer_list<int64_t> perm_x1;
    std::initializer_list<int64_t> perm_x2;
    std::initializer_list<int64_t> perm_y;
    int32_t batch_split_factor = 1;

    ge::DataType input_dtype = DT_FLOAT16;
    ge::DataType y_dtype = DT_FLOAT16;
    std::initializer_list<int64_t> bias_shape;
    ge::Format bias_format;
    ge::Format bias_ori_format;
};

static string to_string(const std::stringstream& tiling_data)
{
    auto data = tiling_data.str();
    string result;
    int32_t tmp = 0;
    for (size_t i = 0; i < data.length(); i += sizeof(int32_t)) {
        memcpy(&tmp, data.c_str() + i, sizeof(tmp));
        result += std::to_string(tmp);
        result += " ";
    }

    return result;
}

class TransposeBatchMatMulTilingRuntime : public testing::TestWithParam<TilingTestParam> {
    virtual void SetUp() {}

protected:
    static void SetUpTestCase() { std::cout << "TransposeBatchMatMulTilingRuntime SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TransposeBatchMatMulTilingRuntime TearDown" << std::endl; }
};

TEST_P(TransposeBatchMatMulTilingRuntime, general_cases)
{
    TilingTestParam param = GetParam();
    gert::StorageShape x1_shape = {param.x1_shape, param.x1_shape};
    gert::StorageShape x2_shape = {param.x2_shape, param.x2_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();

    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(param.compile_info.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType(param.op_type.c_str())
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.perm_x1)},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.perm_x2)},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.perm_y)},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(param.enable_hf32)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(param.batch_split_factor)}})
                 .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                 .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                 .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    cout << "===== " << tiling_key << " === " << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, param.tiling_key);
    ASSERT_EQ(block_dim, param.block_dim);
    ASSERT_EQ(tiling_data_result, param.tiling_data);
}

static TilingTestParam ascend910B_cases_params[] = {
    {"TransposeBatchMatMul_basic_test01",
     "TransposeBatchMatMul",
     R"({"_pattern": "BatchMatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24},"corerect_range_flag":null,"dynamic_mode":"dynamic_mknb", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 24, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {2, 64, 128},
     {2, 128, 256},
     {2, 64, 256},
     false,
     0,
     0,
     24,
     0,
     "24 64 256 128 128 64 256 128 64 256 64 32 8 1 1 0 0 0 0 69632 16384 0 1 1 1 1 16 4 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 4 2 0 0 123 123 0 0 0 0 0 0 0 0 0 0 0 0 24 2 2 2 1 1 1 1 1 1 1 1 1 2 2 2 0 0 64 2 0 0 0 0 0 0 "
     "0 0 1 0 ",
     {0, 1, 2},
     {0, 1, 2},
     {0, 1, 2},
     1},
    {"TransposeBatchMatMul_basic_test02",
     "TransposeBatchMatMul",
     R"({"_pattern": "BatchMatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"enable_hf32":0},
       "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
       "block_dim":{"CORE_NUM":24},"corerect_range_flag":null,"dynamic_mode":"dynamic_mknb", "fused_double_operand_num": 0,
       "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 24, "socVersion": "Ascend910B" },
       "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {64, 2, 128},
     {2, 128, 256},
     {2, 64, 256},
     false,
     0,
     0,
     24,
     32,
     "24 64 256 128 128 64 256 128 64 256 64 32 8 1 1 0 0 0 0 69632 16384 0 1 1 1 1 16 4 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 4 2 0 0 213 123 0 0 0 0 0 0 0 0 0 0 0 0 24 2 2 2 1 1 1 1 1 1 1 1 1 2 2 2 0 0 64 2 0 0 0 0 0 0 "
     "0 0 1 0 ",
     {1, 0, 2},
     {0, 1, 2},
     {0, 1, 2},
     1},
    {"TransposeBatchMatMul_basic_test03",
     "TransposeBatchMatMul",
     R"({"_pattern": "BatchMatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"enable_hf32":0, "batch_split_factor":2},
       "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
       "block_dim":{"CORE_NUM":24},"corerect_range_flag":null,"dynamic_mode":"dynamic_mknb", "fused_double_operand_num": 0,
       "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 24, "socVersion": "Ascend910B" },
       "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {48, 128, 144},
     {128, 144, 512},
     {48, 128, 512},
     false,
     0,
     0,
     24,
     32,
     "24 48 512 144 144 48 512 144 48 512 32 80 8 1 1 0 0 0 0 104448 16384 0 1 1 1 1 40 4 0 0 2 2 1 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 0 1 1 3 2 0 0 213 123 1 0 0 0 0 0 0 0 16 144 0 0 24 128 128 128 1 1 1 1 1 1 1 1 1 128 128 128 0 0 "
     "48 128 0 0 0 0 0 0 0 0 1 0 ",
     {1, 0, 2},
     {0, 1, 2},
     {1, 0, 2},
     1},
    {"TransposeBatchMatMul_base_load_balance_01",
     "TransposeBatchMatMul",
     R"({"_pattern": "BatchMatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"enable_hf32":0, "batch_split_factor":2},
       "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
       "block_dim":{"CORE_NUM":24},"corerect_range_flag":null,"dynamic_mode":"dynamic_mknb", "fused_double_operand_num": 0,
       "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 24, "socVersion": "Ascend910B" },
       "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {1, 8, 4096},
     {8, 4096, 1024},
     {1, 8, 1024},
     false,
     0,
     0,
     24,
     32,
     "24 1 1024 4096 4096 1 384 4096 16 384 32 256 8 1 1 0 0 0 0 393216 16384 0 1 1 1 1 128 4 0 0 2 2 1 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 0 0 0 1 1 1 8 0 0 213 123 0 0 0 0 0 0 0 0 0 0 0 0 24 8 8 8 1 1 1 1 1 1 1 1 1 8 8 8 0 0 1 8 0 0 0 0 "
     "0 0 0 0 1 "
     "0 ",
     {1, 0, 2},
     {0, 1, 2},
     {1, 0, 2},
     1}};

static TilingTestParam ascend950_cases_params[] = {
    {"TransposeBatchMatMul_950_test_iterbatch_1",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 128, 512},
     {32, 32, 512},
     false,
     0,
     0,
     32,
     8193UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 69632 16384 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 1 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {1, 0, 2},
     {0, 1, 2},
     {1, 0, 2},
     1},
    {"TransposeBatchMatMul_950_test_iterbatch_2",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 512, 128},
     {32, 32, 512},
     false,
     0,
     0,
     32,
     8209UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 12288 2048 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 1 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {1, 0, 2},
     {0, 2, 1},
     {1, 0, 2},
     1},
    {"TransposeBatchMatMul_950_test_iterbatch_3",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 128, 512},
     {4, 32, 4096},
     false,
     0,
     0,
     32,
     8449UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 69632 16384 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 4 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {1, 0, 2},
     {0, 1, 2},
     {1, 0, 2},
     4},
    {"TransposeBatchMatMul_950_test_iterbatch_4",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 512, 128},
     {32, 32, 4096},
     false,
     0,
     0,
     32,
     8465UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 12288 2048 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 4 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {1, 0, 2},
     {0, 2, 1},
     {1, 0, 2},
     4},
    {"TransposeBatchMatMul_950_test_iterbatch_5",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 128, 512},
     {32, 32, 512},
     false,
     0,
     0,
     32,
     8192UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 69632 16384 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 1 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {0, 1, 2},
     {0, 1, 2},
     {1, 0, 2},
     1},
    {"TransposeBatchMatMul_950_test_iterbatch_6",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 512, 128},
     {32, 32, 512},
     false,
     0,
     0,
     32,
     8208UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 12288 2048 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 1 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {0, 1, 2},
     {0, 2, 1},
     {1, 0, 2},
     1},
    {"TransposeBatchMatMul_950_test_iterbatch_7",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 128, 512},
     {32, 32, 4096},
     false,
     0,
     0,
     32,
     8448UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 69632 16384 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 4 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {0, 1, 2},
     {0, 1, 2},
     {1, 0, 2},
     4},
    {"TransposeBatchMatMul_950_test_iterbatch_8",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 32, 128},
     {32, 512, 128},
     {32, 32, 4096},
     false,
     0,
     0,
     32,
     8464UL,
     "32 32 512 128 128 256 256 128 256 256 64 4 4 1 1 0 0 0 0 12288 2048 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 32 32 32 1 1 1 1 1 1 1 1 1 1 32 32 32 0 1 4 32 256 128 16843264 256 1 0 1 1 4 "
     "4 ",
     {0, 1, 2},
     {0, 2, 1},
     {1, 0, 2},
     4},
    {"TransposeBatchMatMul_950_base_load_balance_1",
     "TransposeBatchMatMul",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "enable_hf32":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {1, 4, 4096},
     {4, 4096, 1024},
     {1, 4, 1024},
     false,
     0,
     0,
     32,
     8193UL,
     "32 1 1024 4096 4096 16 128 4096 16 128 128 4 4 1 1 0 0 0 0 393216 16384 0 1 1 1 1 2 2 0 0 2 2 1 0 0 0 0 0 0 0 0 "
     "0 0 0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 4 0 4 4 4 1 1 1 1 1 1 1 1 1 1 4 4 4 0 1 1 16 128 256 16843264 16 1 0 1 1 4 4 ",
     {1, 0, 2},
     {0, 1, 2},
     {1, 0, 2},
     1}};

INSTANTIATE_TEST_CASE_P(TransposeBatchMatMul910B, TransposeBatchMatMulTilingRuntime,
                        testing::ValuesIn(ascend910B_cases_params));
INSTANTIATE_TEST_CASE_P(TransposeBatchMatMul950, TransposeBatchMatMulTilingRuntime,
                        testing::ValuesIn(ascend950_cases_params));

// ================== CheckScale unit tests ==================
// CheckScale is a protected method of TransposeBatchMatMulTiling, made accessible
// via the `protected public` macro in kernel_run_context_facker.h.
using optiling::transpose_batch_mat_mul_advanced::TransposeBatchMatMulTiling;

namespace {

// Build a TilingContext for TransposeBatchMatMul with given shapes, dtypes and batchSplitFactor.
// Returns the context via holder (holder must outlive the context).
struct CheckScaleContext {
    gert::KernelRunContextHolder holder;
    gert::TilingContext* ctx = nullptr;
    std::vector<gert::StorageShape> outShapes;
    optiling::MatmulV3CompileInfo compileInfo;
    std::unique_ptr<unsigned char[]> tilingData;
    std::unique_ptr<unsigned char[]> wsSize;
    fe::PlatFormInfos platformInfo;

    CheckScaleContext(const std::initializer_list<int64_t>& x1Shape, const std::initializer_list<int64_t>& x2Shape,
                      const std::initializer_list<int64_t>& yShape, ge::DataType dtype = DT_FLOAT16,
                      int64_t batchSplitFactor = 1)
        : tilingData(gert::TilingData::CreateCap(2048)), wsSize(gert::ContinuousVector::Create<size_t>(4096))
    {
        gert::StorageShape x1ShapeSs = {x1Shape, x1Shape};
        gert::StorageShape x2ShapeSs = {x2Shape, x2Shape};
        outShapes.emplace_back(yShape, yShape);
        std::vector<void*> outShapeRefs = {static_cast<void*>(&outShapes[0])};

        platformInfo.Init();

        holder = gert::TilingContextFaker()
                     .SetOpType("TransposeBatchMatMul")
                     .NodeIoNum(2, 1)
                     .IrInstanceNum({1, 1})
                     .InputShapes({&x1ShapeSs, &x2ShapeSs})
                     .OutputShapes(outShapeRefs)
                     .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                                 {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                                 {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                                 {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                 {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(batchSplitFactor)}})
                     .NodeInputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeInputTd(1, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeOutputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                     .TilingData(tilingData.get())
                     .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsSize.get()))
                     .Build();
        ctx = holder.GetContext<gert::TilingContext>();
    }
};

} // namespace

TEST(TransposeBatchMatMulCheckScaleTest, ScalePassFp16)
{
    CheckScaleContext c({2, 128, 256}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, 1);
    TransposeBatchMatMulTiling tiling(c.ctx);
    tiling.args_.opName = "TransposeBatchMatMul";
    // bPerm = [0,1,2], so b = bShape[0] = 2, n = bShape[2] = 256, b*n = 512
    gert::Shape scaleShape{512, 1};
    EXPECT_EQ(tiling.CheckScale(scaleShape), ge::GRAPH_SUCCESS);
}

TEST(TransposeBatchMatMulCheckScaleTest, ScaleBatchSplitFactorNotOne)
{
    CheckScaleContext c({2, 128, 256}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, 2);
    TransposeBatchMatMulTiling tiling(c.ctx);
    tiling.args_.opName = "TransposeBatchMatMul";
    gert::Shape scaleShape{512, 1};
    EXPECT_EQ(tiling.CheckScale(scaleShape), ge::GRAPH_FAILED);
}

TEST(TransposeBatchMatMulCheckScaleTest, ScaleShapeMismatch)
{
    CheckScaleContext c({2, 128, 256}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, 1);
    TransposeBatchMatMulTiling tiling(c.ctx);
    tiling.args_.opName = "TransposeBatchMatMul";
    // b*n = 512, but scale dim0 = 256 -> mismatch
    gert::Shape scaleShape{256, 1};
    EXPECT_EQ(tiling.CheckScale(scaleShape), ge::GRAPH_FAILED);
}

TEST(TransposeBatchMatMulCheckScaleTest, ScaleNonFp16)
{
    CheckScaleContext c({2, 128, 256}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT, 1);
    TransposeBatchMatMulTiling tiling(c.ctx);
    tiling.args_.opName = "TransposeBatchMatMul";
    gert::Shape scaleShape{512, 1};
    EXPECT_EQ(tiling.CheckScale(scaleShape), ge::GRAPH_FAILED);
}

// ================== EinsumTiling destructor test ==================
TEST(TransposeBatchMatMulEinsumTilingTest, Destructor)
{
    {
        auto* tiling = new optiling::transpose_batch_mat_mul::TransposeBatchMatMulEinsumTiling(nullptr);
        delete tiling;
    }
    {
        optiling::transpose_batch_mat_mul::TransposeBatchMatMulEinsumTiling tiling(nullptr);
    }
}

// ================== GenSimplifiedKey test ==================
TEST(TransposeBatchMatMulGenSimplifiedKeyTest, ContextNull)
{
    char key[128] = {0};
    auto ret = optiling::transpose_batch_matmul::GenSimplifiedKey(nullptr, key);
    EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

TEST(TransposeBatchMatMulGenSimplifiedKeyTest, KeyNull)
{
    auto tilingData = gert::TilingData::CreateCap(64);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    gert::StorageShape inputShape = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape outputShape = {{2, 64, 64}, {2, 64, 64}};
    gert::KernelRunContextHolder holder;
    optiling::MatmulV3CompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    holder = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&inputShape, &inputShape})
                 .OutputShapes({&outputShape})
                 .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compileInfo)
                 .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                 .TilingData(tilingData.get())
                 .Workspace(wsSize)
                 .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    auto ret = optiling::transpose_batch_matmul::GenSimplifiedKey(ctx, nullptr);
    EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

// ================== Advanced tiling failure path tests ==================

namespace {

// Build a TilingContext for advanced tiling tests with custom perm / dtype / optional inputs.
// Returns the context via holder (holder must outlive the context).
struct AdvancedContext {
    gert::KernelRunContextHolder holder;
    gert::TilingContext* ctx = nullptr;
    std::vector<gert::StorageShape> outShapes;
    optiling::MatmulV3CompileInfo compileInfo;
    std::unique_ptr<unsigned char[]> tilingData;
    std::unique_ptr<unsigned char[]> wsSize;
    fe::PlatFormInfos platformInfo;
    // Store optional shapes as members to ensure they outlive the faker build
    gert::StorageShape biasShape_ = {{0}, {0}};
    gert::StorageShape scaleSs_ = {{0}, {0}};

    AdvancedContext(const std::initializer_list<int64_t>& x1Shape, const std::initializer_list<int64_t>& x2Shape,
                    const std::initializer_list<int64_t>& yShape, ge::DataType dtype = DT_FLOAT16,
                    const std::initializer_list<int64_t>& perm_x1 = {1, 0, 2},
                    const std::initializer_list<int64_t>& perm_x2 = {0, 1, 2},
                    const std::initializer_list<int64_t>& perm_y = {1, 0, 2}, int64_t batchSplitFactor = 1,
                    bool hasBias = false, bool hasScale = false, const std::initializer_list<int64_t>& scaleShape = {0})
        : tilingData(gert::TilingData::CreateCap(2048)), wsSize(gert::ContinuousVector::Create<size_t>(4096))
    {
        gert::StorageShape x1ShapeSs = {x1Shape, x1Shape};
        gert::StorageShape x2ShapeSs = {x2Shape, x2Shape};
        outShapes.emplace_back(yShape, yShape);
        std::vector<void*> outShapeRefs = {static_cast<void*>(&outShapes[0])};

        platformInfo.Init();

        // Build input shapes: x1, x2, [bias], [scale]
        std::vector<gert::StorageShape*> inputShapes = {&x1ShapeSs, &x2ShapeSs};
        int inputCount = 2;
        if (hasBias) {
            biasShape_ = {{yShape}, {yShape}};
            inputShapes.push_back(&biasShape_);
            inputCount++;
        }
        if (hasScale) {
            scaleSs_ = {{scaleShape}, {scaleShape}};
            inputShapes.push_back(&scaleSs_);
            inputCount++;
        }
        std::vector<uint32_t> instanceNum(inputCount, 1);

        holder = gert::TilingContextFaker()
                     .SetOpType("TransposeBatchMatMul")
                     .NodeIoNum(inputCount, 1)
                     .IrInstanceNum(instanceNum)
                     .InputShapes(inputShapes)
                     .OutputShapes(outShapeRefs)
                     .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x1)},
                                 {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x2)},
                                 {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_y)},
                                 {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                 {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(batchSplitFactor)}})
                     .NodeInputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeInputTd(1, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeOutputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                     .TilingData(tilingData.get())
                     .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsSize.get()))
                     .Build();
        ctx = holder.GetContext<gert::TilingContext>();
    }
};

} // namespace

// 覆盖 advanced tiling 221,225: invalid permX1
TEST(TransposeBatchMatMulAdvancedTilingTest, InvalidPermX1)
{
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{0, 2, 1}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2});
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 231,235: invalid permX2
TEST(TransposeBatchMatMulAdvancedTilingTest, InvalidPermX2)
{
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{1, 0, 2}, /*perm_y=*/{1, 0, 2});
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 240,244: invalid permY
TEST(TransposeBatchMatMulAdvancedTilingTest, InvalidPermY)
{
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{0, 1, 2});
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 132,141: invalid dtype (not in supported list)
TEST(TransposeBatchMatMulAdvancedTilingTest, InvalidDtype)
{
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_INT32);
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 335,337: bias exists
TEST(TransposeBatchMatMulAdvancedTilingTest, BiasExists)
{
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                      /*batchSplitFactor=*/1, /*hasBias=*/true);
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 340,342: scale exists with CheckScale returning failure
TEST(TransposeBatchMatMulAdvancedTilingTest, ScaleExistsInvalid)
{
    // scale shape {64} does not match batch*n = 2*256 = 512
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                      /*batchSplitFactor=*/1, /*hasBias=*/false, /*hasScale=*/true,
                      /*scaleShape=*/{64});
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 256,261: batchSplitFactor not divisible by batch
TEST(TransposeBatchMatMulAdvancedTilingTest, InvalidBatchSplitFactor)
{
    // batch = 2 (from perm_x1={1,0,2}, x1[0]=2), batchSplitFactor=3, 2%3 != 0
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                      /*batchSplitFactor=*/3);
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 395,400: batchA != batchB (via GetBatchInfo in DoTiling)
TEST(TransposeBatchMatMulAdvancedTilingTest, BatchMismatch)
{
    // x1 batch = 64 (from perm_x1={1,0,2}, aShape[1]=64), x2 batch = 4 (from perm_x2={0,1,2}, bShape[0]=4)
    // GetBatchInfo detects batchA(64) != batchB(4) and returns GRAPH_FAILED
    AdvancedContext c({2, 64, 128}, {4, 128, 256}, {2, 64, 256}, DT_FLOAT16);
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 68,72: shape dim != 3 → TBMMCheckPermAndShapeDim fails
TEST(TransposeBatchMatMulAdvancedTilingTest, ShapeDimNotThree)
{
    // 2D shapes (dim=2) instead of 3D (dim=3) → GetDimNum()=2 != ALLOW_DIM=3
    AdvancedContext c({64, 128}, {128, 256}, {64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                      /*batchSplitFactor=*/1);
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// 覆盖 advanced tiling 78,85: perm size != 3 → TBMMCheckPermAndShapeDim fails
TEST(TransposeBatchMatMulAdvancedTilingTest, PermSizeNotThree)
{
    // perm_x1 has only 2 elements → GetSize()=2 != ALLOW_DIM=3
    AdvancedContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                      /*perm_x1=*/{1, 0}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                      /*batchSplitFactor=*/1);
    TransposeBatchMatMulTiling tiling(c.ctx);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// ================== Base tiling failure path tests ==================
// These test error paths in transpose_batch_mat_mul_base_tiling.cpp
// by directly instantiating TransposeBatchMatMulBaseTiling and calling
// protected methods (made public via `#define protected public`).

namespace {

// Minimal context builder for base tiling tests
struct BaseTilingContext {
    gert::KernelRunContextHolder holder;
    gert::TilingContext* ctx = nullptr;
    std::vector<gert::StorageShape> outShapes;
    optiling::MatmulV3CompileInfo compileInfo;
    std::unique_ptr<unsigned char[]> tilingData;
    std::unique_ptr<unsigned char[]> wsSize;
    gert::StorageShape biasShape_ = {{0}, {0}};
    gert::StorageShape scaleSs_ = {{0}, {0}};
    fe::PlatFormInfos platformInfo;

    BaseTilingContext(const std::initializer_list<int64_t>& x1Shape, const std::initializer_list<int64_t>& x2Shape,
                      const std::initializer_list<int64_t>& yShape, ge::DataType dtype = DT_FLOAT16,
                      const std::initializer_list<int64_t>& perm_x1 = {1, 0, 2},
                      const std::initializer_list<int64_t>& perm_x2 = {0, 1, 2},
                      const std::initializer_list<int64_t>& perm_y = {1, 0, 2}, int64_t batchSplitFactor = 1,
                      bool hasBias = false, bool hasScale = false,
                      const std::initializer_list<int64_t>& scaleShape = {0})
        : tilingData(gert::TilingData::CreateCap(2048)), wsSize(gert::ContinuousVector::Create<size_t>(4096))
    {
        gert::StorageShape x1ShapeSs = {x1Shape, x1Shape};
        gert::StorageShape x2ShapeSs = {x2Shape, x2Shape};
        outShapes.emplace_back(yShape, yShape);
        std::vector<void*> outShapeRefs = {static_cast<void*>(&outShapes[0])};

        platformInfo.Init();

        std::vector<gert::StorageShape*> inputShapes = {&x1ShapeSs, &x2ShapeSs};
        int inputCount = 2;
        if (hasBias) {
            biasShape_ = {{yShape}, {yShape}};
            inputShapes.push_back(&biasShape_);
            inputCount++;
        }
        if (hasScale) {
            scaleSs_ = {{scaleShape}, {scaleShape}};
            inputShapes.push_back(&scaleSs_);
            inputCount++;
        }
        std::vector<uint32_t> instanceNum(inputCount, 1);

        holder = gert::TilingContextFaker()
                     .SetOpType("TransposeBatchMatMul")
                     .NodeIoNum(inputCount, 1)
                     .IrInstanceNum(instanceNum)
                     .InputShapes(inputShapes)
                     .OutputShapes(outShapeRefs)
                     .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x1)},
                                 {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x2)},
                                 {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_y)},
                                 {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                 {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(batchSplitFactor)}})
                     .NodeInputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeInputTd(1, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeOutputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                     .TilingData(tilingData.get())
                     .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsSize.get()))
                     .Build();
        ctx = holder.GetContext<gert::TilingContext>();
    }
};

} // namespace

// 覆盖 base_tiling 619-620: unsupported perm (transA_ not 213 or 123)
TEST(TransposeBatchMatMulBaseTilingTest, InvalidPerm)
{
    BaseTilingContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                        /*perm_x1=*/{2, 0, 1}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2});
    // transA_ = (2+1)(0+1)(1+1) = 312, not 213 or 123
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// 覆盖 base_tiling 522-523: illegal m/k/n values (m=0)
TEST(TransposeBatchMatMulBaseTilingTest, InvalidDim)
{
    BaseTilingContext c({0, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16);
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// 覆盖 base_tiling 491: unsupported dtype
TEST(TransposeBatchMatMulBaseTilingTest, InvalidDtype)
{
    BaseTilingContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_INT32);
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// 覆盖 base_tiling 422-423: scale with batch*n >= 65536 (kSupportedInnerAxis)
TEST(TransposeBatchMatMulBaseTilingTest, ScaleTooLarge)
{
    // batch*n = 64*256 = 16384, but scale shape dim0 = 65536 >= 65536 → fails
    BaseTilingContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                        /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                        /*batchSplitFactor=*/1, /*hasBias=*/false, /*hasScale=*/true,
                        /*scaleShape=*/{65536});
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// 覆盖 base_tiling 559-563: bias shape n does not match nOriValue
TEST(TransposeBatchMatMulBaseTilingTest, BiasNNotMatch)
{
    // biasValue = biasShape[lastDim-1] = 64 (from biasShape={2,64,256}), nOriValue = 256
    // 64 != 256 → GRAPH_FAILED via GetShapeBias
    BaseTilingContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16,
                        /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                        /*batchSplitFactor=*/1, /*hasBias=*/true);
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// ================== Einsum mode tiling test ==================
TEST(TransposeBatchMatMulEinsumTest, DoTilingEinsumMode)
{
    // Use Ascend910B (non-advanced) platform to trigger base tiling dispatcher
    TilingTestParam param = ascend910B_cases_params[0];
    gert::StorageShape x1_shape = {param.x1_shape, param.x1_shape};
    gert::StorageShape x2_shape = {param.x2_shape, param.x2_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(param.compile_info.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::KernelRunContextHolder holder;
    // Use perm_x2={0,2,1} to trigger IsPpMatmulEinsumMode (PermDecode returns 132)
    holder = gert::TilingContextFaker()
                 .SetOpType(param.op_type.c_str())
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 2, 1})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                 .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                 .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);
    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    // Expected: BATCH_SPLIT=0(2b), PP_MAT_MUL_EINSUM_MODE=1(2b), PERM_X1=2(4b), PERM_X2=1(4b)
    // tiling_key = 0 | (1<<2) | (2<<4) | (1<<8) = 292
    EXPECT_EQ(tiling_key, 292UL);
    EXPECT_GT(tiling_context->GetBlockDim(), static_cast<uint32_t>(0));
}

TEST(TransposeBatchMatMulGenSimplifiedKeyTest, ValidKey)
{
    auto tilingData = gert::TilingData::CreateCap(64);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    gert::StorageShape inputShape = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape outputShape = {{2, 64, 64}, {2, 64, 64}};
    gert::KernelRunContextHolder holder;
    optiling::MatmulV3CompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    holder = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&inputShape, &inputShape})
                 .OutputShapes({&outputShape})
                 .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compileInfo)
                 .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                 .TilingData(tilingData.get())
                 .Workspace(wsSize)
                 .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    char key[128] = {0};
    auto ret = optiling::transpose_batch_matmul::GenSimplifiedKey(ctx, key);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

// ================== IsPpMatmulEinsumMode reachable branch tests ==================
// 覆盖 einsum_tiling.cpp lines 53,81-82 (bias/scale in CheckInputArgs),
// lines 97-98 (K >= 65536 or Batch*K >= 65536),
// lines 109-111 (FP32 dtypes path)

struct EinsumModeContext {
    gert::KernelRunContextHolder holder;
    gert::TilingContext* ctx = nullptr;
    std::vector<gert::StorageShape> outShapes;
    optiling::MatmulV3CompileInfo compileInfo;
    std::unique_ptr<unsigned char[]> tilingData;
    std::unique_ptr<unsigned char[]> wsSize;
    fe::PlatFormInfos platformInfo;
    // Store optional shapes as members to ensure they outlive the faker build
    gert::StorageShape biasSs_ = {{0}, {0}};
    gert::StorageShape scaleSs_ = {{0}, {0}};

    EinsumModeContext(const std::initializer_list<int64_t>& x1Shape, const std::initializer_list<int64_t>& x2Shape,
                      const std::initializer_list<int64_t>& yShape, ge::DataType dtype = DT_FLOAT16,
                      const std::initializer_list<int64_t>& perm_x1 = {1, 0, 2},
                      const std::initializer_list<int64_t>& perm_x2 = {0, 2, 1},
                      const std::initializer_list<int64_t>& perm_y = {1, 0, 2}, int64_t batchSplitFactor = 1,
                      bool hasBias = false, bool hasScale = false, int32_t deterministic = 0,
                      int32_t deterministicLevel = 0)
        : tilingData(gert::TilingData::CreateCap(2048)), wsSize(gert::ContinuousVector::Create<size_t>(4096))
    {
        gert::StorageShape x1ShapeSs = {x1Shape, x1Shape};
        gert::StorageShape x2ShapeSs = {x2Shape, x2Shape};
        outShapes.emplace_back(yShape, yShape);
        std::vector<void*> outShapeRefs = {static_cast<void*>(&outShapes[0])};
        platformInfo.Init();

        std::vector<gert::StorageShape*> inputShapes = {&x1ShapeSs, &x2ShapeSs};
        int inputCount = 2;
        // Both bias and scale need to be at correct indices (2 and 3)
        if (hasBias || hasScale) {
            biasSs_ = {{4}, {4}};
            inputShapes.push_back(&biasSs_);
            inputCount++;
        }
        if (hasScale) {
            scaleSs_ = {{4}, {4}};
            inputShapes.push_back(&scaleSs_);
            inputCount++;
        }
        std::vector<uint32_t> instanceNum(inputCount, 1);

        holder = gert::TilingContextFaker()
                     .SetOpType("TransposeBatchMatMul")
                     .NodeIoNum(inputCount, 1)
                     .IrInstanceNum(instanceNum)
                     .InputShapes(inputShapes)
                     .OutputShapes(outShapeRefs)
                     .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x1)},
                                 {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x2)},
                                 {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_y)},
                                 {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                 {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(batchSplitFactor)}})
                     .NodeInputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeInputTd(1, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeOutputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                     .DeterministicInfo(deterministic)
                     .DeterministicLevelInfo(deterministicLevel)
                     .TilingData(tilingData.get())
                     .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsSize.get()))
                     .Build();
        ctx = holder.GetContext<gert::TilingContext>();
    }
};

// 覆盖 einsum_tiling.cpp line 53 (bias != nullptr in CheckInputArgs)
// 和 lines 81-82 (IsPpMatmulEinsumMode early return when CheckInputArgs fails)
TEST(TransposeBatchMatMulEinsumModeTest, BiasPresent)
{
    EinsumModeContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, {1, 0, 2}, {0, 2, 1}, {1, 0, 2}, 1,
                        /*hasBias=*/true);
    auto ret = optiling::transpose_batch_mat_mul::IsPpMatmulEinsumMode(c.ctx);
    EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

// 覆盖 einsum_tiling.cpp line 53 (scale != nullptr in CheckInputArgs)
// 和 lines 81-82 (IsPpMatmulEinsumMode early return)
TEST(TransposeBatchMatMulEinsumModeTest, ScalePresent)
{
    // hasBias=true is also needed to put scale at index 3
    EinsumModeContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, {1, 0, 2}, {0, 2, 1}, {1, 0, 2}, 1,
                        /*hasBias=*/true, /*hasScale=*/true);
    auto ret = optiling::transpose_batch_mat_mul::IsPpMatmulEinsumMode(c.ctx);
    EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

// 覆盖 einsum_tiling.cpp lines 97-98: K >= 65536 or Batch*K >= 65536
TEST(TransposeBatchMatMulEinsumModeTest, LargeK)
{
    // K = 70000 >= 65536, triggers the early return in IsPpMatmulEinsumMode
    EinsumModeContext c({2, 64, 70000}, {2, 70000, 256}, {2, 64, 256});
    auto ret = optiling::transpose_batch_mat_mul::IsPpMatmulEinsumMode(c.ctx);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

// 覆盖 einsum_tiling.cpp lines 97-98: Batch*K >= 65536
TEST(TransposeBatchMatMulEinsumModeTest, LargeBatchK)
{
    // K = 60000 < 65536, but Batch*K = 30000*60000 >= 65536
    EinsumModeContext c({2, 30000, 60000}, {30000, 60000, 256}, {30000, 64, 256});
    auto ret = optiling::transpose_batch_mat_mul::IsPpMatmulEinsumMode(c.ctx);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

// 覆盖 einsum_tiling.cpp lines 109-111: FP32 dtype path
TEST(TransposeBatchMatMulEinsumModeTest, Fp32Dtypes)
{
    // perm_x2={0,1,2} avoids triggering the perm_x2=132 early return at line 100
    EinsumModeContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT, {1, 0, 2}, {0, 1, 2}, {1, 0, 2});
    auto ret = optiling::transpose_batch_mat_mul::IsPpMatmulEinsumMode(c.ctx);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

// ================== GetCloseKShiftFlag branch tests ==================
// 覆盖 einsum_tiling.cpp lines 121-123 (GetDeterministicLevel == INT32_MAX),
// lines 126-127 (GetDeterministic == 1 && GetDeterministicLevel > 1),
// lines 131-132 (env CLOSE_MATMUL_K_SHIFT == "1")

// 覆盖 lines 121-123: deterministic level 非法(INT32_MAX) → 返回 false
TEST(TransposeBatchMatMulGetCloseKShiftTest, InvalidDeterministicLevel)
{
    EinsumModeContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, {1, 0, 2}, {0, 2, 1}, {1, 0, 2}, 1,
                        false, false,
                        /*deterministic=*/0, /*deterministicLevel=*/INT32_MAX);
    EXPECT_EQ(optiling::transpose_batch_mat_mul::GetCloseKShiftFlag(c.ctx), false);
}

// 覆盖 lines 126-127: deterministic == 1 && level > 1 → 返回 true
TEST(TransposeBatchMatMulGetCloseKShiftTest, DeterministicEnabled)
{
    EinsumModeContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, {1, 0, 2}, {0, 2, 1}, {1, 0, 2}, 1,
                        false, false,
                        /*deterministic=*/1, /*deterministicLevel=*/2);
    EXPECT_EQ(optiling::transpose_batch_mat_mul::GetCloseKShiftFlag(c.ctx), true);
}

// 覆盖 lines 131-132: env CLOSE_MATMUL_K_SHIFT=1 → 返回 true
TEST(TransposeBatchMatMulGetCloseKShiftTest, EnvCloseKShift)
{
    EinsumModeContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, {1, 0, 2}, {0, 2, 1}, {1, 0, 2}, 1,
                        false, false,
                        /*deterministic=*/0, /*deterministicLevel=*/0);
    setenv("CLOSE_MATMUL_K_SHIFT", "1", 1);
    EXPECT_EQ(optiling::transpose_batch_mat_mul::GetCloseKShiftFlag(c.ctx), true);
    unsetenv("CLOSE_MATMUL_K_SHIFT");
}

// ================== Base tiling CheckArgs bias path tests ==================
// 覆盖 base_tiling.cpp lines 417-419 (hasBias check in CheckArgs)
// and lines 422-423 (scale check in CheckArgs)

struct BaseCheckArgsContext {
    gert::KernelRunContextHolder holder;
    gert::TilingContext* ctx = nullptr;
    std::vector<gert::StorageShape> outShapes;
    optiling::MatmulV3CompileInfo compileInfo;
    std::unique_ptr<unsigned char[]> tilingData;
    std::unique_ptr<unsigned char[]> wsSize;
    gert::StorageShape biasSs_ = {{0}, {0}};
    gert::StorageShape scaleSs_ = {{0}, {0}};
    fe::PlatFormInfos platformInfo;

    BaseCheckArgsContext(const std::initializer_list<int64_t>& x1Shape, const std::initializer_list<int64_t>& x2Shape,
                         const std::initializer_list<int64_t>& yShape, ge::DataType dtype = DT_FLOAT16,
                         const std::initializer_list<int64_t>& perm_x1 = {1, 0, 2},
                         const std::initializer_list<int64_t>& perm_x2 = {0, 1, 2},
                         const std::initializer_list<int64_t>& perm_y = {1, 0, 2}, int64_t batchSplitFactor = 1,
                         bool hasBias = false, bool hasScale = false,
                         const std::initializer_list<int64_t>& scaleShape = {0})
        : tilingData(gert::TilingData::CreateCap(2048)), wsSize(gert::ContinuousVector::Create<size_t>(4096))
    {
        gert::StorageShape x1ShapeSs = {x1Shape, x1Shape};
        gert::StorageShape x2ShapeSs = {x2Shape, x2Shape};
        outShapes.emplace_back(yShape, yShape);
        std::vector<void*> outShapeRefs = {static_cast<void*>(&outShapes[0])};
        platformInfo.Init();

        std::vector<gert::StorageShape*> inputShapes = {&x1ShapeSs, &x2ShapeSs};
        int inputCount = 2;
        if (hasBias) {
            biasSs_ = {{yShape}, {yShape}};
            inputShapes.push_back(&biasSs_);
            inputCount++;
        }
        if (hasScale) {
            scaleSs_ = {{scaleShape}, {scaleShape}};
            inputShapes.push_back(&scaleSs_);
            inputCount++;
        }
        std::vector<uint32_t> instanceNum(inputCount, 1);

        holder = gert::TilingContextFaker()
                     .SetOpType("TransposeBatchMatMul")
                     .NodeIoNum(inputCount, 1)
                     .IrInstanceNum(instanceNum)
                     .InputShapes(inputShapes)
                     .OutputShapes(outShapeRefs)
                     .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x1)},
                                 {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_x2)},
                                 {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(perm_y)},
                                 {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                 {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(batchSplitFactor)}})
                     .NodeInputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeInputTd(1, dtype, FORMAT_ND, FORMAT_ND)
                     .NodeOutputTd(0, dtype, FORMAT_ND, FORMAT_ND)
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                     .TilingData(tilingData.get())
                     .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsSize.get()))
                     .Build();
        ctx = holder.GetContext<gert::TilingContext>();
    }
};

// 覆盖 base_tiling.cpp lines 417-419: hasBias set to true in CheckArgs
TEST(TransposeBatchMatMulBaseCheckArgsTest, BiasPath)
{
    BaseCheckArgsContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, {1, 0, 2}, {0, 1, 2}, {1, 0, 2}, 1,
                           /*hasBias=*/true);
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    // Expect GRAPH_FAILED because bias shape n(64) != nOriValue(256)
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// 覆盖 base_tiling.cpp lines 422-423: scale dim0 >= 65536 in CheckArgs
// Note: SCALE_IDX=3, so needs both bias (idx=2) and scale (idx=3) as inputs
TEST(TransposeBatchMatMulBaseCheckArgsTest, ScaleDimTooLarge)
{
    BaseCheckArgsContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 256}, DT_FLOAT16, {1, 0, 2}, {0, 1, 2}, {1, 0, 2}, 1,
                           /*hasBias=*/true, /*hasScale=*/true,
                           /*scaleShape=*/{65536});
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// ================== PpMatmulDefaultTilingData direct function tests ==================
// 覆盖 pp_matmul_default.cpp lines 58-63: SetBaseShape

TEST(PpMatmulDefaultTilingDataTest, SetBaseShape)
{
    optiling::pp_matmul::PpMatmulDefaultTilingData data;
    data.SetBaseShape(4, 128, 256, 512);
    EXPECT_EQ(data.opShape.batchSize, 4UL);
    EXPECT_EQ(data.opShape.m, 128UL);
    EXPECT_EQ(data.opShape.k, 256UL);
    EXPECT_EQ(data.opShape.n, 512UL);
}

// 覆盖 pp_matmul_default.cpp lines 66-103, specifically the quant path at 74-85
TEST(PpMatmulDefaultTilingDataTest, SetBaseOpQuantPath)
{
    optiling::pp_matmul::PpMatmulDefaultTilingData data;
    // Set up shapes to hit quant path: transB, mLoop==1, tilingK==0
    data.SetBaseShape(2, 64, 128, 256);
    data.tilingKey = 0b001000; // TRANS_B_MASK set
    data.tilingK = 0;
    optiling::pp_matmul::MatMulInfo mmInfo;
    mmInfo.isQuantBatchMatmulV3 = true;
    mmInfo.isInt8 = true;
    mmInfo.sizeInDtype = 2.0f;
    // coreNum=24, l0cSize=131072, mBase=64, nBase=256
    data.SetBaseOp(24, 131072, 64, 256, mmInfo, false);
    // nLoop should be computed due to quant path branching
    EXPECT_GT(data.nLoop, 0UL);
    EXPECT_GT(data.blockDim, 0UL);
    EXPECT_LE(data.blockDim, 24UL);
}

// 覆盖 pp_matmul_default.cpp lines 87-101: transB non-quant load balance path
TEST(PpMatmulDefaultTilingDataTest, SetBaseOpTransBNonQuant)
{
    optiling::pp_matmul::PpMatmulDefaultTilingData data;
    data.SetBaseShape(1, 64, 128, 4096);
    data.tilingKey = 0b001000; // TRANS_B_MASK set
    optiling::pp_matmul::MatMulInfo mmInfo;
    mmInfo.transB = true;
    mmInfo.isQuantBatchMatmulV3 = false;
    mmInfo.isInt8 = false;
    mmInfo.sizeInDtype = 2.0f;
    // coreNum=32, l0cSize=262144, mBase=64, nBase=256
    data.SetBaseOp(32, 262144, 64, 256, mmInfo, false);
    EXPECT_GT(data.nLoop, 0UL);
    EXPECT_GT(data.blockDim, 0UL);
}

// 覆盖 pp_matmul_default.cpp lines 107-119: End with isNpuArch2002=true
TEST(PpMatmulDefaultTilingDataTest, EndArch2002)
{
    optiling::pp_matmul::PpMatmulDefaultTilingData data;
    data.SetBaseShape(2, 64, 128, 256);
    data.SetBaseOp(24, 131072, 64, 256, optiling::pp_matmul::MatMulInfo{}, false);
    optiling::pp_matmul::MatMulInfo mmInfo;
    mmInfo.isInt8 = false;
    mmInfo.isCompress = false;
    mmInfo.sizeInDtype = 2.0f;
    data.End(mmInfo, true); // isNpuArch2002=true → lines 108-119
    EXPECT_GT(data.kLoop, 0UL);
}

// 覆盖 pp_matmul_default.cpp lines 121-136: End with isNpuArch2002=false
TEST(PpMatmulDefaultTilingDataTest, EndNonArch2002)
{
    optiling::pp_matmul::PpMatmulDefaultTilingData data;
    data.SetBaseShape(2, 64, 128, 256);
    optiling::pp_matmul::MatMulInfo mmInfo;
    mmInfo.isInt8 = false;
    mmInfo.isCompress = false;
    mmInfo.sizeInDtype = 2.0f;
    data.End(mmInfo, false); // isNpuArch2002=false → lines 121-136
    EXPECT_GT(data.kLoop, 0UL);
}

// 覆盖 pp_matmul_default.cpp lines 110-115: End with compress
TEST(PpMatmulDefaultTilingDataTest, EndArch2002Compress)
{
    optiling::pp_matmul::PpMatmulDefaultTilingData data;
    // n=300, n0=256 → 300%256=44 → compressNTile=3 → compressOverlapN=5 > 0
    data.SetBaseShape(2, 64, 128, 300);
    data.SetBaseOp(24, 131072, 64, 256, optiling::pp_matmul::MatMulInfo{}, false);
    optiling::pp_matmul::MatMulInfo mmInfo;
    mmInfo.isInt8 = true;
    mmInfo.isCompress = true;
    mmInfo.tilingK = 4;
    mmInfo.tilingN = 8;
    mmInfo.sizeInDtype = 2.0f;
    data.End(mmInfo, true); // isNpuArch2002=true, isCompress=true
    EXPECT_GT(data.compressOverlapN, 0UL);
    EXPECT_EQ(data.tilingK, 4UL);
    EXPECT_EQ(data.tilingN, 8UL);
    EXPECT_GT(data.kLoop, 0UL);
}

// 覆盖 pp_matmul_default.cpp lines 125-126: End non-2002 with isInt8 and transA
TEST(PpMatmulDefaultTilingDataTest, EndNonArch2002Int8TransA)
{
    optiling::pp_matmul::PpMatmulDefaultTilingData data;
    data.SetBaseShape(2, 64, 128, 256);
    optiling::pp_matmul::MatMulInfo mmInfo;
    mmInfo.isInt8 = true;
    mmInfo.transA = true;
    mmInfo.transB = false;
    mmInfo.isCompress = false;
    mmInfo.sizeInDtype = 2.0f;
    data.End(mmInfo, false);
    EXPECT_GT(data.kLoop, 0UL);
}

// ================== PpMatMulDefault GetHardwareInfo nullptr path (pp_matmul_default.cpp 144-145) ==================
// 覆盖 pp_matmul_default.cpp 144-145: GetHardwareInfo when platformInfo is nullptr
// Uses a bare zero-initialized TilingContext (POD class) so GetPlatformInfo returns nullptr.
TEST(PpMatmulDefaultTilingDataTest, GetHardwareInfoNullPlatform)
{
    gert::TilingContext ctx{};
    optiling::pp_matmul::PpMatMulDefault tiling(&ctx);
    tiling.GetHardwareInfo();
    // No crash; hardwareInfo_ remains default-initialized
    EXPECT_EQ(tiling.hardwareInfo_.coreNum, 0UL);
    EXPECT_EQ(tiling.hardwareInfo_.l0cSize, 0UL);
}

// ================== PpMatMulDefault GetMatMulTilingData else branch (pp_matmul_default.cpp 171-173) ==================
// 覆盖 pp_matmul_default.cpp 171-173: GetMatMulTilingData when m >= n → TilingFunc<true, ...>
// Reuse the full tiling dispatch on 910B with einsum-mode perm_x2={0,2,1} and shapes where m >= n.
// Non-quant GetMatMulInfo: m = storageShape[0], n = outputStorageShape[2].
// With x1={256,2,128}, x2={2,128,256}, y={2,256,128}: m=256, n=128 → m >= n → else branch.
TEST(PpMatmulDefaultTilingDataTest, GetHardwareInfoAndMatMulTilingDataMGeqN)
{
    TilingTestParam param = ascend910B_cases_params[0];
    gert::StorageShape x1_shape = {{256, 2, 128}, {256, 2, 128}};
    gert::StorageShape x2_shape = {{2, 128, 256}, {2, 128, 256}};
    std::vector<gert::StorageShape> output_shapes(1, {{2, 256, 128}, {2, 256, 128}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(param.compile_info.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::KernelRunContextHolder holder;
    // perm_x2={0,2,1} to trigger IsPpMatmulEinsumMode
    holder = gert::TilingContextFaker()
                 .SetOpType(param.op_type.c_str())
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 2, 1})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                 .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                 .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);
    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    // Einsum tiling key with m >= n: expected BATCH_SPLIT=0, PP_MAT_MUL_EINSUM_MODE=1, PERM_X1=2, PERM_X2=1
    // tiling_key = 0 | (1<<2) | (2<<4) | (1<<8) = 292
    EXPECT_EQ(tiling_key, 292UL);
    EXPECT_GT(tiling_context->GetBlockDim(), static_cast<uint32_t>(0));
}

// ================== Einsum GetMatMulInfo quant path (einsum_tiling.cpp 173-189, 212-214) ==================
// 覆盖 einsum_tiling.cpp 173-174 (isQuantBatchMatmulV3_ true branch of ternary),
// 175-176 (same), 178-183 (2D quant shape path), 204 (attrs check), 212-214 (quant transA/transB)
TEST(TransposeBatchMatMulEinsumTest, GetMatMulInfoQuantNoBatch)
{
    // 2D shape → line 179 path: NO_BATCH_DIM_SUM (2) matches → batchSize=1
    EinsumModeContext c({64, 128}, {128, 256}, {64, 256}, DT_FLOAT16);
    optiling::transpose_batch_mat_mul::TransposeBatchMatMulEinsumTiling tiling(c.ctx, /*isQuantBatchMatmulV3=*/true);
    bool ret = tiling.GetMatMulInfo();
    EXPECT_TRUE(ret);
    EXPECT_EQ(tiling.matMulInfo_.batchSize, 1UL);
    EXPECT_EQ(tiling.matMulInfo_.m, 64UL);
    EXPECT_EQ(tiling.matMulInfo_.k, 128UL);
    EXPECT_EQ(tiling.matMulInfo_.n, 256UL);
}

// 覆盖 einsum_tiling.cpp 173-176 (quant ternary branches), 178, 184-189 (3D quant shape path),
// 204 (attrs check executed), 212-214 (quant transA/transB set)
TEST(TransposeBatchMatMulEinsumTest, GetMatMulInfoQuantBatch)
{
    // 3D shape → line 184-189 path: batchSize = shape[0], etc.
    EinsumModeContext c({4, 64, 128}, {4, 128, 256}, {4, 64, 256}, DT_FLOAT16);
    optiling::transpose_batch_mat_mul::TransposeBatchMatMulEinsumTiling tiling(c.ctx, /*isQuantBatchMatmulV3=*/true);
    bool ret = tiling.GetMatMulInfo();
    EXPECT_TRUE(ret);
    EXPECT_EQ(tiling.matMulInfo_.batchSize, 4UL);
    EXPECT_EQ(tiling.matMulInfo_.m, 64UL);
    EXPECT_EQ(tiling.matMulInfo_.k, 128UL);
    EXPECT_EQ(tiling.matMulInfo_.n, 64UL);
}

// ================== Einsum PostTiling memcpy_s failure (einsum_tiling.cpp 277-278) ==================
// 覆盖 einsum_tiling.cpp 277-278: memcpy_s returns non-EOK when capacity < data size
TEST(TransposeBatchMatMulEinsumTest, PostTilingMemcpyFail)
{
    // Create a dedicated context with small tiling data capacity so memcpy_s fails
    auto tinyData = gert::TilingData::CreateCap(4);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 64, 256}, {2, 64, 256}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    gert::KernelRunContextHolder
        h = gert::TilingContextFaker()
                .SetOpType("TransposeBatchMatMul")
                .NodeIoNum(2, 1)
                .IrInstanceNum({1, 1})
                .InputShapes({&x1Ss, &x2Ss})
                .OutputShapes(yRef)
                .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 2, 1})},
                            {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                            {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .CompileInfo(&ci)
                .PlatformInfo(reinterpret_cast<char*>(&pf))
                .TilingData(tinyData.get())
                .Workspace(ws)
                .Build();
    auto ctx2 = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx2, nullptr);

    optiling::transpose_batch_mat_mul::TransposeBatchMatMulEinsumTiling tiling2(ctx2);
    // Set up matMulInfo_ and ppMatmulDefaultTilingData_ with minimal valid state
    tiling2.matMulInfo_.batchSize = 2;
    tiling2.matMulInfo_.m = 64;
    tiling2.matMulInfo_.k = 128;
    tiling2.matMulInfo_.n = 256;
    tiling2.ppMatmulDefaultTilingData_.opShape.batchSize = 2;
    tiling2.ppMatmulDefaultTilingData_.opShape.m = 64;
    tiling2.ppMatmulDefaultTilingData_.opShape.k = 128;
    tiling2.ppMatmulDefaultTilingData_.opShape.n = 256;
    tiling2.ppMatmulDefaultTilingData_.blockDim = 24;
    tiling2.ppMatmulDefaultTilingData_.tilingKey = 292;

    // PostTiling: context_ != nullptr → line 268 check passes.
    // Then memcpy_s should fail due to tiny capacity (4 bytes < sizeof(PpMatmulTilingData)).
    ge::graphStatus retStatus = tiling2.PostTiling();
    EXPECT_EQ(retStatus, ge::GRAPH_FAILED);
}

// ================== Base tiling PostTiling failure paths (base_tiling.cpp 391-392, 398) ==================
// 覆盖 base_tiling.cpp 391-392: memcpy_s failed in PostTiling
TEST(TransposeBatchMatMulBaseTilingTest, PostTilingMemcpyFail)
{
    auto tinyData = gert::TilingData::CreateCap(4);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 64, 256}, {2, 64, 256}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    gert::KernelRunContextHolder
        h = gert::TilingContextFaker()
                .SetOpType("TransposeBatchMatMul")
                .NodeIoNum(2, 1)
                .IrInstanceNum({1, 1})
                .InputShapes({&x1Ss, &x2Ss})
                .OutputShapes(yRef)
                .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                            {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                            {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .CompileInfo(&ci)
                .PlatformInfo(reinterpret_cast<char*>(&pf))
                .TilingData(tinyData.get())
                .Workspace(ws)
                .Build();
    auto ctx2 = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx2, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling2(ctx2);
    ge::graphStatus ret = tiling2.PostTiling();
    EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

// 覆盖 base_tiling.cpp 398: workspaces is nullptr in PostTiling
TEST(TransposeBatchMatMulBaseTilingTest, PostTilingWorkspaceNull)
{
    auto tilingData = gert::TilingData::CreateCap(2048);
    gert::StorageShape x1Ss = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 64, 256}, {2, 64, 256}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    // Do NOT set workspace → workspaces will be nullptr
    gert::KernelRunContextHolder
        h = gert::TilingContextFaker()
                .SetOpType("TransposeBatchMatMul")
                .NodeIoNum(2, 1)
                .IrInstanceNum({1, 1})
                .InputShapes({&x1Ss, &x2Ss})
                .OutputShapes(yRef)
                .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                            {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                            {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .CompileInfo(&ci)
                .PlatformInfo(reinterpret_cast<char*>(&pf))
                .TilingData(tilingData.get())
                .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    // PostTiling: memcpy_s succeeds, SetDataSize, SetBlockDim,
    // then GetWorkspaceSizes(1) returns nullptr → OP_TILING_CHECK triggers GRAPH_FAILED
    ge::graphStatus ret = tiling.PostTiling();
    EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

// ================== Base tiling ResetBasicBlock direct call (base_tiling.cpp 242) ==================
// 覆盖 base_tiling.cpp 242: baseKAlignNum computed in ResetBasicBlock
TEST(TransposeBatchMatMulBaseTilingTest, ResetBasicBlockAlign)
{
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 64, 256}, {2, 64, 256}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l0ASize = 65536;
    ci.l1Size = 524288;
    ci.aicNum = 24;
    gert::KernelRunContextHolder
        h = gert::TilingContextFaker()
                .SetOpType("TransposeBatchMatMul")
                .NodeIoNum(2, 1)
                .IrInstanceNum({1, 1})
                .InputShapes({&x1Ss, &x2Ss})
                .OutputShapes(yRef)
                .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                            {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                            {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                .CompileInfo(&ci)
                .PlatformInfo(reinterpret_cast<char*>(&pf))
                .TilingData(tilingData.get())
                .Workspace(ws)
                .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    // Call ResetBasicBlock with valid non-zero params to avoid early return (line 239-240)
    // Setup args for the (!args_.isATrans && args_.isBTrans) check at line 241
    tiling.args_.isATrans = false;
    tiling.args_.isBTrans = true;
    tiling.args_.kValue = 256;
    tiling.args_.aType = DT_FLOAT16;
    tiling.compileInfo_.l0ASize = 65536;

    // tempBaseM and tempBaseN must both be non-zero to avoid the early return at line 239-240
    tiling.ResetBasicBlock(64, 128);

    // After ResetBasicBlock: baseK should be set due to maxBaseK >= baseKAlignNum
    EXPECT_GT(tiling.runInfo_.baseM, 0UL);
    EXPECT_GT(tiling.runInfo_.baseN, 0UL);
    EXPECT_GT(tiling.runInfo_.baseK, 0UL);
}

// ================== Base tiling BaseLoadBalance loops (base_tiling.cpp 280, 289) ==================
// 覆盖 base_tiling.cpp 280: first while loop (tempBaseN >= tempBaseM * 2 && ...)
// With m=256, n=2048, batchC=1, aicNum=32: after else branch, tempBaseM=64, tempBaseN=256.
// tempBaseN(256) >= tempBaseM(64)*2=128 → enters first while loop.
TEST(TransposeBatchMatMulBaseTilingTest, BaseLoadBalanceLoop1)
{
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    // m=256, n=2048: after else branch → tempBaseM=64, tempBaseN=256 → enters while(tempBaseN >= tempBaseM*2)
    gert::StorageShape x1Ss = {{1, 256, 4096}, {1, 256, 4096}};
    gert::StorageShape x2Ss = {{1, 4096, 2048}, {1, 4096, 2048}};
    gert::StorageShape ySs = {{1, 256, 2048}, {1, 256, 2048}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l0ASize = 65536;
    ci.l1Size = 524288;
    ci.l0CSize = 262144;
    ci.aicNum = 32;
    auto h = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1Ss, &x2Ss})
                 .OutputShapes(yRef)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&ci)
                 .PlatformInfo(reinterpret_cast<char*>(&pf))
                 .TilingData(tilingData.get())
                 .Workspace(ws)
                 .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    tiling.batchInfo_.batchC = 1;
    tiling.compileInfo_.aicNum = 32;
    tiling.args_.mValue = 256;
    tiling.args_.nValue = 2048;
    tiling.args_.aType = DT_FLOAT16;
    tiling.args_.isATrans = false;
    tiling.args_.isBTrans = false;
    tiling.runInfo_.baseM = 64;
    tiling.runInfo_.baseN = 16;

    tiling.BaseLoadBalance();
    EXPECT_GT(tiling.runInfo_.baseM, 0UL);
    EXPECT_GT(tiling.runInfo_.baseN, 0UL);
}

// 覆盖 base_tiling.cpp 289: second while loop (tempBaseM >= tempBaseN * 2 && ...)
// With m=2048, n=512, aicNum=32: else branch (mMaxTile=128 >= nMaxTile=4)
// nCore=4, mCore=FloorDiv(32,4)=8 → tempBaseM=CeilAlign(2048/8,16)=256, tempBaseN=128.
// tempBaseM(256) >= tempBaseN(128)*2=256 and mCore(8) < 16 → enters second while loop.
TEST(TransposeBatchMatMulBaseTilingTest, BaseLoadBalanceLoop2)
{
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{1, 2048, 128}, {1, 2048, 128}};
    gert::StorageShape x2Ss = {{1, 128, 512}, {1, 128, 512}};
    gert::StorageShape ySs = {{1, 2048, 512}, {1, 2048, 512}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l0ASize = 65536;
    ci.l1Size = 524288;
    ci.l0CSize = 262144;
    ci.aicNum = 32;
    auto h = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1Ss, &x2Ss})
                 .OutputShapes(yRef)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&ci)
                 .PlatformInfo(reinterpret_cast<char*>(&pf))
                 .TilingData(tilingData.get())
                 .Workspace(ws)
                 .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    tiling.batchInfo_.batchC = 1;
    tiling.compileInfo_.aicNum = 32;
    tiling.args_.mValue = 2048;
    tiling.args_.nValue = 512;
    tiling.args_.aType = DT_FLOAT16;
    tiling.args_.isATrans = false;
    tiling.args_.isBTrans = false;
    tiling.runInfo_.baseM = 64;
    tiling.runInfo_.baseN = 16;

    tiling.BaseLoadBalance();
    EXPECT_GT(tiling.runInfo_.baseM, 0UL);
    EXPECT_GT(tiling.runInfo_.baseN, 0UL);
}

// ================== Base tiling DoCommonTiling paths (base_tiling.cpp 315-316, 319-320, 334-335) ==================
// 覆盖 base_tiling.cpp 315-316: DoCommonTiling hasQuant path
TEST(TransposeBatchMatMulBaseTilingTest, DoCommonTilingHasQuant)
{
    // Use hasBias=true, hasScale=true so scale is at index 3
    // Shapes: x1={2,2,128}, x2={2,128,256}, y={2,2,256}
    // perm_x1={1,0,2}: batchA = aShape[1]=2, m = aShape[0]=2, kA = aShape[2]=128
    // perm_x2={0,1,2}: batchB = bShape[0]=2, kB = bShape[1]=128, n = bShape[2]=256
    // batchA==batchB → OK; kA==kB → OK
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{2, 2, 128}, {2, 2, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 2, 256}, {2, 2, 256}};
    gert::StorageShape biasSs = {{2, 2, 256}, {2, 2, 256}};
    gert::StorageShape scaleSs = {{4}, {4}};
    std::vector<void*> yRef = {&ySs};
    std::vector<gert::StorageShape*> inputShapes = {&x1Ss, &x2Ss, &biasSs, &scaleSs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l1Size = 524288;
    ci.l0ASize = 65536;
    ci.l0CSize = 262144;
    ci.aicNum = 24;
    auto h = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(4, 1)
                 .IrInstanceNum({1, 1, 1, 1})
                 .InputShapes(inputShapes)
                 .OutputShapes(yRef)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(3, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&ci)
                 .PlatformInfo(reinterpret_cast<char*>(&pf))
                 .TilingData(tilingData.get())
                 .Workspace(ws)
                 .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    ge::graphStatus ret = tiling.GetShapeAttrsInfo();
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    ret = tiling.DoLibApiTiling();
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    // DoCommonTiling ran: hasQuant was true → lines 315-316 executed
    EXPECT_GT(tiling.tbmmTilingData_.matmulTiling.matmulTiling.depthA1, 0UL);
}

// 覆盖 base_tiling.cpp 319-320: DoCommonTiling hasBias path (baseN limited to 256)
TEST(TransposeBatchMatMulBaseTilingTest, DoCommonTilingHasBias)
{
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{2, 2, 128}, {2, 2, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 2, 256}, {2, 2, 256}};
    gert::StorageShape biasSs = {{2, 2, 256}, {2, 2, 256}};
    std::vector<void*> yRef = {&ySs};
    std::vector<gert::StorageShape*> inputShapes = {&x1Ss, &x2Ss, &biasSs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l1Size = 524288;
    ci.l0ASize = 65536;
    ci.l0CSize = 262144;
    ci.aicNum = 24;
    auto h = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes(inputShapes)
                 .OutputShapes(yRef)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&ci)
                 .PlatformInfo(reinterpret_cast<char*>(&pf))
                 .TilingData(tilingData.get())
                 .Workspace(ws)
                 .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    ge::graphStatus ret = tiling.GetShapeAttrsInfo();
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    ret = tiling.DoLibApiTiling();
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_GT(tiling.tbmmTilingData_.matmulTiling.matmulTiling.depthA1, 0UL);
}

// 覆盖 base_tiling.cpp 334-335: DoCommonTiling else branch (stepKb = stepKb/stepKa*stepKa)
// Need stepKa <= stepKb → needs baseM >= baseN → M >= N.
// Shapes: x1={256,1,128}, x2={1,128,2}, y={1,256,2}
// With perm_x1={1,0,2}: batchA=aShape[1]=1, m=aShape[0]=256, kA=aShape[2]=128
// With perm_x2={0,1,2}: batchB=bShape[0]=1, kB=bShape[1]=128, n=bShape[2]=2
// → batchA==batchB, kA==kB → OK.
// After TuneBaseMN: baseM=256, baseN=16, baseK=64
// depthA1=8, depthB1=128 → stepKa=4 <= stepKb=64 → else branch
TEST(TransposeBatchMatMulBaseTilingTest, DoCommonTilingStepKbElse)
{
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{256, 1, 128}, {256, 1, 128}};
    gert::StorageShape x2Ss = {{1, 128, 2}, {1, 128, 2}};
    gert::StorageShape ySs = {{1, 256, 2}, {1, 256, 2}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l1Size = 524288;
    ci.l0ASize = 65536;
    ci.l0CSize = 262144;
    ci.aicNum = 24;
    auto h = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1Ss, &x2Ss})
                 .OutputShapes(yRef)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&ci)
                 .PlatformInfo(reinterpret_cast<char*>(&pf))
                 .TilingData(tilingData.get())
                 .Workspace(ws)
                 .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    ge::graphStatus ret = tiling.GetShapeAttrsInfo();
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    ret = tiling.DoLibApiTiling();
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_GT(tiling.tbmmTilingData_.matmulTiling.matmulTiling.depthA1, 0UL);
}

// ================== Fix existing BiasNNotMatch test (base_tiling.cpp 559-563) ==================
// The original test used yShape with last dim = 256 matching nOriValue=256, so it didn't trigger
// the mismatch. Fix by using yShape where last dim != nOriValue.
TEST(TransposeBatchMatMulBaseTilingTest, BiasNNotMatchFixed)
{
    // yShape last dim = 128, but nOriValue = 256 (from perm_x2={0,1,2}: n = bShape[2] = 256)
    BaseTilingContext c({2, 64, 128}, {2, 128, 256}, {2, 64, 128}, DT_FLOAT16,
                        /*perm_x1=*/{1, 0, 2}, /*perm_x2=*/{0, 1, 2}, /*perm_y=*/{1, 0, 2},
                        /*batchSplitFactor=*/1, /*hasBias=*/true);
    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(c.ctx);
    // GetShapeBias: biasValue = biasShape last dim = yShape last dim = 128
    // nOriValue = 256 from GetShapeMKN (bShape[bPerm[2]] = bShape[2] = 256)
    // 128 != 256 → GRAPH_FAILED
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// ================== Base tiling OpSpecificCheck paths (base_tiling.cpp 475, 491) ==================
// 覆盖 base_tiling.cpp 475: dtype.push_back(biasType) when hasBias is true
TEST(TransposeBatchMatMulBaseTilingTest, OpSpecificCheckBiasType)
{
    // FP16,FP16,FP16 with bias also FP16 is supported (first entry in supported list)
    // Use FP16,FP16,FP16 with unsupported bias=INT32 → fails, reaches line 475
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{2, 2, 128}, {2, 2, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 2, 256}, {2, 2, 256}};
    gert::StorageShape biasSs = {{2, 2, 256}, {2, 2, 256}};
    std::vector<void*> yRef = {&ySs};
    std::vector<gert::StorageShape*> inputShapes = {&x1Ss, &x2Ss, &biasSs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l0ASize = 65536;
    ci.l0CSize = 262144;
    ci.aicNum = 24;
    auto h = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes(inputShapes)
                 .OutputShapes(yRef)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(2, DT_INT32, FORMAT_ND, FORMAT_ND) // unsupported bias type
                 .NodeOutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&ci)
                 .PlatformInfo(reinterpret_cast<char*>(&pf))
                 .TilingData(tilingData.get())
                 .Workspace(ws)
                 .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    // GetShapeAttrsInfo → GetArgs → OpSpecificCheck → fails due to unsupported dtype with bias
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// 覆盖 base_tiling.cpp 491: unsupported dtype log in OpSpecificCheck (without bias)
TEST(TransposeBatchMatMulBaseTilingTest, InvalidDtypeWithoutBias)
{
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());
    gert::StorageShape x1Ss = {{2, 2, 128}, {2, 2, 128}};
    gert::StorageShape x2Ss = {{2, 128, 256}, {2, 128, 256}};
    gert::StorageShape ySs = {{2, 2, 256}, {2, 2, 256}};
    std::vector<void*> yRef = {&ySs};
    fe::PlatFormInfos pf;
    pf.Init();
    optiling::MatmulV3CompileInfo ci;
    ci.l0ASize = 65536;
    ci.l0CSize = 262144;
    ci.aicNum = 24;
    auto h = gert::TilingContextFaker()
                 .SetOpType("TransposeBatchMatMul")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1Ss, &x2Ss})
                 .OutputShapes(yRef)
                 .NodeAttrs({{"perm_x1", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"perm_x2", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})},
                             {"perm_y", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 2})},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                 .NodeInputTd(0, DT_INT32, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_INT32, FORMAT_ND, FORMAT_ND)
                 .NodeOutputTd(0, DT_INT32, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&ci)
                 .PlatformInfo(reinterpret_cast<char*>(&pf))
                 .TilingData(tilingData.get())
                 .Workspace(ws)
                 .Build();
    auto ctx = h.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);

    using namespace optiling::transpose_batch_mat_mul;
    TransposeBatchMatMulBaseTiling tiling(ctx);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

} // namespace
