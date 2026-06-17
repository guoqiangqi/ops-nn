/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <iostream>
#include <vector>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "../../../../mat_mul_v3/op_host/op_tiling/matmul_v3_compile_info.h"

using namespace std;
using namespace ge;
using namespace gert;

namespace {
string get_map_string(const std::map<string, string>& map, const string& key) {
  auto it = map.find(key);
  if (it != map.end()) {
    return it->second;
  } else {
    return "0";
  }
}

struct VectorTilingTestParam {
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
    std::initializer_list<int64_t> x1_shape;
    std::initializer_list<int64_t> x2_shape;
    std::initializer_list<int64_t> y_shape;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;

    ge::DataType input_dtype = DT_FLOAT;
    ge::DataType y_dtype = DT_FLOAT;
};

class BatchMatMulV3VectorTilingTest : public testing::TestWithParam<VectorTilingTestParam> {
  virtual void SetUp() {
  }

protected:
  static void SetUpTestCase() {
    std::cout << "BatchMatMulV3VectorTilingTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "BatchMatMulV3VectorTilingTest TearDown" << std::endl;
  }
};

TEST_P(BatchMatMulV3VectorTilingTest, vector_cases) {
    VectorTilingTestParam param = GetParam();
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
    auto kernel_holder = 
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(param.compile_info.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    map<string, string> aicore_memory_rates;
    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    if (get_map_string(soc_version, "NpuArch") == "3510") {
        aicore_spec["cube_freq"] = "1650";
        aicore_memory_rates["ddr_rate"] = "31";
        aicore_memory_rates["l2_rate"] = "100";
        kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreMemoryRates",
                                                                                        aicore_memory_rates);
    }
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("VectorCore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    if (get_map_string(soc_version, "NpuArch") == "3510") {
        compile_info.aivNum = std::stoi(soc_infos["vector_core_cnt"]);
    }

    auto tiling_data = gert::TilingData::CreateCap(2048);
    ASSERT_NE(tiling_data, nullptr);
    auto kernel_holder_tiling = 
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({&x1_shape, &x2_shape})
            .Outputs(output_shapes_ref.data())
            .TilingData(tiling_data.get())
            .Build();
    ASSERT_TRUE(kernel_holder_tiling.GetContext<gert::TilingContext>()->GetPlatformInfo()->Init());
    kernel_holder_tiling.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder_tiling.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("VectorCore");
    kernel_holder_tiling.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->SetInputDataType(0, param.input_dtype);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->SetInputDataType(1, param.input_dtype);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->SetOutputDataType(0, param.y_dtype);

    auto attr_trans_a = gert::AttrValue::CreateBool(param.trans_a);
    auto attr_trans_b = gert::AttrValue::CreateBool(param.trans_b);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->AddOpAttr("transpose_a", attr_trans_a);
    kernel_holder_tiling.GetContext<gert::TilingContext>()->AddOpAttr("transpose_b", attr_trans_b);

    ASSERT_EQ(tiling_func(kernel_holder_tiling.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    uint32_t block_dim = kernel_holder_tiling.GetContext<gert::TilingContext>()->GetBlockDim();
    std::cout << "Case: " << param.case_name << " BlockDim: " << block_dim << std::endl;
    ASSERT_EQ(block_dim, param.block_dim);

    uint64_t tiling_key = kernel_holder_tiling.GetContext<gert::TilingContext>()->GetTilingKey();
    std::cout << "Case: " << param.case_name << " TilingKey: " << hex << tiling_key << dec << std::endl;
    ASSERT_EQ(tiling_key, param.tiling_key);

    // 验证是否选择了vector计算模式
    // 这里需要根据实际的tiling key解析逻辑进行验证
    // 例如：检查LOADMODE是否为BATCH_MAT_MUL_V3_VECTOR_FULLLOAD
}

// 测试用例定义
INSTANTIATE_TEST_SUITE_P(
    BatchMatMulV3VectorTilingTest,
    BatchMatMulV3VectorTilingTest,
    ::testing::Values(
        // 第一个测试用例：A: (6, 6, 1, 1, 4, 4), B: (6, 1, 1220, 13, 4, 1)
        VectorTilingTestParam{
            "vector_case_1",
            "BatchMatMulV3",
            R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
               "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
               "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
               "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
               "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            false,
            false,
            {6, 6, 1, 1, 4, 4},  // x1_shape: A矩阵形状
            {6, 1, 1220, 13, 4, 1},  // x2_shape: B矩阵形状
            {6, 6, 1220, 13, 4, 1},  // y_shape: 输出矩阵形状（修正后的正确形状）
            1,  // block_dim
            0UL  // tiling_key (需要根据实际情况调整)
        },
        // 第二个测试用例：A: (6, 1220, 4, 4), B: (6, 1220, 4, 1)
        VectorTilingTestParam{
            "vector_case_2",
            "BatchMatMulV3",
            R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
               "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
               "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
               "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
               "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            FORMAT_ND,
            false,
            false,
            {6, 1220, 4, 4},  // x1_shape: A矩阵形状
            {6, 1220, 4, 1},  // x2_shape: B矩阵形状
            {6, 1220, 4, 1},  // y_shape: 输出矩阵形状
            1,  // block_dim
            0UL  // tiling_key (需要根据实际情况调整)
        }
    )
);

} // namespace