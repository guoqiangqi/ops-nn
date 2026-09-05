/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../../mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_compile_info_advanced.h"
#include "../../../op_kernel/arch35/gemm_syrk_tiling_data.h"
#include "../../../op_kernel/arch35/gemm_syrk_tiling_key.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"

using namespace std;
using namespace ge;

namespace {

struct GemmSyrkTilingTestParam {
    string case_name;
    string compile_info;
    ge::Format a_format;
    ge::Format c_format;
    ge::DataType a_dtype;
    ge::DataType c_dtype;
    std::initializer_list<int64_t> a_shape;
    std::initializer_list<int64_t> c_shape;
    float alpha;
    float beta;
    uint32_t block_dim;
    bool check_success;
    uint32_t expect_m;
    uint32_t expect_n;
    uint32_t expect_k;
    uint32_t expect_batch;
};

class GemmSyrkTilingRuntime : public testing::TestWithParam<GemmSyrkTilingTestParam> {
    virtual void SetUp() {}
};

static string get_map_string(const map<string, string>& m, const string& key)
{
    auto it = m.find(key);
    return it == m.end() ? "" : it->second;
}

void TestOneParamCase(const GemmSyrkTilingTestParam& param)
{
    gert::StorageShape a_shape = {param.a_shape, param.a_shape};
    gert::StorageShape c_shape = {param.c_shape, param.c_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.c_shape, param.c_shape});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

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

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GemmSyrk"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmSyrk")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmSyrk")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmSyrk")->gen_simplifiedkey;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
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
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("GemmSyrk")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&a_shape, &c_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(param.alpha)},
                             {"beta", Ops::NN::AnyValue::CreateFrom<float>(param.beta)}})
                 .NodeInputTd(0, param.a_dtype, param.a_format, param.a_format)
                 .NodeInputTd(1, param.c_dtype, param.c_format, param.c_format)
                 .NodeOutputTd(0, param.c_dtype, param.c_format, param.c_format)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    auto ret = tiling_func(tiling_context);
    if (!param.check_success) {
        ASSERT_NE(ret, ge::GRAPH_SUCCESS);
        return;
    }
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);

    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    cout << "===== " << param.case_name << ": tiling_key " << tiling_key << ", block_dim " << block_dim << std::endl;

    EXPECT_EQ(tiling_key, GET_TPL_TILING_KEY(SYRK_KERNEL_BASIC));
    if (param.block_dim != 0) {
        EXPECT_EQ(block_dim, param.block_dim);
    }

    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_GE(raw_tiling_data->GetDataSize(), sizeof(GemmSyrkTilingData));
    const auto* syrkTilingData = reinterpret_cast<const GemmSyrkTilingData*>(raw_tiling_data->GetData());
    // Syrk maps n == m; the B operand is A reinterpreted as A^T by the kernel.
    EXPECT_EQ(syrkTilingData->matMulTilingData.matMulTilingData.m, param.expect_m);
    EXPECT_EQ(syrkTilingData->matMulTilingData.matMulTilingData.n, param.expect_n);
    EXPECT_EQ(syrkTilingData->matMulTilingData.matMulTilingData.k, param.expect_k);
    EXPECT_EQ(syrkTilingData->matMulTilingData.batchDimAll, param.expect_batch);
    EXPECT_FLOAT_EQ(syrkTilingData->alpha, param.alpha);
    EXPECT_FLOAT_EQ(syrkTilingData->beta, param.beta);
}

static const string kAscend950CompileInfo =
    R"({"_pattern": "GemmSyrk", "attrs":{"alpha":1.0, "beta":1.0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

// vector_core_cnt == CORE_NUM: aivNum != aicNum * 2 must be rejected.
static const string kAscend950CompileInfoBadAiv =
    R"({"_pattern": "GemmSyrk", "attrs":{"alpha":1.0, "beta":1.0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 32, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

static const GemmSyrkTilingTestParam general_cases_params[] = {
    {"GemmSyrk_950_basic_2d",
     kAscend950CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_FLOAT16,
     DT_FLOAT16,
     {256, 512},
     {256, 256},
     3.0F,
     2.0F,
     32,
     true,
     256,
     256,
     512,
     1},
    {"GemmSyrk_950_basic_3d",
     kAscend950CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_FLOAT16,
     DT_FLOAT16,
     {2, 128, 64},
     {2, 128, 128},
     1.0F,
     1.0F,
     32,
     true,
     128,
     128,
     64,
     2},
    {"GemmSyrk_950_bf16_tail",
     kAscend950CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_BF16,
     DT_BF16,
     {17, 10},
     {17, 17},
     3.687209F,
     2.067589F,
     32,
     true,
     17,
     17,
     10,
     1},
    {"GemmSyrk_950_reject_non_square_c",
     kAscend950CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_FLOAT16,
     DT_FLOAT16,
     {32, 64},
     {32, 16},
     1.0F,
     1.0F,
     0,
     false,
     0,
     0,
     0,
     0},
    {"GemmSyrk_950_reject_batch_mismatch",
     kAscend950CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_FLOAT16,
     DT_FLOAT16,
     {2, 32, 64},
     {3, 32, 32},
     1.0F,
     1.0F,
     0,
     false,
     0,
     0,
     0,
     0},
    {"GemmSyrk_950_reject_k_zero",
     kAscend950CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_FLOAT16,
     DT_FLOAT16,
     {32, 0},
     {32, 32},
     1.0F,
     1.0F,
     0,
     false,
     0,
     0,
     0,
     0},
    {"GemmSyrk_950_reject_dtype_mismatch",
     kAscend950CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_FLOAT16,
     DT_BF16,
     {32, 64},
     {32, 32},
     1.0F,
     1.0F,
     0,
     false,
     0,
     0,
     0,
     0},
    {"GemmSyrk_950_reject_aiv_not_double_aic",
     kAscend950CompileInfoBadAiv,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     DT_FLOAT16,
     DT_FLOAT16,
     {32, 64},
     {32, 32},
     1.0F,
     1.0F,
     0,
     false,
     0,
     0,
     0,
     0},
};

INSTANTIATE_TEST_SUITE_P(GemmSyrkTilingSuite, GemmSyrkTilingRuntime, testing::ValuesIn(general_cases_params));

TEST_P(GemmSyrkTilingRuntime, general_cases) { TestOneParamCase(GetParam()); }
} // namespace
