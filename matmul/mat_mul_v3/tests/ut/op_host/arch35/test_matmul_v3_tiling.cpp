/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <thread>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "../../../../op_host/op_tiling/matmul_v3_compile_info.h"
#include "../../../../op_host/op_tiling/matmul_v3_sc_splitk_al1_fullload_tiling.h"
#include "../../../../op_host/op_tiling/matmul_v3_common.h"
#include "../../../../op_host/op_tiling/arch35/matmul_v3_tiling_advanced.h"
#include "../../../../op_host/op_tiling/arch35/matmul_v3_k_equal_zero_tiling.h"
#include "../../../../op_host/op_tiling/arch35/matmul_v3_to_mul_tiling.h"
#include "../../../../op_host/op_tiling/arch35/matmul_v3_to_multi_mul_tiling.h"

using namespace std;
using namespace ge;
using namespace gert;

namespace {

string get_map_string(const std::map<string, string>& map, const string& key)
{
    auto it = map.find(key);
    if (it != map.end()) {
        return it->second;
    } else {
        return "0";
    }
}

bool IsDisplayTilingdata(const string& case_name, size_t index, uint64_t tilingKey)
{
    // 0-18 23-27 30-32 48-57 表示mm实际用到的tilingdata
    // 新增rowStride后原字段innerBatch的index=22 按照之前设计, 非连续字段不在参数化用例中验证，单独设计ut验证即可
    // 特修改此处index >= 23UL，跳过innerBatch slice rowStride这些字段
    if (index < 18UL || (index >= 23UL && index <= 27UL) || (index >= 30UL && index <= 32UL) ||
        (index >= 48UL && index <= 57UL)) {
        return true;
    }
    // 非950tiling要检查57位以后的tilingdata
    if (case_name.find("MatMulV3_950") == string::npos && index > 57UL) {
        return true;
    }
    // 基础API校验全部的tilingdata
    stringstream ss;
    ss << hex << uppercase << tilingKey;
    string tilingKeyToVerified = ss.str();
    if (!tilingKeyToVerified.empty() && tilingKeyToVerified.back() == '1') {
        return true;
    }

    return false;
}

static string TilingData2Str(const gert::TilingData* tiling_data, const string& case_name, uint64_t tilingKey)
{
    if (tiling_data == nullptr) {
        return "";
    }
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        if (IsDisplayTilingdata(case_name, i / sizeof(int32_t), tilingKey)) {
            result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
            result += " ";
        }
    }
    return result;
}

static string GenGoldenTilingData(const string& tiling_data, const string& case_name, uint64_t tilingKey)
{
    istringstream iss(tiling_data);
    vector<string> data_list;
    string tmp;
    while (iss >> tmp) {
        data_list.push_back(tmp);
    }
    string golden_tiling_data;
    for (size_t i = 0; i < data_list.size(); i++) {
        if (IsDisplayTilingdata(case_name, i, tilingKey)) {
            golden_tiling_data += data_list[i];
            golden_tiling_data += " ";
        }
    }
    return golden_tiling_data;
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
    int64_t opImplMode; // 0x40 for hf32, 0x4 for enable_force_grp_acc_for_fp32.
    std::initializer_list<int64_t> x1_shape;
    std::initializer_list<int64_t> x2_shape;
    std::initializer_list<int64_t> y_shape;
    std::initializer_list<int64_t> x1_orishape;
    std::initializer_list<int64_t> x2_orishape;
    std::initializer_list<int64_t> y_orishape;

    bool private_attr;
    int32_t input_size;
    int32_t hidden_size;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    string tiling_data;

    ge::DataType input_dtype = DT_FLOAT16;
    ge::DataType y_dtype = DT_FLOAT16;

    std::initializer_list<int64_t> perm_x1;
    std::initializer_list<int64_t> perm_x2;
    std::initializer_list<int64_t> perm_y;

    bool has_bias = false;
    ge::Format bias_format = ge::FORMAT_ND;
    ge::Format bias_ori_format = ge::FORMAT_ND;
    std::initializer_list<int64_t> bias_shape;
    std::initializer_list<int64_t> bias_orishape;
    ge::DataType bias_dtype = DT_FLOAT16;
};

class MatMulV3TilingRuntime : public testing::TestWithParam<TilingTestParam> {
    virtual void SetUp() {}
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

static void TestSlice(const TilingTestParam& param)
{
    gert::StorageShape x1_shape = {param.x1_orishape, param.x1_shape};
    gert::StorageShape x2_shape = {param.x2_orishape, param.x2_shape};
    gert::StorageShape bias_shape = {param.bias_orishape, param.bias_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_orishape, param.y_shape});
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
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance()
                                      .GetOpImpl(param.op_type.c_str())
                                      ->gen_simplifiedkey;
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

    if (param.has_bias) {
        holder = gert::TilingContextFaker()
                     .SetOpType(param.op_type.c_str())
                     .NodeIoNum(3, 1)
                     .IrInstanceNum({1, 1, 1})
                     .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                     .OutputShapes(output_shapes_ref)
                     .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_a)},
                                 {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_b)},
                                 {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(param.offset_x)},
                                 {"opImplMode", Ops::NN::AnyValue::CreateFrom<bool>(param.opImplMode)}})
                     .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                     .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                     .NodeInputTd(2, param.bias_dtype, param.bias_ori_format, param.bias_format)
                     .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                     .CompileInfo(&compile_info)
                     .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                     .TilingData(tiling_data.get())
                     .Workspace(ws_size)
                     .Build();
    } else {
        holder = gert::TilingContextFaker()
                     .SetOpType(param.op_type.c_str())
                     .NodeIoNum(2, 1)
                     .IrInstanceNum({1, 1})
                     .InputShapes({&x1_shape, &x2_shape})
                     .OutputShapes(output_shapes_ref)
                     .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_a)},
                                 {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_b)},
                                 {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(param.offset_x)},
                                 {"opImplMode", Ops::NN::AnyValue::CreateFrom<bool>(param.opImplMode)}})
                     .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                     .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                     .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                     .CompileInfo(&compile_info)
                     .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                     .TilingData(tiling_data.get())
                     .Workspace(ws_size)
                     .Build();
    }

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // get (m, k, n)
    int64_t mkDims[2];
    int64_t knDims[2];
    // init tiling class
    optiling::matmul_v3_advanced::MatMulV3Tiling mmv3Tiling(tiling_context);
    // only for ut coverage
    auto checkNonContiguous = mmv3Tiling.ExtractNonContiguousDims(mkDims, knDims);
    auto checkSlice = mmv3Tiling.ExtractSliceDims(mkDims);
}

static void TestOneParamCase(const TilingTestParam& param)
{
    gert::StorageShape x1_shape = {param.x1_orishape, param.x1_shape};
    gert::StorageShape x2_shape = {param.x2_orishape, param.x2_shape};
    gert::StorageShape bias_shape = {param.bias_orishape, param.bias_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_orishape, param.y_shape});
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
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance()
                                      .GetOpImpl(param.op_type.c_str())
                                      ->gen_simplifiedkey;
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

    if (param.has_bias) {
        holder = gert::TilingContextFaker()
                     .SetOpType(param.op_type.c_str())
                     .NodeIoNum(3, 1)
                     .IrInstanceNum({1, 1, 1})
                     .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                     .OutputShapes(output_shapes_ref)
                     .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_a)},
                                 {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_b)},
                                 {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(param.offset_x)},
                                 {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(param.opImplMode)}})
                     .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                     .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                     .NodeInputTd(2, param.bias_dtype, param.bias_ori_format, param.bias_format)
                     .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                     .CompileInfo(&compile_info)
                     .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                     .TilingData(tiling_data.get())
                     .Workspace(ws_size)
                     .Build();
    } else {
        holder = gert::TilingContextFaker()
                     .SetOpType(param.op_type.c_str())
                     .NodeIoNum(2, 1)
                     .IrInstanceNum({1, 1})
                     .InputShapes({&x1_shape, &x2_shape})
                     .OutputShapes(output_shapes_ref)
                     .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_a)},
                                 {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_b)},
                                 {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(param.offset_x)},
                                 {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(param.opImplMode)}})
                     .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                     .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                     .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                     .CompileInfo(&compile_info)
                     .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                     .TilingData(tiling_data.get())
                     .Workspace(ws_size)
                     .Build();
    }

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), param.case_name, tiling_key);
    auto golden_tiling_data = GenGoldenTilingData(param.tiling_data, param.case_name, param.tiling_key);
    cout << "===== " << tiling_key << " === " << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, param.tiling_key);
    ASSERT_EQ(block_dim, param.block_dim);
    ASSERT_EQ(tiling_data_result, golden_tiling_data);
}

TEST_P(MatMulV3TilingRuntime, general_cases) { TestOneParamCase(GetParam()); }

static TilingTestParam ascend950_cases_params[] = {
    {"MatMulV3_950_basic_testNZ_streamk",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"FRACTAL_NZ","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {4096, 8192},
     {512, 80, 16, 16},
     {4096, 1280},
     {4096, 8192},
     {1280, 8192},
     {4096, 1280},
     false,
     0,
     0,
     32,
     4162UL,
     "32 4096 1280 8192 256 256 256 256 256 64 4096 1 1 1 1 0 0 16843264 0 256 1 0 "},
    {"MatMulV3_950_basic_testNZ_streamk_fp32",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"FRACTAL_NZ","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {248, 10448},
     {1306, 3, 16, 8},
     {248, 39},
     {248, 10448},
     {39, 10448},
     {248, 39},
     false,
     0,
     0,
     32,
     4162UL,
     "32 248 39 10448 256 48 128 256 48 32 328 1 1 1 1 0 0 16843264 0 256 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_basic_testNZ_bFullLoad",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":true,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"FRACTAL_NZ","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     0,
     {89, 11665},
     {3, 6, 16, 16},
     {11665, 47},
     {89, 11665},
     {89, 47},
     {11665, 47},
     false,
     0,
     0,
     31,
     18UL,
     "31 11665 47 89 384 48 128 384 48 32 89 1 1 1 1 0 0 33686016 "},
    {"MatMulV3_950_basic_testNZ_aFullLoad",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":true,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"FRACTAL_NZ","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     true,
     0,
     0,
     {16, 32},
     {1, 525, 16, 16},
     {32, 8400},
     {16, 32},
     {8400, 16},
     {32, 8400},
     false,
     0,
     0,
     31,
     82UL,
     "31 32 8400 16 32 272 64 32 272 16 16 1 1 1 1 0 0 33686016 0 32 1 0 "},
    {"MatMulV3_950_basic_testNZ_aswt",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":true,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"FRACTAL_NZ","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     0,
     {15083, 8906},
     {1, 943, 16, 16},
     {8906, 2},
     {15083, 8906},
     {15083, 2},
     {8906, 2},
     false,
     0,
     0,
     28,
     18UL,
     "28 8906 2 15083 320 16 192 320 16 48 15083 1 1 1 1 0 0 33686016 "},
    {"MatMulV3_950_basic_test15",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {4096, 8192},
     {1280, 8192},
     {4096, 1280},
     {4096, 8192},
     {1280, 8192},
     {4096, 1280},
     false,
     0,
     0,
     32,
     4162UL,
     "32 4096 1280 8192 256 256 256 256 256 64 4096 1 1 1 1 0 0 16843264 0 256 1 0 "},
    {"MatMulV3_950_basic_test16",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {4096, 8192},
     {128, 8192},
     {4096, 128},
     {4096, 8192},
     {128, 8192},
     {4096, 128},
     false,
     0,
     0,
     32,
     4162UL,
     "32 4096 128 8192 256 128 256 256 128 64 4096 1 1 1 1 0 0 16843264 0 256 1 0 "},
    {"MatMulV3_950_streamK_fp16_test17",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {4, 8192},
     {1280, 8192},
     {4, 1280},
     {4, 8192},
     {1280, 8192},
     {4, 1280},
     false,
     0,
     0,
     32,
     4162UL,
     "32 4 1280 8192 16 256 256 16 256 64 1366 1 1 1 1 0 0 16843264 0 16 1 0 "},
    {"MatMulV3_950_streamK2aswt_fp16_test18",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 56},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 56, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {4, 8192},
     {1280, 8192},
     {4, 1280},
     {4, 8192},
     {1280, 8192},
     {4, 1280},
     false,
     0,
     0,
     27,
     66UL,
     "27 4 1280 8192 16 48 1024 16 48 256 8192 1 1 1 1 0 0 33686016 "},
    {"MatMulV3_950_basic_test20",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":true,"transpose_b":true, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     true,
     0,
     0,
     {3952, 224},
     {192, 3952},
     {224, 192},
     {3952, 224},
     {192, 3952},
     {224, 192},
     false,
     0,
     0,
     32,
     4178UL,
     "32 224 192 3952 224 192 256 224 192 64 124 1 1 1 1 0 0 16843264 0 224 1 0 "},
    {"MatMulV3_950_streamK_fp16_test21",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {523, 10866},
     {10866, 246},
     {523, 246},
     {523, 10866},
     {10866, 246},
     {523, 246},
     false,
     0,
     0,
     32,
     2101250UL,
     "32 523 246 10866 176 256 256 176 256 64 1087 1 1 1 1 0 0 16843264 0 176 1 0 "},
    {"MatMulV3_950_al1_full_load_22",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":30 ,"vector_core_cnt": 60},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {48, 953},
     {3306, 953},
     {48, 3306},
     {48, 953},
     {3306, 953},
     {48, 3306},
     false,
     0,
     0,
     30,
     66UL,
     "30 48 3306 953 48 112 512 48 112 128 953 1 1 1 1 0 0 33686016 0 48 1 0 "},
    // {
    //   "MatMulV3_950_al1_full_load_23", "MatMulV3", R"({"_pattern": "MatMul",
    //   "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
    //     "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz":
    //     false, "l2_size":134217728},"binary_mode_flag":true, "block_dim":{"CORE_NUM":32, "vector_core_cnt":
    //     64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0, "hardware_info":
    //     {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true,
    //     "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true,
    //     "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    //     "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64,
    //     "socVersion": "Ascend950" }, "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
    //   ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, true, false, 0, 0,
    //   {1166, 48}, {1166, 673}, {48, 673}, {1166, 48}, {1166, 673}, {48, 673}, false, 0, 0, 32,
    //   10000900009001090001UL, "32 48 673 1166 1166 48 32 1166 48 32 160 8 2 1 1 0 0 0 0 409600 6144 0 1 1 1 1 8 1 0 0
    //   2 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 0 ", ge::DT_FLOAT, ge::DT_FLOAT
    // },
    {"MatMulV3_950_abl1_full_load_03",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":30 ,"vector_core_cnt": 60},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {190, 16},
     {2130, 16},
     {190, 2130},
     {190, 16},
     {2130, 16},
     {190, 2130},
     false,
     0,
     0,
     27,
     66UL,
     "27 190 2130 16 64 256 64 64 256 16 16 1 1 1 1 0 0 33686016 "},
    {"MatMulV3_950_abl1_full_load_04",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":true, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {304, 112},
     {3152, 112},
     {304, 3152},
     {304, 112},
     {3152, 112},
     {304, 3152},
     false,
     0,
     0,
     32,
     66UL,
     "32 304 3152 112 160 208 256 160 208 64 112 1 1 1 1 0 0 33620480 0 160 1 0 "},
    {"MatMulV3_950_al1_full_load_05",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {4, 8192},
     {32000, 8192},
     {4, 32000},
     {4, 8192},
     {32000, 8192},
     {4, 32000},
     false,
     0,
     0,
     32,
     65602UL,
     "32 4 32000 8192 16 336 128 16 336 32 8192 1 1 1 1 0 0 33686016 2 16 1 0 "},
    {"MatMulV3_950_stream_k_black_24",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {1024, 8192},
     {2048, 8192},
     {1024, 2048},
     {1024, 8192},
     {2048, 8192},
     {1024, 2048},
     false,
     0,
     0,
     32,
     24642UL,
     "32 1024 2048 8192 256 256 128 256 256 32 8192 1 1 1 1 0 0 16843264 0 256 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_stream_k_fp16_black_25",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     0,
     {5120, 821},
     {5120, 32},
     {821, 32},
     {5120, 821},
     {5120, 32},
     {821, 32},
     false,
     0,
     0,
     32,
     4114UL,
     "32 821 32 5120 208 32 128 208 32 64 640 1 1 1 1 0 0 16843264 0 208 1 0 ",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16},
    {"MatMulV3_950_stream_k_fp32_white_26",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     {32, 8192},
     {8192, 64},
     {32, 64},
     {32, 8192},
     {8192, 64},
     {32, 64},
     true,
     0,
     0,
     32,
     4098UL,
     "32 32 64 8192 32 64 256 32 64 128 256 1 1 1 1 0 0 16843264 0 32 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_stream_k_dpsk_tf32_white_27",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {1024, 8192},
     {8192, 2304},
     {1024, 2304},
     {1024, 8192},
     {8192, 2304},
     {1024, 2304},
     true,
     0,
     0,
     32,
     4098UL,
     "32 1024 2304 8192 256 256 256 256 256 64 1024 1 1 1 1 0 0 16843264 0 256 1 0 ",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16},
    {"MatMulV3_950_stream_k_dpsk_fp16_black_28",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {1024, 8192},
     {8192, 2048},
     {1024, 2048},
     {1024, 8192},
     {8192, 2048},
     {1024, 2048},
     true,
     0,
     0,
     32,
     24578UL,
     "32 1024 2048 8192 256 256 128 256 256 32 8192 1 1 1 1 0 0 16843264 0 256 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    // ASWT大于一轮切换基础API
    {"MatMulV3_950_stream_k_dpsk_fp16_black_29",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {1024, 8192},
     {8192, 2303},
     {1024, 2303},
     {1024, 8192},
     {8192, 2303},
     {1024, 2303},
     true,
     0,
     0,
     32,
     24578UL,
     "32 1024 2303 8192 256 256 128 256 256 32 8192 4 2 1 1 0 0 16843264 0 256 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_bl1_full_load_26",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {560, 953},
     {80, 953},
     {560, 80},
     {560, 953},
     {80, 953},
     {560, 80},
     false,
     0,
     0,
     27,
     66UL,
     "27 560 80 953 64 32 1024 64 32 256 953 1 1 1 1 0 0 33686016 0 64 1 0 "},
    {"MatMulV3_950_abl1_full_load_27",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     0,
     {32, 640},
     {32, 480},
     {640, 480},
     {32, 640},
     {32, 480},
     {640, 480},
     false,
     0,
     0,
     20,
     18UL,
     "20 640 480 32 128 128 128 128 128 32 32 1 1 1 1 0 0 33686016 "},
    {"MatMulV3_950_abl1_full_load_28",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {512, 1024},
     {16, 1024},
     {512, 1024},
     {512, 1024},
     {16, 1024},
     {512, 1024},
     false,
     0,
     0,
     32,
     131138UL,
     "32 512 16 1024 16 16 1024 16 16 512 1024 1 1 1 1 0 0 33686528 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_abl1_full_load_29",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     0,
     {300, 560},
     {300, 20},
     {560, 20},
     {300, 560},
     {300, 20},
     {560, 20},
     false,
     0,
     0,
     24,
     18UL,
     "24 560 20 300 48 16 640 48 16 160 300 1 1 1 1 0 0 33686016 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_abl1_full_load_31",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":30 ,"vector_core_cnt": 60},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {944, 48},
     {80, 48},
     {944, 80},
     {944, 48},
     {80, 48},
     {944, 80},
     false,
     0,
     0,
     30,
     66UL,
     "30 944 80 48 32 80 192 32 80 48 48 1 1 1 1 0 0 33686016 0 32 1 0 "},
    {"MatMulV3_950_bl1_full_load_32",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     0,
     {1024, 1022},
     {1024, 25},
     {1022, 25},
     {1024, 1022},
     {1024, 25},
     {1022, 25},
     false,
     0,
     0,
     32,
     18UL,
     "32 1022 25 1024 32 32 1024 32 32 256 1024 1 1 1 1 0 0 33686016 0 32 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_fixpipe_opti_01",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {1024, 128},
     {4090, 128},
     {1024, 4090},
     {1024, 128},
     {4090, 128},
     {1024, 4090},
     false,
     0,
     0,
     32,
     1048642UL,
     "32 1024 4090 128 256 256 128 256 256 64 128 1 1 1 1 0 0 16843264 0 256 1 0 "},
    {"MatMulV3_950_fixpipe_opti_02",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {10256, 32},
     {32, 720},
     {10256, 720},
     {10256, 32},
     {32, 720},
     {10256, 720},
     false,
     0,
     0,
     32,
     2097154UL,
     "32 10256 720 32 224 256 32 224 256 32 32 3 1 1 1 0 0 33620480 0 224 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_asw_big_k_01",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {160, 2080000},
     {2080000, 128},
     {160, 128},
     {160, 2080000},
     {2080000, 128},
     {160, 128},
     false,
     0,
     0,
     20,
     24578UL,
     "20 160 128 2080000 32 32 1024 32 32 256 2080000 1 1 1 1 0 0 33686016 0 32 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    // ASWT大于一轮切换基础API
    {"MatMulV3_950_asw_load_balance_m",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {1188, 64},
     {64, 2524},
     {1188, 2524},
     {1188, 64},
     {64, 2524},
     {1188, 2524},
     false,
     0,
     0,
     32,
     2097154UL,
     "32 1188 2524 64 208 256 64 208 256 32 64 1 1 1 1 0 0 33620480 0 208 1 0 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_matmul_to_mul",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     4,
     {1, 4096},
     {4096, 4096},
     {1, 4096},
     {1, 4096},
     {4096, 4096},
     {1, 4096},
     false,
     0,
     0,
     64,
     12289UL,
     "64 64 1 4096 4096 64 0 198 136 21 1 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_bias",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":true,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":true, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     0,
     {1024, 8192},
     {1024, 8192},
     {1024, 1024},
     {1024, 8192},
     {1024, 8192},
     {1024, 1024},
     false,
     0,
     0,
     32,
     4162UL,
     "32 1024 1024 8192 256 256 128 256 256 64 4096 1 1 1 1 0 0 16843264 0 256 1 0",
     DT_FLOAT16,
     DT_FLOAT16,
     {},
     {},
     {},
     true,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1024},
     {1024},
     DT_FLOAT16},
    {"MatMulV3_950_AFullLoad_bias",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":true,"transpose_b":false, "offset_x":0, "opImplMode":0},
      "binary_attrs":{"bias_flag":true, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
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
     0,
     {1, 9398},
     {9398, 135021},
     {1, 135021},
     {1, 9398},
     {9398, 135021},
     {1, 135021},
     false,
     0,
     0,
     32,
     65538UL,
     "32 1 135021 9398 16 384 64 16 384 32 9398 1 1 1 1 0 0 33686528 0 16 1 0 ",
     DT_FLOAT16,
     DT_FLOAT16,
     {},
     {},
     {},
     true,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {135021},
     {135021},
     DT_FLOAT16},
    {"MatMulV3_950_matmul_to_multi_mul",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     4,
     {10, 4096},
     {192, 4096},
     {10, 192},
     {10, 4096},
     {192, 4096},
     {10, 192},
     false,
     0,
     0,
     64,
     16449UL,
     "64 10 192 4096 5 6 64 ",
     ge::DT_FLOAT,
     ge::DT_FLOAT},
    {"MatMulV3_950_4buffer_bias",
     "MatMulV3",
     R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})",
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     true,
     0,
     4,
     {351, 8},
     {229678, 351},
     {8, 229678},
     {351, 8},
     {229678, 351},
     {8, 229678},
     false,
     0,
     0,
     32,
     65618UL,
     "32 8 229678 351 16 480 128 16 480 32 351 1 1 1 1 0 0 33686528 0 16 1 0 ",
     DT_FLOAT16,
     DT_FLOAT16,
     {},
     {},
     {},
     true,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {229678},
     {229678},
     DT_FLOAT}};
INSTANTIATE_TEST_CASE_P(MatMulV3Ascend950, MatMulV3TilingRuntime, testing::ValuesIn(ascend950_cases_params));

static std::string GetPlatformConfigKey(const std::string& compile_info)
{
    try {
        auto j = nlohmann::json::parse(compile_info);
        std::string key;
        if (j.contains("hardware_info")) {
            key += j["hardware_info"].dump();
        }
        if (j.contains("block_dim")) {
            key += j["block_dim"].dump();
        }
        return key;
    } catch (...) {
        return compile_info;
    }
}

static void TestMultiThread(const TilingTestParam* params, size_t testcase_num, size_t thread_num)
{
    if (thread_num == 0) {
        return;
    }
    std::map<std::string, std::vector<size_t>> config_groups;
    for (size_t i = 0; i < testcase_num; ++i) {
        config_groups[GetPlatformConfigKey(params[i].compile_info)].push_back(i);
    }

    for (const auto& kv : config_groups) {
        const auto& indices = kv.second;
        std::vector<std::thread> threads;
        threads.reserve(thread_num);
        for (size_t t = 0; t < thread_num; ++t) {
            threads.emplace_back([&indices, params, t, thread_num]() {
                for (size_t i = t; i < indices.size(); i += thread_num) {
                    TestOneParamCase(params[indices[i]]);
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
    }
}

TEST_F(MatMulV3TilingRuntime, ascend950_thread_cases)
{
    TestMultiThread(ascend950_cases_params, sizeof(ascend950_cases_params) / sizeof(TilingTestParam), 3);
}

class MatMulV3BiasTilingRuntime : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MatMulV3BiasTilingRuntime SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MatMulV3BiasTilingRuntime TearDown" << std::endl; }
};

TEST_F(MatMulV3BiasTilingRuntime, big_axis_cases)
{
    gert::StorageShape x1_shape = {{2, INT32_MAX + 1L}, {2, INT32_MAX + 1L}};
    gert::StorageShape x2_shape = {{INT32_MAX + 1L, 2}, {INT32_MAX + 1L, 2}};
    gert::StorageShape bias_shape = {{
                                         320,
                                     },
                                     {
                                         320,
                                     }};
    std::vector<gert::StorageShape> output_shapes(1, {{2, 2}, {2, 2}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string = R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(MatMulV3BiasTilingRuntime, abnormal_bias_dim_value_case)
{
    gert::StorageShape x1_shape = {{127, 640}, {127, 640}};
    gert::StorageShape x2_shape = {{640, 320}, {640, 320}};
    gert::StorageShape bias_shape = {{321}, {321}};
    std::vector<gert::StorageShape> output_shapes(1, {{127, 320}, {127, 320}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string = R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(MatMulV3BiasTilingRuntime, abnormal_wrong_k_case)
{
    gert::StorageShape x1_shape = {{640, 127}, {640, 127}};
    gert::StorageShape x2_shape = {{640, 320}, {640, 320}};
    gert::StorageShape bias_shape = {{320}, {320}};
    std::vector<gert::StorageShape> output_shapes(1, {{127, 320}, {127, 320}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string = R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_fp32)
{
    gert::StorageShape x1_shape = {{62080, 1536}, {62080, 1536}};
    gert::StorageShape x2_shape = {{1536, 384}, {1536, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{62080, 384}, {62080, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_fp32";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_fp32:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_indivisibleM)
{
    gert::StorageShape x1_shape = {{62081, 1536}, {62081, 1536}};
    gert::StorageShape x2_shape = {{1536, 384}, {1536, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{62081, 384}, {62081, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_indivisibleM";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_indivisibleM:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
    ASSERT_NE(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_indivisibleN)
{
    gert::StorageShape x1_shape = {{384, 1536}, {384, 1536}};
    gert::StorageShape x2_shape = {{1536, 62081}, {1536, 62081}};
    std::vector<gert::StorageShape> output_shapes(1, {{384, 62081}, {384, 62081}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_indivisibleN";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_indivisibleN:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
    ASSERT_NE(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_oddK)
{
    gert::StorageShape x1_shape = {{62080, 768}, {62080, 768}};
    gert::StorageShape x2_shape = {{768, 384}, {768, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{62080, 384}, {62080, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_oddK";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_oddK:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
    ASSERT_NE(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_oddM)
{
    gert::StorageShape x1_shape = {{512, 1536}, {512, 1536}};
    gert::StorageShape x2_shape = {{1536, 65536}, {1536, 65536}};
    std::vector<gert::StorageShape> output_shapes(1, {{512, 65536}, {512, 65536}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_oddM";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_oddM:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
    ASSERT_NE(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_oddN)
{
    gert::StorageShape x1_shape = {{62080, 1536}, {62080, 1536}};
    gert::StorageShape x2_shape = {{1536, 256}, {1536, 256}};
    std::vector<gert::StorageShape> output_shapes(1, {{62080, 256}, {62080, 256}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_oddN";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_oddN:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
    ASSERT_NE(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_invalidRatio)
{
    gert::StorageShape x1_shape = {{2560, 1536}, {2560, 1536}};
    gert::StorageShape x2_shape = {{1536, 384}, {1536, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{2560, 384}, {2560, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_invalidRatio";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_invalidRatio:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
    ASSERT_NE(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_bigMN)
{
    gert::StorageShape x1_shape = {{98304, 1536}, {98304, 1536}};
    gert::StorageShape x2_shape = {{1536, 768}, {1536, 768}};
    std::vector<gert::StorageShape> output_shapes(1, {{98304, 768}, {98304, 768}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_bigMN";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_bigMN: " << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_NE(tiling_key, 65568);
    ASSERT_NE(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_targetShape)
{
    gert::StorageShape x1_shape = {{62080, 1536}, {62080, 1536}};
    gert::StorageShape x2_shape = {{1536, 384}, {1536, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{62080, 384}, {62080, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_targetShape";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_targetShape:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_TRUE(tiling_key == 65568 || tiling_key == 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_randomShape1)
{
    gert::StorageShape x1_shape = {{384, 1536}, {384, 1536}};
    gert::StorageShape x2_shape = {{1536, 49152}, {1536, 49152}};
    std::vector<gert::StorageShape> output_shapes(1, {{384, 49152}, {384, 49152}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_randomShape1";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_randomShape1:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_TRUE(tiling_key == 65568 || tiling_key == 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_nkm_randomShape2)
{
    gert::StorageShape x1_shape = {{50176, 1536}, {50176, 1536}};
    gert::StorageShape x2_shape = {{1536, 384}, {1536, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{50176, 384}, {50176, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_splitK_nkm_randomShape2";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_nkm_randomShape2:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_TRUE(tiling_key == 65568 || tiling_key == 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_shift_mkn_bigK)
{
    gert::StorageShape x1_shape = {{3840, 30720}, {3840, 30720}};
    gert::StorageShape x2_shape = {{30720, 3840}, {30720, 3840}};
    std::vector<gert::StorageShape> output_shapes(1, {{3840, 3840}, {3840, 3840}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_shift_mkn_bigK";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_shift_mkn_bigK:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_TRUE(tiling_key == 65568 || tiling_key == 65632);
}

TEST_F(MatMulV3TilingRuntime, splitK_shift_mkn_bigN)
{
    gert::StorageShape x1_shape = {{384, 1536}, {384, 1536}};
    gert::StorageShape x2_shape = {{1536, 50816}, {1536, 50816}};
    std::vector<gert::StorageShape> output_shapes(1, {{384, 50816}, {384, 50816}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_shift_mkn_bigN";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_shift_mkn_bigN:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_TRUE(tiling_key == 65568 || tiling_key == 65632);
}

TEST_F(MatMulV3TilingRuntime, splitK_shift_nkm_bigM)
{
    gert::StorageShape x1_shape = {{49152, 1536}, {49152, 1536}};
    gert::StorageShape x2_shape = {{1536, 384}, {1536, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{49152, 384}, {49152, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_shift_nkm_bigM";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_shift_nkm_bigM:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, splitK_shift_nkm_targetShape)
{
    gert::StorageShape x1_shape = {{62080, 1536}, {62080, 1536}};
    gert::StorageShape x2_shape = {{1536, 384}, {1536, 384}};
    std::vector<gert::StorageShape> output_shapes(1, {{62080, 384}, {62080, 384}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt": 48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM":24, "vector_core_cnt": 48, "socVersion": "Ascend910B" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    string case_name = "MatMulV3_shift_nkm_targetShape";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    cout << "===== splitK_shift_nkm_targetShape:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, 65616);
}

TEST_F(MatMulV3TilingRuntime, 950_slice_non_contiguous_case)
{
    gert::StorageShape x1_shape = {{5, 2, 7}, {70}};
    gert::StorageShape x2_shape = {{7, 4}, {7, 4}};

    gert::TensorV2 x1Tensor(x1_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);
    gert::TensorV2 x2Tensor(x2_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);

    std::vector<gert::StorageShape> output_shapes(1, {{10, 4}, {10, 4}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;

    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 235952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM":32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
    std::vector<gert::TensorV2*> inputTensors = {&x1Tensor, &x2Tensor};

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .IrInstanceNum({1, 1}, {1})
                 .InputTensors(inputTensors)
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    string case_name = "950_slice_non_contiguous_case";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    auto golden_tiling_data = GenGoldenTilingData("1 10 4 7 16 16 64 16 16 16 7 1 1 1 1 0 0 33686016 0 2 0 0",
                                                  case_name, tiling_key);
    cout << "===== 950_slice_non_contiguous_case:" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, 20482);
    ASSERT_EQ(block_dim, 1);
    ASSERT_EQ(tiling_data_result, golden_tiling_data);
}

// ========== rowStride 验证测试用例 ==========

// Case 1: 连续 + 转置 (rowStride应该等于1)
TEST_F(MatMulV3TilingRuntime, 950_rowstride_continuous_transpose)
{
    gert::StorageShape x1_shape = {{128, 256}, {128, 256}};
    gert::StorageShape x2_shape = {{128, 64}, {128, 64}};

    gert::TensorV2 x1Tensor(x1_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);
    gert::TensorV2 x2Tensor(x2_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);

    std::vector<gert::StorageShape> output_shapes(1, {{256, 64}, {256, 64}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":true,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 235952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM":32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
    std::vector<gert::TensorV2*> inputTensors = {&x1Tensor, &x2Tensor};

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .IrInstanceNum({1, 1}, {1})
                 .InputTensors(inputTensors)
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    string case_name = "950_rowstride_continuous_transpose";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    auto golden_tiling_data = GenGoldenTilingData("4 256 64 128 64 64 512 64 64 128 128 1 1 1 1 0 0 33686016",
                                                  case_name, tiling_key);
    cout << "===== " << case_name << ":" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, 18UL);
    ASSERT_EQ(block_dim, 4);
    ASSERT_EQ(tiling_data_result, golden_tiling_data);
}

// Case 2: 连续 + 不转置 (rowStride应该等于k=256)
TEST_F(MatMulV3TilingRuntime, 950_rowstride_continuous_no_transpose)
{
    gert::StorageShape x1_shape = {{128, 256}, {128, 256}};
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}};

    gert::TensorV2 x1Tensor(x1_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);
    gert::TensorV2 x2Tensor(x2_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);

    std::vector<gert::StorageShape> output_shapes(1, {{128, 64}, {128, 64}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 235952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM":32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
    std::vector<gert::TensorV2*> inputTensors = {&x1Tensor, &x2Tensor};

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .IrInstanceNum({1, 1}, {1})
                 .InputTensors(inputTensors)
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    string case_name = "950_rowstride_continuous_no_transpose";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    auto golden_tiling_data = GenGoldenTilingData("8 128 64 256 16 64 1024 16 64 256 256 1 1 1 1 0 0 33686016",
                                                  case_name, tiling_key);
    cout << "===== " << case_name << ":" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, 2UL);
    ASSERT_EQ(block_dim, 8);
    ASSERT_EQ(tiling_data_result, golden_tiling_data);
}

// Case 3: 非连续 2D slice (rowStride应该等于stride[0]=66)
TEST_F(MatMulV3TilingRuntime, 950_rowstride_noncontiguous_2d_slice)
{
    // view shape: [128, 64], storage shape: [128, 66]
    // stride: [66, 1]
    gert::StorageShape x1_shape = {{128, 64}, {128, 66}};
    gert::StorageShape x2_shape = {{64, 32}, {64, 32}};

    gert::TensorV2 x1Tensor(x1_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);
    gert::TensorV2 x2Tensor(x2_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);

    std::vector<gert::StorageShape> output_shapes(1, {{128, 32}, {128, 32}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 235952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM":32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->gen_simplifiedkey;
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
    std::vector<gert::TensorV2*> inputTensors = {&x1Tensor, &x2Tensor};

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .IrInstanceNum({1, 1}, {1})
                 .InputTensors(inputTensors)
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ge::char_t simplifiedKey[100] = {0};
    ASSERT_EQ(gen_simplifiedkey_func(tiling_context, simplifiedKey), ge::GRAPH_SUCCESS);
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    string case_name = "950_rowstride_noncontiguous_2d_slice";
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), case_name, tiling_key);
    auto golden_tiling_data = GenGoldenTilingData("8 128 32 64 16 32 256 16 32 64 64 1 1 1 1 0 0 33686016", case_name,
                                                  tiling_key);
    cout << "===== " << case_name << ":" << tiling_key << " === \n" << tiling_data_result << std::endl;
    ASSERT_EQ(tiling_key, 2UL);
    ASSERT_EQ(block_dim, 8);
    ASSERT_EQ(tiling_data_result, golden_tiling_data);
}

// =============================================================================
// 白盒覆盖：matmul_v3_basic_streamk_tiling.cpp + matmul_v3_basic_aswt_tiling.cpp
// =============================================================================

// 覆盖 GetL0C2OutFlagDav3510 ND_FIXPIPE 分支 (basic_streamk_tiling.cpp:93-98)
// 条件: nValue > 64, nValue % 16 != 0, mValue > 2, mValue * nValue >= 256

// 覆盖 basic_aswt DoAL1FullLoad: isBTrans && maxStepK == maxStepKWithBufferLimit baseK 加倍
// (basic_aswt_tiling.cpp:182-189) vector_core_cnt=56 禁掉 streamk (aivNum != aicNum*2), 触发 AL1FullLoad 路径

// 覆盖 basic_aswt DoBL1FullLoad: A转置场景, 禁用 streamk (basic_aswt_tiling.cpp:240-248)

// =============================================================================
// 白盒覆盖：matmul_v3_tiling_advanced.cpp 验证/错误路径
// =============================================================================

// 覆盖 ValidateDtype invalid dtype (no-bias) → InvalidDtypeErrorMsg (tiling_advanced.cpp:44-72,342)
// 使用 INT8 dtype（不在支持列表中），验证 tiling 返回 GRAPH_FAILED

// 覆盖 ValidateDtype invalid dtype (with bias) → InvalidDtypeErrorMsg hasBias 分支 (tiling_advanced.cpp:46-47)

// 覆盖 ValidateFormat 非 DAV_RESV 分支 (tiling_advanced.cpp:243-251)
// aFormat = FRACTAL_NZ → GRAPH_FAILED

// 覆盖 ValidateShape: k=0 with bias (tiling_advanced.cpp:267-274)

// 覆盖 ValidateShape: cDimNum < 2 (tiling_advanced.cpp:290-295)

// 覆盖 ValidateBias: biasValue != nOriValue (tiling_advanced.cpp:309-313)

// 覆盖 ValidateOpSpecific: shape dims not 2 (tiling_advanced.cpp:361-369)
// 3D input for MatMulV3 (not batch) → GRAPH_FAILED

// 覆盖 ExtractSliceDims: isATrans error (tiling_advanced.cpp:491-496)
// 1D storage + 2D origin 触发 ASlice NonContiguous 路由，再叠加 trans_a=true
// 使 ExtractSliceDims 命中 "transposeA=true 不支持 slice" 分支，返回 GRAPH_FAILED。
// 同时覆盖 ExtractNonContiguousDims 错误传播 (行 545-547)。
// 不可达分支说明：行 76-99 InvalidDtypeErrorMsgForResv、行 327-333 ValidateDtype DAV_RESV、
// 行 233,240 ValidateFormat DAV_RESV 仅在 DAV_RESV 架构下可达，Ascend950 环境不可达。
// 行 439 CheckArgs、行 457 GetFormat 为旧接口包装函数，正常流程不调用。
// 行 517-522 ExtractTransposeDims 的 oriDimNum!=3 分支通过正常 ExtractNonContiguousDims路由不会触发
// （路由需要输入 3D，if 检查的恰好是 !=3D）。行 562 ExtractTransposeDims B 侧同理。
// 行 594-599 ExtractNormalDims NZ dim<4 在非 3510-DAV_RESV 环境下因 ValidateFormat 拦截 FRACTAL_NZ 格式于 a/out，
// 但可通过 b 的 FRACTAL_NZ 格式覆盖。行 605-610 NZ 对齐校验需要在 NZ 格式下构造形状不匹配，难以精确控制。

//  覆盖 TestSlice 死代码（不调用），保留供参考。

class MatMulV3CoverageTest : public testing::Test {
protected:
    void SetUp() override {}

    // 最小化构造 TilingContext + MatMulV3Tiling，支持 2 输入或 3 输入（bias）
    static optiling::matmul_v3_advanced::MatMulV3Tiling MakeTiling(gert::TilingContextFaker& faker,
                                                                   optiling::MatmulV3CompileInfo* compile_info,
                                                                   std::unique_ptr<gert::TilingData>& tiling_data,
                                                                   std::unique_ptr<gert::ContinuousVector>& ws_holder,
                                                                   gert::KernelRunContextHolder& holder,
                                                                   gert::TilingContext*& tiling_context_out)
    {
        tiling_data = gert::TilingData::CreateCap(2048);
        ws_holder = gert::ContinuousVector::Create<size_t>(4096);
        auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());
        holder = faker.CompileInfo(compile_info).TilingData(tiling_data.get()).Workspace(ws_size).Build();
        tiling_context_out = holder.GetContext<gert::TilingContext>();
        return optiling::matmul_v3_advanced::MatMulV3Tiling(tiling_context_out);
    }
};

TEST_F(MatMulV3CoverageTest, coverage_k_equal_zero_no_bias)
{
    gert::StorageShape x1_shape = {{16, 0}, {16, 0}}; // m=16, k=0
    gert::StorageShape x2_shape = {{0, 16}, {0, 16}}; // k=0, n=16
    std::vector<gert::StorageShape> output_shapes(1, {{16, 16}, {16, 16}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    string compile_info_str =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false,"offset_x":0,"opImplMode":0},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM":32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compile_info_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_str.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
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
    // 显式确保 aicNum 非零 (platform stub 可能返回 0)
    compile_info.aicNum = 32;

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();

    // 直接实例化 MatMulV3KEqZeroTiling（不走 registry，绕过 IsCapable guard）
    optiling::matmul_v3_advanced::MatMulV3Args args;
    args.opName = "coverage_k_equal_zero_no_bias";
    args.isATrans = false;
    args.isBTrans = false;
    args.hasBias = false;
    args.mValue = 16;
    args.kValue = 0;
    args.nValue = 16;
    args.aDtypeSize = sizeof(uint16_t); // fp16
    args.bDtypeSize = sizeof(uint16_t);

    optiling::matmul_v3_advanced::MatMulV3BatchInfo batchInfo;
    args.batchInfo = &batchInfo;

    optiling::MatMulTilingCfg cfg(false, &compile_info, &args);
    optiling::matmul_v3_advanced::MatMulV3KEqZeroTiling tiling(tiling_context, cfg);
    // DoTiling 执行完整流程: GetShapeAttrsInfo/IsCapable/DoOpTiling/PostTiling
    // IsCapable: kValue==0 && !hasBias → true
    auto status = tiling.DoTiling();
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    cout << "===== coverage_k_equal_zero_no_bias: tiling_key=" << tiling_context->GetTilingKey()
         << " block_dim=" << tiling_context->GetBlockDim() << " === " << std::endl;
}

// =============================================================================
// 白盒覆盖：TO_MUL dataCopyMode=false 分支 (matmul_v3_to_mul_tiling.cpp:67-73)
// 条件：isForceGrpAccForFp32=true, m==1, isBTrans=true → dataCopyMode=false
// 覆盖：DoOpTiling 的 else 分支（(k,n) 轴布局计算 + tailMN/baseK/tileNum 计算）
// =============================================================================
TEST_F(MatMulV3CoverageTest, coverage_to_mul_datacopy_false_branch)
{
    // m==1, trans_b=true → dataCopyMode = (1 && !true) || (...) = false
    gert::StorageShape x1_shape = {{1, 4096}, {1, 4096}};   // m=1, k=4096, trans_a=false
    gert::StorageShape x2_shape = {{64, 4096}, {64, 4096}}; // trans_b=true: origin={n,k}
    std::vector<gert::StorageShape> output_shapes(1, {{1, 64}, {1, 64}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    // opImplMode=4 → isForceGrpAccForFp32=true; DT_FLOAT → aDtypeSize=bDtypeSize=4
    string compile_info_str =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true,"offset_x":0,"opImplMode":4},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM":32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compile_info_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_str.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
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
    // 显式确保 aicNum 非零 (platform stub 可能返回 0)
    compile_info.aicNum = 32;

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(4)}})
                 .NodeInputTd(0, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();

    // 直接实例化 MatMulV3ToMulTiling（不走 registry，绕过 IsCapable guard）
    optiling::matmul_v3_advanced::MatMulV3Args args;
    args.opName = "coverage_to_mul_datacopy_false_branch";
    args.isATrans = false;
    args.isBTrans = true;
    args.hasBias = false;
    args.isForceGrpAccForFp32 = true; // opImplMode=4
    args.mValue = 1;
    args.kValue = 4096;
    args.nValue = 64;
    args.aDtypeSize = sizeof(float);
    args.bDtypeSize = sizeof(float);

    optiling::matmul_v3_advanced::MatMulV3BatchInfo batchInfo;
    args.batchInfo = &batchInfo;

    optiling::MatMulTilingCfg cfg(false, &compile_info, &args);
    optiling::matmul_v3_advanced::MatMulV3ToMulTiling tiling(tiling_context, cfg);
    // IsCapable: isForceGrpAccForFp32 && (m==1||n==1) && fp32 → true
    // DoOpTiling: dataCopyMode = (m==1 && !isBTrans) || (n==1 && isATrans) = false → else分支
    auto status = tiling.DoTiling();
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    cout << "===== coverage_to_mul_datacopy_false_branch: tiling_key=" << tiling_context->GetTilingKey()
         << " block_dim=" << tiling_context->GetBlockDim() << " === " << std::endl;
}

// =============================================================================
// 白盒覆盖：TO_MULTI_MUL CalcBasicBlock 第一个while循环 (matmul_v3_to_multi_mul_tiling.cpp:69-76)
// 条件：baseN >= baseM*2 且 nCore < usedCoreNum/2 → 进入第一个 while 循环体
// m=192, n=10000 → baseM=64, baseN=64, mCore=3, nCore=21, baseN=477 >= baseM*2=128, nCore=21<32
// =============================================================================
// 测试 wrapper: 暴露 MatMulV3ToVectorTiling 的 protected 方法
class MatMulV3ToVectorTilingForTest : public optiling::matmul_v3_advanced::MatMulV3ToVectorTiling {
public:
    using optiling::matmul_v3_advanced::MatMulV3ToVectorTiling::CalcBasicBlock;
    using optiling::matmul_v3_advanced::MatMulV3ToVectorTiling::DoOpTiling;
    using optiling::matmul_v3_advanced::MatMulV3ToVectorTiling::MatMulV3ToVectorTiling;
};

TEST_F(MatMulV3CoverageTest, coverage_to_multi_mul_calc_basic_block_first_while)
{
    gert::StorageShape x1_shape = {{192, 4096}, {192, 4096}};     // m=192, k=4096
    gert::StorageShape x2_shape = {{10000, 4096}, {10000, 4096}}; // trans_b: origin={n,k}
    std::vector<gert::StorageShape> output_shapes(1, {{192, 10000}, {192, 10000}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    string compile_info_str =
        R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":true,"offset_x":0,"opImplMode":4},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt": 64},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_l12bt": true, "Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM":32, "vector_core_cnt": 64, "socVersion": "Ascend950" },
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compile_info_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_str.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1800";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3"), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3")->tiling_parse;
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
    // 显式确保 aicNum 非零 (platform stub 可能返回 0)
    compile_info.aicNum = 32;

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(4)}})
                 .NodeInputTd(0, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();

    // 直接实例化 MatMulV3ToVectorTiling（不走 registry，绕过 IsCapable guard）
    optiling::matmul_v3_advanced::MatMulV3Args args;
    args.opName = "coverage_to_multi_mul_calc_basic_block_first_while";
    args.isATrans = false;
    args.isBTrans = true;
    args.hasBias = false;
    args.isForceGrpAccForFp32 = true; // opImplMode=4
    args.mValue = 192;
    args.kValue = 4096;
    args.nValue = 10000;
    args.aDtypeSize = sizeof(float);
    args.bDtypeSize = sizeof(float);

    optiling::matmul_v3_advanced::MatMulV3BatchInfo batchInfo;
    args.batchInfo = &batchInfo;

    optiling::MatMulTilingCfg cfg(false, &compile_info, &args);
    MatMulV3ToVectorTilingForTest tiling(tiling_context, cfg);

    // Step 1: DoTiling 完整流程（IsCapable/DoOpTiling/GetTilingKey/GetTilingData）
    // IsCapable: isForceGrpAccForFp32 && !ATrans && BTrans && !bias && fp32 → true
    auto status = tiling.DoTiling();
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);

    // Step 2: 重置 baseM/baseN/baseK/usedCoreNum 后直接调用 CalcBasicBlock → 进入第一个 while 循环
    // 初始: mCore=3, nCore=157 → mCore<=nCore → baseM=64, nCore=21, baseN=477
    // while: baseN=477 >= baseM*2=128 && nCore=21 < usedCoreNum/2=32 → 执行循环体
    status = tiling.DoOpTiling();
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    tiling.CalcBasicBlock();

    auto tiling_key = tiling_context->GetTilingKey();
    auto block_dim = tiling_context->GetBlockDim();
    cout << "===== coverage_to_multi_mul_calc_basic_block_first_while: tiling_key=" << tiling_key
         << " block_dim=" << block_dim << " === " << std::endl;
}

// =============================================================================
// 白盒覆盖：ScSplitKAl1FullLoad DoTiling+CheckTilingOk (matmul_v3_sc_splitk_al1_fullload_tiling.cpp)
// 基本场景：m=1024, n=4096, k=4096, fp16, !BTrans, !hasBias
// 覆盖：SelectBaseBlock+SearchBaseKForBaseN+CalcPolicyBaseK+SelectL1Steps+AdjustL1Overflow
// =============================================================================
TEST_F(MatMulV3CoverageTest, coverage_sc_splitk_al1_fullload_basic)
{
    optiling::matmul_v3::MatmulV3Args args;
    args.opName = "coverage_sc_splitk";
    args.isATrans = false;
    args.isBTrans = false;
    args.hasBias = false;
    args.mValue = 1024;
    args.nValue = 4096;
    args.kValue = 4096;

    optiling::MatmulV3CompileInfo compileInfo;
    compileInfo.aicNum = 32;
    compileInfo.l1Size = 524288;
    compileInfo.l0ASize = 65536;
    compileInfo.l0BSize = 65536;
    compileInfo.l0CSize = 262144;

    optiling::matmul_v3::MatmulV3RunInfo runInfo;
    constexpr uint64_t fp16Size = sizeof(uint16_t);

    // DoTiling: SelectBaseBlock should succeed with baseM=1024, baseN=512, baseK=32
    bool ok = optiling::matmul_v3::MatmulV3ScSplitKAl1FullLoadTiling::DoTiling("coverage_sc_splitk", args, compileInfo,
                                                                               fp16Size, fp16Size, runInfo);
    ASSERT_TRUE(ok) << "ScSplitKAl1FullLoad DoTiling failed for basic case";

    // CheckTilingOk: all constraints should be satisfied
    bool checkOk = optiling::matmul_v3::MatmulV3ScSplitKAl1FullLoadTiling::CheckTilingOk(
        "coverage_sc_splitk", runInfo, compileInfo, fp16Size, fp16Size);
    ASSERT_TRUE(checkOk) << "ScSplitKAl1FullLoad CheckTilingOk failed for basic case";

    cout << "===== coverage_sc_splitk_al1_fullload_basic: baseN=" << runInfo.baseN << " baseK=" << runInfo.baseK
         << " usedCore=" << runInfo.usedCoreNum << " stepKa=" << runInfo.stepKa << " stepKb=" << runInfo.stepKb
         << " === " << std::endl;
}

// =============================================================================
// 白盒覆盖：ScSplitKAl1FullLoad BTrans k>n 分支
// 覆盖：CalcBkAlignScoreForBaseK + kBTransKgtNMaxBaseN + IsBetterBaseN BTrans分支
// =============================================================================
TEST_F(MatMulV3CoverageTest, coverage_sc_splitk_al1_fullload_btrans)
{
    optiling::matmul_v3::MatmulV3Args args;
    args.opName = "coverage_sc_splitk_btrans";
    args.isATrans = false;
    args.isBTrans = true;
    args.hasBias = false;
    args.mValue = 128;
    args.nValue = 64;
    args.kValue = 4096;

    optiling::MatmulV3CompileInfo compileInfo;
    compileInfo.aicNum = 32;
    compileInfo.l1Size = 524288;
    compileInfo.l0ASize = 65536;
    compileInfo.l0BSize = 65536;
    compileInfo.l0CSize = 262144;

    optiling::matmul_v3::MatmulV3RunInfo runInfo;
    constexpr uint64_t fp16Size = sizeof(uint16_t);

    // isBTrans=true, kValue(4096)>nValue(64) → kBTransKgtNMaxBaseN=128 限制
    bool ok = optiling::matmul_v3::MatmulV3ScSplitKAl1FullLoadTiling::DoTiling(
        "coverage_sc_splitk_btrans", args, compileInfo, fp16Size, fp16Size, runInfo);
    ASSERT_TRUE(ok) << "ScSplitKAl1FullLoad DoTiling failed for BTrans case";

    bool checkOk = optiling::matmul_v3::MatmulV3ScSplitKAl1FullLoadTiling::CheckTilingOk(
        "coverage_sc_splitk_btrans", runInfo, compileInfo, fp16Size, fp16Size);
    ASSERT_TRUE(checkOk) << "ScSplitKAl1FullLoad CheckTilingOk failed for BTrans case";

    cout << "===== coverage_sc_splitk_al1_fullload_btrans: baseN=" << runInfo.baseN << " baseK=" << runInfo.baseK
         << " usedCore=" << runInfo.usedCoreNum << " stepKa=" << runInfo.stepKa << " stepKb=" << runInfo.stepKb
         << " === " << std::endl;
}

// =============================================================================
// 白盒覆盖：ScSplitKAl1FullLoad hasBias 分支
// 覆盖：CalcBiasL1Size + biasL1Size 相关 L1 空间计算
// =============================================================================
TEST_F(MatMulV3CoverageTest, coverage_sc_splitk_al1_fullload_bias)
{
    optiling::matmul_v3::MatmulV3Args args;
    args.opName = "coverage_sc_splitk_bias";
    args.isATrans = false;
    args.isBTrans = false;
    args.hasBias = true;
    args.mValue = 128;
    args.nValue = 4096;
    args.kValue = 4096;

    optiling::MatmulV3CompileInfo compileInfo;
    compileInfo.aicNum = 32;
    compileInfo.l1Size = 524288;
    compileInfo.l0ASize = 65536;
    compileInfo.l0BSize = 65536;
    compileInfo.l0CSize = 262144;

    optiling::matmul_v3::MatmulV3RunInfo runInfo;
    constexpr uint64_t fp16Size = sizeof(uint16_t);

    // hasBias=true → CalcBiasL1Size 计算 biasL1=baseN*4, L1 分配含 bias 预留
    bool ok = optiling::matmul_v3::MatmulV3ScSplitKAl1FullLoadTiling::DoTiling(
        "coverage_sc_splitk_bias", args, compileInfo, fp16Size, fp16Size, runInfo);
    ASSERT_TRUE(ok) << "ScSplitKAl1FullLoad DoTiling failed for hasBias case";

    bool checkOk = optiling::matmul_v3::MatmulV3ScSplitKAl1FullLoadTiling::CheckTilingOk(
        "coverage_sc_splitk_bias", runInfo, compileInfo, fp16Size, fp16Size);
    ASSERT_TRUE(checkOk) << "ScSplitKAl1FullLoad CheckTilingOk failed for hasBias case";

    cout << "===== coverage_sc_splitk_al1_fullload_bias: baseN=" << runInfo.baseN << " baseK=" << runInfo.baseK
         << " usedCore=" << runInfo.usedCoreNum << " stepKa=" << runInfo.stepKa << " stepKb=" << runInfo.stepKb
         << " === " << std::endl;
}

// =============================================================================
// 白盒覆盖：ScSplitKAl1FullLoad CheckTilingOk 负向用例
// 覆盖：stepRelationValid 失败→return false (行598-614)
// =============================================================================
TEST_F(MatMulV3CoverageTest, coverage_sc_splitk_al1_fullload_check_fail)
{
    optiling::matmul_v3::MatmulV3Args args;
    args.opName = "coverage_sc_splitk_check_fail";

    optiling::MatmulV3CompileInfo compileInfo;
    compileInfo.l0ASize = 65536;
    compileInfo.l0BSize = 65536;
    compileInfo.l0CSize = 262144;

    // 默认 MatmulV3RunInfo: depthB1=1, 但 stepN*stepKb*DB_SIZE = 1*1*2 = 2 → 不匹配
    optiling::matmul_v3::MatmulV3RunInfo runInfo;
    runInfo.baseM = 128;
    runInfo.baseN = 256;
    runInfo.baseK = 32;
    runInfo.singleCoreK = 4096;
    runInfo.singleCoreN = 256;
    runInfo.depthA1 = 8;
    runInfo.depthB1 = 1; // 不满足 stepN*stepKb*DB_SIZE
    runInfo.stepKa = 8;
    runInfo.stepKb = 1;
    runInfo.stepN = 1;
    runInfo.usedCoreNum = 1;
    runInfo.dbL0c = 1;

    constexpr uint64_t fp16Size = sizeof(uint16_t);
    bool checkOk = optiling::matmul_v3::MatmulV3ScSplitKAl1FullLoadTiling::CheckTilingOk(
        "coverage_sc_splitk_check_fail", runInfo, compileInfo, fp16Size, fp16Size);
    ASSERT_FALSE(checkOk) << "ScSplitKAl1FullLoad CheckTilingOk should fail for invalid runInfo";
    cout << "===== coverage_sc_splitk_al1_fullload_check_fail: returns false as expected === " << std::endl;
}

// =============================================================================
// 白盒覆盖：matmul_v3_tiling_advanced.cpp 验证/错误路径补全
// =============================================================================

// 覆盖 ValidateDtype invalid dtype (no-bias) → InvalidDtypeErrorMsg 无 bias 分支 (tiling_advanced.cpp:60-73)
// a/b/c 使用 DT_INT8（不在支持列表中），无 bias，触发 ValidateDtype 失败
TEST_F(MatMulV3CoverageTest, coverage_validatedtype_nobias)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    gert::StorageShape x1_shape = {{16, 256}, {16, 256}}; // m=16, k=256
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}}; // k=256, n=64
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // GetArgs 内部执行: ExtractFormat + ExtractDtype + ExtractAttrFlags + GetShape + BaseOpSpecificCheck
    // BaseOpSpecificCheck → ValidateDtype: INT8 not in support list → GRAPH_FAILED (无 bias → 行 60-73)
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ValidateDtype invalid dtype (with bias) → InvalidDtypeErrorMsg hasBias 分支 (tiling_advanced.cpp:46-59)
// a/b/c/bias 使用 DT_INT8，带 bias，触发 ValidateDtype 失败
TEST_F(MatMulV3CoverageTest, coverage_validatedtype_withbias)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    gert::StorageShape x1_shape = {{16, 256}, {16, 256}}; // m=16, k=256
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}}; // k=256, n=64
    gert::StorageShape bias_shape = {{64}, {64}};         // n=64
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(2, DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // CheckArgs → DetectOptionalInputs: hasBias=true; GetArgs 内 ValidateDtype 走 hasBias 分支 → 行 46-59
    ASSERT_EQ(tiling.CheckArgs(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ValidateFormat 非 DAV_RESV 分支 (tiling_advanced.cpp:243-252)
// aFormat = FRACTAL_NZ → GRAPH_FAILED, 不影响 GetArgs 内部 ExtractFormat 读值后 ValidateFormat 失败
TEST_F(MatMulV3CoverageTest, coverage_validateformat_anz)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    gert::StorageShape x1_shape = {{16, 256}, {16, 256}};
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}};
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ) // aFormat=NZ
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // GetArgs 内 ValidateFormat 因 aFormat=NZ 而失败 → GRAPH_FAILED
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ValidateShape: k=0 with bias (tiling_advanced.cpp:267-274)
TEST_F(MatMulV3CoverageTest, coverage_validateshape_kzero_bias)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // k=0, hasBias=true
    gert::StorageShape x1_shape = {{16, 0}, {16, 0}}; // m=16, k=0
    gert::StorageShape x2_shape = {{0, 64}, {0, 64}}; // k=0, n=64
    gert::StorageShape bias_shape = {{64}, {64}};
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // CheckArgs → DetectOptionalInputs: hasBias=true
    ASSERT_EQ(tiling.CheckArgs(), ge::GRAPH_SUCCESS);
    // GetArgs → GetShape → ValidateShape: kValue(0)==kBValue_(0) OK, then kValue==0 && hasBias=true → GRAPH_FAILED
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ValidateShape: m/k/n 超出范围 (tiling_advanced.cpp:277-287)
// m=0 → isValidDimValue(0) = false → GRAPH_FAILED
TEST_F(MatMulV3CoverageTest, coverage_validateshape_mkn_invalid)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // kBValue_ 将等于 args_.kValue，但 mValue=0 导致 isValidDimValue 失败
    gert::StorageShape x1_shape = {{0, 256}, {0, 256}}; // m=0, k=256
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}};
    std::vector<gert::StorageShape> output_shapes(1, {{0, 64}, {0, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // GetArgs → GetShape → ValidateShape: mValue=0 → isValidDimValue(0)=false → GRAPH_FAILED
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ValidateShape: cDimNum < 2 (tiling_advanced.cpp:290-295)
TEST_F(MatMulV3CoverageTest, coverage_validateshape_cdim_lt2)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // 输出 shape 1D: cDimNum=1 < 2 → GRAPH_FAILED
    gert::StorageShape x1_shape = {{16, 256}, {16, 256}};           // m=16, k=256
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}};           // k=256, n=64
    std::vector<gert::StorageShape> output_shapes(1, {{64}, {64}}); // 1D output
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // GetArgs → GetShape: ExtractMKN succeeds (ND 2D shapes), then ValidateShape: cDimNum=1 < 2 → GRAPH_FAILED
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ValidateBias: biasValue != nOriValue (tiling_advanced.cpp:308-316)
TEST_F(MatMulV3CoverageTest, coverage_validatebias_mismatch)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // c shape = {16, 64} → nOriValue=64
    // bias shape = {32}  → biasValue=32 ≠ 64
    gert::StorageShape x1_shape = {{16, 256}, {16, 256}};
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}};
    gert::StorageShape bias_shape = {{32}, {32}}; // biasValue=32 ≠ nOriValue=64
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes({&x1_shape, &x2_shape, &bias_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // CheckArgs → DetectOptionalInputs: hasBias=true
    ASSERT_EQ(tiling.CheckArgs(), ge::GRAPH_SUCCESS);
    // GetArgs: GetShape OK (valid shapes), BaseOpSpecificCheck: ValidateOpSpecific OK,
    // ValidateBias: biasValue(32)!=nOriValue(64) → GRAPH_FAILED
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ValidateOpSpecific: shape dims not 2 (tiling_advanced.cpp:361-369)
// MatMulV3 传入 3D shape → isMatrix 检查失败
TEST_F(MatMulV3CoverageTest, coverage_validateopspecific_3d)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // 3D input shapes for MatMulV3 → 非 BatchMatMulV3 → isMatrix 要求 2D → 失败
    gert::StorageShape x1_shape = {{2, 16, 256}, {2, 16, 256}}; // 3D
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}};       // 2D
    std::vector<gert::StorageShape> output_shapes(1, {{2, 16, 64}, {2, 16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // GetShape 对于 3D input a 仍可能成功（ExtractMKN 提取 batch 2 的 M=16），但 ValidateOpSpecific 失败
    // isSelfSlice_=false → isMatrix requires 2D → 3D fails
    ASSERT_EQ(tiling.GetArgs(), ge::GRAPH_FAILED);
}

// 覆盖 ExtractSliceDims: isATrans error (tiling_advanced.cpp:490-497)
// 通过 view a (origin 2D + storage 1D) + b 2D → isASliceNonContiguous
// trans_a=true → ExtractSliceDims 返回 GRAPH_FAILED
// 同时覆盖 ExtractNonContiguousDims 错误传播 (行 545-547)
TEST_F(MatMulV3CoverageTest, coverage_extractslice_atrans)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // view a: origin {8, 16} (2D), storage {128} (1D) → isANonContiguous
    // b: origin {16, 32} (2D), storage {16, 32} (2D) → mat2DimNum=2
    // → isASliceNonContiguous → ExtractSliceDims → isATrans=true → GRAPH_FAILED
    gert::StorageShape x1_shape = {{8, 16}, {128}}; // origin 2D, storage 1D (view)
    gert::StorageShape x2_shape = {{16, 32}, {16, 32}};
    gert::TensorV2 x1Tensor(x1_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);
    gert::TensorV2 x2Tensor(x2_shape, {ge::FORMAT_ND, ge::FORMAT_ND, ExpandDimsType()}, TensorPlacement::kOnHost,
                            ge::DT_FLOAT16, nullptr, nullptr);

    std::vector<gert::StorageShape> output_shapes(1, {{8, 32}, {8, 32}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];
    std::vector<gert::TensorV2*> inputTensors = {&x1Tensor, &x2Tensor};

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .IrInstanceNum({1, 1}, {1})
                 .InputTensors(inputTensors)
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(true)}, // trans_a=true
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    // 需要手动设置 aFormat/bFormat（input shapes 未调用 InputTd，format 默认为 ND）
    tiling.ExtractFormat();
    tiling.ExtractDtype();
    tiling.ExtractTranspose();
    // ExtractMKN → ExtractNonContiguousDims → isASliceNonContiguous → ExtractSliceDims → isATrans → fail
    ASSERT_EQ(tiling.ExtractMKN(), ge::GRAPH_FAILED);
}

// 覆盖 ExtractNormalDims ND dimNum < 2 for 'a' (tiling_advanced.cpp:553-557 + 584-591 for 'a')
// a storage 1D (ND format, dimNum=1 < 2) → ExtractNormalDims 返回 GRAPH_FAILED
TEST_F(MatMulV3CoverageTest, coverage_extractnormal_a_1d)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // a: origin {16, 256} (2D) 但 storage {16} (1D) → dimNum=1 < 2 ND → fail
    // b: origin {256, 64} (2D)
    // isANonContiguous=false (InputIsView false with InputShapes) → 走 normal dim 提取
    gert::StorageShape x1_shape = {{16, 256}, {16}}; // storage 1D!
    gert::StorageShape x2_shape = {{256, 64}, {256, 64}};
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    tiling.ExtractFormat();
    tiling.ExtractDtype();
    tiling.ExtractTranspose();
    // ExtractNonContiguousDims: !isANonContiguous → normal dim for 'a' → ExtractNormalDims fails (dimNum<2)
    ASSERT_EQ(tiling.ExtractMKN(), ge::GRAPH_FAILED);
}

// 覆盖 ExtractNormalDims ND dimNum < 2 for 'b' (tiling_advanced.cpp:565-569 + 584-591 for 'b')
// b storage 1D (ND format, dimNum=1 < 2) → ExtractNormalDims 返回 GRAPH_FAILED
TEST_F(MatMulV3CoverageTest, coverage_extractnormal_b_1d)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // a: origin {16, 256} (2D)
    // b: origin {256, 64} (2D) 但 storage {256} (1D) → dimNum=1 < 2 ND → fail
    gert::StorageShape x1_shape = {{16, 256}, {16, 256}};
    gert::StorageShape x2_shape = {{256, 64}, {256}}; // storage 1D!
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    tiling.ExtractFormat();
    tiling.ExtractDtype();
    tiling.ExtractTranspose();
    // a side normal OK, b side → ExtractNormalDims fails (dimNum<2)
    ASSERT_EQ(tiling.ExtractMKN(), ge::GRAPH_FAILED);
}

// 覆盖 ExtractNormalDims NZ dimNum < 4 for 'b' (tiling_advanced.cpp:565-569 + 593-600 for 'b')
// b storage format FRACTAL_NZ + 3D (dimNum=3 < 4) → ExtractNormalDims fails
TEST_F(MatMulV3CoverageTest, coverage_extractnormal_b_nz_dim3)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // a ND: origin {16, 256}
    // b NZ: origin {256, 64} (2D) 但 storage 3D FRACTAL_NZ → dimNum=3 < 4 → fail
    gert::StorageShape x1_shape = {{16, 256}, {16, 256}};
    gert::StorageShape x2_shape = {{256, 64}, {4, 16, 16}}; // 3D storage for NZ format
    std::vector<gert::StorageShape> output_shapes(1, {{16, 64}, {16, 64}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ) // b NZ
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    tiling.ExtractFormat();
    tiling.ExtractDtype();
    tiling.ExtractTranspose();
    // a side normal OK, b side → ExtractNormalDims with NZ format, dimNum=3 < 4 → fail
    ASSERT_EQ(tiling.ExtractMKN(), ge::GRAPH_FAILED);
}

// 覆盖 ExtractNormalDims NZ 对齐不匹配 for 'b' (tiling_advanced.cpp:565-569 + 603-611)
// b storage format NZ + 4D 但 ceilAlign(oriN,16) != storageShape0 或 ceilAlign(oriK,32) != storageShape1
TEST_F(MatMulV3CoverageTest, coverage_extractnormal_b_nz_alignment)
{
    optiling::MatmulV3CompileInfo compile_info;
    compile_info.npuArch = NpuArch::DAV_3510;

    // b origin: {9, 40}  → oriN=9, oriK=40
    //   ceilAlign(9, 16) = 16
    //   ceilAlign(40, 32) = 64  (BLOCK_BYTE_SIZE=32 / dtypeSize=2 = 16, wait let me check)
    // b storage NZ 4D: {1, 1, 16, 16} → storageShape0 = storage[1]*storage[2] = 1*16 = 16
    //   storageShape1 = storage[0]*storage[3] = 1*16 = 16
    //  ceilAlign(9, 16) = 16 == storageShape0 = 16 ✓
    //  ceilAlign(40, 16) = 40 != storageShape1 = 16 ✗ → fail
    // Note: BLOCK_BYTE_SIZE = 32 (from basic_block.h or similar), dtypeSize=2 for fp16
    // → BLOCK_BYTE_SIZE / dtypeSize = 32/2 = 16
    gert::StorageShape x1_shape = {{16, 40}, {16, 40}};      // m=16, k=40
    gert::StorageShape x2_shape = {{9, 40}, {1, 1, 16, 16}}; // origin {n,k} = {9,40}, storage 4D NZ
    std::vector<gert::StorageShape> output_shapes(1, {{16, 9}, {16, 9}});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType("MatMulV3")
                 .NodeIoNum(2, 1)
                 .IrInstanceNum({1, 1})
                 .InputShapes({&x1_shape, &x2_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                             {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                             {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ) // b NZ
                 .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                 .CompileInfo(&compile_info)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    optiling::matmul_v3_advanced::MatMulV3Tiling tiling(tiling_context);
    ASSERT_EQ(tiling.InitContext(), ge::GRAPH_SUCCESS);
    tiling.ExtractFormat();
    tiling.ExtractDtype();
    tiling.ExtractTranspose();
    // b side → ExtractNormalDims with NZ format, alignment mismatch → fail
    ASSERT_EQ(tiling.ExtractMKN(), ge::GRAPH_FAILED);
}

} // namespace
