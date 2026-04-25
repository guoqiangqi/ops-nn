/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_backprop_input_v2_ascend950_kb.cpp
 * \brief Ascend950 知识库 UT 用例，基于 config/ascend950/runtime_kb.json 参数生成
 */
#include <fstream>
#include <iostream>
#include <vector>
#include <thread>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "graph/graph.h"
#define private public
#define protected public
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_faker.h"
#include "../../../../common/op_host/op_tiling/platform_util.h"
#include "test_cube_util.h"

#define SUCCESS 0

using namespace std;
using namespace ge;

namespace {
extern std::string GetTestSuiteName();
extern std::string GetTestCaseName();

struct Conv3DBpInputV2TilingTestParam {
    string case_name;
    string soc_version;
    string short_soc_version;
    string compile_info;
    string dtype;

    std::initializer_list<int64_t> input_size;
    std::initializer_list<int64_t> filter_ori_shape;
    std::initializer_list<int64_t> filter_shape;
    std::initializer_list<int64_t> out_backprop_ori_shape;
    std::initializer_list<int64_t> out_backprop_shape;
    std::initializer_list<int64_t> y_ori_shape;
    std::initializer_list<int64_t> y_shape;

    ge::Format input_size_format;
    ge::Format filter_ori_format;
    ge::Format filter_format;
    ge::Format out_backprop_ori_format;
    ge::Format out_backprop_format;
    ge::Format y_ori_format;
    ge::Format y_format;

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups;
    std::string data_format;
    bool enable_hf32;
    std::string padding;
    int64_t _op_impl_mode_enum;

    bool parse_result;
    bool tiling_result;

    uint32_t block_dim;
    uint64_t tiling_key;
    std::string tiling_data;
    std::string tiling_data_in_repo;
};

class Conv3DBackpropInputV2TilingRunTime950KB : public testing::TestWithParam<Conv3DBpInputV2TilingTestParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "Conv3DBackpropInputV2TilingRunTime950KB SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "Conv3DBackpropInputV2TilingRunTime950KB TearDown" << std::endl;
    }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;

    uint32_t startField = 0;
    uint32_t endField = 8 * sizeof(int32_t);
    for (size_t i = startField; i < endField; i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    startField = endField;
    endField += 12 * sizeof(uint8_t);
    for (size_t i = startField; i < endField; i += sizeof(uint8_t)) {
        result += std::to_string((reinterpret_cast<const uint8_t*>(tiling_data->GetData())[i / sizeof(uint8_t)]));
        result += " ";
    }

    startField = endField;
    endField = tiling_data->GetDataSize();
    for (size_t i = startField; i < endField; i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    return result;
}

static void TestOneParamCase(const Conv3DBpInputV2TilingTestParam& param)
{
    std::cout << "run case " << param.case_name << std::endl;

    gert::StorageShape input_size = {param.input_size, param.input_size};
    gert::StorageShape filter_shape = {param.filter_ori_shape, param.filter_shape};
    gert::StorageShape out_backprop_shape = {param.out_backprop_ori_shape, param.out_backprop_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_ori_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(1);

    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compile_info;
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
    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    map<string, string> soc_version_infos = {
        {"SoC_version", param.soc_version}, {"Short_SoC_version", param.short_soc_version}};
    map<string, string> npuarchs = {{"SoC_version", param.soc_version}, {"Short_SoC_version", param.soc_version},
                                    {"NpuArch", param.short_soc_version}};

    std::string op_type("Conv3DBackpropInputV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    ASSERT_NE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo(), nullptr);

    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", npuarchs);
    if (param.parse_result) {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_FAILED);
        return;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto test_dtype = ge::DT_FLOAT16;
    if (param.dtype == "bfloat16") {
        test_dtype = ge::DT_BF16;
    } else if (param.dtype == "float32") {
        test_dtype = ge::DT_FLOAT;
    } else if (param.dtype == "hifloat8") {
        test_dtype = ge::DT_HIFLOAT8;
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_size, &filter_shape, &out_backprop_shape})
                      .OutputShapes(output_shapes_ref)
                      .PlatformInfo(reinterpret_cast<void*>(&platform_info))
                      .NodeAttrs(
                          {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                           {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
                           {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilations)},
                           {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groups)},
                           {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.data_format)},
                           {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(param.enable_hf32)},
                           {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(param.padding)},
                           {"_op_impl_mode_enum", Ops::NN::AnyValue::CreateFrom<int64_t>(param._op_impl_mode_enum)}})
                      .NodeInputTd(0, test_dtype, param.input_size_format, param.input_size_format)
                      .NodeInputTd(1, test_dtype, param.filter_ori_format, param.filter_format)
                      .NodeInputTd(2, test_dtype, param.out_backprop_ori_format, param.out_backprop_format)
                      .NodeOutputTd(0, test_dtype, param.y_ori_format, param.y_format)
                      .CompileInfo(&compile_info)
                      .Workspace(workspace)
                      .TilingData(tiling_data.get())
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();

    if (param.tiling_result) {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
        return;
    }
    auto tiling_key = tiling_context->GetOutputPointer<uint64_t>(0);
    auto block_dim = tiling_context->GetOutputPointer<uint32_t>(1);
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::cout << ">>>>>tilingData<<<<<" << tiling_data_result << std::endl;
    ASSERT_EQ(*tiling_key, param.tiling_key);
    ASSERT_EQ(*block_dim, param.block_dim);
    ASSERT_EQ(tiling_data_result, param.tiling_data);
}

const string COMPILE_INFO_STR_950 = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                          "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                          })";

Conv3DBpInputV2TilingTestParam cases_params_950_kb[] = {
{"conv3d_dx_ascend950_kb_case1_9589_fp32_batch64_cin128_cout256_k5x5_s2x2",
      "Ascend950",
      "Ascend950",
      COMPILE_INFO_STR_950,
      "float32",
      {5},
      {256, 128, 1, 5, 5},
      {256, 128, 1, 5, 5},
      {64, 256, 1, 16, 16},
      {64, 256, 1, 16, 16},
      {64, 128, 1, 32, 32},
      {64, 128, 1, 32, 32},
      ge::FORMAT_ND,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      {1, 1, 1, 2, 2},
      {0, 0, 1, 2, 1, 2},
      {1, 1, 1, 1, 1},
      1,
      "NCDHW",
      1,
      "",
      0,
      true,
      true,
      32,
      16777218,
      "1 1 1 1 1 1 32 0 2 2 2 2 2 1 8 3 3 1 1 0 256 64 128 256 128 256 32 16 32 8 1 16 16 1 32 32 1 5 5 1 1 1 2 2 0 0 1 2 1 2 0 3 2 3 2 1 1 1 1 256 128 1 256 8 128 45 45 1 1 0 256 0 0 0 0 1 ",
      ""},
{"conv3d_dx_ascend950_kb_case2_9589_fp32_batch64_cin32_cout128_k5x5_s2x2",
      "Ascend950",
      "Ascend950",
      COMPILE_INFO_STR_950,
      "float32",
      {5},
      {128, 32, 1, 5, 5},
      {128, 32, 1, 5, 5},
      {64, 128, 1, 32, 32},
      {64, 128, 1, 32, 32},
      {64, 32, 1, 64, 64},
      {64, 32, 1, 64, 64},
      ge::FORMAT_ND,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      {1, 1, 1, 2, 2},
      {0, 0, 1, 2, 1, 2},
      {1, 1, 1, 1, 1},
      1,
      "NCDHW",
      1,
      "",
      0,
      true,
      true,
      32,
      16777218,
      "1 1 1 1 1 1 32 0 2 2 2 2 2 1 8 3 3 1 1 0 256 64 32 128 32 128 16 4 16 2 1 32 32 1 64 64 1 5 5 1 1 1 2 2 0 0 1 2 1 2 0 3 2 3 2 1 1 1 1 128 32 1 1024 8 32 54 54 1 1 0 1024 0 0 0 0 1 ",
      ""},
{"conv3d_dx_ascend950_kb_case1_958b_fp32_batch64_cin128_cout256_k5x5_s2x2",
      "Ascend950",
      "Ascend950",
      COMPILE_INFO_STR_950,
      "float32",
      {5},
      {256, 128, 1, 5, 5},
      {256, 128, 1, 5, 5},
      {64, 256, 1, 16, 16},
      {64, 256, 1, 16, 16},
      {64, 128, 1, 32, 32},
      {64, 128, 1, 32, 32},
      ge::FORMAT_ND,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      {1, 1, 1, 2, 2},
      {0, 0, 1, 2, 1, 2},
      {1, 1, 1, 1, 1},
      1,
      "NCDHW",
      1,
      "",
      0,
      true,
      true,
      32,
      16777218,
      "1 1 1 1 1 1 32 0 2 2 2 2 2 1 8 3 3 1 1 0 256 64 128 256 128 256 32 16 32 8 1 16 16 1 32 32 1 5 5 1 1 1 2 2 0 0 1 2 1 2 0 3 2 3 2 1 1 1 1 256 128 1 256 8 128 45 45 1 1 0 256 0 0 0 0 1 ",
      ""},
{"conv3d_dx_ascend950_kb_case2_958b_fp32_batch64_cin32_cout128_k5x5_s2x2",
      "Ascend950",
      "Ascend950",
      COMPILE_INFO_STR_950,
      "float32",
      {5},
      {128, 32, 1, 5, 5},
      {128, 32, 1, 5, 5},
      {64, 128, 1, 32, 32},
      {64, 128, 1, 32, 32},
      {64, 32, 1, 64, 64},
      {64, 32, 1, 64, 64},
      ge::FORMAT_ND,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      ge::FORMAT_NCDHW,
      {1, 1, 1, 2, 2},
      {0, 0, 1, 2, 1, 2},
      {1, 1, 1, 1, 1},
      1,
      "NCDHW",
      1,
      "",
      0,
      true,
      true,
      32,
      16777218,
      "1 1 1 1 1 1 32 0 2 2 2 2 2 1 8 3 3 1 1 0 256 64 32 128 32 128 16 4 16 2 1 32 32 1 64 64 1 5 5 1 1 1 2 2 0 0 1 2 1 2 0 3 2 3 2 1 1 1 1 128 32 1 1024 8 32 54 54 1 1 0 1024 0 0 0 0 1 ",
      ""},
};

static void ThreadFunc(
    const Conv3DBpInputV2TilingTestParam* params, size_t testcase_num, size_t thread_idx, size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const Conv3DBpInputV2TilingTestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

TEST_F(Conv3DBackpropInputV2TilingRunTime950KB, general_cases_params_multi_thread)
{
    TestMultiThread(cases_params_950_kb, sizeof(cases_params_950_kb) / sizeof(Conv3DBpInputV2TilingTestParam), 2);
}

TEST_P(Conv3DBackpropInputV2TilingRunTime950KB, general_cases)
{
    TestOneParamCase(GetParam());
}

INSTANTIATE_TEST_CASE_P(
    CONV3DDX_cases_params_950_kb, Conv3DBackpropInputV2TilingRunTime950KB, testing::ValuesIn(cases_params_950_kb));

} // namespace