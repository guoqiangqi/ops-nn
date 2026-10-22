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
 * \file test_dynamic_rnn_tiling.cpp
 * \brief
 */
#include <fstream>
#include <iostream>
#include <vector>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "array_ops.h"
#include "graph/graph.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_info.h"

using namespace std;
using namespace ge;
using namespace op;

namespace optiling {

class CompileInfoBase;
using CompileInfoPtr = std::shared_ptr<CompileInfoBase>;

class CompileInfoBase {
public:
    CompileInfoBase() {}
    virtual ~CompileInfoBase() {}
};

struct DynamicRnnCompileInfo : public optiling::CompileInfoBase {
    std::vector<std::vector<int64_t>> tuneShapeList;
};
} // namespace optiling

struct DynamicRNNTilingTestParam {
    string case_name;
    string compile_info;

    std::initializer_list<int64_t> x_shape;
    std::initializer_list<int64_t> w_shape;
    std::initializer_list<int64_t> b_shape;
    std::initializer_list<int64_t> init_shape;
    std::initializer_list<int64_t> y_shape;

    ge::Format x_format;
    ge::Format w_format;
    ge::Format b_format;
    ge::Format y_format;

    ge::DataType x_dtype;
    ge::DataType w_dtype;
    ge::DataType b_dtype;
    ge::DataType y_dtype;

    // attr
    string cell_type;
    string direction;
    int cell_depth;
    bool use_peephole;
    float keep_prob;
    float cell_clip;
    int num_proj;
    bool time_major;
    string activation;
    float forget_bias;
    string gate_order;
    bool is_training;

    bool isInithc;
    bool isSeqLength;

    bool parse_result;
    bool tiling_result;

    // output
    // uint32_t block_dim;
    // uint64_t tiling_key;
    // std::string tiling_data;
};

class DynamicRNNTilingRunTime2 : public testing::TestWithParam<DynamicRNNTilingTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "DynamicRNNTilingTestParam SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DynamicRNNTilingTestParam TearDown" << std::endl; }
};

class DynamicRNNTilingRunTime22 : public testing::TestWithParam<DynamicRNNTilingTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "DynamicRNNTilingTestParam SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DynamicRNNTilingTestParam TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    return result;
}

static std::unique_ptr<uint8_t[]> InitListIntAttr(const std::vector<int32_t>& list_int_attr)
{
    auto attr_ptr = gert::ContinuousVector::Create<int32_t>(list_int_attr.size());
    auto attr = reinterpret_cast<gert::ContinuousVector*>(attr_ptr.get());
    size_t copy_size = list_int_attr.size() * sizeof(int32_t);
    (void)memcpy_s(attr->MutableData(), copy_size, list_int_attr.data(), copy_size);
    return attr_ptr;
}

void RNNTest(DynamicRNNTilingTestParam param)
{
    std::cout << "run case " << param.case_name << std::endl;

    gert::StorageShape x_shape = {param.x_shape, param.x_shape};
    gert::StorageShape w_shape = {param.w_shape, param.w_shape};
    gert::StorageShape b_shape = {param.b_shape, param.b_shape};
    gert::StorageShape seq_shape = {param.y_shape, param.y_shape};
    gert::StorageShape h0_shape = {param.init_shape, param.init_shape};
    gert::StorageShape c0_shape = {param.init_shape, param.init_shape};
    std::vector<gert::StorageShape> output_shapes(8, {param.y_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(8);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }
    std::cout << "myPring \n { ";
    bool is_first = true;
    for (const auto& elem : param.x_shape) {
        if (!is_first) {
            std::cout << ", ";
        }
        std::cout << elem;
        is_first = false;
    }
    std::cout << " }" << std::endl;

    fe::PlatFormInfos platform_info;
    optiling::DynamicRnnCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(param.compile_info.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics);

    std::string op_type("DynamicRNN");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());

    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    if (param.parse_result) {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
        return;
    }

    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(1024 * 1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(6, 8)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&x_shape, &w_shape, &b_shape, &seq_shape, &h0_shape, &c0_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({
                          {"cell_type", Ops::NN::AnyValue::CreateFrom<std::string>(param.cell_type)},
                          {"direction", Ops::NN::AnyValue::CreateFrom<std::string>(param.direction)},
                          {"cell_depth", Ops::NN::AnyValue::CreateFrom<int64_t>(param.cell_depth)},
                          {"use_peephole", Ops::NN::AnyValue::CreateFrom<bool>(param.use_peephole)},
                          {"keep_prob", Ops::NN::AnyValue::CreateFrom<float>(param.keep_prob)},
                          {"cell_clip", Ops::NN::AnyValue::CreateFrom<float>(param.cell_clip)},
                          {"num_proj", Ops::NN::AnyValue::CreateFrom<int64_t>(param.num_proj)},
                          {"time_major", Ops::NN::AnyValue::CreateFrom<bool>(param.time_major)},
                          {"activation", Ops::NN::AnyValue::CreateFrom<std::string>(param.activation)},
                          {"forget_bias", Ops::NN::AnyValue::CreateFrom<float>(param.forget_bias)},
                          {"gate_order", Ops::NN::AnyValue::CreateFrom<std::string>(param.gate_order)},
                          {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(param.is_training)},
                      })
                      .NodeInputTd(0, ge::DT_FLOAT, param.x_format, param.x_format)
                      .NodeInputTd(1, ge::DT_FLOAT, param.w_format, param.w_format)
                      .NodeInputTd(2, ge::DT_FLOAT, param.b_format, param.b_format)
                      .NodeInputTd(3, ge::DT_FLOAT, param.b_format, param.b_format)
                      .NodeInputTd(4, ge::DT_FLOAT, param.b_format, param.b_format)
                      .NodeInputTd(5, ge::DT_FLOAT, param.b_format, param.b_format)
                      .NodeOutputTd(0, ge::DT_FLOAT, param.y_format, param.y_format)
                      .NodeOutputTd(1, ge::DT_FLOAT, param.y_format, param.y_format)
                      .NodeOutputTd(2, ge::DT_FLOAT, param.y_format, param.y_format)
                      .NodeOutputTd(3, ge::DT_FLOAT, param.y_format, param.y_format)
                      .NodeOutputTd(4, ge::DT_FLOAT, param.y_format, param.y_format)
                      .NodeOutputTd(5, ge::DT_FLOAT, param.y_format, param.y_format)
                      .NodeOutputTd(6, ge::DT_FLOAT, param.y_format, param.y_format)
                      .NodeOutputTd(7, ge::DT_FLOAT, param.y_format, param.y_format)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(tiling_data.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_TRUE(tiling_context->GetPlatformInfo()->Init());

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    if (param.tiling_result) {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
        return;
    }
}

TEST_P(DynamicRNNTilingRunTime2, general_cases)
{
    DynamicRNNTilingTestParam param = GetParam();
    RNNTest(param);
}

TEST_P(DynamicRNNTilingRunTime22, general_cases2)
{
    DynamicRNNTilingTestParam param = GetParam();
    RNNTest(param);
}

static DynamicRNNTilingTestParam general_cases_params[] = {{
    "DynamicRNN_fuzz_test1",
    R"({"_pattern": "MatMul", "format_a": "FRACTAL_NZ", "format_b": "FRACTAL_NZ", "dynamic_mode":"dynamic_mknb",
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 24},
        "repo_seeds": {}, "repo_range": {}, "attrs":{"transpose_a": false, "transpose_b": false},
        "binary_attrs":{"bias_flag":false,"nd_flag":false, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":33554432},"binary_mode_flag":true,
        "block_dim": {"133124": 32}, "correct_range_flag":null,
        "_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]},
        "_custom_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]}, "_normal_vars":{"133124":[]},
        "_attr_vars":{"133124":[]}})",
    {2, 16, 16},
    {32, 64},
    {64},
    {1, 16, 16},
    {2, 16, 16},
    ge::FORMAT_ND,
    ge::FORMAT_ND,
    ge::FORMAT_ND,
    ge::FORMAT_ND,
    ge::DT_FLOAT,
    ge::DT_FLOAT,
    ge::DT_FLOAT,
    ge::DT_FLOAT,
    "LSTM",
    "UNIDIRECTIONAL",
    1,
    false,
    1.0,
    -1.0,
    0,
    true,
    "tanh",
    0.0,
    "ifjo",
    true,
    true,
    false,
    true,
    true,

}};

static DynamicRNNTilingTestParam general_cases_params2[] = {{
    "DynamicRNN_fuzz_test2",
    R"({"_pattern": "MatMul", "format_a": "FRACTAL_NZ", "format_b": "FRACTAL_NZ", "dynamic_mode":"dynamic_mknb",
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 24},
        "repo_seeds": {}, "repo_range": {}, "attrs":{"transpose_a": false, "transpose_b": false},
        "binary_attrs":{"bias_flag":false,"nd_flag":false, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":33554432},"binary_mode_flag":true,
        "block_dim": {"133124": 32}, "correct_range_flag":null,
        "_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]},
        "_custom_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]}, "_normal_vars":{"133124":[]},
        "_attr_vars":{"133124":[]}, "vars":{"tune_shape_list":[[2,256,3]]}})",
    {2, 16, 16},
    {32, 64},
    {64},
    {1, 16, 16},
    {2, 16, 16},
    ge::FORMAT_ND,
    ge::FORMAT_ND,
    ge::FORMAT_ND,
    ge::FORMAT_ND,
    ge::DT_FLOAT,
    ge::DT_FLOAT,
    ge::DT_FLOAT,
    ge::DT_FLOAT,
    "LSTM",
    "UNIDIRECTIONAL",
    1,
    false,
    1.0,
    -1.0,
    0,
    true,
    "tanh",
    0.0,
    "ifjo",
    true,
    true,
    false,
    true,
    true,

}};

INSTANTIATE_TEST_CASE_P(DynamicRNN, DynamicRNNTilingRunTime2, testing::ValuesIn(general_cases_params));
INSTANTIATE_TEST_CASE_P(DynamicRNN, DynamicRNNTilingRunTime22, testing::ValuesIn(general_cases_params2));

// ===========================================================================
// 错误码整改负向用例（op_host tiling 层）
//
// 整改点：dynamic_rnn_tiling.cpp 的秩/值校验由泛化内部码改为正式码——
//   * x 秩 != 3            -> OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON，EZ0012
//   * attr num_proj != 0   -> OP_LOGE_FOR_INVALID_VALUE_WITH_REASON，  EZ0026
//   * attr direction 非法  -> OP_LOGE_FOR_INVALID_VALUE_WITH_REASON，  EZ0026
//   公开行为不变：tiling 返回 ge::GRAPH_FAILED（不产生 EZ9999/EZ9903）。
//
// 断言语义：本仓算子 host UT 未提供 ErrorManager 取码接口（全仓算子 UT 无
//   GetErrMgrErrorMessage 用法，仅 opbase 自测使用），故此处通过内建
//   RNNTest(param) 的 param.tiling_result=false 断言 ge::GRAPH_FAILED；
//   期望的正式码由用例名/注释承载，其实际 ErrorManager 输出由集成/日志捕获
//   测试承接。
//
// 触发路由：compile_info 中 Intrinsic_fix_pipe_l0c2out=true 命中 910B/C
//   AscendC 分支，TilingWithAscendC 依次 CheckParamsShape -> CheckParamsDtype
//   -> CheckAttr(CheckAttrOps->CheckAttrTiling) -> GetOpInfo，故上述负向输入
//   均为该路由下的首个失败点（首错唯一）。
// ===========================================================================
namespace {
// 合法 shape 基线（对应 910B/C AscendC 分支）
static std::initializer_list<int64_t> kNegBaseXShape = {2, 16, 16};
static std::initializer_list<int64_t> kNegBaseWShape = {32, 64};
static std::initializer_list<int64_t> kNegBaseBShape = {64};
static std::initializer_list<int64_t> kNegBaseInitShape = {1, 16, 16};
static std::initializer_list<int64_t> kNegBaseYShape = {2, 16, 16};
// 非法 x 形状：秩 = 4（应为 3）
static std::initializer_list<int64_t> kNegBadRankXShape = {2, 16, 16, 4};

static const char* kNegBaseCompileInfo =
    R"({"_pattern": "MatMul", "format_a": "FRACTAL_NZ", "format_b": "FRACTAL_NZ", "dynamic_mode":"dynamic_mknb",
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 24},
        "repo_seeds": {}, "repo_range": {}, "attrs":{"transpose_a": false, "transpose_b": false},
        "binary_attrs":{"bias_flag":false,"nd_flag":false, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":33554432},"binary_mode_flag":true,
        "block_dim": {"133124": 32}, "correct_range_flag":null,
        "_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]},
        "_custom_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]}, "_normal_vars":{"133124":[]},
        "_attr_vars":{"133124":[]}})";

// 非 AscendC 分支（Intrinsic_fix_pipe_l0c2out=false）下的 compile_info 构造：
// 以 general_cases_params2 的合法结构为底，仅替换 vars.tune_shape_list。
// 该分支下 TilingPrepareForDynamicRNN 会真正解析 vars.tune_shape_list 并填入 compileInfo。
static std::string MakeNegNonAscendCCompileInfo(const std::string& tuneShapeListJson)
{
    std::string prefix =
        R"({"_pattern": "MatMul", "format_a": "FRACTAL_NZ", "format_b": "FRACTAL_NZ", "dynamic_mode":"dynamic_mknb",
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 24},
        "repo_seeds": {}, "repo_range": {}, "attrs":{"transpose_a": false, "transpose_b": false},
        "binary_attrs":{"bias_flag":false,"nd_flag":false, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":33554432},"binary_mode_flag":true,
        "block_dim": {"133124": 32}, "correct_range_flag":null,
        "_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]},
        "_custom_vars":{"133124":["m", "k", "n", "batch_single_core", "m_single_core", "n_single_core", "batch_dim",
        "n_dim", "m_dim", "m_al1", "n_bl1", "cub_n1", "m_l0", "k_l0", "n_ub_l0_time", "kal0_factor", "kbl0_factor",
        "kal1_factor", "kbl1_factor", "kal1_16", "kbl1_16", "kl1_times", "batch"]}, "_normal_vars":{"133124":[]},
        "_attr_vars":{"133124":[]}, "vars":{"tune_shape_list":)";
    return prefix + tuneShapeListJson + "}}";
}

// 构造一组“合法”基线参数；负向用例在此基础上仅改坏一个因子
static DynamicRNNTilingTestParam MakeValidTilingParam()
{
    DynamicRNNTilingTestParam p;
    p.case_name = "valid_base";
    p.compile_info = kNegBaseCompileInfo;

    p.x_shape = kNegBaseXShape;
    p.w_shape = kNegBaseWShape;
    p.b_shape = kNegBaseBShape;
    p.init_shape = kNegBaseInitShape;
    p.y_shape = kNegBaseYShape;

    p.x_format = ge::FORMAT_ND;
    p.w_format = ge::FORMAT_ND;
    p.b_format = ge::FORMAT_ND;
    p.y_format = ge::FORMAT_ND;

    p.x_dtype = ge::DT_FLOAT;
    p.w_dtype = ge::DT_FLOAT;
    p.b_dtype = ge::DT_FLOAT;
    p.y_dtype = ge::DT_FLOAT;

    p.cell_type = "LSTM";
    p.direction = "UNIDIRECTIONAL";
    p.cell_depth = 1;
    p.use_peephole = false;
    p.keep_prob = 1.0;
    p.cell_clip = -1.0;
    p.num_proj = 0;
    p.time_major = true;
    p.activation = "tanh";
    p.forget_bias = 0.0;
    p.gate_order = "ifjo";
    p.is_training = true;

    p.isInithc = true;
    p.isSeqLength = false;

    p.parse_result = true;
    p.tiling_result = true;
    return p;
}
} // namespace

class DynamicRNNTilingNegativeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DynamicRNNTilingNegativeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "DynamicRNNTilingNegativeTest TearDown" << std::endl; }
};

// 负向用例 1：x 秩 != 3（此处秩=4）
// 路由：CheckParamsShape -> OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON
// 期望：tiling 失败 GRAPH_FAILED；ErrorManager 首个正式码 EZ0012，参数名 "x"
TEST_F(DynamicRNNTilingNegativeTest, case_invalid_x_rank)
{
    DynamicRNNTilingTestParam param = MakeValidTilingParam();
    param.case_name = "case_invalid_x_rank";
    param.x_shape = kNegBadRankXShape;
    param.tiling_result = false;
    RNNTest(param);
}

// 负向用例 2：attr num_proj != 0
// 路由：CheckAttrTiling -> OP_LOGE_FOR_INVALID_VALUE_WITH_REASON
// 期望：tiling 失败 GRAPH_FAILED；ErrorManager 首个正式码 EZ0026，参数名 "num_proj"
TEST_F(DynamicRNNTilingNegativeTest, case_invalid_num_proj_value)
{
    DynamicRNNTilingTestParam param = MakeValidTilingParam();
    param.case_name = "case_invalid_num_proj_value";
    param.num_proj = 8; // 仅支持 0
    param.tiling_result = false;
    RNNTest(param);
}

// 负向用例 3：attr direction 非法
// 路由：CheckAttrOps -> OP_LOGE_FOR_INVALID_VALUE_WITH_REASON
// 期望：tiling 失败 GRAPH_FAILED；ErrorManager 首个正式码 EZ0026，参数名 "direction"
TEST_F(DynamicRNNTilingNegativeTest, case_invalid_direction_value)
{
    DynamicRNNTilingTestParam param = MakeValidTilingParam();
    param.case_name = "case_invalid_direction_value";
    param.direction = "NOT_A_VALID_DIRECTION"; // 仅支持 UNIDIRECTIONAL / REDIRECTIONAL
    param.tiling_result = false;
    RNNTest(param);
}

// 负向用例 4：x 的 shape 在 tune_shape_list 中匹配不到
// 整改点：TilingForDynamicRNN 中 GetRnnLibItem 返回 DEFAULT_RETURN(-2) 时，改由
//         ReportExecutionErrorWithoutSolution 上报正式码 EZ1009（"no matched schedule"）。
// 路由：非 AscendC 分支（compile_info 中 Intrinsic_fix_pipe_l0c2out=false）-> GetRnnLibItem；
//       x={2,16,16} 而 tune_shape_list=[[2,16,3]]，(16+15)/16=1 != x.dim(2)=16，匹配不到。
// 期望：tiling_parse 成功（tune_shape_list 非空），tiling 失败 GRAPH_FAILED。
// 断言语义：本仓 host UT 未提供 ErrorManager 取码接口，仅能通过 param.tiling_result=false
//           断言 ge::GRAPH_FAILED；EZ1009 由用例名/注释承载。
TEST_F(DynamicRNNTilingNegativeTest, case_no_matched_schedule)
{
    DynamicRNNTilingTestParam param = MakeValidTilingParam();
    param.case_name = "case_no_matched_schedule";
    param.compile_info = MakeNegNonAscendCCompileInfo("[[2,16,3]]");
    param.parse_result = true;
    param.tiling_result = false;
    RNNTest(param);
}

// 负向用例 5：tune_shape_list 为空
// 整改点：TilingPrepareForDynamicRNN 中 compileInfo->tuneShapeList.empty() 改由
//         OP_LOGE_FOR_INVALID_LISTSIZE 上报正式码 EZ0025。
// 路由：非 AscendC 分支（Intrinsic_fix_pipe_l0c2out=false）-> 解析 vars.tune_shape_list=[] ->
//       ReadCompileItem 成功但列表为空 -> 命中新上报路径，tiling_parse 直接失败。
// 期望：tiling_parse 返回 GRAPH_FAILED（RNNTest 在 parse 失败后即返回，不进入 tiling）。
TEST_F(DynamicRNNTilingNegativeTest, case_empty_tune_shape_list)
{
    DynamicRNNTilingTestParam param = MakeValidTilingParam();
    param.case_name = "case_empty_tune_shape_list";
    param.compile_info = MakeNegNonAscendCCompileInfo("[]");
    param.parse_result = false; // 命中 tune_shape_list.empty() 的新上报路径，parse 失败
    param.tiling_result = false;
    RNNTest(param);
}
