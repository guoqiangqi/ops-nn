/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "any_value.h"
#include "../../../../op_host/arch35/rotate_quant_tiling.h"

using namespace std;
using namespace ut_util;

struct RotateQuantAptData {
    gert::StorageShape x_shape;
    gert::StorageShape rot_shape;
    gert::StorageShape y_shape;
    gert::StorageShape scale_shape;
    ge::DataType x_dtype;
    ge::DataType y_dtype;
    ge::DataType scale_dtype;
    string debug_info;
    ge::graphStatus expect_status;
    string round_mode;
    int64_t scale_alg;
    float dst_type_max;
    int64_t axis = -1;
};

class TilingRotateQuantApt : public testing::TestWithParam<RotateQuantAptData> {
protected:
    void SetUp() override { std::cout << "TilingRotateQuantApt SetUp" << std::endl; }
    void TearDown() override { std::cout << "TilingRotateQuantApt TearDown" << std::endl; }
};

static ge::graphStatus RunTilingWithAttrs(const RotateQuantAptData& params)
{
    string op_type("RotateQuant");
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    auto tiling_func = op_impl->tiling;
    auto tiling_parse_func = op_impl->tiling_parse;

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
        "CORE_NUM": 64, "socVersion": "Ascend950"}
    })";

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, socVersion);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    Ops::NN::RotateQuant::RotateQuantAptCompileInfo compile_info;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>());

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8192);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::StorageShape* xShape = const_cast<gert::StorageShape*>(&params.x_shape);
    gert::StorageShape* rotShape = const_cast<gert::StorageShape*>(&params.rot_shape);
    gert::StorageShape* yShape = const_cast<gert::StorageShape*>(&params.y_shape);
    gert::StorageShape* scaleShape = const_cast<gert::StorageShape*>(&params.scale_shape);
    vector<void*> inputShapes = {xShape, rotShape};
    vector<void*> outputShapes = {yShape, scaleShape};

    std::string roundMode = params.round_mode;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RotateQuant")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, params.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params.y_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, params.scale_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(
                          {{"yDtype", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(params.y_dtype))},
                           {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(params.axis)},
                           {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(roundMode)},
                           {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(params.scale_alg)},
                           {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(params.dst_type_max)},
                           {"trans", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    return tiling_func(tiling_context);
}

TEST_P(TilingRotateQuantApt, rotate_quant_apt_tiling)
{
    auto test_params = GetParam();
    ge::graphStatus status = RunTilingWithAttrs(test_params);
    EXPECT_EQ(status, test_params.expect_status) << test_params.debug_info;
}

const auto RotateQuantAptTestCases = ::testing::Values(
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e2m1_4_64",
                       ge::GRAPH_SUCCESS,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_FLOAT16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "fp16_e2m1_4_64",
                       ge::GRAPH_SUCCESS,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{16, 256}, {16, 256}},
                       {{64, 64}, {64, 64}},
                       {{16, 256}, {16, 256}},
                       {{16}, {16}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e2m1_16_64",
                       ge::GRAPH_SUCCESS,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{32, 32}, {32, 32}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e2m1_4_32",
                       ge::GRAPH_SUCCESS,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{128, 128}, {128, 128}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e2m1_4_128",
                       ge::GRAPH_SUCCESS,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 128}, {4, 128}},
                       {{2, 64, 64}, {2, 64, 64}},
                       {{4, 128}, {4, 128}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e2m1_4_128_3d_rot",
                       ge::GRAPH_SUCCESS,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{1, 256}, {1, 256}},
                       {{64, 64}, {64, 64}},
                       {{1, 256}, {1, 256}},
                       {{1}, {1}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e2m1_1_64",
                       ge::GRAPH_SUCCESS,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT8_E4M3FN,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e4m3_4_64",
                       ge::GRAPH_SUCCESS,
                       "rint",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT8_E5M2,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e5m2_4_64",
                       ge::GRAPH_SUCCESS,
                       "rint",
                       1,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "bf16_e2m1_4_64_scaleAlg2",
                       ge::GRAPH_SUCCESS,
                       "round",
                       2,
                       8.0f},
    RotateQuantAptData{{{4, 100}, {4, 100}},
                       {{64, 64}, {64, 64}},
                       {{4, 100}, {4, 100}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "n_not_divisible_by_k",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{48, 48}, {48, 48}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "invalid_k_48",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_INT8,
                       ge::DT_FLOAT8_E8M0,
                       "invalid_ydtype_int8",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT,
                       "invalid_scaledtype_float",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "invalid_axis_0",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f,
                       0},
    RotateQuantAptData{{{4, 256}, {4, 256}},
                       {{64, 64}, {64, 64}},
                       {{4, 256}, {4, 256}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "invalid_axis_neg2",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f,
                       -2},
    RotateQuantAptData{{{0, 256}, {0, 256}},
                       {{64, 64}, {64, 64}},
                       {{0, 256}, {0, 256}},
                       {{0}, {0}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "empty_tensor_m_zero",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f},
    RotateQuantAptData{{{4, 0}, {4, 0}},
                       {{64, 64}, {64, 64}},
                       {{4, 0}, {4, 0}},
                       {{4}, {4}},
                       ge::DT_BF16,
                       ge::DT_FLOAT4_E2M1,
                       ge::DT_FLOAT8_E8M0,
                       "empty_tensor_n_zero",
                       ge::GRAPH_FAILED,
                       "round",
                       0,
                       0.0f});

INSTANTIATE_TEST_SUITE_P(RotateQuantAptTilingCases, TilingRotateQuantApt, RotateQuantAptTestCases);
