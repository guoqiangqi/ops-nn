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
#include <fstream>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/swiglu_mx_quant_tiling_arch35.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;

class SwigluMxQuantTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SwigluMxQuantTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SwigluMxQuantTilingTest TearDown" << std::endl; }
};

static void ExecuteTestCase(ge::DataType xDtype, ge::DataType yDtype, ge::DataType mxscaleDtype,
                            gert::StorageShape xShape, gert::StorageShape yShape, gert::StorageShape mxscaleShape,
                            int64_t activate_dim, bool activate_left, int64_t swiglu_mode, float clamp_limit,
                            float glu_alpha, float glu_bias, int64_t group_mode, int64_t axis, int64_t dst_type,
                            const string& round_mode, int64_t scale_alg, float max_dtype_value,
                            ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> socversions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::SwigluMxQuantCompileInfo compile_info;

    std::string op_type("SwigluMxQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socversions);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &mxscaleShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, mxscaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(activate_dim)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(activate_left)},
                                  {"swiglu_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(swiglu_mode)},
                                  {"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(clamp_limit)},
                                  {"glu_alpha", Ops::NN::AnyValue::CreateFrom<float>(glu_alpha)},
                                  {"glu_bias", Ops::NN::AnyValue::CreateFrom<float>(glu_bias)},
                                  {"group_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(group_mode)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dst_type)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<string>(round_mode)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(scale_alg)},
                                  {"max_dtype_value", Ops::NN::AnyValue::CreateFrom<float>(max_dtype_value)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions);

    EXPECT_EQ(tiling_func(tiling_context), status);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_fp16_to_fp8_e4m3)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{8, 128, 8192}, {8, 128, 8192}};
    gert::StorageShape yShape = {{8, 128, 4096}, {8, 128, 4096}};
    gert::StorageShape mxscaleShape = {{8, 128, 64, 2}, {8, 128, 64, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    36, "rint", 0, 0.0f, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_bf16_to_fp8_e5m2)
{
    ge::DataType xDtype = ge::DT_BF16;
    ge::DataType yDtype = ge::DT_FLOAT8_E5M2;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape mxscaleShape = {{4, 64, 16, 2}, {4, 64, 16, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    35, "rint", 0, 0.0f, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_fp16_to_fp4_e2m1)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT4_E2M1;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    40, "rint", 0, 0.0f, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_bf16_to_fp4_e1m2)
{
    ge::DataType xDtype = ge::DT_BF16;
    ge::DataType yDtype = ge::DT_FLOAT4_E1M2;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{2, 128, 2048}, {2, 128, 2048}};
    gert::StorageShape yShape = {{2, 128, 1024}, {2, 128, 1024}};
    gert::StorageShape mxscaleShape = {{2, 128, 16, 2}, {2, 128, 16, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    41, "floor", 0, 0.0f, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_round_mode_floor_fp4)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT4_E2M1;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    40, "floor", 0, 0.0f, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_invalid_round_mode_fp8)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    36, "floor", 0, 0.0f, ge::GRAPH_FAILED);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_scale_alg_1)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    36, "rint", 1, 0.0f, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_invalid_axis)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, 0,
                    36, "rint", 0, 0.0f, ge::GRAPH_FAILED);
}

TEST_F(SwigluMxQuantTilingTest, test_tiling_invalid_dst_type)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    99, "rint", 0, 0.0f, ge::GRAPH_FAILED);
}

namespace {
// ErrorManager 是进程级单例：用例开头初始化并读取一次清空容器，避免其它用例遗留的首错串扰。
// 锚定 opbase log.cpp.o：预定义码注册表（REG_FORMAT_ERROR_MSG）随该符号链接进本测试二进制。
static void InitErrMgrForCase()
{
    (void)Ops::Base::ToString(ge::DT_FLOAT);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
}

// 取唯一首错并转成 key -> value 映射。
static map<string, string> GetSingleFormalError(const string& expectCode)
{
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    EXPECT_NE(message.error_id, nullptr);
    EXPECT_EQ(string(message.error_id.get()), expectCode);
    map<string, string> arguments;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        EXPECT_NE(message.args_key[i], nullptr);
        EXPECT_NE(message.args_value[i], nullptr);
        EXPECT_TRUE(arguments.emplace(message.args_key[i].get(), message.args_value[i].get()).second);
    }
    return arguments;
}
} // namespace

// 负向用例：x dtype 非法（INT32）。根因层（ValidateInput）应产出唯一 EZ0020 正式首错，
// 携带参数名/算子名/错误值/原因；外层 Tiling4SwigluMxQuant 聚合失败只补 OP_LOGE_WITHOUT_REPORT
// 日志，不重复上报（一次故障一个 ErrorManager 首错）。
TEST_F(SwigluMxQuantTilingTest, test_tiling_invalid_x_dtype_single_formal_error)
{
    InitErrMgrForCase();
    ge::DataType xDtype = ge::DT_INT32;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    36, "rint", 0, 0.0f, ge::GRAPH_FAILED);

    const auto arguments = GetSingleFormalError("EZ0020");
    const map<string, string> expected = {{"param_name", "x"},
                                          {"op_name", "SwigluMxQuant"},
                                          {"incorrect_dtype", "DT_INT32"},
                                          {"reason", "The dtype of x must be FLOAT16 or BF16"}};
    EXPECT_EQ(arguments, expected);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向用例：round_mode 非法（"ceil"）。根因层（ParseAttrs）应产出唯一 EZ0026 正式首错。
TEST_F(SwigluMxQuantTilingTest, test_tiling_invalid_round_mode_single_formal_error)
{
    InitErrMgrForCase();
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT4_E2M1;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape mxscaleShape = {{4, 256, 32, 2}, {4, 256, 32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    40, "ceil", 0, 0.0f, ge::GRAPH_FAILED);

    const auto arguments = GetSingleFormalError("EZ0026");
    const map<string, string> expected = {{"param_name", "round_mode"},
                                          {"op_name", "SwigluMxQuant"},
                                          {"incorrect_value", "ceil"},
                                          {"reason", "round_mode must be rint, round or floor"}};
    EXPECT_EQ(arguments, expected);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向用例：x rank 1。根因层（ValidateInput）应产出唯一 EZ0012 正式首错。
TEST_F(SwigluMxQuantTilingTest, test_tiling_invalid_x_rank_single_formal_error)
{
    InitErrMgrForCase();
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    gert::StorageShape xShape = {{4096}, {4096}};
    gert::StorageShape yShape = {{2048}, {2048}};
    gert::StorageShape mxscaleShape = {{32, 2}, {32, 2}};
    ExecuteTestCase(xDtype, yDtype, mxscaleDtype, xShape, yShape, mxscaleShape, -1, false, 0, 7.0f, 1.702f, 1.0f, 0, -1,
                    36, "rint", 0, 0.0f, ge::GRAPH_FAILED);

    const auto arguments = GetSingleFormalError("EZ0012");
    const map<string, string> expected = {{"param_name", "x"},
                                          {"op_name", "SwigluMxQuant"},
                                          {"incorrect_dim", "1"},
                                          {"reason", "the rank of x must be >= 2 and x must not be an empty tensor"}};
    EXPECT_EQ(arguments, expected);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
