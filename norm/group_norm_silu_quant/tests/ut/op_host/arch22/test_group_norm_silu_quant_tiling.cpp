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
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "array_ops.h"
#include "tests/ut/common/ut_op_util.h"
#include "tests/ut/common/any_value.h"
#include "norm/group_norm_silu_quant/op_host/arch22/group_norm_silu_quant_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class GroupNormSiluQuantTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupNormSiluQuantTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GroupNormSiluQuantTiling TearDown" << std::endl; }
};

// ============================================================================
// 错误码整改负向用例 (EZ0012 / EZ0009 / EZ0021 / EZ0026)
//
// 断言口径说明：本仓 tests/ut/common 未提供日志捕获工具，本文件不为此新增框架。
// 上述错误码由 op_host/arch22/group_norm_silu_quant_tiling.cpp 中的
// OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON / OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON /
// OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON / OP_LOGE_FOR_INVALID_VALUE_WITH_REASON
// 经 ErrorManager 输出；UT 侧统一断言：
//   1) tiling 返回 ge::GRAPH_FAILED（失败返回）；
//   2) tilingKey 未被置为任何合法值（调用前显式归零，失败路径不会写 tilingKey）。
// 错误码文本与"首错唯一（外层 OP_LOGE_WITHOUT_REPORT 不再产生第二次上报）"由 ST /
// ErrorManager 日志校验，不在 UT 内断言。
// ============================================================================
namespace {

constexpr uint64_t GNSQ_ARCH22_VALID_TILING_KEY =
    static_cast<uint64_t>(optiling::GroupNormSiluQuantTilingKey::TILINGKEY_HIGH_PERF_B16);

gert::StorageShape MakeGnsqArch22Shape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

// 复用正向用例的 context 构造方式（tilingParseFunc + tilingFunc），把 x/gamma/beta/quantScale 的
// shape 与 dtype、num_groups 全部显式化，用于逐条触发 CheckInputParams / CheckAttrParams 的失败分支。
// tilingKeyOut 在调用前置 0，负向用例据此断言失败路径未设置合法 tilingKey。
static ge::graphStatus RunGnsqArch22Tiling(const std::vector<int64_t>& xDims, const std::vector<int64_t>& gammaDims,
                                           const std::vector<int64_t>& betaDims,
                                           const std::vector<int64_t>& quantScaleDims, int64_t numGroups,
                                           ge::DataType xDtype, ge::DataType gammaDtype, ge::DataType betaDtype,
                                           uint64_t& tilingKeyOut, bool& setupOk)
{
    // setupOk 用于区分"负向分支被命中"与"上下文构造失败"：构造失败时返回 GRAPH_FAILED 但 setupOk=false，
    // 用例侧 ASSERT_TRUE(setupOk) 会直接失败，避免静默误判为负向通过。
    setupOk = false;
    tilingKeyOut = 0;
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::GroupNormSiluQuantCompileInfo compile_info;

    std::string op_type("GroupNormSiluQuant");
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    if (op_impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = op_impl->tiling;
    auto tiling_parse_func = op_impl->tiling_parse;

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
    if (tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t nDim = xDims.empty() ? 0 : xDims[0];
    std::vector<int64_t> meanDims = {nDim * numGroups};

    gert::StorageShape x_shape = MakeGnsqArch22Shape(xDims);
    gert::StorageShape gamma_shape = MakeGnsqArch22Shape(gammaDims);
    gert::StorageShape beta_shape = MakeGnsqArch22Shape(betaDims);
    gert::StorageShape quantScale_shape = MakeGnsqArch22Shape(quantScaleDims);
    gert::StorageShape y_shape = MakeGnsqArch22Shape(xDims);
    gert::StorageShape mean_shape = MakeGnsqArch22Shape(meanDims);
    gert::StorageShape rstd_shape = MakeGnsqArch22Shape(meanDims);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<gert::StorageShape*> input_shapes = {&x_shape, &gamma_shape, &beta_shape, &quantScale_shape};
    std::vector<gert::StorageShape*> output_shapes = {&y_shape, &mean_shape, &rstd_shape};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes(input_shapes)
                      .OutputShapes(output_shapes)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, gammaDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, betaDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(numGroups)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(0.00001)},
                                  {"activate_silu", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // 显式归零 tilingKey：失败路径不得写入合法 tilingKey，负向用例据此断言"未设置有效 tilingKey"。
    tiling_context->SetTilingKey(0);
    setupOk = true;
    auto status = tiling_func(tiling_context);
    tilingKeyOut = tiling_context->GetTilingKey();
    return status;
}

} // namespace

// x rank < 2 -> EZ0012 (OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON: rank of x >= 2)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_x_rank_too_small)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status = RunGnsqArch22Tiling({320}, {320}, {320}, {1}, 32, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                      tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// x rank > 8 -> EZ0012 (OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON: rank of x <= 8)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_x_rank_too_large)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status = RunGnsqArch22Tiling({2, 32, 1, 1, 1, 1, 1, 1, 1}, {32}, {32}, {1}, 4, ge::DT_FLOAT16,
                                      ge::DT_FLOAT16, ge::DT_FLOAT16, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// gamma 1 维但长度 != C -> EZ0009 (第二个条件 gammaSizes != channel)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_gamma_shape)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status = RunGnsqArch22Tiling({384, 320, 16, 16}, {256}, {320}, {1}, 32, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                      ge::DT_FLOAT16, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// gamma 非 1 维 -> EZ0009 (第一个条件 gammaShape.GetDimNum() != 1)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_gamma_not_1d)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status = RunGnsqArch22Tiling({384, 320, 16, 16}, {320, 1}, {320}, {1}, 32, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                      ge::DT_FLOAT16, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// beta 1 维但长度 != C -> EZ0009 (OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON: beta)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_beta_shape)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status = RunGnsqArch22Tiling({384, 320, 16, 16}, {320}, {256}, {1}, 32, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                      ge::DT_FLOAT16, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// x=fp16 且 gamma=fp32 -> EZ0021 (OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON: x,gamma)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_dtype_mismatch)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status = RunGnsqArch22Tiling({384, 320, 16, 16}, {320}, {320}, {1}, 32, ge::DT_FLOAT16, ge::DT_FLOAT,
                                      ge::DT_FLOAT, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// x=gamma=fp16 且 beta=fp32 -> EZ0021 (OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON: gamma,beta)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_gamma_beta_dtype_mismatch)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status = RunGnsqArch22Tiling({384, 320, 16, 16}, {320}, {320}, {1}, 32, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                      ge::DT_FLOAT, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// num_groups = 0 -> EZ0026 (OP_LOGE_FOR_INVALID_VALUE_WITH_REASON: num_groups > 0)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_num_groups)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status =
        RunGnsqArch22Tiling({384, 320, 16, 16}, {320}, {320}, {1}, 0, ge::DT_FLOAT16, ge::DT_FLOAT16,
                            ge::DT_FLOAT16, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

// C=320 不能被 num_groups=7 整除 -> EZ0026 (OP_LOGE_FOR_INVALID_VALUE_WITH_REASON: C % num_groups != 0)
TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_invalid_num_groups_not_divisible)
{
    uint64_t tiling_key = GNSQ_ARCH22_VALID_TILING_KEY;
    bool setup_ok = false;
    auto status =
        RunGnsqArch22Tiling({384, 320, 16, 16}, {320}, {320}, {1}, 7, ge::DT_FLOAT16, ge::DT_FLOAT16,
                            ge::DT_FLOAT16, tiling_key, setup_ok);
    ASSERT_TRUE(setup_ok) << "tiling context setup failed, negative case not exercised";
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_EQ(tiling_key, 0U) << "failure path must not set a tilingKey, got " << tiling_key;
}

TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_float16_perchannel)
{
    gert::StorageShape x_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape gamma_shape = {{320}, {320}};
    gert::StorageShape beta_shape = {{320}, {320}};
    gert::StorageShape quantScale_shape = {{320}, {320}};
    gert::StorageShape y_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape mean_shape = {{12288}, {12288}};
    gert::StorageShape rstd_shape = {{12288}, {12288}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GroupNormSiluQuantCompileInfo compile_info;

    std::string op_type("GroupNormSiluQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &gamma_shape, &beta_shape, &quantScale_shape})
                      .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(0.00001)},
                                  {"activate_silu", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1031);
}

TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_bf16_perchannel)
{
    gert::StorageShape x_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape gamma_shape = {{320}, {320}};
    gert::StorageShape beta_shape = {{320}, {320}};
    gert::StorageShape quantScale_shape = {{320}, {320}};
    gert::StorageShape y_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape mean_shape = {{12288}, {12288}};
    gert::StorageShape rstd_shape = {{12288}, {12288}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GroupNormSiluQuantCompileInfo compile_info;

    std::string op_type("GroupNormSiluQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &gamma_shape, &beta_shape, &quantScale_shape})
                      .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(0.00001)},
                                  {"activate_silu", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1031);
}

TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_float16_pertensor)
{
    gert::StorageShape x_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape gamma_shape = {{320}, {320}};
    gert::StorageShape beta_shape = {{320}, {320}};
    gert::StorageShape quantScale_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape mean_shape = {{12288}, {12288}};
    gert::StorageShape rstd_shape = {{12288}, {12288}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GroupNormSiluQuantCompileInfo compile_info;

    std::string op_type("GroupNormSiluQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &gamma_shape, &beta_shape, &quantScale_shape})
                      .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(0.00001)},
                                  {"activate_silu", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1031);
}

TEST_F(GroupNormSiluQuantTiling, group_norm_silu_quant_tiling_bf16_pertensor)
{
    gert::StorageShape x_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape gamma_shape = {{320}, {320}};
    gert::StorageShape beta_shape = {{320}, {320}};
    gert::StorageShape quantScale_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{384, 320, 16, 16}, {384, 320, 16, 16}};
    gert::StorageShape mean_shape = {{12288}, {12288}};
    gert::StorageShape rstd_shape = {{12288}, {12288}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GroupNormSiluQuantCompileInfo compile_info;

    std::string op_type("GroupNormSiluQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &gamma_shape, &beta_shape, &quantScale_shape})
                      .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(0.00001)},
                                  {"activate_silu", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1031);
}
