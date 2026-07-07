/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_reverse_v2_tiling.cpp
 * \brief the ut of reverse_v2 tiling (arch35/AscendC path)
 */

#include <iostream>
#include <vector>
#include <cstring>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tensor.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/reverse_v2_tiling_arch35.h"

using namespace std;

class ReverseV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReverseV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReverseV2Tiling TearDown" << std::endl; }
};

template <typename T>
static void SetConstInput(size_t const_index, ge::DataType dtype, const gert::StorageShape& shape,
                          const std::vector<T>& const_data,
                          std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    int64_t data_size = static_cast<int64_t>(const_data.size());
    auto holder =
        std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(T) * static_cast<size_t>(data_size)]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(holder.get());
    gert::Tensor tensor(shape, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kFollowing, dtype, nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[static_cast<size_t>(i)];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    const_tensors.emplace_back(const_index, std::move(holder));
}

struct ReverseV2Param {
    ge::DataType xDtype;
    ge::DataType axisDtype;
    gert::StorageShape xShape;
    gert::StorageShape axisShape;
    gert::StorageShape yShape;
};

static void ExecuteTestCase(const ReverseV2Param& param, const std::vector<int64_t>& axisData,
                            ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compileInfoString.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tiling parse: init compile_info via AscendC path
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // build const axis tensor
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    if (param.axisDtype == ge::DT_INT64) {
        SetConstInput<int64_t>(1, ge::DT_INT64, param.axisShape, axisData, const_tensors);
    } else {
        std::vector<int32_t> axisData32(axisData.begin(), axisData.end());
        SetConstInput<int32_t>(1, ge::DT_INT32, param.axisShape, axisData32, const_tensors);
    }

    auto tiling_param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(tiling_param, nullptr);

    gert::StorageShape xShape = param.xShape;
    gert::StorageShape axisShape = param.axisShape;
    gert::StorageShape yShape = param.yShape;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &axisShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.axisDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(const_tensors)
                      .TilingData(tiling_param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    EXPECT_EQ(tiling_func(tiling_context), status);
}

// ==================== TensorMove path (all reverse dims == 1) ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_tensormove_2d_axis0)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{1, 128}, {1, 128}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{1, 128}, {1, 128}};
    ExecuteTestCase(param, {0});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_tensormove_3d_axis1)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT16;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{8, 1, 64}, {8, 1, 64}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{8, 1, 64}, {8, 1, 64}};
    ExecuteTestCase(param, {1});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_tensormove_2d_axis1_int64)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_INT32;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{64, 1}, {64, 1}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{64, 1}, {64, 1}};
    ExecuteTestCase(param, {1});
}

// ==================== SIMD / common path (reverse dim value > 1) ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_axis0_float)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {0});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_axis1_float16)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT16;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {1});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_axis01_int32)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_INT32;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{2}, {2}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {0, 1});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_3d_axis0_int64)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_INT64;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{4, 8, 16}, {4, 8, 16}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{4, 8, 16}, {4, 8, 16}};
    ExecuteTestCase(param, {0});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_3d_axis2_bool)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_BOOL;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 8, 256}, {4, 8, 256}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{4, 8, 256}, {4, 8, 256}};
    ExecuteTestCase(param, {2});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_4d_axis12_bf16)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_BF16;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2, 4, 8, 16}, {2, 4, 8, 16}};
    param.axisShape = {{2}, {2}};
    param.yShape = {{2, 4, 8, 16}, {2, 4, 8, 16}};
    ExecuteTestCase(param, {1, 2});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_axis0_double)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_DOUBLE;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{16, 64}, {16, 64}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{16, 64}, {16, 64}};
    ExecuteTestCase(param, {0});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_axis0_complex64)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_COMPLEX64;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{16, 64}, {16, 64}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{16, 64}, {16, 64}};
    ExecuteTestCase(param, {0});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_1d_axis0)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{1024}, {1024}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{1024}, {1024}};
    ExecuteTestCase(param, {0});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_5d_axis0)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2, 2, 4, 8, 16}, {2, 2, 4, 8, 16}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{2, 2, 4, 8, 16}, {2, 2, 4, 8, 16}};
    ExecuteTestCase(param, {0});
}

// ==================== negative axis ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_neg_axis1)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {-1});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_neg_axis0)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {-2});
}

// ==================== large shape ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_large_last_dim)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 1024}, {64, 1024}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{64, 1024}, {64, 1024}};
    ExecuteTestCase(param, {1});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_2d_large_axis0)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2048, 64}, {2048, 64}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{2048, 64}, {2048, 64}};
    ExecuteTestCase(param, {0});
}

// ==================== failure cases ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_fail_axis_dup)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{2}, {2}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {0, 0}, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_fail_axis_invalid_dtype)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_FLOAT;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {0}, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_fail_axis_dim_not_1)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{64, 128}, {64, 128}};
    param.axisShape = {{1, 1}, {1, 1}};
    param.yShape = {{64, 128}, {64, 128}};
    ExecuteTestCase(param, {0}, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_fail_input_dim_over_8)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    ExecuteTestCase(param, {0}, ge::GRAPH_FAILED);
}

// ==================== AscendC path: SIMD with splitDim > 0 ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_4d_splitdim2_axis02)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 8, 64, 256}, {4, 8, 64, 256}};
    param.axisShape = {{2}, {2}};
    param.yShape = {{4, 8, 64, 256}, {4, 8, 64, 256}};
    ExecuteTestCase(param, {0, 2});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_3d_splitdim1_axis1)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{32, 64, 256}, {32, 64, 256}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{32, 64, 256}, {32, 64, 256}};
    ExecuteTestCase(param, {1});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_5d_axis1)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2, 4, 8, 8, 256}, {2, 4, 8, 8, 256}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{2, 4, 8, 8, 256}, {2, 4, 8, 8, 256}};
    ExecuteTestCase(param, {1});
}

// ==================== AscendC path: TensorMove large numel ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_tensormove_large_numel)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{30593, 1}, {30593, 1}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{30593, 1}, {30593, 1}};
    ExecuteTestCase(param, {1});
}

TEST_F(ReverseV2Tiling, reverse_v2_tiling_tensormove_small_numel_nodiv)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{100, 1}, {100, 1}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{100, 1}, {100, 1}};
    ExecuteTestCase(param, {1});
}

// ==================== AscendC path: large inputSize (> INT32_MAX) ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_simd_large_inputsize)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{65536, 32769}, {65536, 32769}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{65536, 32769}, {65536, 32769}};
    ExecuteTestCase(param, {0});
}

// ==================== AscendC path: axis size > dim num ====================

TEST_F(ReverseV2Tiling, reverse_v2_tiling_fail_axis_size_over_dim_num)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 8}, {8, 8}};
    param.axisShape = {{3}, {3}};
    param.yShape = {{8, 8}, {8, 8}};
    ExecuteTestCase(param, {0, 1, 2}, ge::GRAPH_FAILED);
}

// ==================== Non-AscendC (non-regbase) path tests ====================

static const std::string NON_REGBASE_COMPILE_INFO =
    R"({"vars": {"max_elements": 512, "max_elements_last_large_size": 512, "dtype_rate": 1, "topk_threshold": 128, "is_vconcat": 0}})";

static const std::string NON_REGBASE_COMPILE_INFO_TOPK =
    R"({"vars": {"max_elements": 512, "max_elements_last_large_size": 512, "dtype_rate": 1, "topk_threshold": 128, "is_vconcat": 1}})";

static void ExecuteTestCaseNonRegbase(const ReverseV2Param& param, const std::vector<int64_t>& axisData,
                                      const std::string& compileInfoJson,
                                      ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2002"}};
    map<string, string> npuarchs = {{"NpuArch", "2002"}};
    GetPlatFormInfos(compileInfoString.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compileInfoJson.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    if (param.axisDtype == ge::DT_INT64) {
        SetConstInput<int64_t>(1, ge::DT_INT64, param.axisShape, axisData, const_tensors);
    } else {
        std::vector<int32_t> axisData32(axisData.begin(), axisData.end());
        SetConstInput<int32_t>(1, ge::DT_INT32, param.axisShape, axisData32, const_tensors);
    }

    auto tiling_param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(tiling_param, nullptr);

    gert::StorageShape xShape = param.xShape;
    gert::StorageShape axisShape = param.axisShape;
    gert::StorageShape yShape = param.yShape;
    auto holder = gert::TilingContextFaker()
                       .SetOpType(op_type)
                       .NodeIoNum(2, 1)
                       .IrInstanceNum({1, 1})
                       .InputShapes({&xShape, &axisShape})
                       .OutputShapes({&yShape})
                       .CompileInfo(&compile_info)
                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                       .NodeInputTd(0, param.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(1, param.axisDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeOutputTd(0, param.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .ConstInput(const_tensors)
                       .TilingData(tiling_param.get())
                       .Workspace(ws_size)
                       .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    EXPECT_EQ(tiling_func(tiling_context), status);
}

// ---- Non-regbase: different tiling keys ----

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key0_last_dim_not_reversed_small)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 8}, {8, 8}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{8, 8}, {8, 8}};
    ExecuteTestCaseNonRegbase(param, {0}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key1_last_dim_not_reversed_16align)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 32}, {8, 32}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{8, 32}, {8, 32}};
    ExecuteTestCaseNonRegbase(param, {0}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key2_last_dim_not_reversed_not16align)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 24}, {8, 24}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{8, 24}, {8, 24}};
    ExecuteTestCaseNonRegbase(param, {0}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key3_last_dim_not_reversed_large)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 1024}, {8, 1024}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{8, 1024}, {8, 1024}};
    ExecuteTestCaseNonRegbase(param, {0}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key4_last_dim_reversed_small)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 8}, {4, 8}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{4, 8}, {4, 8}};
    ExecuteTestCaseNonRegbase(param, {1}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key5_last_dim_reversed_medium)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 256}, {4, 256}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{4, 256}, {4, 256}};
    ExecuteTestCaseNonRegbase(param, {1}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key6_last_dim_reversed_large)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 1024}, {4, 1024}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{4, 1024}, {4, 1024}};
    ExecuteTestCaseNonRegbase(param, {1}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_key11_topk)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{128, 64}, {128, 64}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{128, 64}, {128, 64}};
    ExecuteTestCaseNonRegbase(param, {0}, NON_REGBASE_COMPILE_INFO_TOPK);
}

// ---- Non-regbase: different axis dtypes and negative axis ----

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_int64_axis)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{8, 32}, {8, 32}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{8, 32}, {8, 32}};
    ExecuteTestCaseNonRegbase(param, {0}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_neg_axis)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 256}, {4, 256}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{4, 256}, {4, 256}};
    ExecuteTestCaseNonRegbase(param, {-1}, NON_REGBASE_COMPILE_INFO);
}

// ---- Non-regbase: multi-dim shapes ----

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_3d_axis1)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 8, 16}, {4, 8, 16}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{4, 8, 16}, {4, 8, 16}};
    ExecuteTestCaseNonRegbase(param, {1}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_3d_multi_axis)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{4, 8, 16}, {4, 8, 16}};
    param.axisShape = {{2}, {2}};
    param.yShape = {{4, 8, 16}, {4, 8, 16}};
    ExecuteTestCaseNonRegbase(param, {0, 2}, NON_REGBASE_COMPILE_INFO);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_4d_all_axis)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT16;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2, 4, 8, 32}, {2, 4, 8, 32}};
    param.axisShape = {{2}, {2}};
    param.yShape = {{2, 4, 8, 32}, {2, 4, 8, 32}};
    ExecuteTestCaseNonRegbase(param, {1, 3}, NON_REGBASE_COMPILE_INFO);
}

// ---- Non-regbase: failure cases ----

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_fail_axes_over_rank)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 8}, {8, 8}};
    param.axisShape = {{3}, {3}};
    param.yShape = {{8, 8}, {8, 8}};
    ExecuteTestCaseNonRegbase(param, {0, 1, 2}, NON_REGBASE_COMPILE_INFO, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_fail_empty_tensor)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{0, 8}, {0, 8}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{0, 8}, {0, 8}};
    ExecuteTestCaseNonRegbase(param, {0}, NON_REGBASE_COMPILE_INFO, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_fail_invalid_axis)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 8}, {8, 8}};
    param.axisShape = {{1}, {1}};
    param.yShape = {{8, 8}, {8, 8}};
    ExecuteTestCaseNonRegbase(param, {5}, NON_REGBASE_COMPILE_INFO, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2Tiling, reverse_v2_nonregbase_fail_dup_axis)
{
    ReverseV2Param param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{8, 8}, {8, 8}};
    param.axisShape = {{2}, {2}};
    param.yShape = {{8, 8}, {8, 8}};
    ExecuteTestCaseNonRegbase(param, {0, 0}, NON_REGBASE_COMPILE_INFO, ge::GRAPH_FAILED);
}
