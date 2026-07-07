/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_nd_add_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/scatter_tiling_util.h"

using namespace std;
using namespace ge;

class ScatterNdAddTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdAddTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdAddTiling TearDown" << std::endl; }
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

template <typename T>
static string to_string(void* buf, size_t size)
{
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

static void ExecuteTestCase(ge::DataType var_dtype, ge::DataType indices_dtype, ge::DataType updates_dtype,
                            gert::StorageShape var_shape, gert::StorageShape indices_shape,
                            gert::StorageShape updates_shape, gert::StorageShape output_shape, int32_t deterministic,
                            ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ScatterCompileInfo compile_info;
    compile_info.core_num = 64;
    compile_info.ub_size = 245760 - 32768;  // UB_SIZE - DCACHE_SIZE
    compile_info.var_size = ge::GetSizeByDataType(var_dtype);
    compile_info.indices_size = ge::GetSizeByDataType(indices_dtype);
    compile_info.support_atomic = 1;

    std::string op_type("ScatterNdAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&var_shape, &indices_shape, &updates_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, var_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, updates_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, var_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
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

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_dim2)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp16_int32_dim2)
{
    gert::StorageShape var_shape = {{32, 64}, {32, 64}};
    gert::StorageShape indices_shape = {{8, 2}, {8, 2}};
    gert::StorageShape updates_shape = {{8, 64}, {8, 64}};
    gert::StorageShape output_shape = {{32, 64}, {32, 64}};
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int32_int64_dim2)
{
    gert::StorageShape var_shape = {{100, 50}, {100, 50}};
    gert::StorageShape indices_shape = {{20, 2}, {20, 2}};
    gert::StorageShape updates_shape = {{20, 50}, {20, 50}};
    gert::StorageShape output_shape = {{100, 50}, {100, 50}};
    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int64_int64_dim3)
{
    gert::StorageShape var_shape = {{5, 10, 15}, {5, 10, 15}};
    gert::StorageShape indices_shape = {{3, 3}, {3, 3}};
    gert::StorageShape updates_shape = {{3, 15}, {3, 15}};
    gert::StorageShape output_shape = {{5, 10, 15}, {5, 10, 15}};
    ExecuteTestCase(ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_bool_int32_dim2)
{
    gert::StorageShape var_shape = {{7, 3}, {7, 3}};
    gert::StorageShape indices_shape = {{2, 2}, {2, 2}};
    gert::StorageShape updates_shape = {{2, 3}, {2, 3}};
    gert::StorageShape output_shape = {{7, 3}, {7, 3}};
    ExecuteTestCase(ge::DT_BOOL, ge::DT_INT32, ge::DT_BOOL, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_dim3)
{
    gert::StorageShape var_shape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape indices_shape = {{2, 3}, {2, 3}};
    gert::StorageShape updates_shape = {{2, 16}, {2, 16}};
    gert::StorageShape output_shape = {{4, 8, 16}, {4, 8, 16}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp16_int64_dim4)
{
    gert::StorageShape var_shape = {{2, 4, 8, 16}, {2, 4, 8, 16}};
    gert::StorageShape indices_shape = {{3, 4}, {3, 4}};
    gert::StorageShape updates_shape = {{3, 16}, {3, 16}};
    gert::StorageShape output_shape = {{2, 4, 8, 16}, {2, 4, 8, 16}};
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, ge::DT_FLOAT16, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int32_int32_dim2)
{
    gert::StorageShape var_shape = {{20, 30}, {20, 30}};
    gert::StorageShape indices_shape = {{10, 2}, {10, 2}};
    gert::StorageShape updates_shape = {{10, 30}, {10, 30}};
    gert::StorageShape output_shape = {{20, 30}, {20, 30}};
    ExecuteTestCase(ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_deterministic)
{
    gert::StorageShape var_shape = {{64, 128}, {64, 128}};
    gert::StorageShape indices_shape = {{32, 2}, {32, 2}};
    gert::StorageShape updates_shape = {{32, 128}, {32, 128}};
    gert::StorageShape output_shape = {{64, 128}, {64, 128}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp16_int64_deterministic)
{
    gert::StorageShape var_shape = {{16, 32}, {16, 32}};
    gert::StorageShape indices_shape = {{8, 2}, {8, 2}};
    gert::StorageShape updates_shape = {{8, 32}, {8, 32}};
    gert::StorageShape output_shape = {{16, 32}, {16, 32}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, ge::DT_FLOAT16, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_large_after_axis)
{
    gert::StorageShape var_shape = {{2, 4096}, {2, 4096}};
    gert::StorageShape indices_shape = {{100, 2}, {100, 2}};
    gert::StorageShape updates_shape = {{100, 4096}, {100, 4096}};
    gert::StorageShape output_shape = {{2, 4096}, {2, 4096}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_large_indices)
{
    gert::StorageShape var_shape = {{1, 64}, {1, 64}};
    gert::StorageShape indices_shape = {{1000, 2}, {1000, 2}};
    gert::StorageShape updates_shape = {{1000, 64}, {1000, 64}};
    gert::StorageShape output_shape = {{1, 64}, {1, 64}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_rank1)
{
    gert::StorageShape var_shape = {{100}, {100}};
    gert::StorageShape indices_shape = {{10, 1}, {10, 1}};
    gert::StorageShape updates_shape = {{10}, {10}};
    gert::StorageShape output_shape = {{100}, {100}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_rank7)
{
    gert::StorageShape var_shape = {{2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape indices_shape = {{4, 7}, {4, 7}};
    gert::StorageShape updates_shape = {{4, 2}, {4, 2}};
    gert::StorageShape output_shape = {{2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int32_int64_deterministic)
{
    gert::StorageShape var_shape = {{32, 64}, {32, 64}};
    gert::StorageShape indices_shape = {{16, 2}, {16, 2}};
    gert::StorageShape updates_shape = {{16, 64}, {16, 64}};
    gert::StorageShape output_shape = {{32, 64}, {32, 64}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_single_index)
{
    gert::StorageShape var_shape = {{100, 10}, {100, 10}};
    gert::StorageShape indices_shape = {{1, 2}, {1, 2}};
    gert::StorageShape updates_shape = {{1, 10}, {1, 10}};
    gert::StorageShape output_shape = {{100, 10}, {100, 10}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_rank_out_of_range)
{
    gert::StorageShape var_shape = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape indices_shape = {{1, 8}, {1, 8}};
    gert::StorageShape updates_shape = {{1, 2}, {1, 2}};
    gert::StorageShape output_shape = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0,
                    ge::GRAPH_FAILED);
}

TEST_F(ScatterNdAddTiling, test_tiling_updates_var_dtype_mismatch)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT16, var_shape, indices_shape, updates_shape, output_shape, 0,
                    ge::GRAPH_SUCCESS);
}

TEST_F(ScatterNdAddTiling, test_tiling_output_rank_less_than_rank_size)
{
    gert::StorageShape var_shape = {{100}, {100}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5}, {5}};
    gert::StorageShape output_shape = {{100}, {100}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0,
                    ge::GRAPH_FAILED);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_deterministic_large)
{
    gert::StorageShape var_shape = {{2, 8192}, {2, 8192}};
    gert::StorageShape indices_shape = {{200, 2}, {200, 2}};
    gert::StorageShape updates_shape = {{200, 8192}, {200, 8192}};
    gert::StorageShape output_shape = {{2, 8192}, {2, 8192}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp16_int64_deterministic_large)
{
    gert::StorageShape var_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape indices_shape = {{128, 2}, {128, 2}};
    gert::StorageShape updates_shape = {{128, 4096}, {128, 4096}};
    gert::StorageShape output_shape = {{4, 4096}, {4, 4096}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, ge::DT_FLOAT16, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_simd_nondeterministic)
{
    gert::StorageShape var_shape = {{1, 8192}, {1, 8192}};
    gert::StorageShape indices_shape = {{512, 2}, {512, 2}};
    gert::StorageShape updates_shape = {{512, 8192}, {512, 8192}};
    gert::StorageShape output_shape = {{1, 8192}, {1, 8192}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp16_int64_simd_nondeterministic)
{
    gert::StorageShape var_shape = {{2, 4096}, {2, 4096}};
    gert::StorageShape indices_shape = {{256, 2}, {256, 2}};
    gert::StorageShape updates_shape = {{256, 4096}, {256, 4096}};
    gert::StorageShape output_shape = {{2, 4096}, {2, 4096}};
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, ge::DT_FLOAT16, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_rank5)
{
    gert::StorageShape var_shape = {{2, 2, 4, 8, 16}, {2, 2, 4, 8, 16}};
    gert::StorageShape indices_shape = {{3, 5}, {3, 5}};
    gert::StorageShape updates_shape = {{3, 16}, {3, 16}};
    gert::StorageShape output_shape = {{2, 2, 4, 8, 16}, {2, 2, 4, 8, 16}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_bf16_int64_dim2)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_BF16, ge::DT_INT64, ge::DT_BF16, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_bf16_int32_dim2)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int8_int64_dim2)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_INT8, ge::DT_INT64, ge::DT_INT8, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int64_int32_dim2)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_bool_int64_dim2)
{
    gert::StorageShape var_shape = {{7, 3}, {7, 3}};
    gert::StorageShape indices_shape = {{2, 2}, {2, 2}};
    gert::StorageShape updates_shape = {{2, 3}, {2, 3}};
    gert::StorageShape output_shape = {{7, 3}, {7, 3}};
    ExecuteTestCase(ge::DT_BOOL, ge::DT_INT64, ge::DT_BOOL, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_rank6)
{
    gert::StorageShape var_shape = {{2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2}};
    gert::StorageShape indices_shape = {{4, 6}, {4, 6}};
    gert::StorageShape updates_shape = {{4, 2}, {4, 2}};
    gert::StorageShape output_shape = {{2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int32_int64_deterministic_nondetermin_dtype)
{
    gert::StorageShape var_shape = {{32, 64}, {32, 64}};
    gert::StorageShape indices_shape = {{16, 2}, {16, 2}};
    gert::StorageShape updates_shape = {{16, 64}, {16, 64}};
    gert::StorageShape output_shape = {{32, 64}, {32, 64}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_bf16_int64_deterministic_nondetermin_dtype)
{
    gert::StorageShape var_shape = {{16, 32}, {16, 32}};
    gert::StorageShape indices_shape = {{8, 2}, {8, 2}};
    gert::StorageShape updates_shape = {{8, 32}, {8, 32}};
    gert::StorageShape output_shape = {{16, 32}, {16, 32}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_BF16, ge::DT_INT64, ge::DT_BF16, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_simd_single_col_large_indices)
{
    gert::StorageShape var_shape = {{1, 2048}, {1, 2048}};
    gert::StorageShape indices_shape = {{5000, 2}, {5000, 2}};
    gert::StorageShape updates_shape = {{5000, 2048}, {5000, 2048}};
    gert::StorageShape output_shape = {{1, 2048}, {1, 2048}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_sort_branch_small_after_axis)
{
    gert::StorageShape var_shape = {{2, 8}, {2, 8}};
    gert::StorageShape indices_shape = {{100, 2}, {100, 2}};
    gert::StorageShape updates_shape = {{100, 8}, {100, 8}};
    gert::StorageShape output_shape = {{2, 8}, {2, 8}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_deterministic_cast_int16_int64_idx)
{
    gert::StorageShape var_shape = {{256, 1}, {256, 1}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 1}, {5, 1}};
    gert::StorageShape output_shape = {{256, 1}, {256, 1}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int32_deterministic_cast_int16_int32_idx)
{
    gert::StorageShape var_shape = {{256, 1}, {256, 1}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 1}, {5, 1}};
    gert::StorageShape output_shape = {{256, 1}, {256, 1}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_deterministic_cast_int32_large_var_in_axis)
{
    gert::StorageShape var_shape = {{32768, 1}, {32768, 1}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 1}, {5, 1}};
    gert::StorageShape output_shape = {{32768, 1}, {32768, 1}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_deterministic_opti_branch)
{
    gert::StorageShape var_shape = {{1000, 8}, {1000, 8}};
    gert::StorageShape indices_shape = {{40, 2}, {40, 2}};
    gert::StorageShape updates_shape = {{40, 8}, {40, 8}};
    gert::StorageShape output_shape = {{1000, 8}, {1000, 8}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_empty_indices)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{0, 2}, {0, 2}};
    gert::StorageShape updates_shape = {{0, 20}, {0, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_int64_int64_ub_large_slice)
{
    gert::StorageShape var_shape = {{1, 20000}, {1, 20000}};
    gert::StorageShape indices_shape = {{1, 2}, {1, 2}};
    gert::StorageShape updates_shape = {{1, 20000}, {1, 20000}};
    gert::StorageShape output_shape = {{1, 20000}, {1, 20000}};
    ExecuteTestCase(ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_deterministic_rank1_small)
{
    gert::StorageShape var_shape = {{64}, {64}};
    gert::StorageShape indices_shape = {{40, 1}, {40, 1}};
    gert::StorageShape updates_shape = {{40}, {40}};
    gert::StorageShape output_shape = {{64}, {64}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}

TEST_F(ScatterNdAddTiling, test_tiling_var_shape_size_zero)
{
    gert::StorageShape var_shape = {{0, 20}, {0, 20}};
    gert::StorageShape indices_shape = {{5, 2}, {5, 2}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{0, 20}, {0, 20}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0,
                    ge::GRAPH_FAILED);
}

TEST_F(ScatterNdAddTiling, test_tiling_indices_last_dim_zero)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 0}, {5, 0}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0,
                    ge::GRAPH_FAILED);
}

TEST_F(ScatterNdAddTiling, test_tiling_rank_size_exceed_max)
{
    gert::StorageShape var_shape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape indices_shape = {{1, 9}, {1, 9}};
    gert::StorageShape updates_shape = {{1, 2}, {1, 2}};
    gert::StorageShape output_shape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0,
                    ge::GRAPH_FAILED);
}

TEST_F(ScatterNdAddTiling, test_tiling_output_rank_less_than_indices_last_dim)
{
    gert::StorageShape var_shape = {{10, 20}, {10, 20}};
    gert::StorageShape indices_shape = {{5, 3}, {5, 3}};
    gert::StorageShape updates_shape = {{5, 20}, {5, 20}};
    gert::StorageShape output_shape = {{10, 20}, {10, 20}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0,
                    ge::GRAPH_FAILED);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_simd_single_col_large_after_axis)
{
    gert::StorageShape var_shape = {{1, 16384}, {1, 16384}};
    gert::StorageShape indices_shape = {{5000, 2}, {5000, 2}};
    gert::StorageShape updates_shape = {{5000, 16384}, {5000, 16384}};
    gert::StorageShape output_shape = {{1, 16384}, {1, 16384}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_simd_split_large_after_axis)
{
    gert::StorageShape var_shape = {{1, 16384}, {1, 16384}};
    gert::StorageShape indices_shape = {{1000, 2}, {1000, 2}};
    gert::StorageShape updates_shape = {{1000, 16384}, {1000, 16384}};
    gert::StorageShape output_shape = {{1, 16384}, {1, 16384}};
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape, 0);
}

TEST_F(ScatterNdAddTiling, test_tiling_fp32_int64_deterministic_no_cast_large_var_in_axis)
{
    gert::StorageShape var_shape = {{2147483648}, {2147483648}};
    gert::StorageShape indices_shape = {{5, 1}, {5, 1}};
    gert::StorageShape updates_shape = {{5}, {5}};
    gert::StorageShape output_shape = {{2147483648}, {2147483648}};
    int32_t deterministic = 1;
    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, var_shape, indices_shape, updates_shape, output_shape,
                    deterministic);
}
