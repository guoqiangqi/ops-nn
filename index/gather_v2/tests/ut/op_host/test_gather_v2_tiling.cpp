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
 * \file test_gather_v2_tiling.cpp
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
#include "../../../op_host/arch35/gather_v2_tiling.h"

using namespace std;
using namespace ge;
using namespace optiling;

class GatherV2Tiling : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "GatherV2Tiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "GatherV2Tiling TearDown" << std::endl;
    }
};

struct GatherV2TestParam {
    gert::StorageShape x_shape;
    gert::StorageShape indices_shape;
    gert::StorageShape axis_shape;
    gert::StorageShape out_shape;
    ge::DataType x_dtype;
    ge::DataType indices_dtype;
    int64_t batch_dims;
    bool negative_index_support;
    ge::graphStatus expected_status;
    uint64_t expected_tiling_key;
    bool check_exact_key;
};

static void ExecuteTestCase(const GatherV2TestParam& param)
{
    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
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

    optiling::GatherV2TilingData compile_info;

    string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param_holder = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param_holder, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape x_shape = param.x_shape;
    gert::StorageShape idx_shape = param.indices_shape;
    gert::StorageShape ax_shape = param.axis_shape;
    gert::StorageShape out_shape = param.out_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &idx_shape, &ax_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(param.batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(param.negative_index_support)}})
                      .TilingData(param_holder.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), param.expected_status);
    if (param.expected_status == ge::GRAPH_SUCCESS) {
        auto tiling_key = tiling_context->GetTilingKey();
        ASSERT_GT(tiling_key, 0);
        if (param.check_exact_key) {
            ASSERT_EQ(tiling_key, param.expected_tiling_key);
        }
        auto raw_tiling_data = tiling_context->GetRawTilingData();
        ASSERT_NE(raw_tiling_data, nullptr);
        ASSERT_GT(raw_tiling_data->GetDataSize(), 0);
    }
}

// Case 1: FLOAT 2D small, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_fp32_2d_small)
{
    GatherV2TestParam param;
    param.x_shape = {{5, 4}, {5, 4}};
    param.indices_shape = {{3}, {3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{3, 4}, {3, 4}};
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 2: FLOAT16 2D large inner, SIMD_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_fp16_2d_large_simd_two_dim)
{
    GatherV2TestParam param;
    param.x_shape = {{32, 8192}, {32, 8192}};
    param.indices_shape = {{64}, {64}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{64, 8192}, {64, 8192}};
    param.x_dtype = ge::DT_FLOAT16;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 1000000299UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 3: INT32 2D, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_int32_2d)
{
    GatherV2TestParam param;
    param.x_shape = {{10, 20}, {10, 20}};
    param.indices_shape = {{5}, {5}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{5, 20}, {5, 20}};
    param.x_dtype = ge::DT_INT32;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 4: INT8 1D, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_int8_1d)
{
    GatherV2TestParam param;
    param.x_shape = {{10}, {10}};
    param.indices_shape = {{3}, {3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{3}, {3}};
    param.x_dtype = ge::DT_INT8;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000001UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 5: INT64 2D, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_int64_2d)
{
    GatherV2TestParam param;
    param.x_shape = {{8, 16}, {8, 16}};
    param.indices_shape = {{4}, {4}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{4, 16}, {4, 16}};
    param.x_dtype = ge::DT_INT64;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 6: BF16 3D, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_bf16_3d)
{
    GatherV2TestParam param;
    param.x_shape = {{2, 4, 6}, {2, 4, 6}};
    param.indices_shape = {{3}, {3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{3, 4, 6}, {3, 4, 6}};
    param.x_dtype = ge::DT_BF16;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 7: FLOAT with INT64 indices, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_int64_indices)
{
    GatherV2TestParam param;
    param.x_shape = {{5, 4}, {5, 4}};
    param.indices_shape = {{3}, {3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{3, 4}, {3, 4}};
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT64;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 8: FLOAT16 2D medium, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_fp16_2d_medium)
{
    GatherV2TestParam param;
    param.x_shape = {{64, 32}, {64, 32}};
    param.indices_shape = {{16}, {16}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{16, 32}, {16, 32}};
    param.x_dtype = ge::DT_FLOAT16;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 9: FLOAT multi-dimensional x (4D), SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_fp32_multi_dim)
{
    GatherV2TestParam param;
    param.x_shape = {{3, 4, 5, 6}, {3, 4, 5, 6}};
    param.indices_shape = {{2, 3}, {2, 3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 10: FLOAT 2D with negative_index_support, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_negative_index_support)
{
    GatherV2TestParam param;
    param.x_shape = {{5, 4}, {5, 4}};
    param.indices_shape = {{3}, {3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{3, 4}, {3, 4}};
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = true;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000008UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Case 11: INT32 1D, SIMT_TWO_DIM path
TEST_F(GatherV2Tiling, test_tiling_int32_1d)
{
    GatherV2TestParam param;
    param.x_shape = {{50}, {50}};
    param.indices_shape = {{10}, {10}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{10}, {10}};
    param.x_dtype = ge::DT_INT32;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_SUCCESS;
    param.expected_tiling_key = 2000000004UL;
    param.check_exact_key = true;
    ExecuteTestCase(param);
}

// Error Case 1: Invalid indices dtype (DT_FLOAT)
TEST_F(GatherV2Tiling, test_tiling_error_indices_dtype)
{
    GatherV2TestParam param;
    param.x_shape = {{5, 4}, {5, 4}};
    param.indices_shape = {{3}, {3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{3, 4}, {3, 4}};
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_FLOAT;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_FAILED;
    param.expected_tiling_key = 0;
    param.check_exact_key = false;
    ExecuteTestCase(param);
}

// Error Case 2: Invalid x dtype (DT_UNDEFINED)
TEST_F(GatherV2Tiling, test_tiling_error_x_dtype)
{
    GatherV2TestParam param;
    param.x_shape = {{5, 4}, {5, 4}};
    param.indices_shape = {{3}, {3}};
    param.axis_shape = {{1}, {1}};
    param.out_shape = {{3, 4}, {3, 4}};
    param.x_dtype = ge::DT_UNDEFINED;
    param.indices_dtype = ge::DT_INT32;
    param.batch_dims = 0;
    param.negative_index_support = false;
    param.expected_status = ge::GRAPH_FAILED;
    param.expected_tiling_key = 0;
    param.check_exact_key = false;
    ExecuteTestCase(param);
}
