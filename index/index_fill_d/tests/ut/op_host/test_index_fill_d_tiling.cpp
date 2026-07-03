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
 * \file test_index_fill_d_tiling.cpp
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
#include "../../../op_host/arch35/index_fill_d_tiling.h"

using namespace std;
using namespace ge;
using namespace optiling;

class IndexFillDTilingTest : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "IndexFillDTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "IndexFillDTiling TearDown" << std::endl;
    }
};

struct IndexFillDTestParam {
    gert::StorageShape shape;
    int64_t dim;
    ge::DataType x_dtype;
    ge::DataType assist1_dtype;
    ge::DataType assist2_dtype;
    ge::DataType y_dtype;
    ge::graphStatus expected_status;
};

static void ExecuteTestCase(const IndexFillDTestParam& param)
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

    optiling::IndexFillDCompileInfo compile_info;

    string op_type("IndexFillD");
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

    gert::StorageShape s = param.shape;

    auto holder = gert::TilingContextFaker()
                       .SetOpType(op_type)
                       .NodeIoNum(3, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&s, &s, &s})
                       .OutputShapes({&s})
                       .CompileInfo(&compile_info)
                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                       .NodeInputTd(0, param.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(1, param.assist1_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(2, param.assist2_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeOutputTd(0, param.y_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(param.dim)}})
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
        ASSERT_EQ(tiling_key, 200);
        auto raw_tiling_data = tiling_context->GetRawTilingData();
        ASSERT_NE(raw_tiling_data, nullptr);
        ASSERT_GT(raw_tiling_data->GetDataSize(), 0);
    }
}

static void VerifyRawTilingData(gert::TilingContext* tiling_context,
                                int64_t exp_normal_core_data, int64_t exp_tail_core_data,
                                int64_t exp_ub_factor, int64_t exp_tail_ub_factor,
                                int64_t exp_tail_core_tail_ub_factor, int64_t exp_normal_core_loop,
                                int64_t exp_tail_core_loop)
{
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);

    optiling::IndexFillDTilingData expected_data;
    expected_data.set_normalCoreData(exp_normal_core_data);
    expected_data.set_tailCoreData(exp_tail_core_data);
    expected_data.set_ubFactor(exp_ub_factor);
    expected_data.set_tailUbFactor(exp_tail_ub_factor);
    expected_data.set_tailCoreTailUbFactor(exp_tail_core_tail_ub_factor);
    expected_data.set_normalCoreLoop(exp_normal_core_loop);
    expected_data.set_tailCoreLoop(exp_tail_core_loop);

    std::vector<char> expected_buffer(expected_data.GetDataSize());
    expected_data.SaveToBuffer(expected_buffer.data(), expected_buffer.size());

    ASSERT_EQ(raw_tiling_data->GetDataSize(), expected_data.GetDataSize());
    ASSERT_EQ(memcmp(raw_tiling_data->GetData(), expected_buffer.data(), expected_data.GetDataSize()), 0);
}

// Case 1: FLOAT, 1D (10000), dim=0
TEST_F(IndexFillDTilingTest, test_tiling_float_1d_large_dim0)
{
    IndexFillDTestParam param;
    param.shape = {{10000}, {10000}};
    param.dim = 0;
    param.x_dtype = ge::DT_FLOAT;
    param.assist1_dtype = ge::DT_FLOAT;
    param.assist2_dtype = ge::DT_FLOAT;
    param.y_dtype = ge::DT_FLOAT;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

// Case 2: FLOAT, 2D small (4x5=20), dim=0 - with RawTilingData verification
TEST_F(IndexFillDTilingTest, test_tiling_float_2d_small_dim0)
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

    optiling::IndexFillDCompileInfo compile_info;

    string op_type("IndexFillD");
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

    gert::StorageShape s = {{4, 5}, {4, 5}};

    auto holder = gert::TilingContextFaker()
                       .SetOpType(op_type)
                       .NodeIoNum(3, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&s, &s, &s})
                       .OutputShapes({&s})
                       .CompileInfo(&compile_info)
                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                       .TilingData(param_holder.get())
                       .Workspace(ws_size)
                       .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling_context->GetTilingKey(), 200);

    VerifyRawTilingData(tiling_context, 20, 20, 6144, 20, 20, 1, 1);
}

// Case 3: FLOAT, 2D large (200x300=60000), dim=1
TEST_F(IndexFillDTilingTest, test_tiling_float_2d_large_dim1)
{
    IndexFillDTestParam param;
    param.shape = {{200, 300}, {200, 300}};
    param.dim = 1;
    param.x_dtype = ge::DT_FLOAT;
    param.assist1_dtype = ge::DT_FLOAT;
    param.assist2_dtype = ge::DT_FLOAT;
    param.y_dtype = ge::DT_FLOAT;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

// Case 4: INT32, 1D (500), dim=0
TEST_F(IndexFillDTilingTest, test_tiling_int32_1d_small_dim0)
{
    IndexFillDTestParam param;
    param.shape = {{500}, {500}};
    param.dim = 0;
    param.x_dtype = ge::DT_INT32;
    param.assist1_dtype = ge::DT_INT32;
    param.assist2_dtype = ge::DT_INT32;
    param.y_dtype = ge::DT_INT32;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

// Case 5: FLOAT16, 3D (4x3x2=24), dim=-1
TEST_F(IndexFillDTilingTest, test_tiling_fp16_3d_dim_minus1)
{
    IndexFillDTestParam param;
    param.shape = {{4, 3, 2}, {4, 3, 2}};
    param.dim = -1;
    param.x_dtype = ge::DT_FLOAT16;
    param.assist1_dtype = ge::DT_FLOAT16;
    param.assist2_dtype = ge::DT_FLOAT16;
    param.y_dtype = ge::DT_FLOAT16;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

// Case 6: BF16, 2D large (50x100=5000), dim=0 - with RawTilingData verification
TEST_F(IndexFillDTilingTest, test_tiling_bf16_2d_large_dim0)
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

    optiling::IndexFillDCompileInfo compile_info;

    string op_type("IndexFillD");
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

    gert::StorageShape s = {{50, 100}, {50, 100}};

    auto holder = gert::TilingContextFaker()
                       .SetOpType(op_type)
                       .NodeIoNum(3, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&s, &s, &s})
                       .OutputShapes({&s})
                       .CompileInfo(&compile_info)
                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                       .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                       .TilingData(param_holder.get())
                       .Workspace(ws_size)
                       .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling_context->GetTilingKey(), 200);

    VerifyRawTilingData(tiling_context, 1024, 904, 12288, 1024, 904, 1, 1);
}

// Case 7: BOOL, 2D (16x8=128), dim=0
TEST_F(IndexFillDTilingTest, test_tiling_bool_2d_dim0)
{
    IndexFillDTestParam param;
    param.shape = {{16, 8}, {16, 8}};
    param.dim = 0;
    param.x_dtype = ge::DT_BOOL;
    param.assist1_dtype = ge::DT_BOOL;
    param.assist2_dtype = ge::DT_BOOL;
    param.y_dtype = ge::DT_BOOL;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

// Case 8: INT64, 2D (32x32=1024), dim=1
TEST_F(IndexFillDTilingTest, test_tiling_int64_2d_dim1)
{
    IndexFillDTestParam param;
    param.shape = {{32, 32}, {32, 32}};
    param.dim = 1;
    param.x_dtype = ge::DT_INT64;
    param.assist1_dtype = ge::DT_INT64;
    param.assist2_dtype = ge::DT_INT64;
    param.y_dtype = ge::DT_INT64;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

// Error 1: Unsupported dtype DT_DOUBLE
TEST_F(IndexFillDTilingTest, test_tiling_error_unsupported_dtype)
{
    IndexFillDTestParam param;
    param.shape = {{4, 5}, {4, 5}};
    param.dim = 0;
    param.x_dtype = ge::DT_DOUBLE;
    param.assist1_dtype = ge::DT_DOUBLE;
    param.assist2_dtype = ge::DT_DOUBLE;
    param.y_dtype = ge::DT_DOUBLE;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

// Error 2: Dtype mismatch
TEST_F(IndexFillDTilingTest, test_tiling_error_dtype_mismatch)
{
    IndexFillDTestParam param;
    param.shape = {{4, 5}, {4, 5}};
    param.dim = 0;
    param.x_dtype = ge::DT_FLOAT;
    param.assist1_dtype = ge::DT_INT32;
    param.assist2_dtype = ge::DT_FLOAT;
    param.y_dtype = ge::DT_FLOAT;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}
