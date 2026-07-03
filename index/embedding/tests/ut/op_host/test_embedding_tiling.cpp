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
 * \file test_embedding_tiling.cpp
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
#include "../../../op_host/arch35/embedding_tiling_simt.h"

using namespace std;
using namespace ge;
using namespace optiling;

class EmbeddingTilingUT : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "EmbeddingTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "EmbeddingTiling TearDown" << std::endl;
    }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }
    return result;
}

struct EmbeddingParam {
    ge::DataType x_dtype;
    ge::DataType indices_dtype;
    gert::StorageShape x_shape;
    gert::StorageShape indices_shape;
    gert::StorageShape y_shape;
    uint64_t expect_tiling_key;
};

static void ExecuteTestCase(const EmbeddingParam& param, ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::EmbeddingCompileInfo compile_info;
    std::string op_type("Embedding");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param_holder = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param_holder, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape x_shape = param.x_shape;
    gert::StorageShape indices_shape = param.indices_shape;
    gert::StorageShape y_shape = param.y_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x_shape, &indices_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param_holder.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), status);
    if (status == ge::GRAPH_FAILED) {
        return;
    }
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_GT(tiling_key, 0);
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    ASSERT_GT(raw_tiling_data->GetDataSize(), 0);
    auto tiling_data_result = TilingData2Str(raw_tiling_data);
    ASSERT_GT(tiling_data_result.length(), 0);
}

// FLOAT x, INT32 indices
TEST_F(EmbeddingTilingUT, tiling_float_int32_2d_small)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{7, 8}, {7, 8}};
    param.indices_shape = {{450}, {450}};
    param.y_shape = {{450, 8}, {450, 8}};
    param.expect_tiling_key = 2000000008;
    ExecuteTestCase(param);
}

// INT8 x, INT64 indices
TEST_F(EmbeddingTilingUT, tiling_int8_int64_2d)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_INT8;
    param.indices_dtype = ge::DT_INT64;
    param.x_shape = {{2, 18}, {2, 18}};
    param.indices_shape = {{130}, {130}};
    param.y_shape = {{130, 18}, {130, 18}};
    param.expect_tiling_key = 2000000001;
    ExecuteTestCase(param);
}

// FLOAT x, INT32 indices - medium
TEST_F(EmbeddingTilingUT, tiling_float_int32_2d_medium)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{11, 69}, {11, 69}};
    param.indices_shape = {{800}, {800}};
    param.y_shape = {{800, 69}, {800, 69}};
    param.expect_tiling_key = 2000000004;
    ExecuteTestCase(param);
}

// INT8 x, INT32 indices
TEST_F(EmbeddingTilingUT, tiling_int8_int32_2d)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_INT8;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{12, 69}, {12, 69}};
    param.indices_shape = {{780}, {780}};
    param.y_shape = {{780, 69}, {780, 69}};
    param.expect_tiling_key = 2000000001;
    ExecuteTestCase(param);
}

// FLOAT16 x, INT32 indices
TEST_F(EmbeddingTilingUT, tiling_float16_int32_2d)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_FLOAT16;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{5, 32}, {5, 32}};
    param.indices_shape = {{200}, {200}};
    param.y_shape = {{200, 32}, {200, 32}};
    param.expect_tiling_key = 2000000002;
    ExecuteTestCase(param);
}

// BF16 x, INT32 indices
TEST_F(EmbeddingTilingUT, tiling_bf16_int32_2d)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_BF16;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{3, 32}, {3, 32}};
    param.indices_shape = {{100}, {100}};
    param.y_shape = {{100, 32}, {100, 32}};
    param.expect_tiling_key = 2000000002;
    ExecuteTestCase(param);
}

// INT32 x, INT32 indices
TEST_F(EmbeddingTilingUT, tiling_int32_int32_2d)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_INT32;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{10, 16}, {10, 16}};
    param.indices_shape = {{500}, {500}};
    param.y_shape = {{500, 16}, {500, 16}};
    param.expect_tiling_key = 2000000008;
    ExecuteTestCase(param);
}

// Large shape: INT8 x with INT32 indices
TEST_F(EmbeddingTilingUT, tiling_int8_int32_large)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_INT8;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{1000, 256}, {1000, 256}};
    param.indices_shape = {{5000}, {5000}};
    param.y_shape = {{5000, 256}, {5000, 256}};
    param.expect_tiling_key = 2000000001;
    ExecuteTestCase(param);
}

// Error case: unsupported x dtype (DT_STRING)
TEST_F(EmbeddingTilingUT, tiling_invalid_x_dtype)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_STRING;
    param.indices_dtype = ge::DT_INT32;
    param.x_shape = {{7, 8}, {7, 8}};
    param.indices_shape = {{450}, {450}};
    param.y_shape = {{450, 8}, {450, 8}};
    param.expect_tiling_key = 0;
    ExecuteTestCase(param, ge::GRAPH_FAILED);
}

// Error case: unsupported indices dtype (DT_FLOAT)
TEST_F(EmbeddingTilingUT, tiling_invalid_indices_dtype)
{
    EmbeddingParam param;
    param.x_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_FLOAT;
    param.x_shape = {{7, 8}, {7, 8}};
    param.indices_shape = {{450}, {450}};
    param.y_shape = {{450, 8}, {450, 8}};
    param.expect_tiling_key = 0;
    ExecuteTestCase(param, ge::GRAPH_FAILED);
}
