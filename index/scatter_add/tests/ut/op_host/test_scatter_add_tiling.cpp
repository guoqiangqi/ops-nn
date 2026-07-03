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
 * \file test_scatter_add_tiling.cpp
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
#include "../../../op_host/arch35/scatter_add_tiling.h"

using namespace std;
using namespace ge;

class ScatterAddTilingUT : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterAddTilingUT SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ScatterAddTilingUT TearDown" << std::endl;
    }
};

static string tiling_data_to_str(const gert::TilingData* tiling_data)
{
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }
    return result;
}

struct ScatterAddParam {
    ge::DataType var_dtype;
    ge::DataType indices_dtype;
    gert::StorageShape var_shape;
    gert::StorageShape indices_shape;
    gert::StorageShape updates_shape;
    int32_t deterministic;
};

static void ExecuteTestCase(const ScatterAddParam& param, ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ScatterAddCompileInfo compile_info;
    compile_info.core_num = 64;
    compile_info.ub_size = 253952;

    std::string op_type("ScatterAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param_data = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param_data, nullptr);

    gert::StorageShape var_shape = param.var_shape;
    gert::StorageShape indices_shape = param.indices_shape;
    gert::StorageShape updates_shape = param.updates_shape;

    int32_t det = param.deterministic;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&var_shape, &indices_shape, &updates_shape})
                      .OutputShapes({&var_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.var_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, param.var_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.var_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(&det)
                      .TilingData(param_data.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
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
    ASSERT_GT(tiling_key, 0u);
    auto tiling_data_result = tiling_data_to_str(tiling_context->GetRawTilingData());
    ASSERT_GT(tiling_data_result.length(), 0);
}

// FLOAT var, INT32 indices, SIMD path
TEST_F(ScatterAddTilingUT, tiling_float_int32_2d_simd)
{
    ScatterAddParam param;
    param.var_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{4, 3}, {4, 3}};
    param.indices_shape = {{2}, {2}};
    param.updates_shape = {{2, 3}, {2, 3}};
    param.deterministic = 0;
    ExecuteTestCase(param);
}

// FLOAT16 var, INT32 indices
TEST_F(ScatterAddTilingUT, tiling_float16_int32_2d)
{
    ScatterAddParam param;
    param.var_dtype = ge::DT_FLOAT16;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{10, 64}, {10, 64}};
    param.indices_shape = {{4}, {4}};
    param.updates_shape = {{4, 64}, {4, 64}};
    param.deterministic = 0;
    ExecuteTestCase(param);
}

// UINT8 var, INT32 indices
TEST_F(ScatterAddTilingUT, tiling_uint8_int32_simd)
{
    ScatterAddParam param;
    param.var_dtype = ge::DT_UINT8;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{191, 1, 130}, {191, 1, 130}};
    param.indices_shape = {{65, 133}, {65, 133}};
    param.updates_shape = {{65, 133, 1, 130}, {65, 133, 1, 130}};
    param.deterministic = 0;
    ExecuteTestCase(param);
}

// Error case: unsupported var dtype (DT_STRING)
TEST_F(ScatterAddTilingUT, tiling_invalid_var_dtype)
{
    ScatterAddParam param;
    param.var_dtype = ge::DT_STRING;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{4, 3}, {4, 3}};
    param.indices_shape = {{2}, {2}};
    param.updates_shape = {{2, 3}, {2, 3}};
    param.deterministic = 0;
    ExecuteTestCase(param, ge::GRAPH_FAILED);
}
