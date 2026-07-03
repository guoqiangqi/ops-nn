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
 * \file test_scatter_update_tiling.cpp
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
#include "../../../op_host/arch35/scatter_update_tiling_arch35.h"

using namespace std;
using namespace ge;
using namespace optiling;

class ScatterUpdateTilingUT : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterUpdateTilingUT SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ScatterUpdateTilingUT TearDown" << std::endl;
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

struct ScatterUpdateParam {
    ge::DataType var_dtype;
    ge::DataType indices_dtype;
    gert::StorageShape var_shape;
    gert::StorageShape indices_shape;
    gert::StorageShape updates_shape;
};

static const string k_compile_info_string = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false,
                      "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l0c2ub": true,
                      "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 64}
                  })";

static void InitPlatform(
    fe::PlatFormInfos& platform_info, map<string, string>& soc_infos, map<string, string>& aicore_spec,
    map<string, string>& intrinsics)
{
    GetPlatFormInfos(k_compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    platform_info.Init();
    platform_info.SetPlatformRes("SoCInfo", soc_infos);
    platform_info.SetPlatformRes("AICoreSpec", aicore_spec);
    platform_info.SetCoreNumByCoreType("AICore");
    platform_info.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
}

static void ExecuteTestCase(const ScatterUpdateParam& param, ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    std::string op_type("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platform_info;
    InitPlatform(platform_info, soc_infos, aicore_spec, intrinsics);

    optiling::ScatterUpdateCompileInfo compile_info;
    compile_info.core_num = 64;
    compile_info.ub_size = 253952;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(k_compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param_data = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param_data, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape var_shape = param.var_shape;
    gert::StorageShape indices_shape = param.indices_shape;
    gert::StorageShape updates_shape = param.updates_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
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
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param_data.get())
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
    ASSERT_GT(tiling_key, 0u);
    auto tiling_data_result = tiling_data_to_str(tiling_context->GetRawTilingData());
    ASSERT_GT(tiling_data_result.length(), 0);
}

// FLOAT var, INT32 indices
TEST_F(ScatterUpdateTilingUT, tiling_float_int32_2d)
{
    ScatterUpdateParam param;
    param.var_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{8, 4}, {8, 4}};
    param.indices_shape = {{5}, {5}};
    param.updates_shape = {{5, 4}, {5, 4}};
    ExecuteTestCase(param);
}

// FLOAT16 var, INT32 indices
TEST_F(ScatterUpdateTilingUT, tiling_float16_int32_2d)
{
    ScatterUpdateParam param;
    param.var_dtype = ge::DT_FLOAT16;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{16, 64}, {16, 64}};
    param.indices_shape = {{10}, {10}};
    param.updates_shape = {{10, 64}, {10, 64}};
    ExecuteTestCase(param);
}

// INT32 var, INT32 indices
TEST_F(ScatterUpdateTilingUT, tiling_int32_int32_2d)
{
    ScatterUpdateParam param;
    param.var_dtype = ge::DT_INT32;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{10, 6}, {10, 6}};
    param.indices_shape = {{3}, {3}};
    param.updates_shape = {{3, 6}, {3, 6}};
    ExecuteTestCase(param);
}

// Error case: unsupported var dtype (DT_BOOL)
TEST_F(ScatterUpdateTilingUT, tiling_invalid_var_dtype)
{
    ScatterUpdateParam param;
    param.var_dtype = ge::DT_BOOL;
    param.indices_dtype = ge::DT_INT32;
    param.var_shape = {{8, 4}, {8, 4}};
    param.indices_shape = {{5}, {5}};
    param.updates_shape = {{5, 4}, {5, 4}};
    ExecuteTestCase(param, ge::GRAPH_FAILED);
}
