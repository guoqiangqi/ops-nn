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
 * \file test_scatter_nd_update_tiling.cpp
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
#include "../../../op_host/arch35/scatter_nd_update_tiling_regbase.h"

using namespace std;
using namespace ge;
using namespace optiling;

class ScatterNdUpdateTilingUT : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterNdUpdateTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ScatterNdUpdateTiling TearDown" << std::endl;
    }
};

struct ScatterNdUpdateTestParam {
    gert::StorageShape var_shape;
    gert::StorageShape indices_shape;
    gert::StorageShape updates_shape;
    gert::StorageShape output_shape;
    ge::DataType var_dtype;
    ge::DataType indices_dtype;
    ge::DataType updates_dtype;
    ge::graphStatus expected_status;
};

static void ExecuteTestCase(const ScatterNdUpdateTestParam& param)
{
    string compile_info_str = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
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
    GetPlatFormInfos(compile_info_str.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ScatterNdUpdateCompileInfo compile_info;

    string op_type("ScatterNdUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_str.c_str()), reinterpret_cast<void*>(&platform_info)})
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

    gert::StorageShape var_s = param.var_shape;
    gert::StorageShape idx_s = param.indices_shape;
    gert::StorageShape upd_s = param.updates_shape;
    gert::StorageShape out_s = param.output_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&var_s, &idx_s, &upd_s})
                      .OutputShapes({&out_s})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.var_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, param.updates_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.var_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param_data.get())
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
        auto raw_tiling_data = tiling_context->GetRawTilingData();
        ASSERT_NE(raw_tiling_data, nullptr);
        ASSERT_GT(raw_tiling_data->GetDataSize(), 0);
    }
}

// tilingKey = 100 (int32 address space) or 200 (int64 address space)

TEST_F(ScatterNdUpdateTilingUT, test_tiling_fp32_int32_small)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{4, 3}, {4, 3}};
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 1}, {2, 1}};
    param.output_shape = {{4, 3}, {4, 3}};
    param.var_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_fp16_int32)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{10, 5}, {10, 5}};
    param.indices_shape = {{3, 2}, {3, 2}};
    param.updates_shape = {{3, 3}, {3, 3}};
    param.output_shape = {{10, 5}, {10, 5}};
    param.var_dtype = ge::DT_FLOAT16;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT16;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_bf16_int32)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{6, 8}, {6, 8}};
    param.indices_shape = {{4, 2}, {4, 2}};
    param.updates_shape = {{4, 6}, {4, 6}};
    param.output_shape = {{6, 8}, {6, 8}};
    param.var_dtype = ge::DT_BF16;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_BF16;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_int64_indices)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{8, 6}, {8, 6}};
    param.indices_shape = {{4, 2}, {4, 2}};
    param.updates_shape = {{4, 4}, {4, 4}};
    param.output_shape = {{8, 6}, {8, 6}};
    param.var_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT64;
    param.updates_dtype = ge::DT_FLOAT;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_int64_var)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{5, 3}, {5, 3}};
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 1}, {2, 1}};
    param.output_shape = {{5, 3}, {5, 3}};
    param.var_dtype = ge::DT_INT64;
    param.indices_dtype = ge::DT_INT64;
    param.updates_dtype = ge::DT_INT64;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_int8_var)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{3, 4}, {3, 4}};
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 2}, {2, 2}};
    param.output_shape = {{3, 4}, {3, 4}};
    param.var_dtype = ge::DT_INT8;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_INT8;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_large_dims_fp16)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{256, 128}, {256, 128}};
    param.indices_shape = {{64, 2}, {64, 2}};
    param.updates_shape = {{64, 64}, {64, 64}};
    param.output_shape = {{256, 128}, {256, 128}};
    param.var_dtype = ge::DT_FLOAT16;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT16;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_bool_var)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{3, 4}, {3, 4}};
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 2}, {2, 2}};
    param.output_shape = {{3, 4}, {3, 4}};
    param.var_dtype = ge::DT_BOOL;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_BOOL;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_error_dtype_mismatch)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{4, 3}, {4, 3}};
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 1}, {2, 1}};
    param.output_shape = {{4, 3}, {4, 3}};
    param.var_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT16; // mismatched with var
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdUpdateTilingUT, test_tiling_error_indices_dims_too_small)
{
    ScatterNdUpdateTestParam param;
    param.var_shape = {{4, 3}, {4, 3}};
    param.indices_shape = {{2}, {2}}; // need dims >= 2
    param.updates_shape = {{2, 1}, {2, 1}};
    param.output_shape = {{4, 3}, {4, 3}};
    param.var_dtype = ge::DT_FLOAT;
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT;
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}
