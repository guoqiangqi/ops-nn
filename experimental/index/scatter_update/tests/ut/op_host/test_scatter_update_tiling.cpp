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
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
const char* g_compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 48}
                        })";

void RunScatterUpdateTilingTest(ge::DataType dataType, int64_t axis, ge::graphStatus expected)
{
    // 形状构造照搬已合入主干的官方 ST 基准 index/scatter/tests/st/atk_aclnnInplaceScatterUpdate.json：
    // data 四维 {1,7,1,7}，indices 一维 {1}，updates 与 data 维度数量和大小一致，axis=-2
    gert::StorageShape data_shape = {{1, 7, 1, 7}, {1, 7, 1, 7}};
    gert::StorageShape indices_shape = {{1}, {1}};
    gert::StorageShape updates_shape = {{1, 7, 1, 7}, {1, 7, 1, 7}};
    gert::StorageShape out_shape = {{1, 7, 1, 7}, {1, 7, 1, 7}};

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(g_compileInfoString, soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct ScatterUpdateCompileInfo {};
    ScatterUpdateCompileInfo compile_info;

    std::string op_type("ScatterUpdate");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(g_compileInfoString), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&data_shape, &indices_shape, &updates_shape})
                      .OutputShapes({&out_shape})
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>((int64_t)axis)}})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    EXPECT_EQ(tiling_func(tiling_context), expected);
}
} // namespace

class ScatterUpdateTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterUpdateTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterUpdateTiling TearDown" << std::endl; }
};

TEST_F(ScatterUpdateTiling, scatter_update_float32_success)
{
    RunScatterUpdateTilingTest(ge::DT_FLOAT, -2, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTiling, scatter_update_float16_success)
{
    RunScatterUpdateTilingTest(ge::DT_FLOAT16, -2, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTiling, scatter_update_bf16_success)
{
    RunScatterUpdateTilingTest(ge::DT_BF16, -2, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTiling, scatter_update_int8_success)
{
    RunScatterUpdateTilingTest(ge::DT_INT8, -2, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTiling, scatter_update_axis_out_of_range)
{
    // data 是 4 维，axis=4 越界，tiling 应返回失败
    RunScatterUpdateTilingTest(ge::DT_FLOAT, 4, ge::GRAPH_FAILED);
}
