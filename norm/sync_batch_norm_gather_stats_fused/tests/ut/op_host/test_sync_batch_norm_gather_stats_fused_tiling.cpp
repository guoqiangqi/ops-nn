/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "any_value.h"

using namespace std;
using namespace Ops::NN;

struct SyncBatchNormGatherStatsFusedCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t blockSize = 0;
    int64_t vlFp32 = 0;
    bool isRegBase = false;
};

class SyncBatchNormGatherStatsFusedTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SyncBatchNormGatherStatsFusedTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SyncBatchNormGatherStatsFusedTiling TearDown" << std::endl; }
};

TEST_F(SyncBatchNormGatherStatsFusedTiling, test_case_101_fp32)
{
    size_t N = 4;
    size_t C = 256;
    
    // 输入shape定义
    gert::StorageShape mean_shape = {{N, C}, {N, C}};        // mean: [N, C]
    gert::StorageShape invstd_shape = {{N, C}, {N, C}};      // invstd: [N, C]
    gert::StorageShape counts_shape = {{N}, {N}};            // counts: [N]
    gert::StorageShape runningVar_shape = {{C}, {C}};        // runningVar: [C]
    gert::StorageShape countsSum_shape = {{1}, {1}};         // countsSum: [1]
    
    // 输出shape定义
    gert::StorageShape meanAllOut_shape = {{C}, {C}};        // meanAllOut: [C]
    gert::StorageShape invstdAllOut_shape = {{C}, {C}};      // invstdAllOut: [C]
    gert::StorageShape runningVarOut_shape = {{C}, {C}};     // runningVarOut: [C]

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "CORE_NUM": 48}
                          })";
    
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    SyncBatchNormGatherStatsFusedCompileInfo compile_info;

    std::string op_type("SyncBatchNormGatherStatsFused");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
        .KernelIONum(2, 1)
        .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
        .Outputs({&compile_info})
        .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType("SyncBatchNormGatherStatsFused")
        .NodeIoNum(5, 3)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&mean_shape, &invstd_shape, &counts_shape, &runningVar_shape, &countsSum_shape})
        .OutputShapes({&meanAllOut_shape, &invstdAllOut_shape, &runningVarOut_shape})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // mean
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // invstd
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // counts (always FLOAT)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // runningVar
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // countsSum (always FLOAT)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)     // meanAllOut
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)     // invstdAllOut
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)     // runningVarOut
        .NodeAttrs({{"momentum",  Ops::NN::AnyValue::CreateFrom<float>(0.1f)},
                    {"eps",  Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get())
        .Workspace(ws_size)
        .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 101);
}

TEST_F(SyncBatchNormGatherStatsFusedTiling, test_case_102_fp16)
{
    size_t N = 4;
    size_t C = 256;
    
    gert::StorageShape mean_shape = {{N, C}, {N, C}};
    gert::StorageShape invstd_shape = {{N, C}, {N, C}};
    gert::StorageShape counts_shape = {{N}, {N}};
    gert::StorageShape runningVar_shape = {{C}, {C}};
    gert::StorageShape countsSum_shape = {{1}, {1}};
    
    gert::StorageShape meanAllOut_shape = {{C}, {C}};
    gert::StorageShape invstdAllOut_shape = {{C}, {C}};
    gert::StorageShape runningVarOut_shape = {{C}, {C}};

    string compile_info_string = R"({"hardware_info": {"CORE_NUM": 48}})";
    
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    SyncBatchNormGatherStatsFusedCompileInfo compile_info;

    std::string op_type("SyncBatchNormGatherStatsFused");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
        .KernelIONum(2, 1)
        .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
        .Outputs({&compile_info})
        .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType("SyncBatchNormGatherStatsFused")
        .NodeIoNum(5, 3)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&mean_shape, &invstd_shape, &counts_shape, &runningVar_shape, &countsSum_shape})
        .OutputShapes({&meanAllOut_shape, &invstdAllOut_shape, &runningVarOut_shape})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"momentum",  Ops::NN::AnyValue::CreateFrom<float>(0.1f)},
                    {"eps",  Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get())
        .Workspace(ws_size)
        .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 102);
}

TEST_F(SyncBatchNormGatherStatsFusedTiling, test_case_301_fp32_first_axis)
{
    size_t N = 256;
    size_t C = 4;
    
    gert::StorageShape mean_shape = {{N, C}, {N, C}};
    gert::StorageShape invstd_shape = {{N, C}, {N, C}};
    gert::StorageShape counts_shape = {{N}, {N}};
    gert::StorageShape runningVar_shape = {{C}, {C}};
    gert::StorageShape countsSum_shape = {{1}, {1}};
    
    gert::StorageShape meanAllOut_shape = {{C}, {C}};
    gert::StorageShape invstdAllOut_shape = {{C}, {C}};
    gert::StorageShape runningVarOut_shape = {{C}, {C}};

    string compile_info_string = R"({"hardware_info": {"CORE_NUM": 48}})";
    
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    SyncBatchNormGatherStatsFusedCompileInfo compile_info;

    std::string op_type("SyncBatchNormGatherStatsFused");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
        .KernelIONum(2, 1)
        .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
        .Outputs({&compile_info})
        .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType("SyncBatchNormGatherStatsFused")
        .NodeIoNum(5, 3)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&mean_shape, &invstd_shape, &counts_shape, &runningVar_shape, &countsSum_shape})
        .OutputShapes({&meanAllOut_shape, &invstdAllOut_shape, &runningVarOut_shape})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"momentum",  Ops::NN::AnyValue::CreateFrom<float>(0.1f)},
                    {"eps",  Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get())
        .Workspace(ws_size)
        .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 301);
}