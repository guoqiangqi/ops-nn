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
 * \file test_softshrink_tiling.cpp
 * \brief Softshrink Tiling UT (arch35 / Ascend950)
 *
 * 仿 leaky_relu tiling UT 范式：单输入 + 单 float attr，覆盖 fp32 / fp16 / bf16 三 dtype 路径。
 * 断言：tiling_func 返回 GRAPH_SUCCESS、tiling_key 与 dtype 对应的 schMode 一致
 *   schMode FP32=0 / FP16=1 / BF16=2（与 softshrink_tiling_key.h 中宏对齐）。
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../../../op_host/arch35/softshrink_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SoftshrinkTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftshrinkTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SoftshrinkTilingTest TearDown" << std::endl;
    }
};

static void RunSoftshrinkTilingCase(gert::StorageShape& shape, ge::DataType dtype, float lambdValue,
                                    uint64_t expectedTilingKey)
{
    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"},
                                                            {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("Softshrink");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::SoftshrinkCompileInfo compile_info;

    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    auto tiling_func = op_impl->tiling;
    auto tiling_parse_func = op_impl->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(1, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape})
                      .OutputShapes({&shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .NodeAttrs({{"lambd", Ops::NN::AnyValue::CreateFrom<float>(lambdValue)}})
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_EQ(tiling_key, expectedTilingKey);
}

TEST_F(SoftshrinkTilingTest, test_softshrink_tiling_fp32)
{
    gert::StorageShape shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    RunSoftshrinkTilingCase(shape, ge::DT_FLOAT, 0.5f, /* expected schMode FP32 */ 0);
}

TEST_F(SoftshrinkTilingTest, test_softshrink_tiling_fp16)
{
    gert::StorageShape shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    RunSoftshrinkTilingCase(shape, ge::DT_FLOAT16, 0.5f, /* expected schMode FP16 */ 1);
}

TEST_F(SoftshrinkTilingTest, test_softshrink_tiling_bf16)
{
    gert::StorageShape shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    RunSoftshrinkTilingCase(shape, ge::DT_BF16, 0.5f, /* expected schMode BF16 */ 2);
}

TEST_F(SoftshrinkTilingTest, test_softshrink_tiling_large_shape)
{
    gert::StorageShape shape = {{1024, 1024}, {1024, 1024}};
    RunSoftshrinkTilingCase(shape, ge::DT_FLOAT, 1.0f, /* expected schMode FP32 */ 0);
}

TEST_F(SoftshrinkTilingTest, test_softshrink_tiling_1d_shape)
{
    gert::StorageShape shape = {{1048576}, {1048576}};
    RunSoftshrinkTilingCase(shape, ge::DT_FLOAT16, 0.1f, /* expected schMode FP16 */ 1);
}
