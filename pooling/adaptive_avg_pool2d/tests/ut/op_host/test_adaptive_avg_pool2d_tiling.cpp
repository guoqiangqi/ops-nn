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
 * \file test_adaptive_avg_pool2d_tiling.cpp
 * \brief Tiling测试 - TestAdaptiveAvgPool2dTiling
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include <string>

#include "../../../../op_host/arch35/adaptive_avg_pool2d_small_kernel_tiling.h"
#include "../../../../op_host/arch35/adaptive_avg_pool2d_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class TestAdaptiveAvgPool2dTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "TestAdaptiveAvgPool2dTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "TestAdaptiveAvgPool2dTiling TearDown" << std::endl;
    }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    if (tiling_data == nullptr) {
        return "";
    }
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }
    return result;
}

/**
 * 辅助函数：执行tiling测试用例
 * @param x_shape 输入shape
 * @param y_shape 输出shape
 * @param dtype 数据类型
 * @param output_size 输出尺寸属性
 * @param expect_tiling_key 期望的tilingkey
 * @param expect_success 期望是否成功
 */
static void ExecuteTilingTestCase(
    gert::StorageShape& x_shape, gert::StorageShape& y_shape, ge::DataType dtype, std::vector<int64_t> output_size,
    uint64_t expect_tiling_key, bool expect_success = true)
{
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};

    fe::PlatFormInfos platFormInfo;
    optiling::AdaptiveAvgPool2dCompileInfo compileInfo;
    GetPlatFormInfos(compile_info_string.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platFormInfo.Init();

    std::string opType("AdaptiveAvgPool2d");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platFormInfo)})
            .Outputs(std::vector<void*>{&compileInfo})
            .Build();

    ASSERT_TRUE((kernel_holder.GetContext<gert::TilingParseContext>())->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", socVersion);
    ASSERT_EQ(tiling_parse_func((kernel_holder.GetContext<gert::KernelContext>())), ge::GRAPH_SUCCESS);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"output_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(output_size)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    auto result = tiling_func(tiling_context);
    if (expect_success) {
        EXPECT_EQ(result, ge::GRAPH_SUCCESS);
        // 校验tilingkey
        auto tiling_key = tiling_context->GetTilingKey();
        EXPECT_EQ(tiling_key, expect_tiling_key);
    } else {
        EXPECT_EQ(result, ge::GRAPH_FAILED);
    }
}

// 测试用例1: simt - 4D
TEST_F(TestAdaptiveAvgPool2dTiling, test_small_kernel_ub_not_enough)
{
    gert::StorageShape x_shape = {{3, 1, 79, 109}, {3, 1, 79, 109}};
    gert::StorageShape y_shape = {{3, 1, 68, 46}, {3, 1, 68, 46}};
    ExecuteTilingTestCase(x_shape, y_shape, ge::DT_FLOAT16, {68, 46}, 0, true);
}

// 测试用例2: simt - 3D
TEST_F(TestAdaptiveAvgPool2dTiling, test_small_kernel_ub_not_enough)
{
    gert::StorageShape x_shape = {{2, 9226, 3}, {2, 9226, 3}};
    gert::StorageShape y_shape = {{2, 88, 53}, {2, 88, 53}};
    ExecuteTilingTestCase(x_shape, y_shape, ge::DT_FLOAT16, {88, 53}, 0, true);
}