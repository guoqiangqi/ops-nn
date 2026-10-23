/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>

#include <gtest/gtest.h>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../op_kernel/fast_gelu_v2_tiling_data.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class FastGeluV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FastGeluV2 Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FastGeluV2 Tiling TearDown" << std::endl; }
};

// 与 op_host/fast_gelu_v2_tiling.cpp 中的 TilingParse 模板参数保持一致
struct FastGeluV2CompileInfo {};

static void ExecuteFastGeluV2TilingCase(gert::StorageShape xShape, gert::StorageShape yShape, ge::DataType dtype,
                                        ge::graphStatus expectedResult)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    std::string op_type("FastGeluV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    FastGeluV2CompileInfo compile_info{};

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(1, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tiling_data, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tiling_data.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    auto ret = tiling_func(tiling_context);
    ASSERT_EQ(ret, expectedResult);
    if (expectedResult == ge::GRAPH_SUCCESS) {
        ASSERT_GT(tiling_context->GetBlockDim(), 0);
    }
}

TEST_F(FastGeluV2Tiling, tiling_fp32)
{
    gert::StorageShape xShape = {{4, 8}, {4, 8}};
    gert::StorageShape yShape = {{4, 8}, {4, 8}};
    ExecuteFastGeluV2TilingCase(xShape, yShape, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

// double-buffer 路径（totalNum > 1024）
TEST_F(FastGeluV2Tiling, tiling_fp16_double_buffer)
{
    gert::StorageShape xShape = {{2048}, {}};
    gert::StorageShape yShape = {{2048}, {}};
    ExecuteFastGeluV2TilingCase(xShape, yShape, ge::DT_FLOAT16, ge::GRAPH_SUCCESS);
}

// BF16 提升 FP32 后与 FP16 同款缓冲布局（24/28 B/elem）
TEST_F(FastGeluV2Tiling, tiling_bf16_double_buffer)
{
    gert::StorageShape xShape = {{2048}, {}};
    gert::StorageShape yShape = {{2048}, {}};
    ExecuteFastGeluV2TilingCase(xShape, yShape, ge::DT_BF16, ge::GRAPH_SUCCESS);
}

// 空张量路径：安全 tiling 默认值，Process 循环次数为 0
TEST_F(FastGeluV2Tiling, tiling_empty_tensor)
{
    gert::StorageShape xShape = {{0}, {0}};
    gert::StorageShape yShape = {{0}, {0}};
    ExecuteFastGeluV2TilingCase(xShape, yShape, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

// 输入/输出元素数不一致拒绝
TEST_F(FastGeluV2Tiling, tiling_shape_mismatch_rejected)
{
    gert::StorageShape xShape = {{4, 8}, {4, 8}};
    gert::StorageShape yShape = {{2, 8}, {2, 8}};
    ExecuteFastGeluV2TilingCase(xShape, yShape, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

// 非支持 dtype 拒绝
TEST_F(FastGeluV2Tiling, tiling_invalid_dtype_rejected)
{
    gert::StorageShape xShape = {{4, 8}, {4, 8}};
    gert::StorageShape yShape = {{4, 8}, {4, 8}};
    ExecuteFastGeluV2TilingCase(xShape, yShape, ge::DT_INT8, ge::GRAPH_FAILED);
}
